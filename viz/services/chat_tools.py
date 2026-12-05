"""Herramientas del asistente TECNOMOL (las ejecuta el servidor, no el LLM).

Gemini solo propone llamadas; este módulo busca en la biblioteca, resuelve
nombres en PubChem, predice con el GIN y arma tarjetas con enlace a ``/analyze``.
La API key de Gemini nunca pasa por aquí.

Las declaraciones y resultados van compactos a propósito: cada vuelta de tools
cuenta como tokens de entrada.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from viz.config import TASK_DESCRIPTIONS, TASK_NAMES
from viz.services.library import list_by_family

MAX_LIBRARY_HITS = 4
MAX_PUBCHEM_HITS = 2
MAX_PREDICTIONS = 2
MAX_MOLECULE_CARDS = 3

# Declaraciones cortas (type=function) — menos tokens de entrada por request.
TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "search_library",
        "description": "Busca compuestos del catálogo del visor por nombre o familia química.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "family": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "lookup_compound",
        "description": "Resuelve un nombre químico en PubChem si no está en el catálogo (máx. 2).",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "type": "function",
        "name": "score_tox21",
        "description": (
            "Obtiene puntuaciones del modelo GIN en los 12 ensayos públicos Tox21 "
            "para un SMILES ya conocido. Máx. 2 por mensaje."
        ),
        "parameters": {
            "type": "object",
            "properties": {"smiles": {"type": "string"}},
            "required": ["smiles"],
        },
    },
    {
        "type": "function",
        "name": "show_molecules",
        "description": "Muestra hasta 3 fichas con enlace a /analyze. Solo SMILES ya conocidos.",
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "smiles": {"type": "string"},
                            "name": {"type": "string"},
                            "family": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["smiles", "reason"],
                    },
                },
            },
            "required": ["items"],
        },
    },
]

# Lista corta para el system prompt (sin descripciones largas).
TASK_NAMES_SHORT = ", ".join(TASK_NAMES)


def risk_level(max_prob: float) -> str:
    if max_prob > 0.7:
        return "ALTO"
    if max_prob >= 0.4:
        return "MODERADO"
    return "BAJO"


def analyze_href(smiles: str, name: str = "", family: str = "") -> str:
    """Arma el enlace a la vista de análisis (nunca lo inventa el modelo)."""
    parts = [f"smiles={quote(smiles, safe='')}"]
    if name:
        parts.append(f"name={quote(name, safe='')}")
    if family:
        parts.append(f"family={quote(family, safe='')}")
    return "/analyze?" + "&".join(parts)


def _fold(text: str) -> str:
    folded = unicodedata.normalize("NFD", str(text).lower())
    return "".join(c for c in folded if unicodedata.category(c) != "Mn")


def _library_compounds() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for section in list_by_family():
        family = section.get("family") or ""
        for compound in section.get("compounds") or []:
            smiles = (compound.get("smiles") or "").strip()
            if not smiles:
                continue
            rows.append({
                "name": compound.get("name") or "",
                "family": family,
                "formula": compound.get("formula") or "",
                "smiles": smiles,
                "id": compound.get("id"),
            })
    return rows


_SMILES_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])("
    r"(?:Cl|Br|Si|Na|Ca|Fe|Zn|Cu|Se|As|B|C|N|O|P|S|F|I|H|c|n|o|s|p)"
    r"[A-Za-z0-9@+\-\[\]\(\)=#$:\\/\.%]{3,}"
    r")(?![A-Za-z0-9])"
)
_SMILES_STRUCT = frozenset("()=[]#@+/\\%")


def _silence_rdkit_logs() -> None:
    try:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass


def extract_smiles_from_text(text: str) -> list[str]:
    """Extrae candidatos a SMILES del mensaje del usuario."""
    found: list[str] = []
    for match in _SMILES_TOKEN.finditer(text or ""):
        token = match.group(1)
        if _looks_like_smiles(token):
            found.append(token)
    return found


def _looks_like_smiles(token: str) -> bool:
    if len(token) < 5:
        return False
    if token.isalpha():
        return False
    has_struct = any(ch in token for ch in _SMILES_STRUCT)
    has_digit = any(c.isdigit() for c in token)
    if not has_struct and not has_digit:
        return False
    _silence_rdkit_logs()
    try:
        from rdkit import Chem

        return Chem.MolFromSmiles(token) is not None
    except Exception:
        return False


def canonicalize_smiles(smiles: str) -> str | None:
    _silence_rdkit_logs()
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


@dataclass
class ToolSession:
    """Estado por mensaje: allowlist de SMILES, predicciones y tarjetas."""

    allowed_smiles: set[str] = field(default_factory=set)
    meta_by_smiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    predictions_by_smiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    prediction_count: int = 0
    molecules: list[dict[str, Any]] = field(default_factory=list)

    def allow(self, smiles: str, *, name: str = "", family: str = "", formula: str = "") -> str | None:
        canon = canonicalize_smiles(smiles)
        if not canon:
            return None
        self.allowed_smiles.add(canon)
        prev = self.meta_by_smiles.get(canon, {})
        self.meta_by_smiles[canon] = {
            "name": name or prev.get("name") or "",
            "family": family or prev.get("family") or "",
            "formula": formula or prev.get("formula") or "",
            "smiles": canon,
        }
        return canon

    def is_allowed(self, smiles: str) -> str | None:
        canon = canonicalize_smiles(smiles)
        if canon and canon in self.allowed_smiles:
            return canon
        if smiles.strip() in self.allowed_smiles:
            return smiles.strip()
        return None


def seed_session_from_context(
    session: ToolSession,
    *,
    context_smiles: str | None,
    context_name: str | None,
    user_messages: list[str],
) -> None:
    if context_smiles:
        session.allow(context_smiles, name=context_name or "")
    for text in user_messages:
        for smi in extract_smiles_from_text(text):
            session.allow(smi)


def search_library(query: str, family: str | None = None, *, session: ToolSession) -> dict[str, Any]:
    q = _fold(query or "")
    fam = _fold(family or "") if family else ""
    hits: list[dict[str, Any]] = []
    for row in _library_compounds():
        hay = " ".join([
            _fold(row.get("name") or ""),
            _fold(row.get("family") or ""),
            _fold(row.get("formula") or ""),
            _fold(row.get("smiles") or ""),
        ])
        if q and q not in hay:
            continue
        if fam and fam not in _fold(row.get("family") or ""):
            continue
        canon = session.allow(
            row["smiles"],
            name=row.get("name") or "",
            family=row.get("family") or "",
            formula=row.get("formula") or "",
        )
        if not canon:
            continue
        hits.append({
            "name": row.get("name") or "",
            "family": row.get("family") or "",
            "smiles": canon,
        })
        if len(hits) >= MAX_LIBRARY_HITS:
            break
    return {"n": len(hits), "hits": hits}


def lookup_compound(name: str, *, session: ToolSession) -> dict[str, Any]:
    name = (name or "").strip()
    if not name:
        return {"n": 0, "hits": [], "error": "Nombre vacío."}
    try:
        from viz.services.pubchem import search_compounds

        raw = search_compounds(name, limit=MAX_PUBCHEM_HITS)
    except Exception:
        return {"n": 0, "hits": [], "error": "PubChem no respondió."}

    hits: list[dict[str, Any]] = []
    for row in raw[:MAX_PUBCHEM_HITS]:
        smiles = (row.get("smiles") or "").strip()
        canon = session.allow(
            smiles,
            name=row.get("name") or name,
            family="",
            formula=row.get("formula") or "",
        )
        if not canon:
            continue
        hits.append({"name": row.get("name") or name, "smiles": canon})
    return {"n": len(hits), "hits": hits}


def predict_toxicity(smiles: str, *, session: ToolSession) -> dict[str, Any]:
    canon = session.is_allowed(smiles)
    if not canon:
        maybe = canonicalize_smiles(smiles)
        if maybe and maybe in session.allowed_smiles:
            canon = maybe
        else:
            return {"error": "SMILES no permitido. Usá search_library/lookup_compound o un SMILES del usuario."}

    if session.prediction_count >= MAX_PREDICTIONS:
        return {"error": f"Límite de {MAX_PREDICTIONS} predicciones por mensaje.", "smiles": canon}

    try:
        from viz.services.inference import model_available, predict
    except Exception as exc:
        return {"error": f"Inferencia no disponible: {exc.__class__.__name__}."}

    if not model_available():
        return {"error": "Modelo GIN no disponible.", "smiles": canon}

    try:
        preds = predict(canon)
    except RuntimeError as exc:
        return {"error": str(exc) or "Error al predecir.", "smiles": canon}

    if not preds:
        return {"error": "SMILES inválido.", "smiles": canon}

    session.prediction_count += 1
    max_p = max(preds.values()) if preds else 0.0
    risk = risk_level(max_p)
    top = sorted(preds.items(), key=lambda kv: kv[1], reverse=True)[:3]
    top_tasks = [
        {"task": name, "p": round(prob, 3)}
        for name, prob in top
    ]
    # Guardamos el detalle completo en sesión; al modelo solo le mandamos el resumen.
    full = {
        "smiles": canon,
        "predictions": {k: round(v, 4) for k, v in preds.items()},
        "risk": risk,
        "max_probability": round(max_p, 4),
        "top_tasks": [
            {
                "task": name,
                "description": TASK_DESCRIPTIONS.get(name, ""),
                "probability": round(prob, 4),
            }
            for name, prob in top
        ],
        "meta": session.meta_by_smiles.get(canon, {}),
    }
    session.predictions_by_smiles[canon] = full
    return {"smiles": canon, "risk": risk, "top": top_tasks}


def show_molecules(items: list[dict[str, Any]] | None, *, session: ToolSession) -> dict[str, Any]:
    cards: list[dict[str, Any]] = []
    rejected = 0
    for raw in (items or [])[:MAX_MOLECULE_CARDS * 2]:
        if len(cards) >= MAX_MOLECULE_CARDS:
            break
        if not isinstance(raw, dict):
            rejected += 1
            continue
        smiles = str(raw.get("smiles") or "").strip()
        canon = session.is_allowed(smiles)
        if not canon:
            rejected += 1
            continue
        meta = session.meta_by_smiles.get(canon, {})
        name = str(raw.get("name") or meta.get("name") or "Compuesto").strip() or "Compuesto"
        family = str(raw.get("family") or meta.get("family") or "").strip()
        reason = str(raw.get("reason") or "").strip() or "Candidato para analizar."
        pred = session.predictions_by_smiles.get(canon, {})
        card = {
            "name": name[:80],
            "family": family[:40],
            "smiles": canon,
            "reason": reason[:160],
            "href": analyze_href(canon, name=name, family=family),
        }
        if pred.get("risk"):
            card["risk"] = pred["risk"]
        if pred.get("top_tasks"):
            card["top_tasks"] = pred["top_tasks"]
        cards.append(card)

    session.molecules = cards
    return {
        "shown": len(cards),
        "rejected": rejected,
        "names": [c["name"] for c in cards],
    }


def dispatch_tool(name: str, arguments: dict[str, Any] | None, session: ToolSession) -> dict[str, Any]:
    args = arguments or {}
    if name == "search_library":
        return search_library(
            str(args.get("query") or ""),
            str(args.get("family") or "") or None,
            session=session,
        )
    if name == "lookup_compound":
        return lookup_compound(str(args.get("name") or ""), session=session)
    if name in ("score_tox21", "predict_toxicity"):
        return predict_toxicity(str(args.get("smiles") or ""), session=session)
    if name == "show_molecules":
        items = args.get("items")
        if not isinstance(items, list):
            items = []
        return show_molecules(items, session=session)
    return {"error": f"Herramienta desconocida: {name}"}


def tool_result_payload(result: dict[str, Any]) -> list[dict[str, str]]:
    return [{"type": "text", "text": json.dumps(result, ensure_ascii=False, separators=(",", ":"))}]


# Compat: tests / imports antiguos
TASK_BLURB = TASK_NAMES_SHORT
