"""Cliente Gemini para el asistente TECNOMOL.

La clave se lee solo de ``GEMINI_API_KEY`` en el entorno (Vercel / local).
Nunca se incluye en respuestas HTTP, logs ni mensajes de error al cliente.

Para no hinchar la entrada: prompt corto, historial acotado, resultados de
tools compactos, y encadenamiento de tools con ``previous_interaction_id``
(store=True solo dentro del turno) en lugar de reenviar thoughts firmados.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

from viz.config import (
    TASK_NAMES,
    chat_max_output_tokens,
    chat_model,
    chat_thinking_level,
    gemini_api_key_configured,
)
from viz.services.chat_tools import (
    TASK_NAMES_SHORT,
    TOOL_DECLARATIONS,
    ToolSession,
    dispatch_tool,
    seed_session_from_context,
    tool_result_payload,
)

# search → lookup → predict → show_molecules → texto = hasta 5 llamadas.
MAX_TOOL_ROUNDS = 4
MAX_HISTORY_MESSAGES = 6  # pares user/assistant enviados al modelo
SAFE_ERROR = "No se pudo completar la respuesta del asistente."
RATE_LIMIT_ERROR = "Demasiadas consultas al modelo. Esperá un momento e intentá de nuevo."

_SECRET_PATTERNS = (
    re.compile(r"(?i)gemini[_-]?api[_-]?key\s*[:=]\s*\S+"),
    re.compile(r"(?i)api[_-]?key\s*[:=]\s*['\"]?AIza[^\s'\"]+"),
    re.compile(r"(?i)authorization\s*[:=]\s*\S+"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"AQ\.[A-Za-z0-9_\-]{20,}"),
)


@dataclass
class LlmOutcome:
    reply: str
    suggestions: list[str] = field(default_factory=list)
    molecules: list[dict[str, Any]] = field(default_factory=list)
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


def sanitize_error_text(exc: BaseException | str) -> str:
    """Mensaje seguro para el cliente: sin clave ni headers."""
    text = str(exc) if not isinstance(exc, str) else exc
    if not text:
        return SAFE_ERROR
    lowered = text.lower()
    if "429" in text or "resource exhausted" in lowered or ("rate" in lowered and "limit" in lowered):
        return RATE_LIMIT_ERROR
    for pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return SAFE_ERROR
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key and key in text:
        return SAFE_ERROR
    if len(text) > 240:
        return SAFE_ERROR
    return text


def build_system_prompt(context: Any) -> str:
    """Prompt corto: menos tokens de entrada en cada request."""
    lines = [
        "Asistente TECNOMOL (GNN-GIN + Tox21 + XAI). Español, voseo, claro.",
        "Respuestas orientativas; no reemplazan evaluación toxicológica oficial.",
        "No inventes AUC, ensayos ni GHS: solo tools o contexto de pantalla.",
        "Riesgo: ALTO >70%, MODERADO 40–70%, BAJO <40% (máx. de las 12 dianas).",
        f"Dianas: {TASK_NAMES_SHORT}.",
        "Tools: search_library → (opcional lookup_compound) → predict_toxicity → show_molecules.",
        "En un caso: 1) search_library por familia, 2) predict 1–2 hits, 3) show_molecules, 4) texto breve.",
        "No encadenes más de lo necesario. El XAI/3D está en /analyze.",
    ]

    page = getattr(context, "page", "home") or "home"
    if page == "analysis":
        name = getattr(context, "compound_name", None)
        smiles = getattr(context, "smiles", None)
        risk = getattr(context, "risk", None)
        preds = getattr(context, "predictions", None)
        bits = ["Página: análisis."]
        if name:
            bits.append(f"nombre={name}")
        if smiles:
            bits.append(f"SMILES={smiles}")
        if risk:
            bits.append(f"riesgo={risk}")
        if isinstance(preds, dict) and preds:
            # Solo top-3 en pantalla para no inflar el prompt.
            top = sorted(preds.items(), key=lambda kv: float(kv[1]), reverse=True)[:3]
            bits.append(
                "top=" + ",".join(f"{t}:{float(p):.0%}" for t, p in top if t in TASK_NAMES or True)
            )
        lines.append(" ".join(bits))
    else:
        lines.append("Página: inicio (sin molécula abierta).")

    return "\n".join(lines)


def local_suggestions(page: str, asked: list[str]) -> list[str]:
    home = [
        "¿Qué significan las 12 dianas Tox21?",
        "¿Cómo leo el mapa de importancia XAI?",
        "¿Qué es un SMILES?",
        "¿Cómo se calcula el nivel de riesgo?",
    ]
    analysis = [
        "Explicame estas predicciones",
        "¿Qué átomos influyen más?",
        "¿Cómo se calcula el nivel de riesgo?",
        "Buscame azoles relacionados",
    ]
    pool = analysis if page == "analysis" else home
    asked_fold = {a.strip().lower() for a in asked if a}
    return [s for s in pool if s.strip().lower() not in asked_fold][:4]


def _get_client():
    if not gemini_api_key_configured():
        raise RuntimeError("Asistente no configurado")
    try:
        from google import genai
    except ImportError:
        try:
            import google.genai as genai  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError(
                "Falta el paquete google-genai en el servidor. "
                "Revisá requirements.txt / pyproject.toml en el despliegue."
            ) from exc
    return genai.Client()


def _usage_dict(interaction: Any) -> dict[str, int]:
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return {}
    out: dict[str, int] = {}
    for key in (
        "total_input_tokens",
        "total_output_tokens",
        "total_thought_tokens",
        "total_tool_use_tokens",
        "total_tokens",
    ):
        val = getattr(usage, key, None)
        if val is None and isinstance(usage, dict):
            val = usage.get(key)
        if isinstance(val, (int, float)):
            out[key] = int(val)
    return out


def _merge_usage(acc: dict[str, int], part: dict[str, int]) -> dict[str, int]:
    for key, val in part.items():
        acc[key] = acc.get(key, 0) + int(val)
    return acc


def _function_calls(steps: list[Any]) -> list[Any]:
    out = []
    for step in steps or []:
        stype = getattr(step, "type", None) or (step.get("type") if isinstance(step, dict) else None)
        if stype == "function_call":
            out.append(step)
    return out


def _output_text(interaction: Any) -> str:
    text = getattr(interaction, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    parts: list[str] = []
    for step in getattr(interaction, "steps", None) or []:
        stype = getattr(step, "type", None)
        if stype in ("model_output", "text"):
            content = getattr(step, "content", None) or []
            for block in content:
                btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
                if btype == "text":
                    t = getattr(block, "text", None) or (block.get("text") if isinstance(block, dict) else None)
                    if t:
                        parts.append(str(t))
    return "".join(parts).strip()


def _fc_name(step: Any) -> str:
    return str(getattr(step, "name", None) or (step.get("name") if isinstance(step, dict) else "") or "")


def _fc_id(step: Any) -> str | None:
    return getattr(step, "id", None) or (step.get("id") if isinstance(step, dict) else None)


def _fc_args(step: Any) -> dict[str, Any]:
    raw = getattr(step, "arguments", None)
    if raw is None and isinstance(step, dict):
        raw = step.get("arguments")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _history_from_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """Historial corto (solo texto). Sin thoughts — eso lo guarda el servidor en el turno."""
    trimmed = list(messages)[-MAX_HISTORY_MESSAGES:]
    history: list[dict[str, Any]] = []
    for msg in trimmed:
        role = getattr(msg, "role", None) or msg.get("role")
        content = getattr(msg, "content", None) or msg.get("content") or ""
        content = str(content).strip()
        if not content:
            continue
        # Recortar mensajes muy largos del historial.
        if len(content) > 1500:
            content = content[:1500] + "…"
        if role == "user":
            history.append({
                "type": "user_input",
                "content": [{"type": "text", "text": content}],
            })
        elif role == "assistant":
            history.append({
                "type": "model_output",
                "content": [{"type": "text", "text": content}],
            })
    return history


def _generation_config(*, force_text: bool = False) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "thinking_level": chat_thinking_level(),
        "max_output_tokens": chat_max_output_tokens(),
    }
    if force_text:
        # Evita otra function_call cuando ya hay que cerrar con prosa.
        cfg["tool_choice"] = "none"
    return cfg


def _delete_interaction(client: Any, interaction_id: str | None) -> None:
    if not interaction_id:
        return
    try:
        deleter = getattr(client.interactions, "delete", None)
        if callable(deleter):
            deleter(interaction_id)
    except Exception:
        pass


def run_chat_turn(
    messages: list[Any],
    context: Any,
    *,
    client: Any | None = None,
) -> LlmOutcome:
    """Loop de herramientas (máx. 3) + respuesta final.

    Dentro del turno usa ``store=True`` + ``previous_interaction_id`` para no
    reenviar thoughts firmados (el gran costo de entrada). Entre mensajes del
    usuario solo viaja el historial de texto acotado.
    """
    system = build_system_prompt(context)
    session = ToolSession()
    user_texts = [
        str(getattr(m, "content", None) or (m.get("content") if isinstance(m, dict) else "") or "")
        for m in messages
        if (getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else None)) == "user"
    ]
    seed_session_from_context(
        session,
        context_smiles=getattr(context, "smiles", None),
        context_name=getattr(context, "compound_name", None),
        user_messages=user_texts[-2:],  # solo últimos mensajes del usuario
    )

    history = _history_from_messages(messages)
    if not history:
        raise ValueError("messages vacío")

    cli = client or _get_client()
    model_id = chat_model()
    reply = ""
    usage_acc: dict[str, int] = {}
    prev_id: str | None = None
    created_ids: list[str] = []
    pending_results: list[dict[str, Any]] | None = None

    def _create(**kwargs: Any) -> Any:
        nonlocal usage_acc, prev_id
        try:
            interaction = cli.interactions.create(**kwargs)
        except Exception as exc:
            raise RuntimeError(sanitize_error_text(exc)) from exc
        usage_acc = _merge_usage(usage_acc, _usage_dict(interaction))
        iid = getattr(interaction, "id", None)
        if iid:
            prev_id = str(iid)
            created_ids.append(str(iid))
        return interaction

    def _exec_calls(calls: list[Any]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for call in calls:
            name = _fc_name(call)
            args = _fc_args(call)
            result = dispatch_tool(name, args, session)
            results.append({
                "type": "function_result",
                "name": name,
                "call_id": _fc_id(call),
                "result": tool_result_payload(result),
            })
        return results

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            create_kwargs: dict[str, Any] = {
                "model": model_id,
                "system_instruction": system,
                "tools": TOOL_DECLARATIONS,
                "generation_config": _generation_config(),
                "store": True,
            }
            if prev_id is None:
                create_kwargs["input"] = history
            else:
                create_kwargs["previous_interaction_id"] = prev_id
                create_kwargs["input"] = pending_results or []

            interaction = _create(**create_kwargs)
            calls = _function_calls(list(getattr(interaction, "steps", None) or []))
            if not calls:
                reply = _output_text(interaction)
                break
            pending_results = _exec_calls(calls)
        else:
            # Última function_call pendiente (p. ej. show_molecules) + cierre en texto.
            if pending_results and prev_id:
                interaction = _create(
                    model=model_id,
                    system_instruction=system,
                    tools=TOOL_DECLARATIONS,
                    generation_config=_generation_config(),
                    store=True,
                    previous_interaction_id=prev_id,
                    input=pending_results,
                )
                calls = _function_calls(list(getattr(interaction, "steps", None) or []))
                if calls:
                    pending_results = _exec_calls(calls)
                else:
                    reply = _output_text(interaction)
                    pending_results = None

            if not reply:
                interaction = _create(
                    model=model_id,
                    system_instruction=system,
                    tools=TOOL_DECLARATIONS,
                    generation_config=_generation_config(force_text=True),
                    store=True,
                    previous_interaction_id=prev_id,
                    input=pending_results or (
                        "Respondé al usuario en español con lo que ya obtuviste de las herramientas."
                    ),
                )
                reply = _output_text(interaction)
    finally:
        # No acumular conversaciones en el proyecto de AI Studio.
        for iid in created_ids:
            _delete_interaction(cli, iid)

    if not reply:
        reply = (
            "Listo. Revisá las tarjetas de abajo para abrir el análisis, "
            "o pedime otra molécula o diana."
            if session.molecules
            else (
                "El modelo no devolvió texto (suele pasar si se agota el cupo de "
                "tokens en el thinking). Probá de nuevo; si sigue fallando, subí "
                "GEMINI_MAX_OUTPUT_TOKENS o bajá GEMINI_THINKING_LEVEL a low."
            )
        )

    page = getattr(context, "page", "home") or "home"
    asked = [
        str(getattr(m, "content", None) or (m.get("content") if isinstance(m, dict) else "") or "")
        for m in messages
        if (getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else None)) == "user"
    ]
    return LlmOutcome(
        reply=reply,
        suggestions=local_suggestions(page, asked),
        molecules=list(session.molecules),
        model=model_id,
        usage=usage_acc,
    )


def iter_reply_chunks(text: str, size: int = 24) -> Iterator[str]:
    if not text:
        return
    buf = text
    while buf:
        yield buf[:size]
        buf = buf[size:]


async def stream_chat_turn(
    messages: list[Any],
    context: Any,
    *,
    client: Any | None = None,
) -> AsyncIterator[dict[str, Any] | str]:
    outcome = run_chat_turn(messages, context, client=client)
    for chunk in iter_reply_chunks(outcome.reply):
        yield {"delta": chunk}
    if outcome.molecules:
        yield {"molecules": outcome.molecules}
    if outcome.suggestions:
        yield {"suggestions": outcome.suggestions}
