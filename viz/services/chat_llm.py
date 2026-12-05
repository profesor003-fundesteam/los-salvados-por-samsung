"""Cliente Gemini para el asistente TECNOMOL.

La clave se lee solo de ``GEMINI_API_KEY`` en el entorno (Vercel / local).
Nunca se incluye en respuestas HTTP, logs ni mensajes de error al cliente.

Para no hinchar la entrada: prompt corto, historial acotado, resultados de
tools compactos, y encadenamiento de tools con ``previous_interaction_id``
(store=True solo dentro del turno) en lugar de reenviar thoughts firmados.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

from viz.config import (
    TASK_NAMES,
    chat_google_search,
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

GOOGLE_SEARCH_TOOL: dict[str, str] = {"type": "google_search"}

logger = logging.getLogger("viz.chat")

# search → lookup → predict → show_molecules → texto = hasta 5 llamadas.
MAX_TOOL_ROUNDS = 4
MAX_HISTORY_MESSAGES = 6
SAFE_ERROR = "No se pudo completar la respuesta del asistente."
RATE_LIMIT_ERROR = "Demasiadas consultas al modelo. Esperá un momento e intentá de nuevo."
QUOTA_ERROR = (
    "Se agotó la cuota gratuita de Gemini (HTTP 429). "
    "Esperá o revisá el uso en Google AI Studio."
)
PAYMENT_ERROR = (
    "Gemini exige plan de pago para este modelo o cuota (HTTP 402). "
    "Activá billing en Google AI Studio o usá un modelo free."
)
BAD_REQUEST_ERROR = (
    "Gemini rechazó el pedido (HTTP 400). Suele ser un parámetro inválido "
    "del chat; revisá los logs chat_error."
)
CONTENT_BLOCKED_ERROR = (
    "Gemini bloqueó el mensaje con su filtro de seguridad (a veces falla con "
    "temas de biología o química). Reformulá la pregunta o empezá una "
    "conversación nueva con el botón de limpiar."
)
MODEL_ERROR = "El modelo de Gemini no existe o no está habilitado (HTTP 404)."
AUTH_ERROR = "La API key de Gemini fue rechazada. Revisá GEMINI_API_KEY en el entorno."
ABORTED_ERROR = (
    "La solicitud se cortó antes de terminar (HTTP 499 / timeout / cancelación). "
    "Probá de nuevo con una pregunta más corta."
)

_SECRET_PATTERNS = (
    re.compile(r"(?i)gemini[_-]?api[_-]?key\s*[:=]\s*\S+"),
    re.compile(r"(?i)api[_-]?key\s*[:=]\s*['\"]?AIza[^\s'\"]+"),
    re.compile(r"(?i)authorization\s*[:=]\s*\S+"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"AQ\.[A-Za-z0-9_\-]{20,}"),
)
_CODE_RE = re.compile(r"(?i)error code:\s*(\d{3})")
_MSG_RE = re.compile(r"'message':\s*'((?:\\'|[^'])*)'")


@dataclass
class LlmOutcome:
    reply: str
    suggestions: list[str] = field(default_factory=list)
    molecules: list[dict[str, Any]] = field(default_factory=list)
    model: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


def _redact_secrets(text: str) -> str:
    out = text
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub("[REDACTED]", out)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        out = out.replace(key, "[REDACTED]")
    return out


def _status_code(exc: BaseException | str) -> int | None:
    if isinstance(exc, BaseException):
        for attr in ("status_code", "code", "status"):
            val = getattr(exc, attr, None)
            if isinstance(val, int) and 100 <= val <= 599:
                return val
            if isinstance(val, str) and val.isdigit():
                return int(val)
    text = str(exc) if not isinstance(exc, str) else exc
    match = _CODE_RE.search(text)
    if match:
        return int(match.group(1))
    lowered = text.lower()
    if "resource_exhausted" in lowered or "resource exhausted" in lowered:
        return 429
    if "payment" in lowered or "billing" in lowered:
        return 402
    if "not_found" in lowered or "not found" in lowered:
        return 404
    if "permission" in lowered or "unauthenticated" in lowered or "invalid api key" in lowered:
        return 401
    if "canceled" in lowered or "cancelled" in lowered or "aborted" in lowered:
        return 499
    return None


def _extract_provider_message(text: str) -> str:
    match = _MSG_RE.search(text)
    if match:
        return match.group(1).replace("\\'", "'").strip()
    # Quitar prefijo "Error code: NNN - "
    cleaned = _CODE_RE.sub("", text).strip(" -:")
    return cleaned.strip()


def sanitize_error_text(exc: BaseException | str) -> str:
    """Mensaje corto y seguro para el cliente (sin clave ni headers)."""
    text = str(exc) if not isinstance(exc, str) else exc
    if not text:
        return SAFE_ERROR

    code = _status_code(exc)
    lowered = text.lower()

    if code == 402 or "payment required" in lowered or "billing" in lowered:
        return PAYMENT_ERROR
    if (
        code == 429
        or "quota" in lowered
        or "resource_exhausted" in lowered
        or "resource exhausted" in lowered
        or "rate limit" in lowered
        or "rate_limit" in lowered
    ):
        if "quota" in lowered or "resource_exhausted" in lowered or "resource exhausted" in lowered:
            return QUOTA_ERROR
        return RATE_LIMIT_ERROR
    if code in (401, 403):
        return AUTH_ERROR
    if code == 404:
        return MODEL_ERROR
    if (
        "content_blocked" in lowered
        or "input blocked" in lowered
        or "blocked by gemini" in lowered
        or "blocked by gemini's filters" in lowered
        or "'code': 'safety'" in lowered
        or '"code": "safety"' in lowered
        or "'code': 'content_blocked'" in lowered
    ):
        return CONTENT_BLOCKED_ERROR
    if code == 400 or "invalid_argument" in lowered or "bad request" in lowered:
        provider = _extract_provider_message(text)
        safe = _redact_secrets(provider or text).strip().replace("\n", " ")
        if "blocked" in safe.lower() or "filter" in safe.lower():
            return CONTENT_BLOCKED_ERROR
        if safe and safe != "[REDACTED]" and len(safe) < 220:
            return f"Pedido inválido a Gemini: {safe}"
        return BAD_REQUEST_ERROR
    if code == 499:
        return ABORTED_ERROR

    provider = _extract_provider_message(text)
    safe = _redact_secrets(provider or text).strip()
    if not safe or safe == "[REDACTED]":
        return SAFE_ERROR
    # Una línea corta, sin JSON enorme.
    safe = safe.replace("\n", " ")
    if len(safe) > 220:
        safe = safe[:217] + "…"
    return safe


def log_chat_exception(where: str, exc: BaseException) -> str:
    """Loguea el error en el servidor (redactado) y devuelve mensaje para el cliente."""
    client_msg = sanitize_error_text(exc)
    code = _status_code(exc)
    redacted = _redact_secrets(str(exc))[:800]
    logger.error(
        "chat_error where=%s type=%s status=%s client_msg=%s detail=%s",
        where,
        type(exc).__name__,
        code,
        client_msg,
        redacted,
        exc_info=True,
    )
    return client_msg


def chat_tools(*, google_search: bool | None = None) -> list[dict[str, Any]]:
    """Tools enviadas a Gemini: Search opcional + function calling del visor."""
    enabled = chat_google_search() if google_search is None else bool(google_search)
    if enabled:
        return [GOOGLE_SEARCH_TOOL, *TOOL_DECLARATIONS]
    return list(TOOL_DECLARATIONS)


def build_system_prompt(context: Any, *, google_search: bool | None = None) -> str:
    """Prompt corto y enmarcado como UI educativa (menos falsos positivos del filtro)."""
    search_on = chat_google_search() if google_search is None else bool(google_search)
    lines = [
        "Asistente del visor TECNOMOL (app educativa de química computacional).",
        "Contexto: investigación académica; explicar resultados del benchmark público "
        "MoleculeNet/Tox21 (12 ensayos in vitro) estimados por un modelo GNN-GIN, "
        "y ayudar a navegar el catálogo molecular del visor.",
        "Español, voseo, claro. Orientativo; no es un dictamen regulatorio ni clínico.",
        "Números Tox21 / bandas / predicciones del visor: solo tools locales "
        "(score_tox21, pantalla) — no inventes ni busques esos scores en la web.",
        "Bandas del visor (según la probabilidad máxima entre ensayos): "
        "ALTA >70%, MEDIA 40–70%, BAJA <40%.",
        f"Ensayos Tox21: {TASK_NAMES_SHORT}.",
        "Tools del visor: search_library → lookup_compound (opcional) → "
        "score_tox21 → show_molecules.",
        "Flujo típico en el catálogo: buscar familia → score 1–2 → show_molecules → texto breve.",
        "El detalle XAI/3D está en /analyze.",
    ]
    if search_on:
        lines.extend([
            "Tenés Google Search: usalo para literatura, mecanismos documentados, "
            "PPDB, GHS o uso agrícola cuando aporte contexto externo.",
            "Cuando cites la web, mencioná la fuente; el servidor anexará links.",
        ])
    else:
        lines.append(
            "No tenés acceso a internet en este despliegue: no inventes papers ni "
            "fichas externas; limitate al visor y a las tools locales."
        )

    page = getattr(context, "page", "home") or "home"
    if page == "analysis":
        name = getattr(context, "compound_name", None)
        smiles = getattr(context, "smiles", None)
        risk = getattr(context, "risk", None)
        preds = getattr(context, "predictions", None)
        bits = ["Página: ficha molecular."]
        if name:
            bits.append(f"nombre={name}")
        if smiles:
            bits.append(f"SMILES={smiles}")
        if risk:
            risk_map = {"ALTO": "ALTA", "MODERADO": "MEDIA", "BAJO": "BAJA"}
            bits.append(f"banda={risk_map.get(str(risk).upper(), risk)}")
        if isinstance(preds, dict) and preds:
            top = sorted(preds.items(), key=lambda kv: float(kv[1]), reverse=True)[:3]
            bits.append("top=" + ",".join(f"{t}:{float(p):.0%}" for t, p in top))
        lines.append(" ".join(bits))
    else:
        lines.append("Página: inicio del visor.")

    return "\n".join(lines)


def extract_url_citations(interaction: Any) -> list[dict[str, str]]:
    """Extrae url_citation de un Interaction (Grounding)."""
    citations: list[dict[str, str]] = []
    seen: set[str] = set()
    for step in getattr(interaction, "steps", None) or []:
        stype = getattr(step, "type", None) or (step.get("type") if isinstance(step, dict) else None)
        if stype != "model_output":
            continue
        content = getattr(step, "content", None) or (step.get("content") if isinstance(step, dict) else None) or []
        for block in content:
            btype = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
            if btype != "text":
                continue
            anns = getattr(block, "annotations", None) or (
                block.get("annotations") if isinstance(block, dict) else None
            ) or []
            for ann in anns:
                atype = getattr(ann, "type", None) or (ann.get("type") if isinstance(ann, dict) else None)
                if atype != "url_citation":
                    continue
                url = getattr(ann, "url", None) or (ann.get("url") if isinstance(ann, dict) else None) or ""
                title = getattr(ann, "title", None) or (ann.get("title") if isinstance(ann, dict) else None) or ""
                url = str(url).strip()
                if not url or not url.startswith("http") or url in seen:
                    continue
                seen.add(url)
                citations.append({
                    "title": (str(title).strip() or url)[:120],
                    "url": url,
                })
    return citations


def format_sources_markdown(citations: list[dict[str, str]]) -> str:
    """Bloque markdown 'Fuentes:' para anexar al reply."""
    if not citations:
        return ""
    lines = ["", "Fuentes:"]
    for item in citations[:8]:
        title = str(item.get("title") or item.get("url") or "fuente").replace("]", "")
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        lines.append(f"- [{title}]({url})")
    return "\n".join(lines) if len(lines) > 2 else ""


def append_sources_to_reply(reply: str, interaction: Any | None) -> str:
    if not interaction:
        return reply
    block = format_sources_markdown(extract_url_citations(interaction))
    if not block:
        return reply
    if "Fuentes:" in (reply or ""):
        return reply
    return (reply or "").rstrip() + block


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
    trimmed = list(messages)[-MAX_HISTORY_MESSAGES:]
    history: list[dict[str, Any]] = []
    for msg in trimmed:
        role = getattr(msg, "role", None) or msg.get("role")
        content = getattr(msg, "content", None) or msg.get("content") or ""
        content = str(content).strip()
        if not content:
            continue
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
        cfg["tool_choice"] = "none"
    return cfg


def _delete_interaction(client: Any, interaction_id: str | None) -> None:
    if not interaction_id:
        return
    try:
        deleter = getattr(client.interactions, "delete", None)
        if callable(deleter):
            deleter(interaction_id)
    except Exception as exc:
        logger.debug("chat_cleanup_failed id=%s err=%s", interaction_id, type(exc).__name__)


def run_chat_turn(
    messages: list[Any],
    context: Any,
    *,
    client: Any | None = None,
) -> LlmOutcome:
    """Loop de herramientas (máx. 4) + respuesta final."""
    search_on = chat_google_search()
    tools = chat_tools(google_search=search_on)
    system = build_system_prompt(context, google_search=search_on)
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
        user_messages=user_texts[-2:],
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
    last_interaction: Any | None = None

    def _create(**kwargs: Any) -> Any:
        nonlocal usage_acc, prev_id, last_interaction
        try:
            interaction = cli.interactions.create(**kwargs)
        except Exception as exc:
            raise RuntimeError(log_chat_exception("interactions.create", exc)) from exc
        usage_acc = _merge_usage(usage_acc, _usage_dict(interaction))
        last_interaction = interaction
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
            try:
                result = dispatch_tool(name, args, session)
            except Exception as exc:
                logger.exception("chat_tool_failed name=%s", name)
                result = {"error": f"Falló la herramienta {name}."}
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
                "tools": tools,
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
            if pending_results and prev_id:
                interaction = _create(
                    model=model_id,
                    system_instruction=system,
                    tools=tools,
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
                    tools=tools,
                    generation_config=_generation_config(force_text=True),
                    store=True,
                    previous_interaction_id=prev_id,
                    input=pending_results or (
                        "Respondé al usuario en español con lo que ya obtuviste de las herramientas."
                    ),
                )
                reply = _output_text(interaction)
    finally:
        for iid in created_ids:
            _delete_interaction(cli, iid)

    if usage_acc:
        logger.info(
            "chat_usage model=%s search=%s in=%s out=%s thought=%s total=%s molecules=%s",
            model_id,
            search_on,
            usage_acc.get("total_input_tokens", 0),
            usage_acc.get("total_output_tokens", 0),
            usage_acc.get("total_thought_tokens", 0),
            usage_acc.get("total_tokens", 0),
            len(session.molecules),
        )

    if not reply:
        reply = (
            "Listo. Revisá las tarjetas de abajo para abrir el análisis, "
            "o pedime otra molécula o diana."
            if session.molecules
            else (
                "El modelo no devolvió texto. Probá de nuevo; si se agotó la cuota "
                "de Gemini, esperá unos minutos."
            )
        )
    else:
        reply = append_sources_to_reply(reply, last_interaction)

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
