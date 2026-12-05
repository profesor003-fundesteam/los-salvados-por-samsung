"""Cliente Gemini 4 Neon para el asistente TECNOMOL.

La clave se lee solo de ``GEMINI_API_KEY`` en el entorno (Vercel / local).
Nunca se incluye en respuestas HTTP, logs ni mensajes de error al cliente.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

from viz.config import (
    TASK_DESCRIPTIONS,
    TASK_NAMES,
    chat_max_output_tokens,
    chat_model,
    chat_thinking_level,
    gemini_api_key_configured,
)
from viz.services.chat_tools import (
    TASK_BLURB,
    TOOL_DECLARATIONS,
    ToolSession,
    dispatch_tool,
    seed_session_from_context,
    tool_result_payload,
)

MAX_TOOL_ROUNDS = 3
SAFE_ERROR = "No se pudo completar la respuesta del asistente."
RATE_LIMIT_ERROR = "Demasiadas consultas al modelo. Esperá un momento e intentá de nuevo."

_SECRET_PATTERNS = (
    re.compile(r"(?i)gemini[_-]?api[_-]?key\s*[:=]\s*\S+"),
    re.compile(r"(?i)api[_-]?key\s*[:=]\s*['\"]?AIza[^\s'\"]+"),
    re.compile(r"(?i)authorization\s*[:=]\s*\S+"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"),
)


@dataclass
class LlmOutcome:
    reply: str
    suggestions: list[str] = field(default_factory=list)
    molecules: list[dict[str, Any]] = field(default_factory=list)
    model: str | None = None


def sanitize_error_text(exc: BaseException | str) -> str:
    """Mensaje seguro para el cliente: sin clave ni headers."""
    text = str(exc) if not isinstance(exc, str) else exc
    if not text:
        return SAFE_ERROR
    lowered = text.lower()
    if "429" in text or "resource exhausted" in lowered or "rate" in lowered and "limit" in lowered:
        return RATE_LIMIT_ERROR
    for pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return SAFE_ERROR
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key and key in text:
        return SAFE_ERROR
    # Truncar detalles internos del proveedor
    if len(text) > 240:
        return SAFE_ERROR
    return text


def build_system_prompt(context: Any) -> str:
    """Prompt de sistema: rol TECNOMOL + hechos fijos + contexto de pantalla."""
    lines = [
        "Sos el asistente de TECNOMOL, un visor de química computacional que predice "
        "toxicidad de plaguicidas con una red GNN-GIN entrenada sobre Tox21 (12 dianas) "
        "y ofrece explicaciones XAI (Grad-CAM / GNNExplainer).",
        "Respondé en español, claro y con voseo, como la interfaz del visor.",
        "Las respuestas son orientativas y pueden contener errores. "
        "No sustituyen una evaluación toxicológica oficial ni un dictamen regulatorio.",
        "No inventes AUC, resultados de ensayos, códigos GHS ni datos que no te hayan "
        "dado las herramientas o el contexto de la página.",
        "",
        "Nivel de riesgo del visor (según la probabilidad más alta de las 12 dianas):",
        "- ALTO si supera 70 %",
        "- MODERADO entre 40 % y 70 %",
        "- BAJO si es menor a 40 %",
        "",
        "Dianas Tox21:",
        TASK_BLURB,
        "",
        "Herramientas:",
        "- search_library: buscá primero en el catálogo del visor.",
        "- lookup_compound: PubChem solo si la biblioteca no alcanza.",
        "- predict_toxicity: solo SMILES ya conocidos (búsqueda, PubChem, mensaje o pantalla).",
        "- show_molecules: mostrá hasta 4 tarjetas con enlace al análisis antes de cerrar "
        "cuando el usuario describa un caso y propongas moléculas.",
        "Cuando el usuario describa un caso (cultivo, plaga, familia, nombre o SMILES), "
        "buscá, predice las candidatas que vayas a mostrar y llamá show_molecules. "
        "El detalle XAI y el 3D están en la página de análisis; no digas que los generaste acá.",
    ]

    page = getattr(context, "page", "home") or "home"
    if page == "analysis":
        lines.append("")
        lines.append("El usuario está en la página de análisis de una molécula:")
        name = getattr(context, "compound_name", None)
        smiles = getattr(context, "smiles", None)
        risk = getattr(context, "risk", None)
        preds = getattr(context, "predictions", None)
        if name:
            lines.append(f"- Nombre: {name}")
        if smiles:
            lines.append(f"- SMILES: {smiles}")
        if risk:
            lines.append(f"- Riesgo en pantalla: {risk}")
        if isinstance(preds, dict) and preds:
            lines.append("- Probabilidades en pantalla:")
            for task in TASK_NAMES:
                if task in preds:
                    desc = TASK_DESCRIPTIONS.get(task, "")
                    lines.append(f"  · {task} ({desc}): {float(preds[task]):.2%}")
        lines.append(
            "Podés explicar estas predicciones y, si hace falta, llamar predict_toxicity "
            "con este mismo SMILES o proponer otras moléculas relacionadas."
        )
    else:
        lines.append("")
        lines.append("El usuario está en el inicio del visor (aún sin una molécula abierta).")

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
    out = [s for s in pool if s.strip().lower() not in asked_fold]
    return out[:4]


def _get_client():
    if not gemini_api_key_configured():
        raise RuntimeError("Asistente no configurado")
    try:
        from google import genai
    except ImportError:
        try:
            import google.genai as genai  # type: ignore[no-redef]
        except ImportError as exc:
            # Suele pasar si el deploy instaló requirements sin google-genai.
            raise RuntimeError(
                "Falta el paquete google-genai en el servidor. "
                "Revisá requirements.txt / pyproject.toml en el despliegue."
            ) from exc

    # El SDK lee GEMINI_API_KEY del entorno; no pasamos la clave a logs.
    return genai.Client()


def _step_to_dict(step: Any) -> dict[str, Any]:
    if hasattr(step, "model_dump"):
        data = step.model_dump(exclude_none=True)
        if isinstance(data, dict):
            return data
    if isinstance(step, dict):
        return step
    return {"type": getattr(step, "type", "unknown")}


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
    # Fallback: juntar bloques de texto del último model_output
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
        delta = getattr(step, "delta", None)
        if delta is not None:
            dtype = getattr(delta, "type", None)
            if dtype == "text":
                t = getattr(delta, "text", None)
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
    """Historial de texto del frontend → pasos user_input / model_output intercalados."""
    history: list[dict[str, Any]] = []
    for msg in messages:
        role = getattr(msg, "role", None) or msg.get("role")
        content = getattr(msg, "content", None) or msg.get("content") or ""
        content = str(content).strip()
        if not content:
            continue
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


def _generation_config() -> dict[str, Any]:
    return {
        "thinking_level": chat_thinking_level(),
        "max_output_tokens": chat_max_output_tokens(),
    }


def run_chat_turn(
    messages: list[Any],
    context: Any,
    *,
    client: Any | None = None,
) -> LlmOutcome:
    """Loop de herramientas (máx. 3 vueltas) + respuesta final de texto."""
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
        user_messages=user_texts,
    )

    history = _history_from_messages(messages)
    if not history:
        raise ValueError("messages vacío")

    cli = client or _get_client()
    model_id = chat_model()
    reply = ""

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            interaction = cli.interactions.create(
                model=model_id,
                system_instruction=system,
                input=history,
                store=False,
                tools=TOOL_DECLARATIONS,
                generation_config=_generation_config(),
            )
        except Exception as exc:
            raise RuntimeError(sanitize_error_text(exc)) from exc

        steps = list(getattr(interaction, "steps", None) or [])
        for step in steps:
            history.append(_step_to_dict(step))

        calls = _function_calls(steps)
        if not calls:
            reply = _output_text(interaction)
            break

        for call in calls:
            name = _fc_name(call)
            args = _fc_args(call)
            result = dispatch_tool(name, args, session)
            history.append({
                "type": "function_result",
                "name": name,
                "call_id": _fc_id(call),
                "result": tool_result_payload(result),
            })
    else:
        # Tras 3 vueltas con tools, una llamada más para el texto final.
        try:
            interaction = cli.interactions.create(
                model=model_id,
                system_instruction=system,
                input=history,
                store=False,
                tools=TOOL_DECLARATIONS,
                generation_config=_generation_config(),
            )
            for step in list(getattr(interaction, "steps", None) or []):
                history.append(_step_to_dict(step))
            reply = _output_text(interaction)
        except Exception as exc:
            raise RuntimeError(sanitize_error_text(exc)) from exc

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
    )


def iter_reply_chunks(text: str, size: int = 24) -> Iterator[str]:
    """Parte el texto final en deltas SSE (sin re-llamar al proveedor)."""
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
    """Ejecuta el turno y rinde eventos: deltas, molecules, suggestions."""
    outcome = run_chat_turn(messages, context, client=client)
    for chunk in iter_reply_chunks(outcome.reply):
        yield {"delta": chunk}
    if outcome.molecules:
        yield {"molecules": outcome.molecules}
    if outcome.suggestions:
        yield {"suggestions": outcome.suggestions}
