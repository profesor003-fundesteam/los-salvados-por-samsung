"""Endpoints del asistente TECNOMOL (chatbot).

El frontend (``public/static/js/chat.js``) habla con este contrato.
Sin ``GEMINI_API_KEY`` en el entorno, ``POST /api/chat`` responde 501 y el
widget entra en modo demo. La clave nunca se envía al navegador ni se incluye
en respuestas o mensajes de error.

Endpoints (bajo ``/api``):

    GET  /chat/status   → ChatStatus
    POST /chat          → ChatResponse               si ``stream`` es False
                        → text/event-stream (SSE)    si ``stream`` es True

Formato SSE:

    data: {"delta": "texto parcial"}
    data: {"molecules": [...]}          (opcional)
    data: {"suggestions": ["..."]}      (opcional)
    data: [DONE]
"""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from viz.config import chat_model, gemini_api_key_configured
from viz.services.chat_llm import (
    RATE_LIMIT_ERROR,
    SAFE_ERROR,
    run_chat_turn,
    sanitize_error_text,
    stream_chat_turn,
)

router = APIRouter(prefix="/api", tags=["chat"])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatContext(BaseModel):
    """Lo que el usuario está viendo en pantalla (lo arma el frontend)."""

    page: Literal["home", "analysis"] = "home"
    smiles: str | None = Field(default=None, max_length=512)
    compound_name: str | None = Field(default=None, max_length=200)
    risk: str | None = Field(default=None, max_length=32)
    predictions: dict[str, float] | None = None


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=40)
    context: ChatContext = Field(default_factory=ChatContext)
    stream: bool = False


class MoleculeCard(BaseModel):
    name: str
    family: str = ""
    smiles: str
    reason: str = ""
    href: str
    risk: str | None = None
    top_tasks: list[dict[str, Any]] | None = None


class ChatResponse(BaseModel):
    reply: str
    suggestions: list[str] = Field(default_factory=list)
    molecules: list[MoleculeCard] = Field(default_factory=list)
    model: str | None = None


class ChatStatus(BaseModel):
    available: bool
    model: str | None = None
    detail: str | None = None


def sse(payload: dict | str) -> str:
    """Formatea un evento SSE como lo espera chat.js."""
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n"


def _http_from_runtime(exc: Exception) -> HTTPException:
    msg = sanitize_error_text(exc)
    if msg == RATE_LIMIT_ERROR:
        return HTTPException(status_code=429, detail=msg)
    return HTTPException(status_code=502, detail=msg or SAFE_ERROR)


@router.get("/chat/status", response_model=ChatStatus)
def chat_status() -> ChatStatus:
    """¿Hay clave de Gemini en el entorno? Nunca expone el valor."""
    if gemini_api_key_configured():
        return ChatStatus(
            available=True,
            model=chat_model(),
            detail=None,
        )
    return ChatStatus(
        available=False,
        model=None,
        detail="Asistente no configurado",
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Responde al usuario con Gemini 4 Neon (+ herramientas del visor)."""
    if not gemini_api_key_configured():
        raise HTTPException(status_code=501, detail="Asistente no implementado todavía")

    if req.stream:
        async def events():
            try:
                async for event in stream_chat_turn(req.messages, req.context):
                    yield sse(event)
            except Exception as exc:
                yield sse({"error": sanitize_error_text(exc)})
            yield sse("[DONE]")

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        outcome = run_chat_turn(req.messages, req.context)
    except Exception as exc:
        raise _http_from_runtime(exc) from exc

    return ChatResponse(
        reply=outcome.reply,
        suggestions=outcome.suggestions,
        molecules=[MoleculeCard(**m) for m in outcome.molecules],
        model=outcome.model,
    )
