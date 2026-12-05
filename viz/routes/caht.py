"""Endpoints del asistente TECNOMOL (chatbot) — SOLO FIRMAS, para adaptar.

El frontend (``viz/static/js/chat.js``) ya está terminado y habla con este
contrato. Mientras ``POST /api/chat`` responda 404/405/501, el widget funciona
en modo demo (insignia "Demo"); en cuanto este endpoint devuelva 200, el modo
demo se apaga solo. No hay que tocar nada del frontend.

Para activarlo (2 líneas en ``viz/app.py``):

    from viz.routes.chat import router as chat_router
    app.include_router(chat_router)

Endpoints (bajo ``/api``):

    GET  /chat/status   → ChatStatus                 (opcional; solo informa la insignia)
    POST /chat          → ChatResponse               si ``stream`` es False
                        → text/event-stream (SSE)    si ``stream`` es True

Formato SSE esperado por el frontend (una línea ``data:`` por evento):

    data: {"delta": "texto parcial"}
    data: {"delta": "más texto"}
    data: {"suggestions": ["¿Pregunta de seguimiento 1?", "..."]}   (opcional)
    data: [DONE]

Si algo falla a mitad del stream: ``data: {"error": "mensaje legible"}``.

Notas de implementación:
  * La API key del LLM se lee de una variable de entorno (p. ej. ``LLM_API_KEY``);
    nunca se envía al navegador. En Vercel: Project Settings → Environment Variables.
  * ``vercel.json`` limita la función a ``maxDuration: 60`` s; el streaming debe
    terminar dentro de ese límite.
  * Pydantic v2 (el que instala FastAPI hoy). En v1 cambiar ``min_length`` /
    ``max_length`` de las listas por ``min_items`` / ``max_items``.
"""

from __future__ import annotations

import json
from typing import AsyncIterator, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api", tags=["chat"])


# --------------------------------------------------------------------------- #
# Modelos de datos (espejo de los typedef de chat.js)
# --------------------------------------------------------------------------- #

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatContext(BaseModel):
    """Lo que el usuario está viendo en pantalla (lo arma el frontend)."""

    page: Literal["home", "analysis"] = "home"
    smiles: str | None = None
    compound_name: str | None = None
    risk: str | None = None                        # "BAJO" | "MODERADO" | "ALTO"
    predictions: dict[str, float] | None = None    # {"NR-AR": 0.12, ...} en [0, 1]


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=40)
    context: ChatContext = Field(default_factory=ChatContext)
    stream: bool = False


class ChatResponse(BaseModel):
    reply: str
    suggestions: list[str] = Field(default_factory=list)   # máx. 4 preguntas de seguimiento
    model: str | None = None


class ChatStatus(BaseModel):
    available: bool
    model: str | None = None
    detail: str | None = None


# --------------------------------------------------------------------------- #
# Firmas a implementar
# --------------------------------------------------------------------------- #

def build_system_prompt(context: ChatContext) -> str:
    """Construye el prompt de sistema del LLM a partir del contexto de la página.

    TODO: rol (asistente de TECNOMOL: toxicidad de plaguicidas, GNN-GIN, 12 dianas
    Tox21, XAI), tono (español, claro), límites (orientativo; no sustituye una
    evaluación toxicológica oficial) y, si ``context.page == "analysis"``, incluir
    ``smiles``, ``compound_name``, ``risk`` y ``predictions``.
    """
    raise NotImplementedError


async def call_llm(messages: list[ChatMessage], system: str) -> ChatResponse:
    """Llama a la API del LLM y devuelve la respuesta completa (sin streaming).

    TODO: usar el cliente HTTP/SDK del proveedor, ``system`` como instrucción de
    sistema y ``messages`` como historial. Mapear errores del proveedor a
    ``HTTPException`` (429 si hay límite de uso, 502 si el proveedor falla).
    """
    raise NotImplementedError


async def stream_llm(messages: list[ChatMessage], system: str) -> AsyncIterator[str]:
    """Llama a la API del LLM en streaming; rinde fragmentos de texto (deltas).

    TODO: ``async for chunk in <stream del proveedor>: yield chunk_text``.
    """
    raise NotImplementedError
    yield ""  # pragma: no cover  (hace que Python lo trate como generador asíncrono)


def sse(payload: dict | str) -> str:
    """Formatea un evento SSE como lo espera chat.js."""
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n"


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@router.get("/chat/status", response_model=ChatStatus)
def chat_status() -> ChatStatus:
    """¿Está conectado el LLM? (TODO: ``available=True`` si existe la API key)."""
    return ChatStatus(available=False, detail="Asistente no configurado")


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Responde al usuario con el LLM.

    Flujo previsto:
        system = build_system_prompt(req.context)
        if req.stream:
            async def events():
                try:
                    async for delta in stream_llm(req.messages, system):
                        yield sse({"delta": delta})
                    yield sse({"suggestions": [...]})   # opcional
                except Exception as exc:
                    yield sse({"error": "No se pudo completar la respuesta."})
                yield sse("[DONE]")
            return StreamingResponse(events(), media_type="text/event-stream")
        return await call_llm(req.messages, system)

    Mientras no esté implementado responde 501 → el frontend usa el modo demo.
    """
    raise HTTPException(status_code=501, detail="Asistente no implementado todavía")