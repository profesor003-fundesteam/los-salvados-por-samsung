"""Tests del asistente TECNOMOL (herramientas, SSE, clave oculta)."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from viz.routes.chat import sse
from viz.services.chat_llm import (
    CONTENT_BLOCKED_ERROR,
    GOOGLE_SEARCH_TOOL,
    MODEL_ERROR,
    PAYMENT_ERROR,
    QUOTA_ERROR,
    SAFE_ERROR,
    append_sources_to_reply,
    build_system_prompt,
    chat_tools,
    extract_url_citations,
    format_sources_markdown,
    iter_reply_chunks,
    run_chat_turn,
    sanitize_error_text,
)
from viz.services.chat_tools import (
    TOOL_DECLARATIONS,
    ToolSession,
    analyze_href,
    dispatch_tool,
    extract_smiles_from_text,
    predict_toxicity,
    search_library,
    show_molecules,
)


def test_sanitize_hides_api_key_material():
    assert "AIza" not in sanitize_error_text(
        "boom Authorization: Bearer AIzaSyFakeKey123456789012345678"
    )
    assert "AIzaSyFakeKey" not in sanitize_error_text(
        "GEMINI_API_KEY=AIzaSyFakeKey123456789012345678"
    )
    with patch.dict(os.environ, {"GEMINI_API_KEY": "super-secret-key-xyz"}, clear=False):
        assert "super-secret-key-xyz" not in sanitize_error_text(
            "failed super-secret-key-xyz upstream"
        )


def test_sanitize_rate_limit_and_quota():
    assert "Demasiadas" in sanitize_error_text("429 rate limit exceeded")
    quota = sanitize_error_text(
        "Error code: 429 - {'error': {'message': 'You exceeded your current quota.', "
        "'code': 'resource_exhausted'}}"
    )
    assert quota == QUOTA_ERROR


def test_sanitize_long_provider_message_keeps_useful_text():
    raw = (
        "Error code: 400 - {'error': {'message': "
        "'tool_choice none is invalid for this request', 'code': 'invalid_argument'}}"
    )
    msg = sanitize_error_text(raw)
    assert msg != SAFE_ERROR
    assert "tool_choice" in msg or "invalid" in msg.lower()


def test_sanitize_payment_and_not_found():
    assert sanitize_error_text("Error code: 402 - Payment Required") == PAYMENT_ERROR
    assert sanitize_error_text("Error code: 404 - {'error': {'message': 'Model x not found'}}") == MODEL_ERROR


def test_sanitize_content_blocked():
    raw = (
        "Error code: 400 - {'error': {'message': \"Input blocked: This request was "
        "blocked by Gemini's filters. They can occasionally trigger by mistake on "
        "safe coding, security, or biology-related queries.\", 'code': 'content_blocked'}}"
    )
    assert sanitize_error_text(raw) == CONTENT_BLOCKED_ERROR


def test_build_system_prompt_home_and_analysis():
    home = build_system_prompt(SimpleNamespace(page="home"), google_search=True)
    assert "TECNOMOL" in home
    assert "Tox21" in home
    assert "Google Search" in home
    assert "no tenés acceso a internet" not in home.lower()

    home_off = build_system_prompt(SimpleNamespace(page="home"), google_search=False)
    assert "Google Search" not in home_off
    assert "no tenés acceso a internet" in home_off.lower()

    ctx = SimpleNamespace(
        page="analysis",
        compound_name="Atrazina",
        smiles="CCNc1nc(Cl)nc(NC(C)C)n1",
        risk="ALTO",
        predictions={"NR-AR": 0.12, "SR-ARE": 0.81},
    )
    analysis = build_system_prompt(ctx, google_search=True)
    assert "Atrazina" in analysis
    assert "CCNc1nc(Cl)nc(NC(C)C)n1" in analysis
    assert "SR-ARE" in analysis


def test_chat_tools_respect_google_search_flag():
    off = chat_tools(google_search=False)
    assert GOOGLE_SEARCH_TOOL not in off
    assert off == list(TOOL_DECLARATIONS)

    on = chat_tools(google_search=True)
    assert on[0] == GOOGLE_SEARCH_TOOL
    assert on[1:] == list(TOOL_DECLARATIONS)


def test_sse_format():
    assert sse({"delta": "hola"}) == 'data: {"delta": "hola"}\n\n'
    assert sse("[DONE]") == "data: [DONE]\n\n"


def test_iter_reply_chunks():
    assert "".join(iter_reply_chunks("abcdefghij", size=3)) == "abcdefghij"


@pytest.fixture
def session() -> ToolSession:
    return ToolSession()


def test_extract_smiles_ignores_spanish_words():
    assert extract_smiles_from_text("Puedes ayudarme con neurologia y atrazina") == []
    hits = extract_smiles_from_text("Probá CCNc1nc(Cl)nc(NC(C)C)n1 por favor")
    assert hits
    assert any("Cl" in h or "nc" in h for h in hits)


def test_search_library_allows_smiles(session: ToolSession):
    result = search_library("atrazina", session=session)
    assert "hits" in result
    assert result["n"] == len(result["hits"])
    for row in result["hits"]:
        assert row["smiles"] in session.allowed_smiles


def test_predict_rejects_unknown_smiles(session: ToolSession):
    out = predict_toxicity("CCO", session=session)
    assert "error" in out
    assert "permitido" in out["error"].lower()


def test_predict_accepts_allowed_smiles(session: ToolSession):
    canon = session.allow("CCO", name="Etanol")
    assert canon

    fake_preds = {
        name: 0.1
        for name in (
            "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
            "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
            "SR-ARE", "SR-AtAD5", "SR-HSE", "SR-MMP", "SR-p53",
        )
    }
    fake_preds["SR-ARE"] = 0.82

    with patch("viz.services.inference.model_available", return_value=True), patch(
        "viz.services.inference.predict", return_value=fake_preds
    ):
        out = predict_toxicity("CCO", session=session)

    assert "error" not in out
    assert out["risk"] == "ALTO"
    assert out["smiles"] == canon
    assert session.prediction_count == 1


def test_prediction_cap(session: ToolSession):
    session.allow("CCO")
    fake = {
        "NR-AR": 0.2, "NR-AR-LBD": 0.2, "NR-AhR": 0.2, "NR-Aromatase": 0.2,
        "NR-ER": 0.2, "NR-ER-LBD": 0.2, "NR-PPAR-gamma": 0.2,
        "SR-ARE": 0.2, "SR-AtAD5": 0.2, "SR-HSE": 0.2, "SR-MMP": 0.2, "SR-p53": 0.2,
    }
    with patch("viz.services.inference.model_available", return_value=True), patch(
        "viz.services.inference.predict", return_value=fake
    ):
        for _ in range(2):
            assert "error" not in predict_toxicity("CCO", session=session)
        capped = predict_toxicity("CCO", session=session)
    assert "error" in capped
    assert "límite" in capped["error"].lower() or "Límite" in capped["error"]


def test_show_molecules_builds_href_and_rejects_invented(session: ToolSession):
    session.allow("CCO", name="Etanol", family="Otros")
    out = show_molecules(
        [
            {"smiles": "CCO", "name": "Etanol", "reason": "Solvente de prueba"},
            {"smiles": "C1CCCCC1", "name": "Fake", "reason": "Inventado"},
        ],
        session=session,
    )
    assert out["shown"] == 1
    assert out["rejected"] == 1
    assert out["names"] == ["Etanol"]
    card = session.molecules[0]
    assert card["href"].startswith("/analyze?")
    assert "smiles=" in card["href"]
    assert card["href"] == analyze_href(card["smiles"], name="Etanol", family="Otros")


def test_dispatch_unknown_tool(session: ToolSession):
    assert "error" in dispatch_tool("no_existe", {}, session)


class _Step:
    def __init__(self, type: str, **kwargs):
        self.type = type
        for key, value in kwargs.items():
            setattr(self, key, value)

    def model_dump(self, exclude_none: bool = True):
        data = {"type": self.type}
        for key, value in self.__dict__.items():
            if key == "type":
                continue
            if exclude_none and value is None:
                continue
            data[key] = value
        return data


class _Interaction:
    def __init__(self, steps, output_text: str = ""):
        self.steps = steps
        self.output_text = output_text


class _FakeInteractions:
    def __init__(self, script: list):
        self._script = list(script)

    def create(self, **kwargs):
        assert kwargs.get("store") is True
        if not self._script:
            raise RuntimeError("script vacío")
        item = self._script.pop(0)
        if getattr(item, "id", None) is None:
            item.id = f"fake-{len(self._script)}"
        return item

    def delete(self, _interaction_id):
        return None


class _FakeClient:
    def __init__(self, script: list):
        self.interactions = _FakeInteractions(script)


def test_format_sources_from_url_citations():
    interaction = _Interaction(
        [
            _Step(
                "model_output",
                content=[
                    {
                        "type": "text",
                        "text": "Según la ficha, el compuesto actúa sobre el SNC.",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "title": "PPDB Cypermethrin",
                                "url": "https://sitem.herts.ac.uk/aeru/ppdb/en/Reports/123.htm",
                            },
                            {
                                "type": "url_citation",
                                "title": "Dup",
                                "url": "https://sitem.herts.ac.uk/aeru/ppdb/en/Reports/123.htm",
                            },
                            {"type": "url_citation", "title": "Bad", "url": "ftp://ignore"},
                        ],
                    }
                ],
            )
        ],
        output_text="Según la ficha, el compuesto actúa sobre el SNC.",
    )
    cites = extract_url_citations(interaction)
    assert len(cites) == 1
    assert cites[0]["title"] == "PPDB Cypermethrin"

    block = format_sources_markdown(cites)
    assert "Fuentes:" in block
    assert "[PPDB Cypermethrin](https://sitem.herts.ac.uk/aeru/ppdb/en/Reports/123.htm)" in block

    reply = append_sources_to_reply("Texto del modelo.", interaction)
    assert reply.startswith("Texto del modelo.")
    assert "Fuentes:" in reply
    assert append_sources_to_reply("Ya tiene\n\nFuentes:\n- [x](https://a)", interaction) == (
        "Ya tiene\n\nFuentes:\n- [x](https://a)"
    )


def test_run_chat_turn_with_tool_then_text():
    ethanol = "CCO"
    call = _Step(
        "function_call",
        id="call-1",
        name="show_molecules",
        arguments={
            "items": [
                {"smiles": ethanol, "name": "Etanol", "reason": "Ejemplo del contexto"},
            ]
        },
    )
    first = _Interaction([call], output_text="")
    second = _Interaction(
        [_Step("model_output", content=[{"type": "text", "text": "Acá tenés una opción."}])],
        output_text="Acá tenés una opción.",
    )
    client = _FakeClient([first, second])

    messages = [SimpleNamespace(role="user", content="Proponeme una molécula simple")]
    context = SimpleNamespace(
        page="analysis",
        smiles=ethanol,
        compound_name="Etanol",
        risk="BAJO",
        predictions=None,
    )

    outcome = run_chat_turn(messages, context, client=client)
    assert "opción" in outcome.reply.lower() or "Acá" in outcome.reply
    assert outcome.molecules
    assert outcome.molecules[0]["href"].startswith("/analyze")
    assert outcome.model


def test_chat_status_and_501_without_key():
    from viz.app import app

    env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
    with patch.dict(os.environ, env, clear=True):
        client = TestClient(app)
        status = client.get("/api/chat/status")
        assert status.status_code == 200
        body = status.json()
        assert body["available"] is False
        assert "AIza" not in json.dumps(body)

        res = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "Hola"}],
                "context": {"page": "home"},
                "stream": False,
            },
        )
        assert res.status_code == 501


def test_chat_status_available_with_key_does_not_leak():
    from viz.app import app

    with patch.dict(os.environ, {"GEMINI_API_KEY": "AIzaSyShouldNeverAppearInBody999"}, clear=False):
        client = TestClient(app)
        status = client.get("/api/chat/status")
        assert status.status_code == 200
        assert "AIzaSyShouldNeverAppearInBody999" not in status.text
        assert status.json()["available"] is True


def test_stream_error_sanitizes_secret():
    from viz.app import app

    async def boom_agen(*args, **kwargs):
        raise RuntimeError("upstream Authorization: Bearer AIzaSyLeakedKey000111222333")
        if False:  # pragma: no cover
            yield {"delta": "x"}

    with patch.dict(os.environ, {"GEMINI_API_KEY": "present-but-secret"}, clear=False), patch(
        "viz.routes.chat.stream_chat_turn", boom_agen
    ):
        client = TestClient(app)
        with client.stream(
            "POST",
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "Hola"}],
                "context": {"page": "home"},
                "stream": True,
            },
        ) as res:
            assert res.status_code == 200
            payload = "".join(res.iter_text())
        assert "AIzaSyLeakedKey" not in payload
        assert "present-but-secret" not in payload
        assert "[DONE]" in payload
