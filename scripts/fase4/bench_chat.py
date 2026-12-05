#!/usr/bin/env python
"""Benchmark local del asistente: modelo × thinking × max_output_tokens.

Mide tokens reales (``interaction.usage``) y si hay respuesta vacía.
Usa ``GEMINI_API_KEY`` del entorno o de ``.env`` (nunca imprime la clave).

Ejemplos:
    python scripts/fase4/bench_chat.py
    python scripts/fase4/bench_chat.py --quick
    python scripts/fase4/bench_chat.py --models gemini-4-hydrogen gemini-3.5-flash-lite
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from viz.config import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from viz.services.chat_llm import (  # noqa: E402
    build_system_prompt,
    run_chat_turn,
)
from viz.services.chat_tools import TOOL_DECLARATIONS  # noqa: E402


PROMPTS = {
    "faq": "¿Qué significan las 12 dianas Tox21 en una frase?",
    "caso": "Buscame 2 azoles útiles para banano y decime el riesgo aproximado.",
}


def _set_env(model: str, thinking: str, max_out: int) -> None:
    os.environ["GEMINI_MODEL"] = model
    os.environ["GEMINI_THINKING_LEVEL"] = thinking
    os.environ["GEMINI_MAX_OUTPUT_TOKENS"] = str(max_out)


def _prompt_chars() -> dict[str, int]:
    ctx = SimpleNamespace(page="home", smiles=None, compound_name=None, risk=None, predictions=None)
    system = build_system_prompt(ctx)
    tools = json.dumps(TOOL_DECLARATIONS, ensure_ascii=False, separators=(",", ":"))
    return {
        "system_chars": len(system),
        "tools_chars": len(tools),
        "system_approx_tokens": max(1, len(system) // 4),
        "tools_approx_tokens": max(1, len(tools) // 4),
    }


def run_one(model: str, thinking: str, max_out: int, prompt_key: str) -> dict:
    _set_env(model, thinking, max_out)
    messages = [SimpleNamespace(role="user", content=PROMPTS[prompt_key])]
    context = SimpleNamespace(
        page="home",
        smiles=None,
        compound_name=None,
        risk=None,
        predictions=None,
    )
    t0 = time.perf_counter()
    err = None
    outcome = None
    try:
        outcome = run_chat_turn(messages, context)
    except Exception as exc:
        err = f"{exc.__class__.__name__}: {exc}"
    elapsed = time.perf_counter() - t0
    usage = (outcome.usage if outcome else {}) or {}
    reply = (outcome.reply if outcome else "") or ""
    empty = (not reply) or reply.startswith("El modelo no devolvió texto")
    return {
        "model": model,
        "thinking": thinking,
        "max_out": max_out,
        "prompt": prompt_key,
        "ok": err is None and not empty,
        "empty_reply": empty,
        "error": err,
        "seconds": round(elapsed, 2),
        "in": usage.get("total_input_tokens", 0),
        "out": usage.get("total_output_tokens", 0),
        "thought": usage.get("total_thought_tokens", 0),
        "tools": usage.get("total_tool_use_tokens", 0),
        "total": usage.get("total_tokens", 0),
        "reply_preview": (reply[:120] + "…") if len(reply) > 120 else reply,
        "n_molecules": len(outcome.molecules) if outcome else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Bench del chat TECNOMOL vs Gemini")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-3.8-flash"],
    )
    parser.add_argument("--thinking", nargs="+", default=["low", "medium"])
    parser.add_argument("--max-out", nargs="+", type=int, default=[2048, 4096])
    parser.add_argument("--prompts", nargs="+", default=["faq", "caso"], choices=list(PROMPTS))
    parser.add_argument("--quick", action="store_true", help="1 modelo × low × 2048 × faq")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "results" / "chat_bench.json",
    )
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY", "").strip():
        print("Falta GEMINI_API_KEY en el entorno o en .env", file=sys.stderr)
        return 1

    if args.quick:
        args.models = ["gemini-4-hydrogen"]
        args.thinking = ["low"]
        args.max_out = [2048]
        args.prompts = ["faq"]

    sizes = _prompt_chars()
    print("=== Tamaño estático del prompt (aprox. chars/4) ===")
    print(json.dumps(sizes, indent=2, ensure_ascii=False))
    print()

    rows: list[dict] = []
    for model in args.models:
        for thinking in args.thinking:
            for max_out in args.max_out:
                for prompt_key in args.prompts:
                    print(f"→ {model} | think={thinking} | max={max_out} | {prompt_key} …", flush=True)
                    row = run_one(model, thinking, max_out, prompt_key)
                    rows.append(row)
                    status = "OK" if row["ok"] else ("EMPTY" if row["empty_reply"] else "ERR")
                    print(
                        f"  [{status}] in={row['in']} out={row['out']} "
                        f"thought={row['thought']} {row['seconds']}s"
                    )
                    if row["error"]:
                        print(f"  error: {row['error']}")
                    elif row["reply_preview"]:
                        print(f"  reply: {row['reply_preview']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"static": sizes, "runs": rows}
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("=== Resumen (ordenados por input tokens) ===")
    printable = [r for r in rows if r["in"] or r["ok"] or r["error"]]
    printable.sort(key=lambda r: (r["in"] or 10**9, r["thought"] or 0))
    header = f"{'model':28} {'th':6} {'max':5} {'prm':5} {'in':6} {'out':5} {'thot':5} {'ok':3}"
    print(header)
    print("-" * len(header))
    for r in printable:
        print(
            f"{r['model'][:28]:28} {r['thinking'][:6]:6} {r['max_out']:5} "
            f"{r['prompt'][:5]:5} {r['in']:6} {r['out']:5} {r['thought']:5} "
            f"{'Y' if r['ok'] else 'N':3}"
        )
    print()
    print(f"Guardado: {args.out}")
    print(
        "Recomendación: elegí la fila OK con menor `in`+`thot` estable; "
        "luego seteá GEMINI_MODEL / GEMINI_THINKING_LEVEL / GEMINI_MAX_OUTPUT_TOKENS."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
