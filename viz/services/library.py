"""Biblioteca de moléculas ya analizadas para el visor.

Agrupa por familia química las entradas de ``analyzed_library.json``
(nombres) y ``pubchem_panama_cids.csv`` (familia). No es un listado
del registro: solo alimenta las tarjetas del visor.
"""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from typing import Any

from pathlib import Path

from viz.config import PANAMA_CIDS_CSV

_LIBRARY_PATH = Path(__file__).resolve().parents[1] / "data" / "analyzed_library.json"

FAMILY_ORDER = [
    "mixed",
    "Organophosphates",
    "Carbamates",
    "Triazines",
    "Azole_fungicides",
    "Pyrethroids",
    "Herbicides",
]

FAMILY_LABELS = {
    "mixed": "Nombres comunes",
    "Organophosphates": "Organofosforados",
    "Carbamates": "Carbamatos",
    "Triazines": "Triazinas",
    "Azole_fungicides": "Azoles",
    "Pyrethroids": "Piretroides",
    "Herbicides": "Herbicidas",
}


def _family_of(raw: str) -> str:
    return FAMILY_LABELS.get(raw, raw or "Otras")


@lru_cache(maxsize=1)
def list_by_family() -> list[dict[str, Any]]:
    """Secciones {family, count, compounds} para las tarjetas del visor."""
    by_cid: dict[int, dict[str, str]] = {}
    if PANAMA_CIDS_CSV.is_file():
        with PANAMA_CIDS_CSV.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    cid = int(row["CID"])
                except (KeyError, TypeError, ValueError):
                    continue
                smiles = (row.get("SMILES_canonical") or row.get("SMILES") or "").strip()
                by_cid[cid] = {
                    "family": (row.get("family") or "").strip(),
                    "name": (row.get("name") or "").strip(),
                    "smiles": smiles,
                    "formula": (row.get("formula") or "").strip(),
                }

    records: list[dict[str, Any]] = []
    if _LIBRARY_PATH.is_file():
        records = json.loads(_LIBRARY_PATH.read_text(encoding="utf-8"))

    grouped: dict[str, list[dict[str, Any]]] = {}
    seen: set[int] = set()
    for row in records:
        try:
            cid = int(row["cid"])
        except (KeyError, TypeError, ValueError):
            continue
        if cid in seen:
            continue
        seen.add(cid)
        meta = by_cid.get(cid, {})
        smiles = (row.get("smiles") or meta.get("smiles") or "").strip()
        if not smiles:
            continue
        label = _family_of(meta.get("family") or "")
        grouped.setdefault(label, []).append({
            "id": str(cid),
            "name": row.get("name") or meta.get("name") or f"CID {cid}",
            "formula": row.get("formula") or meta.get("formula") or "",
            "smiles": smiles,
            "family": label,
        })

    order = [_family_of(key) for key in FAMILY_ORDER]
    sections = []
    for label in order + sorted(k for k in grouped if k not in order):
        compounds = grouped.get(label)
        if not compounds:
            continue
        compounds.sort(key=lambda item: item["name"].lower())
        sections.append({
            "family": label,
            "count": len(compounds),
            "compounds": compounds,
        })
    return sections
