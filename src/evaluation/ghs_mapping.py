"""Mapeo canónico GHS (H-statements) ↔ dianas Tox21 — fuente única compartida.

Usado por el script de validación externa (``scripts/fase5/validate_ghs.py``) para que
la correspondencia predicción↔etiqueta GHS viva en un solo lugar.

Correspondencias (predicción compuesta ↔ categoría GHS):
    endocrine : max(NR-AR, NR-ER, NR-ER-LBD)  ↔ endocrine_risk (H360/H361)
    genotox   : max(SR-p53, SR-AtAD5)          ↔ genotoxic      (H340/H350)
    oxidative : SR-ARE                          ↔ toxic_oral     (H300–H302)
    aquatic   : max(todas las 12 dianas)        ↔ aquatic_tox    (H400–H412)
"""

from __future__ import annotations

# Dianas Tox21 que componen cada predicción compuesta (aquatic usa el max global)
COMPOSITE_TASKS: dict[str, list[str]] = {
    "endocrine": ["NR-AR", "NR-ER", "NR-ER-LBD"],
    "genotox": ["SR-p53", "SR-AtAD5"],
    "oxidative": ["SR-ARE"],
}

# (clave compuesta, columna binaria en pubchem_ghs_labels.csv, etiqueta legible)
GHS_PAIRS: list[tuple[str, str, str]] = [
    ("endocrine", "endocrine_risk", "Endocrino (NR-AR/ER) vs H360/H361"),
    ("genotox", "genotoxic", "Genotóxico (SR-p53/AtAD5) vs H340/H350"),
    ("oxidative", "toxic_oral", "Estrés oxidativo (SR-ARE) vs H300–H302"),
    ("aquatic", "aquatic_tox", "Toxicidad acuática vs H400–H412"),
]


def composite_from_probs(probs: dict[str, float]) -> dict[str, float]:
    """Reduce las 12 probabilidades Tox21 a las 4 predicciones compuestas GHS."""

    def _max(keys: list[str]) -> float:
        vals = [probs[k] for k in keys if probs.get(k) is not None]
        return max(vals) if vals else 0.0

    return {
        "endocrine": _max(COMPOSITE_TASKS["endocrine"]),
        "genotox": _max(COMPOSITE_TASKS["genotox"]),
        "oxidative": _max(COMPOSITE_TASKS["oxidative"]),
        "aquatic": max(probs.values()) if probs else 0.0,
    }
