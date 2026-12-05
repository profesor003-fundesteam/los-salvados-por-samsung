"""Rutas HTML (Jinja2) para el visor GNN 3D.

Endpoints:
    GET /                       → herramienta de predicción (PubChem / SMILES / dibujo)
    GET /visor                  → mismo punto de entrada (alias)
    GET /analyze?smiles=...     → análisis en vivo (SMILES / PubChem)
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from viz.config import TASK_DESCRIPTIONS, TASK_NAMES, TEMPLATES_DIR
from viz.services.library import list_by_family

router = APIRouter(tags=["views"])
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _render_visor(request: Request):
    """Herramienta de predicción GNN y biblioteca de moléculas analizadas."""
    families = list_by_family()
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "active_nav": "viewer",
            "task_names": TASK_NAMES,
            "task_descriptions": TASK_DESCRIPTIONS,
            "families": families,
            "total_compounds": sum(section["count"] for section in families),
        },
    )


@router.get("/", response_class=HTMLResponse)
def index(request: Request):
    """Visor GNN — punto de entrada."""
    return _render_visor(request)


@router.get("/visor", response_class=HTMLResponse)
def visor(request: Request):
    """Alias del visor (compatibilidad con enlaces internos)."""
    return _render_visor(request)


@router.get("/analyze", response_class=HTMLResponse)
def analyze_page(
    request: Request,
    smiles: str = "",
    name: str = "",
    family: str = "",
):
    """Vista de analisis para un SMILES arbitrario (inferencia en vivo)."""
    return templates.TemplateResponse(
        request,
        "molecule.html",
        {
            "compound": None,
            "compound_id": None,
            "smiles_input": smiles,
            "compound_name": name,
            "compound_family": family,
            "active_nav": "viewer",
            "task_names": TASK_NAMES,
            "task_descriptions": TASK_DESCRIPTIONS,
            "from_corpus": False,
            "live_analysis": bool(smiles),
        },
    )
