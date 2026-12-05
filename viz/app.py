"""Aplicación FastAPI del visor GNN 3D + XAI (proyecto TECNOMOL).

Estructura:
    /                        → herramienta de predicción (PubChem / SMILES / dibujo)
    /visor                   → mismo punto de entrada (alias)
    /analyze                 → predicción en vivo + XAI
    /api/*                   → REST: predicción GIN, XAI, propiedades, PubChem
    /xai/<filename>          → SVGs precomputados (GNNExplainer/Grad-CAM)
    /health                  → estado del servidor
    /static/*                → CSS, JS, imágenes
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from viz.config import PROJECT_ROOT, STATIC_DIR
from viz.routes.api import router as api_router
from viz.routes.chat import router as chat_router
from viz.routes.views import router as views_router
from viz.services.dashboard import xai_figures_dir

app = FastAPI(
    title="GNN-Tox Viewer",
    description="Visor GNN-GIN/XAI — TECNOMOL",
    version="0.2.0",
)

def _mount_static(url: str, directory, name: str) -> None:
    """En Vercel `public/` lo sirve la CDN y no está dentro de la función."""
    if directory.is_dir():
        app.mount(url, StaticFiles(directory=str(directory)), name=name)


_mount_static("/static", STATIC_DIR, "static")
_mount_static("/library", PROJECT_ROOT / "public" / "library", "library")
app.include_router(views_router)
app.include_router(api_router)
app.include_router(chat_router)


@app.get("/xai/{filename}")
def serve_xai_svg(filename: str):
    """Sirve figuras XAI precomputadas desde ``outputs/xai/figures/``.

    Solo acepta archivos SVG. Útil para incrustar explicaciones GNNExplainer/Grad-CAM
    en las plantillas Jinja2 sin tener que regenerarlas en cada petición.
    """
    directory = xai_figures_dir()
    path = directory / filename
    if not path.is_file() or path.suffix.lower() != ".svg":
        raise HTTPException(404, "Figura XAI no encontrada")
    return FileResponse(path, media_type="image/svg+xml")


@app.get("/health")
def health_check():
    """Health check del visor GNN."""
    from viz.services import inference

    return {
        "status": "ok",
        "gin_model_available": inference.model_available(),
    }


if __name__ == "__main__":
    import uvicorn

    from viz.config import viz_host, viz_port

    uvicorn.run("viz.app:app", host=viz_host(), port=viz_port(), reload=True)
