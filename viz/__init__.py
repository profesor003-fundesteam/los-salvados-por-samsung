"""Visor web GNN-Tox (FastAPI + 3Dmol).

Empaqueta en una sola aplicación FastAPI:

  - Herramienta de predicción (``/``, ``/analyze``) — Tox21 + XAI sobre estructura 3D.
  - APIs REST (``/api/...``) para predicción, XAI, propiedades y PubChem.
  - Health check (``/health``).

Submódulos:
    app             — entry point FastAPI; monta static y routers
    config          — paths del proyecto, TASK_NAMES locales, viz host/port
    routes/views    — vistas HTML (index, analyze)
    routes/api      — JSON API: /predict, /explain, /analyze, /mol3d
    services/inference — carga del modelo GIN + predict + GNNExplainer/GradCAM
    services/molecule  — utilidades RDKit (SMILES → SDF, propiedades)
    services/dashboard — resolución de SVGs XAI
"""
