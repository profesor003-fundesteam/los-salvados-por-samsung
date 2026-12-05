"""Servicio de inferencia: carga el modelo GIN y ejecuta predicción + XAI.

Mantiene el modelo cargado como singleton en memoria para evitar pagar
el coste de re-cargar el state_dict en cada petición HTTP.

Funciones públicas (todas thread-safe vía el GIL):
    model_available() / get_model_error() — diagnóstico para /api/status y /health
    get_device() — torch.device (cuda si disponible, cpu si no)
    get_model() — devuelve el ``GINToxicity`` cargado (lazy)
    predict(smiles) — 12 probabilidades Tox21 (dict) o None si SMILES inválido
    explain_gnnexplainer(smiles, task_idx) — importancia por átomo [0,1]
    explain_gradcam(smiles, task_idx) — importancia por átomo [0,1] (más rápido)
    full_analysis(smiles) — predict + XAI para tareas top + propiedades RDKit
"""

from __future__ import annotations

from typing import Any
import threading

import numpy as np
import torch

from viz.config import CONFIG_PATH, MODEL_PATH, TASK_NAMES

_model = None
_device = None
_model_error: str | None = None
# GNNExplainer pone el modelo en train(); peticiones concurrentes con batch=1
# rompen BatchNorm. Serializar acceso al singleton.
_model_lock = threading.Lock()


def _load_config() -> dict[str, Any]:
    import yaml
    with CONFIG_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device() -> torch.device:
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device


def model_available() -> bool:
    """Indica si el checkpoint del modelo existe en disco."""
    return MODEL_PATH.is_file()


def get_model_error() -> str | None:
    """Mensaje de error si el modelo no pudo cargarse."""
    return _model_error


def get_model():
    """Carga el modelo GIN entrenado (singleton, se carga una sola vez)."""
    global _model, _model_error
    if _model is not None:
        return _model
    if _model_error is not None:
        raise RuntimeError(_model_error)

    from src.models.gin import GINToxicity

    if not MODEL_PATH.is_file():
        _model_error = (
            f"No se encontro el modelo en {MODEL_PATH}. "
            "Ejecuta: make train-gin"
        )
        raise RuntimeError(_model_error)

    try:
        cfg = _load_config()["model"]
        device = get_device()

        model = GINToxicity(
            node_feat_dim=int(cfg["node_feat_dim"]),
            edge_feat_dim=int(cfg["edge_feat_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            n_layers=int(cfg["n_layers"]),
            n_tasks=int(cfg["n_tasks"]),
            dropout=float(cfg["dropout"]),
        ).to(device)

        try:
            state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state)
        model.eval()
        _model = model
        return model
    except Exception as exc:
        _model_error = str(exc)
        raise RuntimeError(_model_error) from exc


def smiles_to_graph(smiles: str):
    """Convierte un SMILES a grafo PyG usando el featurizer del proyecto."""
    from src.data.featurizer import smiles_to_graph as _s2g
    return _s2g(smiles)


def predict(smiles: str) -> dict[str, float] | None:
    """Ejecuta prediccion del modelo sobre un SMILES.

    Retorna dict {task_name: probabilidad} o None si el SMILES es invalido.
    """
    graph = smiles_to_graph(smiles)
    if graph is None:
        return None

    model = get_model()
    device = get_device()

    graph = graph.to(device)
    batch = torch.zeros(graph.x.size(0), dtype=torch.long, device=device)
    edge_attr = graph.edge_attr if hasattr(graph, "edge_attr") else None

    with _model_lock:
        model.eval()
        with torch.no_grad():
            logits = model(graph.x, graph.edge_index, batch, edge_attr=edge_attr)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()

    return {name: float(round(p, 4)) for name, p in zip(TASK_NAMES, probs)}


def predict_masked(smiles: str, keep_indices: list[int]) -> dict[str, float] | None:
    """Predice conservando solo los atomos en ``keep_indices``.

    Enmascara (pone a cero) las features de los atomos que NO estan en
    ``keep_indices`` y reejecuta el modelo. Los enlaces se mantienen intactos:
    es un enmascarado de features, no una eliminacion de nodos del grafo
    (aproximacion pragmatica para evidenciar fidelidad, no una metrica formal).

    Retorna dict {task_name: probabilidad} o None si el SMILES es invalido.
    """
    graph = smiles_to_graph(smiles)
    if graph is None:
        return None

    model = get_model()
    device = get_device()
    graph = graph.to(device)

    n = graph.x.size(0)
    keep = torch.zeros(n, dtype=torch.bool, device=device)
    for i in keep_indices:
        if 0 <= i < n:
            keep[i] = True

    x = graph.x.clone()
    x[~keep] = 0.0
    batch = torch.zeros(n, dtype=torch.long, device=device)
    edge_attr = graph.edge_attr if hasattr(graph, "edge_attr") else None

    with _model_lock:
        model.eval()
        with torch.no_grad():
            logits = model(x, graph.edge_index, batch, edge_attr=edge_attr)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()

    return {name: float(round(p, 4)) for name, p in zip(TASK_NAMES, probs)}


def _tensor_to_importance(imp: torch.Tensor) -> list[float]:
    arr = imp.detach().cpu().numpy().astype(np.float64)
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max - arr_min > 1e-8:
        arr = (arr - arr_min) / (arr_max - arr_min)
    else:
        arr = np.zeros_like(arr)
    return [float(round(v, 4)) for v in arr]


def explain_gnnexplainer(smiles: str, task_index: int) -> list[float] | None:
    """Genera importancia por atomo usando GNNExplainer para una tarea."""
    graph = smiles_to_graph(smiles)
    if graph is None:
        return None

    model = get_model()
    device = get_device()
    graph = graph.to(device)

    try:
        from src.xai.gnn_explainer import build_explainer, explain_molecule

        with _model_lock:
            model.eval()
            explainer = build_explainer(model, task_index)
            node_imp, _ = explain_molecule(explainer, graph)
            model.eval()
            return _tensor_to_importance(node_imp)
    except Exception as e:
        print(f"[GNNExplainer] Error: {e}")
        return None
    finally:
        # PyG Explainer pone el modelo en train() al optimizar la máscara;
        # BatchNorm falla después con batch=1 si no se restaura eval().
        with _model_lock:
            model.eval()


def explain_gradcam(smiles: str, task_index: int) -> list[float] | None:
    """Genera importancia por atomo usando Grad-CAM sobre la ultima capa GIN."""
    graph = smiles_to_graph(smiles)
    if graph is None:
        return None

    model = get_model()
    device = get_device()
    graph = graph.to(device)

    try:
        from src.xai.grad_cam import grad_cam_graph

        with _model_lock:
            model.eval()
            cam = grad_cam_graph(model, graph, task_index)
            model.eval()
            return _tensor_to_importance(cam)
    except Exception as e:
        print(f"[Grad-CAM] Error: {e}")
        return None
    finally:
        with _model_lock:
            model.eval()

def full_analysis(smiles: str) -> dict[str, Any] | None:
    """Ejecuta prediccion + XAI completo para un SMILES.

    Retorna dict con predictions, xai por tarea, y metadatos.
    """
    predictions = predict(smiles)
    if predictions is None:
        return None

    from viz.services.molecule import atom_symbols, molecular_properties

    props = molecular_properties(smiles)
    symbols = atom_symbols(smiles)

    top_task_idx = int(np.argmax([predictions[t] for t in TASK_NAMES]))
    top_task = TASK_NAMES[top_task_idx]

    xai_gnnexp: dict[str, list[float] | None] = {}
    xai_gradcam: dict[str, list[float] | None] = {}

    # XAI para la tarea con mayor prediccion (rapido) + las que superen 0.4
    tasks_to_explain = {top_task_idx}
    for i, t in enumerate(TASK_NAMES):
        if predictions[t] > 0.4:
            tasks_to_explain.add(i)

    for ti in tasks_to_explain:
        tname = TASK_NAMES[ti]
        xai_gnnexp[tname] = explain_gnnexplainer(smiles, ti)
        xai_gradcam[tname] = explain_gradcam(smiles, ti)

    from src.xai.visualizer import importance_to_hex_colors

    def _colors(imp: list[float] | None) -> list[str] | None:
        if imp is None:
            return None
        return importance_to_hex_colors(np.array(imp))

    xai_colors_gnnexp = {t: _colors(xai_gnnexp[t]) for t in xai_gnnexp}
    xai_colors_gradcam = {t: _colors(xai_gradcam[t]) for t in xai_gradcam}

    return {
        "smiles": props["canonical_smiles"] if props else smiles,
        "predictions": predictions,
        "top_task": top_task,
        "xai": {
            "gnnexplainer": xai_gnnexp,
            "gradcam": xai_gradcam,
        },
        "xai_colors": {
            "gnnexplainer": xai_colors_gnnexp,
            "gradcam": xai_colors_gradcam,
        },
        "atom_symbols": symbols,
        "properties": props,
    }


def fidelity(
    smiles: str,
    task_name: str,
    k: int = 5,
    importance: list[float] | None = None,
    method: str = "gradcam",
) -> dict[str, Any] | None:
    """Fidelidad del subgrafo: cuanto sostiene el modelo con solo los top-k atomos.

    Conserva los ``k`` atomos de mayor importancia (segun ``importance`` o el
    metodo XAI indicado) y re-predice; luego conserva el complemento. Si la
    explicacion es fiel, ``prob_topk`` se acerca a ``prob_full`` y ``prob_rest``
    (sin los atomos clave) cae.

    Retorna dict con las tres probabilidades y los atomos conservados, o None.
    """
    if task_name not in TASK_NAMES:
        return None
    task_idx = TASK_NAMES.index(task_name)

    full = predict(smiles)
    if full is None:
        return None

    if not importance:
        importance = (
            explain_gnnexplainer(smiles, task_idx)
            if method == "gnnexplainer"
            else explain_gradcam(smiles, task_idx)
        )
    if not importance:
        return None

    n = len(importance)
    k = max(1, min(int(k), n))
    order = sorted(range(n), key=lambda i: importance[i], reverse=True)
    top_k = order[:k]
    rest = order[k:]

    p_full = full[task_name]
    masked_top = predict_masked(smiles, top_k)
    p_topk = masked_top[task_name] if masked_top else 0.0
    if rest:
        masked_rest = predict_masked(smiles, rest)
        p_rest = masked_rest[task_name] if masked_rest else 0.0
    else:
        p_rest = 0.0

    return {
        "task": task_name,
        "k": k,
        "n_atoms": n,
        "prob_full": round(p_full, 4),
        "prob_topk": round(p_topk, 4),
        "prob_rest": round(p_rest, 4),
        "kept_atoms": top_k,
        "fidelity_drop": round(p_full - p_rest, 4),
    }
