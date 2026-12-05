# TECNOMOL — Predicción de Toxicidad de Agroquímicos (GNN-GIN + XAI)

Sistema de química computacional que modela moléculas como **grafos** (átomos = nodos, enlaces = aristas), entrena una **GNN tipo GIN** sobre el benchmark **Tox21** (12 tareas de toxicidad) e incorpora **explicabilidad** (GNNExplainer, Grad-CAM) para identificar qué grupos funcionales causan la toxicidad predicha. El **visor GNN** (3D + XAI) vive en `viz/` (puerto 8000).

---

## Estructura del repositorio

```
TECNOMOL/
├── config/
│   └── config.yaml                       # Hiperparámetros del modelo y entrenamiento
│
├── src/                                  # Código fuente
│   ├── data/
│   │   ├── featurizer.py                 # SMILES → grafo PyG (45 feat. átomo, 9 feat. enlace)
│   │   ├── dataset.py                    # ToxicityDataset + TASK_NAMES (12 tareas Tox21)
│   │   ├── splitter.py                   # Scaffold split de Murcko
│   │   ├── tox21_deepchem.py             # Carga Tox21 desde DeepChem
│   │   └── pubchem_api.py                # Cliente PubChem (BioAssay, Compound, GHS)
│   ├── models/
│   │   ├── gin.py                        # GNN-GIN (GINEConv + residual + multitarea)
│   │   └── baselines.py                  # RF, MLP, SMILES2vec
│   ├── training/
│   │   ├── trainer.py                    # Loop con early stopping y CV scaffold
│   │   ├── loss.py                       # MaskedBCELoss (ignora NaN + pos_weight)
│   │   ├── schedulers.py                 # Cosine+warmup o ReduceLROnPlateau
│   │   ├── checkpoint.py                 # Selección del mejor modelo
│   │   └── metrics.py                    # Re-exporta métricas de evaluación
│   ├── xai/
│   │   ├── gnn_explainer.py              # GNNExplainer con _SingleTaskWrapper
│   │   ├── grad_cam.py                   # Grad-CAM adaptado a grafos
│   │   └── visualizer.py                 # SVG + colores hex YlOrRd (2D y 3D)
│   └── evaluation/
│       ├── cross_validation.py           # AUC-ROC/AUPRC multitarea + folds scaffold
│       ├── chemical_coherence.py         # Validación XAI con patrones SMARTS
│       └── ghs_mapping.py                # Mapeo GHS ↔ dianas Tox21
│
├── viz/                                  # Visor GNN 3D + XAI (puerto 8000)
│   ├── app.py
│   ├── config.py                         # Rutas GNN, TASK_NAMES, host/port
│   ├── routes/
│   │   ├── views.py                      # Visor 3D (HTML)
│   │   └── api.py                        # REST GNN: predict/explain/mol3d/svg
│   ├── services/
│   │   ├── inference.py                  # Modelo GIN cargado en memoria
│   │   ├── molecule.py                   # SMILES → SDF 3D, propiedades RDKit
│   │   ├── pubchem.py                    # Búsqueda PubChem
│   │   └── dashboard/                    # Resolución SVGs XAI
│   ├── templates/                        # Jinja2: index, molecule
│   └── static/                           # CSS, JS (3Dmol.js)
│
├── scripts/                              # Pipelines CLI
│   ├── fase1/                            # Tox21 → grafos
│   ├── fase2/                            # Baselines (RF, MLP, SMILES2vec)
│   ├── fase3/                            # Entrenamiento GIN + 5-fold CV
│   ├── fase4/                            # Visor (viz_serve)
│   └── fase5/                            # Validación GHS
│
├── tests/                                # pytest: loss, splitter, cross_validation
├── data/                                 # Datos crudos y procesados (no en git)
├── outputs/                              # Modelos, resultados, gráficos (no en git)
├── Makefile                              # Comandos de pipeline
├── AGENTS.md                             # Planificación y contexto (fuente única)
├── CLAUDE.md                             # Puntero → AGENTS.md
└── README.md                             # Este archivo
```

---

## Setup

Requisito: **Python 3.10–3.12** (DeepChem no soporta 3.13+). El flujo principal usa el `Makefile` y un venv local en `.venv/`.

### 0. Instalar Make

| SO | Cómo |
|---|---|
| **Windows** | [Chocolatey](https://chocolatey.org/): `choco install make` · o [GnuWin32 Make](https://gnuwin32.sourceforge.net/packages/make.htm) · o usar **Git Bash** / **MSYS2** (`pacman -S make`) |
| **macOS** | `xcode-select --install` (incluye Make) · o `brew install make` |
| **Linux** | `sudo apt install make` / `sudo dnf install make` / `sudo pacman -S make` |

Comprobar: `make --version`

### 1. Flujo principal (`make`)

Desde la raíz del repo:

```bash
make setup                  # crea .venv e instala requirements.txt
make setup-gpu              # PyTorch + CUDA + extensiones PyG
make check-gin-gpu          # verifica CUDA
```

Pasos GPU por separado (si preferís control fino):

```bash
make install-torch-gpu      # CUDA cu130 por defecto; override: TORCH_CUDA=cu126
make install-pyg-ext        # torch-scatter / torch-sparse
```

Tests:

```bash
make check-gin-gpu
.venv/Scripts/python.exe -m pytest          # Windows
# .venv/bin/python -m pytest                # Linux / macOS
```

### 2. Alternativa sin Make (Python + venv)

Misma pila, sin conda:

```bash
# Windows
py -3.10 -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

# GPU (Linux/macOS — cu130; en Windows el Makefile pinnea cu126)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install torch_geometric
pip install --only-binary=:all: torch_scatter torch_sparse \
  -f https://data.pyg.org/whl/torch-2.12.0+cu130.html

python -c "import torch; print('CUDA:', torch.cuda.is_available())"
pytest
```

---

# TECNOMOL · GNN-GIN + XAI sobre Tox21

Sistema de química computacional con explicabilidad orientado a evaluar el perfil toxicológico de plaguicidas registrados en el MIDA de Panamá.

## Idea central

| Aspecto | Detalle |
|---|---|
| **Problema** | Evaluar el perfil de toxicidad multitarea de plaguicidas sin depender solo de ensayos costosos |
| **Enfoque** | Grafo molecular + GIN (mensajes agregados con suma) + readout mean+max + cabeza multitarea (12 salidas) |
| **Datos** | Tox21 vía DeepChem (~8000 moléculas, 12 ensayos biológicos, datos faltantes con `MaskedBCELoss`) |
| **Split** | Scaffold de Murcko (sin filtración entre train/test) |
| **Baselines** | Random Forest, MLP, SMILES2vec — misma evaluación para comparación justa |
| **XAI** | GNNExplainer + Grad-CAM; colores YlOrRd unificados en SVG 2D y modelo 3D |
| **Visor web** | FastAPI: predicción en vivo (PubChem / SMILES / dibujo) + visualización 3D/2D / XAI |
| **Objetivo** | AUC-ROC medio > 0.82 en test con scaffold split |

**Hipótesis:** Una GNN-GIN entrenada en grafos Tox21 predice el perfil de toxicidad de plaguicidas panameños con AUC-ROC superior a modelos QSAR clásicos, y las explicaciones XAI identifican grupos funcionales coherentes con mecanismos documentados.

## Las 5 fases

| Fase | Descripción |
|---|---|
| I | Pipeline de datos: SMILES → grafos, scaffold split, corpus panameño |
| II | Baselines: RF, MLP, SMILES2vec como referencia |
| III | Modelo GNN-GIN: arquitectura, entrenamiento, evaluación |
| IV | XAI: GNNExplainer, Grad-CAM, validación química, visor web |
| V | Aplicación a plaguicidas de Panamá y validación GHS |

## Pipeline de entrenamiento

Flujo recomendado con `make` (usa el Python de `.venv/`):

```bash
make prepare-graphs             # Tox21 → data/processed/graphs_*.pt
make train-baselines            # RF / MLP / SMILES2vec
make train-gin                  # GNN-GIN → outputs/models/best_gin_model.pt
make train-gin-cv               # 5-fold CV scaffold (opcional)
make setup-viz-full && make viz # visor en http://127.0.0.1:8000
```

Variantes útiles:

```bash
make train-baselines-verbose
make train-gin-verbose
make train-gin-wandb            # Weights & Biases
make train-gin-all              # prepare-graphs + train-gin
make validate-ghs               # predicciones vs etiquetas GHS
```

En el visor podés buscar por nombre (PubChem), pegar un SMILES o dibujar la molécula para ver predicciones Tox21 + XAI en vivo.

### Alternativa: scripts con Python

Con el venv activado (o prefijando `.venv/.../python`):

```bash
python scripts/fase1/prepare_tox21_graphs.py
python scripts/fase2/train_baselines.py
python scripts/fase3/train_gin.py --config config/config.yaml
python scripts/fase3/run_gin_cv.py --config config/config.yaml
python scripts/fase4/viz_serve.py
python scripts/fase5/validate_ghs.py
```

## Configuración (`config/config.yaml`)

| Parámetro | Default | Descripción |
|---|---|---|
| `model.hidden_dim` | 128 | Dimensión oculta de las capas GIN |
| `model.n_layers` | 3 | Capas de message passing |
| `model.dropout` | 0.3 | Regularización |
| `training.lr` | 0.001 | Learning rate |
| `training.early_stopping_patience` | 50 | Épocas sin mejora antes de parar |
| `training.model_save_path` | `outputs/models/best_gin_model.pt` | Checkpoint del mejor modelo |
| `evaluation.n_folds` | 5 | Folds para cross-validation |

## Convenciones importantes

- **Scaffold split obligatorio** — nunca usar split aleatorio para comparar con literatura.
- **NaN manejados con máscara** — no tratar NaN como ceros.
- **`TASK_NAMES`** definido una sola vez en `src/data/dataset.py` (replicado en `viz/config.py` para que el visor no dependa de torch_geometric — ver AUDIT P5).
- **PubChem API**: respetar rate limit (`time.sleep` entre peticiones).
- **GINEConv** (no GINConv): el modelo usa features de enlaces.
- **Colores XAI**: generados en `src/xai/visualizer.py` con matplotlib YlOrRd; el 3D usa los mismos hex que el SVG.

## Salidas generadas

| Ruta | Contenido |
|---|---|
| `data/processed/graphs_*.pt` | Grafos moleculares Tox21 |
| `outputs/models/best_gin_model.pt` | Mejor checkpoint GIN |
| `outputs/results/baseline_results.csv` | AUC por tarea — baselines |
| `outputs/results/gin_results.csv` | AUC por tarea — GNN-GIN |
| `outputs/results/gin_cv_summary.csv` | Resultado 5-fold CV scaffold (`make train-gin-cv`) |
| `outputs/baselines/` | Gráficos de comparación de baselines |
| `data/raw/pubchem_ghs_labels.csv` | Etiquetas GHS por CID (validación externa) |
| `outputs/reports/ghs_validation.csv` | Correlación predicción vs GHS (`make validate-ghs`) |
| `outputs/xai/figures/*.svg` | Moléculas coloreadas por importancia XAI |

---

# Visor web — GNN-Tox Viewer

Dashboard FastAPI para explorar toxicidad molecular con explicabilidad integrada (3D + XAI).

## Arranque

```bash
make train-gin
make setup-viz-full    # deps del visor
make viz               # http://127.0.0.1:8000
```

Comandos adicionales:

```bash
make viz VIZ_PORT=8765   # puerto personalizado
make viz-lan             # accesible en la red local (0.0.0.0)
make viz-prod            # sin auto-reload (presentaciones)
```

## Páginas (visor GNN, puerto 8000)

| Ruta | Descripción |
|---|---|
| `/` | Herramienta de predicción (PubChem, SMILES o dibujo) |
| `/analyze?smiles=...` | Análisis en vivo 3D + 2D + XAI |
| `/health` | Health check para despliegue cloud |

## Funcionalidades del visor 3D

| Función | Descripción |
|---|---|
| **Análisis en vivo** | Predicción + XAI sobre cualquier SMILES válido (requiere modelo) |
| **Visor 3D** | Estructura molecular interactiva con [3Dmol.js](https://3dmol.csb.pitt.edu/) |
| **Visor 2D** | SVG RDKit coloreado por importancia XAI (paleta YlOrRd) |
| **Coloración unificada** | Mismos colores hex en 3D y 2D, calculados en servidor |
| **Grad-CAM / GNNExplainer** | Selector de método y diana biológica Tox21 |
| **Tabla de átomos** | Importancia por átomo con hover sincronizado al 3D |
| **Propiedades** | Peso molecular, LogP, TPSA, fórmula (RDKit) |

## API REST

### Visor GNN (`/api/...`)

| Endpoint | Método | Descripción |
|---|---|---|
| `/api/status` | GET | Estado del modelo |
| `/api/predict` | POST | Predicción multitarea sobre SMILES |
| `/api/explain` | POST | Explicación XAI (gradcam o gnnexplainer) |
| `/api/analyze` | POST | Predicción + XAI completo |
| `/api/mol3d` | GET | Estructura 3D (SDF) desde SMILES |
| `/api/properties` | GET | Propiedades fisicoquímicas |
| `/api/svg` | POST | SVG 2D coloreado + `atom_colors` |
| `/api/xai-colors` | POST | Colores hex YlOrRd para un vector de importancias |
| `/api/tasks` | GET | Lista de tareas Tox21 con descripciones |

---

## Comandos Makefile (referencia rápida)

### Setup y entrenamiento

| Comando | Descripción |
|---|---|
| `make setup` | Crea venv e instala `requirements.txt` |
| `make install-torch-gpu` | Reinstala PyTorch con CUDA (`cu130`; override: `TORCH_CUDA=cu126`) |
| `make install-pyg-ext` | Extensiones PyG (en Windows puede no haber wheels CUDA recientes) |
| `make setup-gpu` | Stack GPU listo (Windows: torch 2.12+cu126 + scatter; Linux: cu130) |
| `make check-gin-gpu` | Verifica disponibilidad CUDA |
| `make prepare-graphs` | Genera grafos Tox21 |
| `make train-baselines` | Entrena modelos de referencia |
| `make train-gin` | Entrena GNN-GIN |
| `make train-gin-cv` | 5-fold CV scaffold (AUDIT E2) |
| `make train-gin-all` | Grafos + entrenamiento GIN |

### Validación GHS (Fase V)

| Comando | Descripción |
|---|---|
| `make validate-ghs` | Correlación predicciones vs GHS |

### Visor web

| Comando | Descripción |
|---|---|
| `make setup-viz` / `make setup-viz-full` | Instala deps del visor |
| `make viz` | Arranca servidor en http://127.0.0.1:8000 |
| `make viz-lan` | Servidor accesible en red local |
| `make viz-prod` | Sin auto-reload (presentaciones) |
| `make viz-check` | Smoke test de la aplicación FastAPI |

---

## Licencia y contexto

Proyecto de investigación **TECNOMOL** sobre toxicidad de plaguicidas registrados por el MIDA de Panamá. Las predicciones son herramientas de priorización e investigación, **no sustituyen** evaluación toxicológica oficial.
