# TECNOMOL — Makefile (GNN-GIN + XAI)
# Ejecutar siempre desde la raíz del repositorio.
# Ayuda: make  |  make help

.DEFAULT_GOAL := help

PYTHON_WSL := python3
VENV_DIR := .venv
CONFIG := config/config.yaml

ifeq ($(OS),Windows_NT)
  PYTHON_PS := py -3.10
  VENV_PYTHON := $(CURDIR)/$(VENV_DIR)/Scripts/python.exe
  RM_RF := rmdir /s /q
else
  PYTHON_PS := python3.10
  VENV_PYTHON := $(CURDIR)/$(VENV_DIR)/bin/python
  RM_RF := rm -rf
endif

# ── Rutas compartidas ───────────────────────────────────────────────────────

MODEL := outputs/models/best_gin_model.pt
PANAMA_PREDICTIONS := outputs/results/panama_predictions.csv
GHS_LABELS := data/raw/pubchem_ghs_labels.csv

VIZ_HOST := 127.0.0.1
VIZ_PORT := 8000

# PyTorch GPU — override: make install-torch-gpu TORCH_CUDA=cu126
# cu130 = estable (drivers CUDA 13.x) | cu126 = legacy | cu132 = experimental
TORCH_CUDA ?= cu130
TORCH_INDEX := https://download.pytorch.org/whl/$(TORCH_CUDA)
# Índice PyG: mayor.menor.0 del torch instalado (2.12.x → 2.12.0)
PYG_TORCH_MM ?= 2.12.0
PYG_WHL := https://data.pyg.org/whl/torch-$(PYG_TORCH_MM)+$(TORCH_CUDA).html
# En Windows, scatter/sparse CUDA solo tienen wheels oficiales para torch 2.12 + cu126
# (torchaudio no se publica en 2.12; el proyecto no lo usa)
WIN_TORCH_CUDA := cu126
WIN_TORCH_PKGS := torch==2.12.1 torchvision==0.27.1
WIN_PYG_WHL := https://data.pyg.org/whl/torch-2.12.0+cu126.html

# ═══════════════════════════════════════════════════════════════════════════
# AYUDA (target por defecto)
# ═══════════════════════════════════════════════════════════════════════════

.PHONY: help
help:
	@echo.
	@echo   TECNOMOL — Makefile
	@echo   Raiz: $(CURDIR)
	@echo.
	@echo   === Entorno ===
	@echo   make setup                  Crear .venv e instalar requirements.txt
	@echo   make install-torch-gpu      Reinstalar PyTorch con CUDA ($(TORCH_CUDA))
	@echo   make install-pyg-ext        Extensiones PyG (torch-scatter, etc.; tras install-torch-gpu)
	@echo   make setup-gpu              GPU listo: Windows=torch2.12+cu126+PyG; Linux=cu130+PyG
	@echo   make clean                  Eliminar .venv
	@echo   make check-gin-gpu          Comprobar CUDA / GPU
	@echo.
	@echo   === Datos y baselines (Fases I-II) ===
	@echo   make prepare-graphs         Tox21 DeepChem -^> data/processed/graphs_*.pt
	@echo   make train-baselines        Entrenar RF / MLP / SMILES2vec (CLI)
	@echo   make train-baselines-verbose  Idem con logs detallados
	@echo.
	@echo   === GNN-GIN (Fase III) ===
	@echo   make train-gin              Entrenar GIN (requiere prepare-graphs)
	@echo   make train-gin-cv           5-fold CV scaffold
	@echo   make train-gin-verbose      Entrenamiento con logs por epoca
	@echo   make train-gin-wandb        Entrenamiento + Weights ^& Biases
	@echo   make train-gin-all          prepare-graphs + train-gin
	@echo.
	@echo   === Visor GNN 3D + XAI (Fase IV, puerto $(VIZ_PORT)) ===
	@echo   make install-viz            pip install viz/requirements.txt
	@echo   make build-viz-corpus       Corpus JSON con modelo real (viz/data/)
	@echo   make build-viz-corpus-demo  Corpus demo sin modelo
	@echo   make setup-viz              install-viz + corpus demo
	@echo   make setup-viz-full         install-viz + corpus real
	@echo   make xai-demo               setup-viz (demo rapido)
	@echo   make xai-all                train-gin + setup-viz-full
	@echo   make viz-check              Verificar deps del visor GNN
	@echo   make viz                    Visor GNN http://$(VIZ_HOST):$(VIZ_PORT)
	@echo   make viz-lan                Visor en 0.0.0.0 (red local)
	@echo   make viz-prod               Visor sin auto-reload
	@echo.
	@echo   === Validacion GHS (Fase V) ===
	@echo   make validate-ghs           Predicciones vs etiquetas GHS
	@echo.

# ═══════════════════════════════════════════════════════════════════════════
# ENTORNO
# ═══════════════════════════════════════════════════════════════════════════

.PHONY: setup install-torch-gpu install-pyg-ext setup-gpu clean check-gin-gpu
setup:
	$(PYTHON_PS) -m venv $(VENV_DIR)
	"$(VENV_PYTHON)" -m pip install --upgrade pip
	"$(VENV_PYTHON)" -m pip install -r requirements.txt

# Reemplaza el wheel CPU (p. ej. 2.12.1+cpu) por el build CUDA.
# Requiere driver NVIDIA compatible (RTX 3060 + driver reciente → cu130).
# Alternativas: make install-torch-gpu TORCH_CUDA=cu126
install-torch-gpu:
	@echo === Instalando PyTorch CUDA ($(TORCH_CUDA)) ===
	-"$(VENV_PYTHON)" -m pip uninstall -y torch torchvision torchaudio
	"$(VENV_PYTHON)" -m pip install --upgrade torch torchvision --index-url $(TORCH_INDEX)
	@$(MAKE) check-gin-gpu

# Quita extensiones incompatibles y reinstala wheels precompilados.
# torch_cluster no tiene wheel win+cuda reciente; no lo instalamos (el proyecto no lo usa).
# --only-binary evita que pip intente compilar desde el .tar.gz de PyPI.
install-pyg-ext:
	@echo === Extensiones PyG (solo wheels) ===
	-"$(VENV_PYTHON)" -m pip uninstall -y torch-scatter torch-sparse torch-cluster pyg-lib
ifeq ($(OS),Windows_NT)
	@echo Windows: $(WIN_PYG_WHL)
	"$(VENV_PYTHON)" -m pip install --no-cache-dir --only-binary=:all: \
		torch_scatter torch_sparse -f $(WIN_PYG_WHL)
else
	@echo $(PYG_WHL)
	"$(VENV_PYTHON)" -m pip install --no-cache-dir --only-binary=:all: \
		torch_scatter torch_sparse torch_cluster -f $(PYG_WHL)
endif

# Stack GPU listo para entrenar. En Windows pinnea torch 2.12.1+cu126 para poder
# instalar torch-scatter (unica combinacion con wheels oficiales win+cuda recientes).
setup-gpu:
ifeq ($(OS),Windows_NT)
	@echo === setup-gpu Windows: PyTorch $(WIN_TORCH_PKGS) + PyG ($(WIN_PYG_WHL)) ===
	-"$(VENV_PYTHON)" -m pip uninstall -y torch torchvision torchaudio torch-scatter torch-sparse torch-cluster pyg-lib
	"$(VENV_PYTHON)" -m pip install --upgrade $(WIN_TORCH_PKGS) --index-url https://download.pytorch.org/whl/$(WIN_TORCH_CUDA)
	"$(VENV_PYTHON)" -m pip install --no-cache-dir --only-binary=:all: \
		torch_scatter torch_sparse -f $(WIN_PYG_WHL)
else
	@$(MAKE) install-torch-gpu
	@$(MAKE) install-pyg-ext
endif
	@$(MAKE) check-gin-gpu
	@"$(VENV_PYTHON)" -c "import torch_scatter; print('torch_scatter: OK', torch_scatter.__version__)"

clean:
ifeq ($(OS),Windows_NT)
	if exist $(VENV_DIR) $(RM_RF) $(VENV_DIR)
else
	$(RM_RF) $(VENV_DIR)
endif

check-gin-gpu:
	"$(VENV_PYTHON)" -c "import torch; print('torch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

# ═══════════════════════════════════════════════════════════════════════════
# Datos y baselines (Fases I-II)
# ═══════════════════════════════════════════════════════════════════════════

.PHONY: prepare-graphs powershell-extract-data-from-tox21 wsl-extract-data-from-tox21 train-baselines train-baselines-verbose
prepare-graphs:
	"$(VENV_PYTHON)" scripts/fase1/prepare_tox21_graphs.py

powershell-extract-data-from-tox21: prepare-graphs
wsl-extract-data-from-tox21: prepare-graphs

train-baselines:
	"$(VENV_PYTHON)" scripts/fase2/train_baselines.py

train-baselines-verbose:
	"$(VENV_PYTHON)" scripts/fase2/train_baselines.py -v

# ═══════════════════════════════════════════════════════════════════════════
# GNN-GIN (Fase III)
# ═══════════════════════════════════════════════════════════════════════════

.PHONY: train-gin train-gin-cv train-gin-verbose train-gin-wandb train-gin-all train-gin-all-verbose
train-gin:
	"$(VENV_PYTHON)" scripts/fase3/train_gin.py --config $(CONFIG)

train-gin-cv:
	"$(VENV_PYTHON)" scripts/fase3/run_gin_cv.py --config $(CONFIG)

train-gin-verbose:
	"$(VENV_PYTHON)" scripts/fase3/train_gin.py --config $(CONFIG) -v

train-gin-wandb:
	"$(VENV_PYTHON)" scripts/fase3/train_gin.py --config $(CONFIG) -v --wandb

train-gin-all: prepare-graphs train-gin
train-gin-all-verbose: prepare-graphs train-gin-verbose

# ═══════════════════════════════════════════════════════════════════════════
# Visor GNN 3D + XAI (Fase IV)
# ═══════════════════════════════════════════════════════════════════════════

.PHONY: build-viz-corpus build-viz-corpus-demo setup-viz setup-viz-full xai-all xai-demo install-viz viz-check viz viz-serve viz-lan viz-prod
build-viz-corpus:
	"$(VENV_PYTHON)" scripts/fase4/build_viz_corpus.py

build-viz-corpus-demo:
	"$(VENV_PYTHON)" scripts/fase4/build_viz_corpus.py --demo

setup-viz: install-viz build-viz-corpus-demo
setup-viz-full: install-viz build-viz-corpus

xai-all: train-gin setup-viz-full
xai-demo: setup-viz

install-viz:
	"$(VENV_PYTHON)" -m pip install -r viz/requirements.txt

viz-check:
	"$(VENV_PYTHON)" scripts/fase4/viz_serve.py --check-only

viz: viz-check
	"$(VENV_PYTHON)" scripts/fase4/viz_serve.py --host $(VIZ_HOST) --port $(VIZ_PORT) --reload

viz-serve: viz

viz-lan: viz-check
	"$(VENV_PYTHON)" scripts/fase4/viz_serve.py --host 0.0.0.0 --port $(VIZ_PORT) --reload

viz-prod: viz-check
	"$(VENV_PYTHON)" scripts/fase4/viz_serve.py --host $(VIZ_HOST) --port $(VIZ_PORT)

# ═══════════════════════════════════════════════════════════════════════════
# Validación GHS (Fase V)
# ═══════════════════════════════════════════════════════════════════════════

.PHONY: validate-ghs
validate-ghs:
	"$(VENV_PYTHON)" scripts/fase5/validate_ghs.py \
		--predictions $(PANAMA_PREDICTIONS) \
		--ghs $(GHS_LABELS) \
		--output outputs/reports/ghs_validation.csv
