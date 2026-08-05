.PHONY: help install install-models install-mamba dev env-conda docker docker-cpu \
        check test lint format verify-syn verify-clinic syn syn-metal clinic \
        profile compare clean

CHECKPOINTS ?= checkpoints
DATA        ?= data/SynDeepLesion
CLINIC      ?= data/clinic/test
MODEL       ?= marmamba

help:
	@echo "Setup"
	@echo "  make env-conda        create the conda environment"
	@echo "  make install          core deps + this package (no torch)"
	@echo "  make install-models   + torch, timm, einops, lpips, thop"
	@echo "  make install-mamba    + mamba-ssm (MARMamba only; needs nvcc)"
	@echo "  make dev              + pytest, ruff"
	@echo "  make docker           build the CUDA image"
	@echo "  make docker-cpu       build the slim CPU image"
	@echo ""
	@echo "Checks"
	@echo "  make check            dependencies, GPU, checkpoints, configs"
	@echo "  make verify-syn       validate the SynDeepLesion layout   (DATA=...)"
	@echo "  make verify-clinic    validate the CLINIC-metal layout    (CLINIC=...)"
	@echo "  make test / lint / format"
	@echo ""
	@echo "Evaluation                                     (MODEL=marmamba|marvit|...)"
	@echo "  make syn              SynDeepLesion, metal region excluded"
	@echo "  make syn-metal        SynDeepLesion, full image"
	@echo "  make clinic           CLINIC-metal figures"
	@echo "  make profile          params / MACs / latency / memory, all models"
	@echo "  make compare          comparison table from results/"

install:
	pip install -e .

install-models:
	pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
	pip install -r requirements/models.txt

install-mamba:
	pip install -r requirements/mamba.txt --no-build-isolation

dev:
	pip install -e ".[dev]"

env-conda:
	conda env create -f environment.yml
	@echo "now: conda activate mareval && make install"

docker:
	docker build -f docker/Dockerfile -t mareval:cuda .

docker-cpu:
	docker build -f docker/Dockerfile.cpu -t mareval:cpu .

check:
	python scripts/check_setup.py --checkpoint-dir $(CHECKPOINTS)

verify-syn:
	python tools/data/verify_data.py --dataset syn --root $(DATA) --deep

verify-clinic:
	python tools/data/verify_data.py --dataset clinic --root $(CLINIC)

test:
	python -m pytest tests

lint:
	ruff check mareval scripts tools tests

format:
	ruff check --fix mareval scripts tools tests

syn:
	python scripts/evaluate_syn.py -m $(MODEL) --data-root $(DATA) --checkpoint-dir $(CHECKPOINTS)

syn-metal:
	python scripts/evaluate_syn.py -m $(MODEL) --data-root $(DATA) --checkpoint-dir $(CHECKPOINTS) --test-mode has_metal

clinic:
	python scripts/evaluate_clinic.py -m $(MODEL) --data-root $(CLINIC) --checkpoint-dir $(CHECKPOINTS)

profile:
	python scripts/profile_models.py --checkpoint-dir $(CHECKPOINTS) --no-weights

compare:
	python scripts/compare_models.py results/* --output results/comparison.md

clean:
	find . -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info .coverage
