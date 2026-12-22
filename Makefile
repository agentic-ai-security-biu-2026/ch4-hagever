ifeq ($(OS),Windows_NT)
PYTHON ?= .venv/Scripts/python.exe
else
PYTHON ?= .venv/bin/python
endif
COMPOSE ?= docker compose
MODEL_REPO ?= agentic-ai-security-biu-2026/ch4-hagever
MODEL_TAG ?= v1.0-models
MODEL_ASSET := policy-compiler-models-int8.tar.gz
MODEL_SHA256 := 335ed1421b14289b3de76d5d810ebbdb8de5887afcfb1d9eedd01acebee2b854

.PHONY: test demo export-regressions redteam compose-smoke generated-tests download-models

test:
	$(PYTHON) -m pytest -q

demo:
	$(PYTHON) demo.py --compare --no-color

export-regressions:
	$(PYTHON) -c "import pathlib; pathlib.Path('dist').mkdir(exist_ok=True)"
	$(PYTHON) -m tools.regressions --from-demo -o dist/test_audit_regressions.py

redteam:
	$(PYTHON) -m redteam.runner --episodes 780 --seed 42

compose-smoke:
	./scripts/compose_smoke.sh

generated-tests:
	$(PYTHON) -m tools.testgen --demo -o tests/generated/test_demo_laws.py

download-models:
	$(PYTHON) scripts/download_models.py --repo "$(MODEL_REPO)" --tag "$(MODEL_TAG)" --asset "$(MODEL_ASSET)" --sha256 "$(MODEL_SHA256)"
