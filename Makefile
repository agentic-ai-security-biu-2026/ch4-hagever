PYTHON ?= .venv/bin/python
COMPOSE ?= docker compose
MODEL_REPO ?= OrenChakon/ch4-hagever
MODEL_TAG ?= v1.0-models
MODEL_ASSET := policy-compiler-models-int8.tar.gz
MODEL_SHA256 := 335ed1421b14289b3de76d5d810ebbdb8de5887afcfb1d9eedd01acebee2b854

.PHONY: test demo export-regressions redteam compose-smoke generated-tests download-models

test:
	$(PYTHON) -m pytest -q

demo:
	$(PYTHON) demo.py --compare --no-color

export-regressions:
	mkdir -p dist
	$(PYTHON) -m enforcer.regressions --from-demo -o dist/test_audit_regressions.py

redteam:
	$(PYTHON) -m redteam.runner --episodes 780 --seed 42

compose-smoke:
	./scripts/compose_smoke.sh

generated-tests:
	$(PYTHON) -m enforcer.testgen --demo -o tests/generated/test_demo_laws.py

download-models:
	@set -e; \
	tmp="$$(mktemp "$${TMPDIR:-/tmp}/policy-models.XXXXXX")"; \
	trap 'rm -f "$$tmp"' EXIT; \
	url="https://github.com/$(MODEL_REPO)/releases/download/$(MODEL_TAG)/$(MODEL_ASSET)"; \
	if command -v curl >/dev/null 2>&1 && curl -fsSL "$$url" -o "$$tmp" 2>/dev/null; then \
		true; \
	elif command -v gh >/dev/null 2>&1; then \
		gh release download "$(MODEL_TAG)" -R "$(MODEL_REPO)" -p "$(MODEL_ASSET)" -O "$$tmp"; \
	else \
		echo "ERROR: could not download $$url (install curl or gh)" >&2; exit 1; \
	fi; \
	python3 -c 'import hashlib, sys; got=hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest(); assert got==sys.argv[2], f"SHA-256 mismatch: {got} != {sys.argv[2]}"' "$$tmp" "$(MODEL_SHA256)"; \
	tar -xzf "$$tmp" -C .; \
	echo "Verified SHA-256 and extracted checkpoints/ from $(MODEL_REPO)@$(MODEL_TAG)"
