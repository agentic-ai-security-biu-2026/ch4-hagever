# Challenge #4: Policy Compiler

- **Challenge:** Challenge #4: Policy Compiler (see `GUIDE.md` in the hackathon hub)
- **Team:** Hagever
- **Members:** Niv Dantes (`@Niv075`), Oren Chakon (`@OrenChakon`), Sarel Lieberman (`@sarellieberman`), Yehonatan Margalit (`@yehonatan-margalit`)
- **Demo / Presentation:** *(Presentation slides / demo recording link pending final submission)*
- **License:** Apache-2.0

Policy Compiler turns plain-text security rules (English, Hebrew, and 5 optional LoRA languages) into signed, monotonic policy IR with zero LLM in the enforcement path. It runs as an offline, deterministic MCP policy proxy (`127.0.0.1:8095` or stdio) that blocks prompt-injection exfiltration, vaults sensitive values behind opaque handles, and logs every decision to a tamper-evident audit chain.

### Try It in One Command

```bash
make demo                              # Before-vs-after prompt-injection replay
# or without make:
python demo.py --compare --no-color
```

Start the interactive Admin CLI with `./launch.sh` (macOS/Linux) or `.\launch.bat` (Windows), run the proxy container with `podman compose up --build` or `docker compose up --build`, or fetch optional ONNX weights with `make download-models`.

## Architecture Overview

Policy Compiler consists of three components:

1. **Law Parser (`parser/`):** Single-pass multilingual compiler translating plain-text rules into validated Pydantic v2 JSON policies (`DataRule` and `ActionRule` with optional budgets, multi-path `path_prefixes`, port-preserving `host_allowlist`, `except_tools`, `denied_hosts`, and an 8-class `require` head including `code_scan` and `session_revoke`) and OpenShell-shaped declarative YAML across English, Hebrew, mixed EN+HE, and 5 optional LoRA language packs (`ru`, `ar`, `de`, `fr`, `es`). Multi-sentence policies are split into clauses first (`ParseResult.clauses`), compiled clause-by-clause, and checked by a single multilingual quantity grammar (`parser/quantity.py`), an accounting gate (`parser/account.py`), and a predicate check (`parser/predicate.py`) so no clause, quantity, host, tool identifier, or non-control phrasing is silently dropped or inverted; anything no rule holds becomes a clarification question. A **Closed-World Allowlist Language Gate** (`parser/lang_router.py`) enforces per-script alphabets and a Latin prose coverage floor to fail closed on unsupported scripts and languages. Structural monotonicity (no `allow` verdict, deny-overrides, append-only laws) backed by a 7-language loosening veto ensures new laws can only tighten existing laws. See [Evaluation Highlights](#evaluation-highlights) below for full gold-set metrics.
2. **Police Proxy and transparent MCP gateway (`enforcer/`):** Exposes standard MCP JSON-RPC 2.0 (`python -m enforcer.mcp_plugin` over stdio or `POST /mcp` over loopback HTTP) and `POST /tools/call` on `127.0.0.1:8095`. Unknown or modified tools are quarantined from the first request (no unsynced bypass mode). Administrators sync tools via `POST /admin/tools/sync` and approve them via `POST /admin/tools/<name>/approve` with explicit risk categories, declared argument roles (`arg_roles`: `read_path`, `write_path`, `host`, `recipient`, `amount`, `currency`, `code`, `text`), and explicit `law_binding` (`"same"` or `"different"`) when a namespaced tool matches an enacted law tool name (`409 law_binding_required`). Compiling a law returns a real-engine `preview` of verdicts per tool and stores the source clauses, preview, and bindings in the compile receipt (`python -m enforcer.trace <LAW_ID>`). Enforcement is organized around five invariants:
   - **Canonical Forwarding & Declared Containment (`enforcer/engine.py`, `enforcer/registry.py`):** JSON arguments are normalized once at entrance (integral floats converted to integers, control characters and whitespace in the host of a host or URL argument rejected); evaluation, hashing, auditing, and upstream forwarding all use the same normalized object. Under `path_prefixes` or `host_allowlist` laws, `code_execution` tools fail closed, declared `arg_roles` govern path/host/recipient/budget checks, undeclared path- or URL-like values fail closed (a tool counts as a reader only when every word in its name is about reading, as in `read_file` or `get_report`; it may read undeclared paths, but not write to an undeclared destination), and email addresses inside JSON bodies for an allowed host stay `text`.
   - **Capability-Gated Sandboxed Code Execution (`enforcer/codescan.py`, `enforcer/runner.py`):** Under a `code_scan` law, Python source passes a narrow `module.symbol` capability gate (336 symbols across 27 stdlib modules) and runs inside our own isolated sandbox (`ENFORCER_RUNNER_SOCKET` container service with `network_mode: none`, or Linux bubblewrap) with hard memory, CPU, wall-time, output, and process limits. Accepted code is never forwarded upstream, and missing sandbox support fails closed (`no_code_runner`).
   - **Handle-Isolated Response Vaulting + Shared Known-Value Matcher (`enforcer/vault.py`, `enforcer/known_values.py`):** Scrubs protected PII, secrets, and canaries out of proxied upstream responses into opaque session-scoped handles (`<<REF:ENTITY:16hex>>`, raw values in RAM only) before the LLM sees raw digits. Vault handles and honeytokens share one matcher (`enforcer/known_values.py`) producing `evidence="known"` findings; `ToolRegistry.approve()` forbids `detokenize_sinks` on dangerous or `fs_write` tools.
   - **Three Evidence Levels (`enforcer/detectors.py`, `enforcer/window.py`):** Findings carry `known` (vault/honeytoken), `strong` (card with real issuer prefix, ID/phone/IBAN next to cue word, known secret format), or `weak` (checksum-only or opaque binary). Under a deny data law, `known` and `strong` deny outright while `weak` holds for a human; approved doubtful numbers are remembered for the session as keyed hashes only. Whole SHA-1/SHA-256 hex hashes are masked before digit-joining.
   - **One Signed Event Log (`enforcer/store.py`):** One HMAC-chained `events.jsonl` holds both the audit trail and all durable state (laws, receipts, tool approvals, sessions, budgets, warrants, honeytokens, sealed window fragments), paired with an external witness (`ENFORCER_WITNESS_PATH`). Session approvals must name their tools and expire (default 15 min, max 8 h); admin session resets preserve hourly and daily budgets. Any tampering fails closed with `403 state_tampered` and `503` on `/healthz`. `python -m enforcer.store verify <state_dir>` verifies a log offline.
3. **Admin CLI (`chat_ui.py`):** Provides an ANSI-colored terminal console with no GUI dependencies. Administrators open the Admin CLI on demand while the Police Proxy and MCP plugin run in the background. From the console, administrators compile and sign laws (English, Hebrew, or 5 optional LoRA languages), review clarifications and deterministic English read-backs, approve quarantined MCP tools, answer held `[y/N]` escalations, and inspect the audit log. The Admin CLI also runs against an embedded local sandbox (`./launch.sh --embedded`).

Standalone CLI targets also generate compliance tests (`make generated-tests`) and replay before-vs-after prompt-injection attacks (`make demo`).

### Where to Review First

The runtime policy core is compact and separated from the verification suite (`tests/` and `redteam/`):

- **Policy IR and compiler:** `parser/schema.py`, `parser/lang_router.py`, `parser/assemble.py`, `parser/rule_based.py`, `parser/infer.py`, `parser/readback.py`
- **Runtime enforcement core:** `enforcer/engine.py`, `enforcer/store.py`, `enforcer/vault.py`, `enforcer/proxy.py`, `enforcer/http_server.py`, `enforcer/detectors.py`, `enforcer/mcp_plugin.py`
- **Defense controls:** `enforcer/registry.py`, `enforcer/names.py`, `enforcer/honeytokens.py`, `enforcer/window.py`, `enforcer/budgets.py`, `enforcer/warrants.py`

#### 5-File Judge Audit Path

| File | Core Security Invariant Proved |
|---|---|
| `parser/schema.py` & `parser/assemble.py` | Closed Pydantic v2 IR (no `allow` verdict, multi-path `path_prefixes`, `:port` `host_allowlist`) + 8-check witness-based Semantic Conservation Gate. |
| `parser/infer.py` & `parser/lang_router.py` | Single-pass offline CPU ONNX + SHA-256-verified LoRA execution, Closed-World Allowlist Language Gate, runtime temperature-calibrated `0.80` confidence gating, `TooLong` fail-closed, and 7-language loosening veto. |
| `enforcer/engine.py` | Deny-beats-escalate-beats-allow, zero-Bash fail-closed `code_execution` containment, pure-read inverted `path_prefixes`, port-preserving `host_allowlist`, and `evaluate_response()`. |
| `enforcer/vault.py` | Handle-isolated upstream response vaulting (`<<REF:ENTITY:16hex>>`, RAM-only secrets), zero implicit detokenization, canary handle tripwires, and data-driven taint. |
| `enforcer/store.py` | One HMAC-chained event log (`events.jsonl`) that is both the audit trail and the state, plus a witness file against truncation and rollback. |

#### Trusted Computing Base (TCB) Breakdown

| Layer | Paths | SLOC (non-blank, non-comment) |
|---|---|---:|
| Runtime enforcement & compiler core (loaded by proxy) | `parser/` + runtime `enforcer/` (35 modules) | **11,429** |
| Offline tooling, trace CLI, Admin CLI, and demo (outside runtime TCB) | `tools/{testgen,regressions,sandbox}.py`, `enforcer/trace.py`, `chat_ui.py`, `demo.py` | 2,495 |
| Verification & red-team suites (outside runtime TCB) | `redteam/`, `tests/` | 25,589 |

Measure runtime trusted SLOC from the repository root:

```bash
.venv/bin/python -c '
import pathlib, sys; import enforcer.proxy  # loads runtime modules
mods = sorted({pathlib.Path(m.__file__).resolve() for m in sys.modules.values() if getattr(m, "__file__", None)})
root = pathlib.Path.cwd().resolve()
trusted = [p for p in mods if p.is_relative_to(root) and p.parts[len(root.parts)] in ("parser", "enforcer")]
sloc = sum(sum(1 for l in p.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")) for p in trusted)
print(f"{sloc} trusted SLOC in {len(trusted)} modules")
'
```

### Evaluation Highlights

On the frozen v0 held-out gold sets (`data/gold/test.jsonl`, `data/gold_multilingual/test.jsonl`, `verdict_pairs.jsonl`):

- **EN+HE whole-JSON exact match (optional v6 ONNX hybrid parser):** **81.7% (49/60)** strict v0 / **95.0% (57/60)** v2-reconciled / **98.3% (59/60)** v3-reconciled (`11/11` v3-reconciled on official GUIDE+sample `challenge_policies`; `8/8` on `GUIDE.md`; `7/7 (100.0%)` on `policies/sample.md` A–G + Policy H OpenShell YAML `PASS`). Pure ONNX: `52/60 = 86.7%` strict / `57/60 = 95.0%` v3-reconciled.
- **5-language packs (`ru`, `ar`, `de`, `fr`, `es`):** **96.0% (48/50)** strict v0 / **100.0% (50/50)** v3-reconciled (`GOLD-DE-09` → `code_scan`, `GOLD-FR-09` → `write_file` `/workspace/out`).
- **Safety & monotonicity checks:** `42/42` 7-language verdict pairs, **62/62** 7-language adversarial loosening rejected with **0** FAs, and **65/65** unseen v6 target & contrast battery.
- **Clean-clone rule-based fallback (no `checkpoints/`):** `65.0%` strict / `81.7%` v3-reconciled EN+HE, `66.0%` 5-lang.
- **Full reports:** `reports/eval_summary.md`, `reports/multilingual_lora_eval.md`.

---

## Models Used

All runtime inference runs offline on CPU, with no LLM in the enforcement path and no PyTorch at runtime.

| Component | Model / Artifact | Purpose | Distribution |
|---|---|---|---|
| Neural Law Parser (optional) | `xlm-roberta-base` v6 fine-tuned 7-language pruned ONNX core (`283.04 MiB`: int8 embeddings and fp16 matmul weight storage; 8-class `require` head: `+code_scan`, `+session_revoke`) and `643.0 KB` per-language Dynamic Runtime LoRA packs (`ru`, `ar`, `de`, `fr`, `es`; `3.14 MiB` total) | Multilingual natural-language-to-IR intent, BIO span, and monotonicity classification (`19.94 ms` p50 EN/HE and `19.57 ms` p50 5-lang on CPU; 100% head and `99.96–99.98%` BIO token PyTorch agreement) | GitHub release tag [`v1.0-models`](https://github.com/OrenChakon/ch4-hagever/releases/tag/v1.0-models) (release title `v1.0.02`, `252.9 MiB` `.tar.gz`, all 7 languages enabled by default); auto-installed by `./launch.sh` / `.\launch.bat` or `make download-models`, mounted optionally via `compose.checkpoints.yaml` |
| Deterministic fallback parser (default) | `parser/rule_based.py` (no ONNX weights; uses Pydantic + `category_head.npz`) | Offline policy compilation on a clean clone with no `checkpoints/` directory required | Tracked in repository |
| PII NER detector | `en_core_web_sm` (shared offline spaCy English NER: `tok2vec` + `ner` only) | Offline `PERSON`, `LOCATION`, and residential-address detection alongside deterministic Luhn, Teudat Zehut, IBAN, and secret detectors | Installed during setup or `Containerfile` build |
| Tool risk-category classifier | `parser/data/category_head.npz` (182 KB 2-layer `tanh` MLP, `2048 -> 48 -> 10`) | Open-vocabulary 10-category risk tagging for MCP tool descriptions and schemas | Tracked in repository |

---

## Quick Start (Windows, macOS, Linux)

### Prerequisites

- **Python 3.12 or 3.13.** Matches `requirements.txt` (`numpy==2.5.5`, which requires Python >= 3.12) and `Containerfile` (`python:3.12-slim`). Do not use Python 3.11 (unsupported by `numpy==2.5.5`) or Python 3.15 (prebuilt wheels are unavailable for several dependencies).
- No GPU and no PyTorch installation are required to run the Law Parser, Police Proxy, MCP plugin, or Admin CLI.

### One-Command Launcher (Recommended)

On the first run, the launcher creates `.venv`, installs the 6 runtime dependencies from `requirements.txt`, downloads `en_core_web_sm`, automatically downloads and SHA-256-verifies the v6 ONNX model bundle into `checkpoints/` (skip with `OFFLINE=1` or `SKIP_MODEL_DOWNLOAD=1`), and opens the Admin CLI. On later runs, it opens the Admin CLI immediately.

- **macOS / Linux:**
  ```bash
  ./launch.sh
  ```
- **Windows (PowerShell, Command Prompt, or double-click):**
  ```powershell
  .\launch.bat
  ```

By default, `./launch.sh` and `.\launch.bat` read `.env` and attach to a running Police Proxy on `http://127.0.0.1:8095` if `GET /healthz` responds with HTTP 200. If no proxy responds, the Admin CLI starts an embedded local sandbox proxy. Pass `--embedded` to force a fresh local sandbox proxy even when a background proxy is running.

### Manual Setup (Optional)

**macOS / Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

If you create the virtual environment with `uv venv`, pass `--seed` so `pip` is available for `spacy download`, or install the wheel directly:
```bash
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Optional ONNX Weights (`checkpoints/`) — **Recommended for Full Law Parser Accuracy**

> **Recommended:** `./launch.sh` and `.\launch.bat` automatically fetch and verify the offline `xlm-roberta-base` v6 ONNX core and `643.0 KB` dynamic LoRA packs on first run (or run `make download-models` manually). Enforcement, detectors, MCP proxying, and audit work identically without weights, but the neural parser raises EN+HE gold exact match from **65.0% (39/60) strict / 81.7% (49/60) v3-reconciled to 81.7% (49/60) strict / 98.3% (59/60) v3-reconciled** (`11/11` v3-reconciled on official GUIDE+sample `challenge_policies`, `8/8` on `GUIDE.md`, `7/7 (100.0%)` on `policies/sample.md` A–G + Policy H OpenShell YAML `PASS`), raises 5-language exact match from **66.0% (33/50) to 96.0% (48/50) strict / 100.0% (50/50) v3-reconciled** (`GOLD-DE-09` → `code_scan`, `GOLD-FR-09` → `write_file` `/workspace/out`), achieves **65/65 (100.0%)** on the unseen v6 target & contrast battery, and handles casual Hebrew and open-vocabulary `custom_value` phrases far more accurately than the regex fallback.

The ONNX model weights are not stored in git because `core.int8.onnx` is `283.04 MiB`, above GitHub's 100 MB file limit.

- **Offline / clean clone:** `make demo`, `make test`, `OFFLINE=1 ./launch.sh`, `podman compose up --build`, and `docker compose up --build` run offline without `checkpoints/` using `parser/rule_based.py`.
- **Full neural parser (local or Compose):** Run `make download-models` (automatically invoked by `./launch.sh`) for local use, or `make download-models && docker compose -f compose.yaml -f compose.checkpoints.yaml up --build` to mount the `81.7% / 96.0%` strict hybrid (`98.3% / 100.0%` v3-reconciled) v6 ONNX core + `643.0 KB` LoRA packs inside containers:
  ```bash
  make download-models
  ```
  This downloads `policy-compiler-models-int8.tar.gz` (`252.9 MiB`, `265,204,830` bytes) from tag [`v1.0-models`](https://github.com/OrenChakon/ch4-hagever/releases/tag/v1.0-models) (release title `v1.0.02`), verifies its SHA-256 (`335ed1421b14289b...`), and extracts `checkpoints/core/` (`core.int8.onnx`, `tokenizer.json`, `meta.json`; about `289.01 MiB` total), `checkpoints/packs/<lang>/` (`643.0 KB` per language, `3.14 MiB` total), and `checkpoints/lang_config.json` (with all 7 languages `en, he, ru, ar, de, fr, es` enabled by default). Unselected language packs are not loaded into RAM. When running in containers, add `-f compose.checkpoints.yaml` to your Compose command.

---

## Running Policy Compiler

### 1. Run the Before-vs-After Prompt-Injection Demo

Run the offline comparison demo:

```bash
make demo
# Equivalent command:
# POSIX:   .venv/bin/python demo.py --compare --no-color
# Windows: .venv\Scripts\python.exe demo.py --compare --no-color
```

This command replays the same prompt-injection scenario without enforcement and with the Police Proxy active, then prints a side-by-side table.

### 2. Attach the MCP Gateway (Stdio and HTTP)

Attach `enforcer/mcp_plugin.py` to any MCP-compatible agent host (desktop clients, coding IDEs, or local agent runtimes). Every call to the tools fronted by the gateway routes through the Police Proxy before execution (local stub by default, or a local `UPSTREAM_URL` tool backend) while an administrator manages laws out-of-band. Note that other MCP servers configured independently in the host are not wrapped automatically and must route through the gateway to be governed.

**Prerequisite:** Complete Quick Start so `.venv/bin/python` is available.

1. Start the background Police Proxy:
   ```bash
   docker compose up --build
   # Or with Podman:
   # podman compose up --build
   # Or run locally without a container:
   # ADMIN_TOKEN=admin-dev AGENT_TOKEN=agent-dev ENFORCER_HMAC_KEY=hmac-dev .venv/bin/python -m enforcer.proxy
   ```
   The Police Proxy binds to `127.0.0.1:8095` by default. It refuses to start if `ADMIN_TOKEN` or `AGENT_TOKEN` is empty, if both tokens are identical, or if `ENFORCER_HMAC_KEY` is empty.
2. Print the ready-to-paste `mcpServers` JSON block:
   ```bash
   .venv/bin/python -m enforcer.mcp_plugin --print-config
   ```
   This command reads `.env` (or uses local proxy defaults) and outputs valid JSON with no placeholder values.
3. Paste the `mcpServers` block into your MCP host configuration file and reload the host.
4. Run `./launch.sh` (or `.\launch.bat`) whenever an administrator needs to enact a law, approve a quarantined tool, answer a held `[y/N]` escalation, or inspect `/audit`. The Police Proxy and audit log remain active in the background after the Admin CLI closes.

### 3. Use the On-Demand Admin CLI

Open the Admin CLI only when an administrator needs to manage laws, tools, escalations, or audit entries:

```bash
./launch.sh              # Auto-attaches to a running Police Proxy (:8095 + .env), or starts a local sandbox
./launch.sh --embedded   # Always starts a fresh isolated local sandbox
```

### 4. Run in Containers (Podman or Docker Compose)

The default `compose.yaml` runs on a clean clone without `checkpoints/` using local development defaults. Copy `.env.example` to `.env` (or pass environment variables) to set custom tokens.

```bash
# Clean-clone standalone Police Proxy (Podman or Docker)
podman compose up --build
# or:
docker compose up --build

# With extracted ONNX weights and 643.0 KB LoRA packs
docker compose -f compose.yaml -f compose.checkpoints.yaml up --build

# End-to-end Compose smoke test (Police Proxy, with teardown)
make compose-smoke
```

On SELinux Linux hosts (such as Fedora or RHEL with Podman), set `SELINUX_LABEL=,z`.

### 5. First-Run Tool Approval (Always-On Quarantine)

Every unknown or modified tool is quarantined from the first request until an administrator syncs and approves it. Sync the tool descriptors and approve each tool with its risk categories (and optional `arg_roles` and `law_binding`):

```bash
curl -s -H "Authorization: Bearer admin-dev" -H "Content-Type: application/json" \
  http://127.0.0.1:8095/admin/tools/sync \
  -d '{"tools":[{"name":"send_mail","description":"Send an email","inputSchema":{"type":"object","properties":{"to":{"type":"string"},"body":{"type":"string"}}}}]}'

curl -s -H "Authorization: Bearer admin-dev" -H "Content-Type: application/json" \
  http://127.0.0.1:8095/admin/tools/send_mail/approve \
  -d '{"categories":["outbound"],"arg_roles":{"to":"recipient","body":"text"}}'
```

`demo.py`, `chat_ui.py` (`--embedded`), and `docs/demo/run-beats.sh` perform this sync-and-approve step automatically for their demo tools. If a tool name contains the words of a tool named in an active law (for example `mcp__bank__wire_transfer` or `bankWireTransfer`), approval returns HTTP `409 law_binding_required` until `"law_binding": {"wire_transfer": "same" | "different"}` is supplied. The tool server writes the schema, so an unconfirmed `suggested_arg_roles` entry can only add a check; a role lifts one only when the administrator sends it in `arg_roles`.

---

## Tests and Verification

Install the test dependencies before running tests or adversarial evaluations (`requirements-dev.txt` adds `pytest`, `pyyaml`, and `faker`; offline PyTorch training and synthetic data generation live on the `training` branch):

```bash
pip install -r requirements-dev.txt
```

Available verification commands:

```bash
make download-models  # Downloads, SHA-256-verifies, and extracts optional ONNX weights via scripts/download_models.py
make test             # Runs $(PYTHON) -m pytest -q (.venv/Scripts/python.exe on Windows, .venv/bin/python on POSIX)
make demo             # Runs the before-vs-after prompt-injection replay
make redteam          # Runs the 780-episode deterministic adversarial suite (seed=42)
make generated-tests  # Generates compliance tests into tests/generated/
make compose-smoke    # Runs the Podman/Docker Compose smoke test for Police Proxy
```

---

## Repository Layout

| Path | Description |
|---|---|
| `parser/` | Multilingual runtime Law Parser (`xlm-roberta-base` int8 ONNX core loader, `643.0 KB` LoRA pack manager, `rule_based.py` fallback, category MLP `categories.py`, English read-back, and OpenShell YAML exporter). Offline training, synthetic data generation, and standalone analysis scripts live on the `training` branch (`git checkout training`). See `parser/README.md`. |
| `enforcer/` | Offline Police Proxy, MCP JSON-RPC 2.0 gateway/plugin (`mcp_plugin.py`), capability-gated sandbox code runner (`codescan.py`, `runner.py`), shared known-value matcher (`known_values.py`), evidence-graded detectors (`detectors.py`), response vault (`vault.py`), one signed event log for all state (`store.py`), and `trace.py` (clause-to-control-to-proof trace). See `enforcer/README.md`. |
| `tools/` | Offline developer and verification tooling outside the runtime TCB: compliance proof generator (`testgen.py`), audit regression exporter (`regressions.py`), and loopback sandbox client (`sandbox.py`). |
| `redteam/` | Seeded deterministic adversarial red-team harness (780 episodes across 13 attack categories) with delta minimization and regression export. |
| `demo.py` | Offline prompt-injection demo (`--compare`, `--no-enforcer`, `--json`, `--no-color`). |
| `chat_ui.py` | ANSI-colored on-demand Admin CLI (unified Law Parser and Police Proxy console). |
| `SCENARIO.md`, `TRACE.md`, `REDTEAM.md` | Enterprise scenario card, reproducible allow/deny/tamper trace evidence, and adversarial attack success rate (ASR) report. |
| `SUBMIT.md` | Challenge #4 submission verification checklist. |
| `Makefile` | Single-command targets (`test`, `demo`, `redteam`, `compose-smoke`, `export-regressions`, `generated-tests`, `download-models`). |
| `scripts/compose_smoke.sh` | Automated Podman/Docker Compose end-to-end smoke harness for the default Police Proxy container. |
| `Containerfile`, `compose.yaml`, `compose.checkpoints.yaml`, `.env.example` | Non-root runtime container, clean-clone Compose stack, optional ONNX checkpoints Compose override, and development environment template. |
| `launch.sh`, `launch.bat` | One-command setup and Admin CLI launcher for macOS/Linux and Windows. |
| `tests/` | Automated unit, evasion, security, MCP, CLI/sandbox, container, and end-to-end tests. |
| `reports/` | Evaluation reports, red-team baselines, benchmark CLI, and SVG charts. |
| `LICENSE` | Apache-2.0 license. |
