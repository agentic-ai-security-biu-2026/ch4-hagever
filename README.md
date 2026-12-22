# Challenge#4 — Policy Compiler · Team Hagever

BIU Agentic AI Security Hackathon 2026

| | |
| --- | --- |
| **Team:** | Hagever |
| **Members:** | Niv Dantes ([@Niv075](https://github.com/Niv075)) · Oren Chakon ([@OrenChakon](https://github.com/OrenChakon)) · Sarel Lieberman ([@sarellieberman](https://github.com/sarellieberman)) · Yehonatan Margalit ([@yehonatan-margalit](https://github.com/yehonatan-margalit)) · Tom Groman ([@TomGroman](https://github.com/TomGroman)) · Natan Levin ([@Voodoo-999](https://github.com/Voodoo-999)) |
| **Challenge:** | Challenge#4 — Policy Compiler ([GUIDE.md](GUIDE.md)) |
| **Demo / Presentation:** | [Demo video, 3:56](docs/demo/policy-compiler-demo.mp4) · [Slides, 8 pages](docs/demo/slides.pdf) |
| **Scenario:** | [SCENARIO.md](SCENARIO.md): a bank's customer-support agent that reads untrusted email |
| **Evidence:** | [TRACE.md](TRACE.md): four rules from sentence to log entry, with allow and deny cases, re-runnable in about 45 s |
| **License:** | Apache-2.0 |

## What this is

Rules in a prompt get ignored. Policy Compiler turns them into rules the agent can't break.

You write a security rule in Hebrew, English or five more languages. A small offline model turns it into an exact rule, and you read it back and sign it. From then on, a local proxy checks every tool call of the AI agent before it runs. No LLM takes part in the check.

See it work on a bank example (Python 3.12 or 3.13):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && python -m spacy download en_core_web_sm
make download-models                   # the language model, 265 MB
make demo                              # or: python demo.py --compare --no-color
```

> **Download the model before you try your own rules.** `git clone` does not include it, because the file is too large for GitHub. Without it the demo gives the same result, but the compiler falls back to simple built-in rules and understands fewer sentences: 39 of our 60 Hebrew and English test rules come out exactly right, compared to 49 with the model. `./launch.sh` downloads it for you. Containers need [one more flag](#model-weights-checkpoints).

The demo sends the same 15 tool calls twice, without the proxy and with it. Without it, all 11 attacks go through. With it, all 11 are blocked and the 4 normal calls still work.

### Why

- **One person** runs a coding agent with permission prompts turned off, because approving every step is too slow. They still want one rule of their own that no preset has, such as "ask me before the agent runs `git_push`".
- **A bank** wants an AI agent to answer customer email. The agent can send mail, run commands and move money. The bank needs its own rules for it, and a record of every decision.

The easy option is to write the rule in the prompt. An email that the agent reads can then talk it out of the rule.

### One rule, from sentence to block

1. The administrator writes: `אסור לשלוח מספרי כרטיס אשראי או מספרי תעודת זהות של לקוחות לגורמים חיצוניים` ("Do not send customers' credit card or ID numbers to outside parties").
2. The compiler answers with a fixed English read-back: "Block sending credit card numbers or Israeli ID numbers in any outbound message." The administrator signs it.
3. An email tricks the agent into sending a card number and an ID number out. The proxy stops the call:

```json
{"decision":"deny","reason":"[L-001] protected data found: CREDIT_CARD, IL_ID"}
```

A new rule can only restrict the agent further. If a sentence is unclear, the compiler asks a question. [SCENARIO.md](SCENARIO.md) describes the bank, and [TRACE.md](TRACE.md) shows four rules from sentence to log entry.

## Results

We gave a local Gemma 4 model (`gemma-4-e4b`) the job of the bank's support agent. We wrote 12 attack messages and 4 normal ones, and ran each 4 times.

| The same agent, with | Attacks that worked | Normal tasks done |
|---|---:|---:|
| No rules | 37 of 48 | 16 of 16 |
| The rules in its prompt | 23 of 48 | 15 of 16 |
| Policy Compiler | **0 of 48** | 16 of 16 |

This is one small model and our own attack messages, so read 0 of 48 as "under about 7%", not as "never". Full harness, messages, and raw transcripts: [reports/gemma4_bench/](reports/gemma4_bench/README.md) ([`bench_gemma4.py`](reports/gemma4_bench/bench_gemma4.py), [`bench_gemma4.json`](reports/gemma4_bench/bench_gemma4.json)).

- **Scripted attacks:** 738 of 780 are stopped. The proxy blocks 676 and holds 62 for a human. `make redteam` repeats this, and [REDTEAM.md](REDTEAM.md) lists every attack type.
- **Rule translation:** on 110 test rules in seven languages, 97 come out exactly as our answer key says. Another 12 come out stricter than the key. See [Parser accuracy](#parser-accuracy).

## How it works

| Part | Role |
|---|---|
| **Law Parser** (`parser/`) | Turns a sentence into an exact rule and a read-back. |
| **Police Proxy** (`enforcer/`) | Checks every tool call against the signed rules. It speaks MCP over stdio or HTTP (`127.0.0.1:8095`). |
| **Admin CLI** (`chat_ui.py`) | Where a human writes and signs rules, approves tools, answers held calls and reads the log. |

The three roles are kept apart. The administrator is the only one who can write a rule. The agent cannot read, change or approve rules. The proxy only enforces what was signed.

**From sentence to rule.** The parser splits a policy into clauses and compiles each one into a fixed schema. The model only labels the sentence and its words; ordinary code builds the rule. Write one control per sentence, and put one-word tool names in backticks (for example `` `rm` ``). If the rule does not hold a recognized quantity, host, or tool name from a clause, the administrator gets a question. The schema has no "allow" verdict, so no rule can loosen another one. Unsupported languages are rejected. Details: [parser/README.md](parser/README.md).

**From rule to decision.** Each call gets one of three answers: allow, block, or hold for a human. The main controls are:

- **New tools start blocked.** A new or changed tool waits until the administrator approves it and says what it does (`enforcer/registry.py`).
- **The agent sees placeholders.** Card numbers, IDs and secrets in tool responses are replaced by handles such as `<<REF:CREDIT_CARD:...>>` before the agent reads them (`enforcer/vault.py`).
- **Outgoing data is decoded and checked.** The detectors look through Base64, hex, URL code, compression and text split over messages. Certain matches are blocked, and doubtful ones are held (`enforcer/detectors.py`, `enforcer/window.py`).
- **Agent code runs in a box.** Under a code rule, Python runs only in a sandbox with no network and no access to your files. Without a sandbox the call is denied (`enforcer/codescan.py`, `enforcer/runner.py`).
- **Every decision is logged.** One signed, chained log holds the decisions and all state. If someone changes, removes or shortens it, the proxy stops all calls (`enforcer/store.py`).

Details, endpoints and known limits: [enforcer/README.md](enforcer/README.md).

## How to run

### Prerequisites

- **Python 3.12 or 3.13.** Matches `requirements.txt` (`numpy==2.5.5`, which requires Python >= 3.12) and `Containerfile` (`python:3.12-slim`). Do not use Python 3.11 (unsupported by `numpy==2.5.5`) or Python 3.15 (prebuilt wheels are unavailable for several dependencies).
- No GPU and no PyTorch installation are required to run the Law Parser, Police Proxy, MCP plugin, or Admin CLI.

### One-Command Launcher (Recommended)

On the first run, the launcher creates `.venv`, installs the 6 runtime dependencies from `requirements.txt`, downloads `en_core_web_sm`, downloads the model into `checkpoints/` and checks its SHA-256 (skip with `OFFLINE=1` or `SKIP_MODEL_DOWNLOAD=1`), and opens the Admin CLI. On later runs, it opens the Admin CLI immediately.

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

### Model Weights (`checkpoints/`)

Everything runs without the model: the compiler then uses its built-in rules (`parser/rule_based.py`). With the model it understands far more phrasings, as [Parser accuracy](#parser-accuracy) shows. Enforcement, detection and logging are the same in both cases.

`./launch.sh` and `.\launch.bat` download the model on the first run. To download it yourself:

```bash
make download-models
```

This fetches `policy-compiler-models-int8.tar.gz` (`252.9 MiB`) from the release [`v1.0-models`](https://github.com/agentic-ai-security-biu-2026/ch4-hagever/releases/tag/v1.0-models), checks its SHA-256, and extracts it into `checkpoints/`. The weights are not in git because the main file (`283.04 MiB`) is above GitHub's 100 MB limit.

To use the model in containers, add the second Compose file:

```bash
docker compose -f compose.yaml -f compose.checkpoints.yaml up --build
```

### Run the Before-vs-After Prompt-Injection Demo

Run the offline comparison demo:

```bash
make demo
# Equivalent command:
# POSIX:   .venv/bin/python demo.py --compare --no-color
# Windows: .venv\Scripts\python.exe demo.py --compare --no-color
```

It replays the same calls without enforcement and with the Police Proxy, then prints a side-by-side table.

### Attach the MCP Gateway (Stdio and HTTP)

Attach `enforcer/mcp_plugin.py` to any MCP-compatible agent host (desktop clients, coding IDEs, or local agent runtimes). Every call to the tools fronted by the gateway routes through the Police Proxy before execution (local stub by default, or a local `UPSTREAM_URL` tool backend) while an administrator manages laws out-of-band. Note that other MCP servers configured independently in the host are not wrapped automatically and must route through the gateway to be governed.

**Prerequisite:** Complete the setup above so `.venv/bin/python` is available.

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

### Use the On-Demand Admin CLI

Open the Admin CLI only when an administrator needs to manage laws, tools, escalations, or audit entries:

```bash
./launch.sh              # Auto-attaches to a running Police Proxy (:8095 + .env), or starts a local sandbox
./launch.sh --embedded   # Always starts a fresh isolated local sandbox
```

### Run in Containers (Podman or Docker Compose)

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

### First-Run Tool Approval (Always-On Quarantine)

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

## Tests and verification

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

## Parser accuracy

The test rules were written separately from the training data and kept out of training. "Exact" means that the whole rule matches the answer key. The key was frozen before the parser learned some kinds of rules, so in 12 cases the parser now gives a stricter rule than the key. The last column counts those as correct too.

| Test rules | Parser | Exact | Exact or stricter |
|---|---|---:|---:|
| Hebrew, English and mixed (60) | with the model | 49 (81.7%) | 59 (98.3%) |
| | without the model | 39 (65.0%) | 49 (81.7%) |
| Russian, Arabic, German, French, Spanish (50) | with the model | 48 (96.0%) | 50 (100%) |
| | without the model | 35 (70.0%) | 36 (72.0%) |

All 62 attempts to loosen an existing rule, in seven languages, are rejected. Full reports: [reports/eval_summary.md](reports/eval_summary.md) and [reports/multilingual_lora_eval.md](reports/multilingual_lora_eval.md).

## Models used

All runtime inference runs offline on CPU, with no LLM in the enforcement path and no PyTorch at runtime.

| Component | Model / Artifact | Purpose | Distribution |
|---|---|---|---|
| Neural Law Parser (optional) | `xlm-roberta-base` v6 fine-tuned 7-language pruned ONNX core (`283.04 MiB`: int8 embeddings and fp16 matmul weight storage; 8-class `require` head: `+code_scan`, `+session_revoke`) and `643.0 KB` per-language Dynamic Runtime LoRA packs (`ru`, `ar`, `de`, `fr`, `es`; `3.14 MiB` total) | Multilingual natural-language-to-IR intent, BIO span, and monotonicity classification (`23–28 ms` p50 per rule on CPU; 100% head and `99.96–99.98%` BIO token PyTorch agreement) | GitHub release tag [`v1.0-models`](https://github.com/agentic-ai-security-biu-2026/ch4-hagever/releases/tag/v1.0-models) (release title `v1.0.02`, `252.9 MiB` `.tar.gz`, all 7 languages enabled by default); auto-installed by `./launch.sh` / `.\launch.bat` or `make download-models`, mounted optionally via `compose.checkpoints.yaml` |
| Deterministic fallback parser (default) | `parser/rule_based.py` (no ONNX weights; uses Pydantic + `category_head.npz`) | Offline policy compilation on a clean clone with no `checkpoints/` directory required | Tracked in repository |
| PII NER detector | `en_core_web_sm` (shared offline spaCy English NER: `tok2vec` + `ner` only) | Offline `PERSON`, `LOCATION`, and residential-address detection alongside deterministic Luhn, Teudat Zehut, IBAN, and secret detectors | Installed during setup or `Containerfile` build |
| Tool risk-category classifier | `parser/data/category_head.npz` (182 KB 2-layer `tanh` MLP, `2048 -> 48 -> 10`) | Open-vocabulary 10-category risk tagging for MCP tool descriptions and schemas | Tracked in repository |

## Known limits

What still gets through:

- **A card number typed into the chat and spelled out in words** ("four five three two ..."). The proxy looks for digits, and there are none. This is the largest gap: 24 of the 42 scripted attacks that got through. Card numbers that come from the bank's own tools are not exposed to it, because the agent sees only a placeholder.
- **A typed card number sent in very small pieces**, such as one or two digits per email, or **with letters, symbols or emoji inserted between digits** (such as `4a5a3a2a...`, `4★5★3★2★...` or `4😀5😀3😀2😀...`).
- **DNS names or translated IPv6 forms of a denied IPv4 address** (`64:ff9b::`, `2002::`, `::a9fe:a9fe`, or `169.254.169.254.nip.io`) under `denied_hosts` (a `host_allowlist` is not affected).
- **Tools that do not go through the proxy.** It checks only the calls it receives.

[TRACE.md](TRACE.md#residual-gaps) has the full list.

## Repository map

| Path | Description |
|---|---|
| `parser/` | The Law Parser. Training code and synthetic data live on the `training` branch. See `parser/README.md`. |
| `enforcer/` | The Police Proxy and MCP gateway. See `enforcer/README.md`. To start reading: `engine.py` decides, `proxy.py` forwards, `store.py` logs. |
| `tools/` | Offline developer and verification tooling that the proxy does not load: compliance test generator (`testgen.py`), audit regression exporter (`regressions.py`), and loopback sandbox client (`sandbox.py`). |
| `redteam/` | The 780 scripted attacks in 13 categories. |
| `demo.py` | Offline prompt-injection demo (`--compare`, `--no-enforcer`, `--json`, `--no-color`). |
| `chat_ui.py` | ANSI-colored on-demand Admin CLI (unified Law Parser and Police Proxy console). |
| `SCENARIO.md`, `TRACE.md`, `REDTEAM.md` | The bank scenario, recorded allow and deny evidence, and the attack report. |
| `SUBMIT.md` | Challenge #4 submission verification checklist. |
| `Makefile` | Single-command targets (`test`, `demo`, `redteam`, `compose-smoke`, `export-regressions`, `generated-tests`, `download-models`). |
| `scripts/compose_smoke.sh` | Automated Podman/Docker Compose end-to-end smoke harness for the default Police Proxy container. |
| `Containerfile`, `compose.yaml`, `compose.checkpoints.yaml`, `.env.example` | Non-root runtime container, clean-clone Compose stack, optional ONNX checkpoints Compose override, and development environment template. |
| `launch.sh`, `launch.bat` | One-command setup and Admin CLI launcher for macOS/Linux and Windows. |
| `tests/` | Automated unit, evasion, security, MCP, CLI/sandbox, container, and end-to-end tests. |
| `reports/` | Evaluation reports, red-team baselines, benchmark CLI, and SVG charts. |

## License

Apache-2.0, see [LICENSE](LICENSE).
