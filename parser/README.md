# Law Parser (`parser/`)

The Law Parser compiles plain-text policies into validated Pydantic v2 JSON rules (`DataRule` and `ActionRule`) with deterministic English read-backs. It supports English, Hebrew, mixed EN+HE, and optional Russian, Arabic, German, French, and Spanish LoRA language packs. It runs fully offline on CPU with zero `torch` or `transformers` dependencies at inference time.

```
law text
  │  clauses.py     sanitize, loosening veto (loosening.py), cut into clauses
  ▼
for each clause, one proposer:
  │  infer.py       language gate, frozen v6 core (core.int8.onnx) + optional 643.0 KB LoRA pack
  │  rule_based.py  word rules: the offline fallback, and laws where the words alone fix a field
  ▼
head labels + character spans
  │  assemble.py      build typed rules (guards.py refuses unsafe text first)
  │  conservation.py  compare the rules with the law: make them stricter, or ask
  │  account.py       what is still not explained becomes a question
  ▼
clauses.py joins the clauses ─► ParseResult
```

Each clause is compiled alone and has one proposer: the ONNX encoder, or the cue rules when there is no model, when the model is unsure, or when the words alone fix a field that the model has no label for (a limit, path, host or tool list). Both emit head labels and character spans. `assemble.py` builds the rules from them without a model, and `conservation.py` checks every rule against the text of the law. The neural model never generates free-form JSON.

A clause that gives no rule becomes a question to the administrator (`No rule for: "..."`). `ParseResult.clauses` lists each clause with the indexes of its rules. Write one control per sentence and put one-word tool names in backticks (for example `` `rm` ``). The accounting gate (`account.py`) asks about recognized quantities, periods, comparisons, hosts, tool names, or exclusivity words such as "only" that no rule field holds.

## Module Map

| File | Responsibility |
|---|---|
| `labels.py`, `schema.py` | Single source of truth for closed label vocabularies and Pydantic v2 models (`DataRule`, `ActionRule`, `Reject`, `ParseResult`, `Record`). |
| `quantity.py` | One grammar for money, counts, durations and periods in seven languages. It returns a typed value or "not understood", and never guesses a missing period. |
| `account.py` | Accounting gate: what a clause names must be held by a rule field, or the administrator gets a question. Also reads tool lists ("agents may only call A and B"). |
| `normalize.py` | Multilingual normalizers (EN, HE, RU, AR, DE, FR, ES) for tool IDs, 12h/24h clocks, business hours, and blocked/allowed windows. |
| `mentions.py` | What a law text names: data types, secrets, paths, hosts and address ranges, and whether each mention is allowed or denied. `rule_based.py` proposes rules from it and `conservation.py` checks the rules against it. |
| `predicate.py` | Who does what to whom in a clause: the order (block, allow, ask), exceptions, receivers, places, and words that refer back to the clause before. |
| `lexicon.py`, `data/lexicon/` | Every word and pattern the parser knows, as data. One JSON file per topic (`loosening.json`, `controls.json`, ...), with named groups by language and meaning. `lexicon.py` turns them into regular expressions and refuses a name that is defined twice. |
| `lang_router.py` | `<0.02 ms` stdlib Closed-World Allowlist Language Gate and router selecting the EN/HE core (`zero_adapter`) or an enabled `ru`/`ar`/`de`/`fr`/`es` LoRA pack while rejecting unsupported scripts and unsupported Latin-script languages. |
| `lang_packs.py` | Selective pack loader (`lang_config.json`), SHA-256 and `core_sha256` verification (`allow_pickle=False`), and `list_installed()` verification metadata. |
| `clauses.py` | Cuts a law into clauses, compiles each one alone and joins the results. One loosening clause refuses the whole law. "Forbid A and require approval for B" becomes two clauses, so A stays forbidden. So does a ban on data beside an order for a tool ("never send card numbers outside, also block B"). |
| `loosening.py` | The 7-language loosening veto (catches double negations, agent-discretion clauses, compound tighten+loosen statements, and zero-width evasion). Its docstring lists the tests in order. |
| `boundaries.py` | Path and host limits ("write only under /srv/out"), and the refusal of limits that no rule can hold. |
| `assemble.py` | Head labels and spans to typed rules: scopes, targets, hours, limits, risk categories, and questions about what is unclear (ambiguous hours, unknown units, catch-all actions, non-ASCII tool IDs). |
| `conservation.py` | Compares the finished rules with the law: exceptions, controls, hosts, paths, personal data and places. It makes a rule stricter or asks. |
| `guards.py` | Refuses text that no rule may come from: shell metacharacters in names, impossible durations. |
| `readback.py` | Fixed English read-back sentences rendered from deterministic templates (never from the model). |
| `rule_based.py` | Deterministic word rules: the words of one clause to head labels and spans. |
| `categories.py` | 10-category risk taxonomy, keyword/annotation hints, and 182 KB 2-layer `tanh` MLP (`parser/data/category_head.npz`) for open-vocabulary MCP tool risk tagging. |
| `export_openshell.py` | Zero-dependency declarative OpenShell-shaped YAML exporter (`sandbox:`). |
| `infer.py` | Runtime `parse()`, `parse_hybrid()`, `reload()`, and `parse_file()` using `onnxruntime`, `tokenizers`, and `numpy` only. |

*Offline model training (`train.py`, `train_lora.py`, `train_category.py`, `model.py`, `lora.py`), ONNX exporters (`export_onnx.py`, `export_lora_onnx.py`), synthetic data generators (`parser/datagen/`), and standalone analysis scripts (`analyze_laws.py`, `export_risk_map.py`) live on the `training` branch (`git checkout training`) to keep `main` focused on runtime and verification.*

## Setup (Runtime and Tests)

**Prerequisite:** Use **Python 3.12 or 3.13**. `numpy==2.5.5` does not support Python 3.11, and several packages have no prebuilt wheels for Python 3.15.

```bash
uv venv --seed --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
```

## Commands

```bash
# Fetch optional ONNX core + 5 LoRA packs (SHA-256 verified)
make download-models

# Independent evaluation and test suite
.venv/bin/python reports/eval.py
.venv/bin/python -m pytest -q tests/

# For synthetic data generation, PyTorch training, and ONNX export:
git checkout training
```

## Model Discovery, Integrity, and Fallback

1. **Default precedence:** `infer.py` loads `$PARSER_CORE/core.int8.onnx` (default `checkpoints/core/core.int8.onnx`, Dynamic-LoRA core) first, then `$PARSER_MODEL/model.int8.onnx` (default `checkpoints/best/model.int8.onnx`), then `rule_based.parse`. Setting `$PARSER_MODEL` explicitly overrides default core precedence (used by version benchmarks).
2. **Integrity verification:** ONNX weights are SHA-256 verified against `core_sha256` or `model_sha256` in `meta.json`, and `tokenizer.json` is SHA-256 verified against `tokenizer_sha256` (required for dynamic-LoRA cores and whenever present in `meta.json`), raising fail-closed `PackTamperError` on mismatch. Corrupt or missing files fall back cleanly to `rule_based.parse`. Each optional language pack (`adapter.npz`) is verified against both its SHA-256 and `core_sha256` with `allow_pickle=False` before loading. Unselected languages in `lang_config.json` never touch disk or RAM.
3. **Token cap:** Clauses exceeding `max_len` (96 tokens) are never silently truncated. Loosening attacks are rejected as `loosening`, and other oversized inputs fail closed as `out_of_scope` (`low_confidence=True`).

## Footprint and Performance

| Artifact | Size | CPU Latency (p50 / p95) | Notes |
|---|---:|---:|---|
| `checkpoints/core/core.int8.onnx` | `283.04 MiB` | `23–28 / 30–36 ms` EN/HE (`23–27 / 27–35 ms` 5-lang), full parser | 7-lang pruned int8 embeddings + fp16 matmul weight storage (`Cast` to fp32 compute; 8-class `require` head: `+code_scan`, `+session_revoke`; 100% head / `99.96–99.98%` BIO token PyTorch parity, zero `torch`) |
| Per-language LoRA pack (`adapter.npz`) | `643.0 KB` | `~0 ms` delta | 5 packs combined = `3.14 MiB` (0.12% trainable params) |
| `rule_based.py` fallback | `0 MB` | `4–5 / 8 ms` | Runs immediately on a fresh clone with no checkpoints |

Latency is the range of three `reports/eval.py` runs per gold set on commit `c14b745`. It depends on the CPU and its load.

For full gold-set evaluation metrics (Pure ONNX, ONNX+veto, and Hybrid `0.80` with runtime temperature calibration across EN/HE and RU/AR/DE/FR/ES), see `reports/eval_summary.md` and `reports/multilingual_lora_eval.md`.

## Safety Invariants

- **Monotonic tightening:** Laws may only tighten existing rules, never loosen them (`Reject(loosening)`).
- **Fail-closed clarifications:** Ambiguous bare hours (`2 to 4`), assumed business hours (`08:00-18:00`), unparseable duration units, catch-all `ActionRule(tool=None, scope="n/a")`, and non-ASCII or homoglyph tool IDs set `low_confidence=True` and block activation until explicitly resolved.
- **Closed-World Allowlist Language Gate:** `detect_unsupported_lang()` in `parser/lang_router.py` enforces exact per-script allowed alphabets for `{en, he, ru, ar, de, fr, es}` (rejecting unsupported scripts, non-Russian Cyrillic, Persian/Urdu Arabic, mixed-script homoglyph obfuscation, and non-`{de,fr,es}` Latin diacritics) plus a Latin prose coverage floor to fail closed on unsupported Latin-script languages (`pt`, `it`, `nl`, `pl`, `tr`, `sv`, `ro`, `cs`, etc.).
- **Deterministic canonical output:** Inference uses zero sampling, sorts `entities` in `labels.py` order, and produces byte-identical JSON across repeated calls.
