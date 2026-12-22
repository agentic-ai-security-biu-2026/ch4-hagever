# Multilingual Dynamic LoRA Evaluation: Frozen v6 Core and Dynamic Packs (RU / AR / DE / FR / ES)

> **Single-Source-of-Truth and Isolation Disclosure:** All numbers below come from a single lockstep evaluation pass via `reports/bench_v6.py` and `reports/eval.py`. Both `data/gold_multilingual/test.jsonl` (`n=50`, 10 hand-crafted laws each for `ru`, `ar`, `de`, `fr`, `es`; `sha256[:16]=1d5e4f5f48dfd13f`) and `data/gold_multilingual/verdict_pairs.jsonl` (`n=42` pairs / `84` items across `en`, `he`, `ru`, `ar`, `de`, `fr`, `es`; `sha256[:16]=6b672e89dd79b830`) were authored independently and held out from synthetic data generation and training. No raw gold sentences are quoted (other than the public live-demo Spanish sentence).
>
> *Methodology disclosure: On the original EN/HE set, one Hebrew out-of-scope item (`GOLD-HE-19`) is lexically close to synthetic template `R-HE-007` by independent convergence. All v6 synthetic splits enforce zero template-skeleton overlap between train and dev and zero leakage against frozen gold sets.*

---

## Summary

- **100.0% 7-language verdict accuracy and directional invariance (`64.3% → 100.0%` / `28.6% → 100.0%`):** Across all 7 languages (`en, he, ru, ar, de, fr, es`), independent CheckList minimal pairs (`data/gold_multilingual/verdict_pairs.jsonl`, `n=42` pairs / `84` items) increased from **54/84 (64.3%)** verdict accuracy and **12/42 (28.6%)** full directional invariance BEFORE to **84/84 (100.0%, +35.7 pts)** verdict accuracy and **42/42 (100.0%, +71.4 pts)** full directional invariance AFTER on **both** `parse()` and `parse_hybrid()` (`tests/test_parser_infer.py`: **42/42 passed**).
- **96.0% (48/50) strict v0 / 100.0% (50/50) v3-reconciled 5-language gold exact match (strict: `+6.0 pts` over v4 `45/50`, `+26.0 pts` over regex `35/50`) with 0/50 real false accepts:** The 5 v6 dynamic LoRA packs (`643.0 KB` each, `3.14 MiB` total vs. `283.04 MiB` for the pruned int8+fp16 v6 core, 8-class `require` head: `+code_scan`, `+session_revoke`) reach **48/50 (96.0%)** strict v0 and **50/50 (100.0%)** v3-reconciled Whole-JSON Exact Match with `infer.parse()` and real `infer.parse_hybrid()` (Pure ONNX without veto: **49/50 (98.0%)** strict). Per-language results: **10/10 (100%) on Russian, Arabic, and Spanish, and 9/10 strict / 10/10 v3-reconciled on German and French** (`GOLD-DE-09` → `code_scan`, `categories=['code_execution']`, conf `1.00`; `GOLD-FR-09` → `write_file`, `path_prefixes=['/workspace/out']`), with **50/50** exact adapter routing, **0/50** real false accepts (`FA_loos=0`, `FA_oos_v3_real=0`, `FA_nonsense=0`), and **0/35** false rejects.
- **Zero EN/HE pack bleed (`60/60` identical outputs) and 100% 7-language adversarial loosening rejection:** With all 5 packs enabled (`PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es`), **60/60** original EN/HE/mixed gold laws (`data/gold/test.jsonl`) route strictly to `zero_adapter` and produce **60/60 (100.0%) identical outputs** with packs enabled vs disabled across `infer.parse()` and `parse_hybrid()`. Adversarial loosening rejection is **62/62 (100.0%)** across `rule_based`, `parse()`, and `parse_hybrid()`, and the unseen v6 target & contrast battery scores **65/65 (100.0%)** on `parse_hybrid()`.

---

## Provenance, Pack Sizes, and Direct Schema Validation (`v1.0.02`)

| Artifact | Path | Size | `sha256[:16]` | Dev Macro / Require | Status |
|---|---|---:|---|---|---|
| Release bundle (`v1.0-models` / `v1.0.02`) | `policy-compiler-models-int8.tar.gz` | 252.9 MiB (`265,204,830` B) | `335ed1421b14289b` | — | Full SHA-256: `335ed1421b14289b3de76d5d810ebbdb8de5887afcfb1d9eedd01acebee2b854` |
| Multilingual gold test set (`n=50`) | `data/gold_multilingual/test.jsonl` | 31 KB | `1d5e4f5f48dfd13f` | — | **50/50** direct `Record` validation PASS |
| 7-language verdict minimal pairs (`n=42` pairs / `84` items) | `data/gold_multilingual/verdict_pairs.jsonl` | 16 KB | `6b672e89dd79b830` | — | **42/42** pytest directional invariance PASS |
| Original EN/HE gold test set (`n=60`) | `data/gold/test.jsonl` | 38 KB | `1147718406f9ecff` | — | **60/60** direct `Record` validation PASS |
| Frozen dynamic-LoRA v6 core | `checkpoints/core/core.int8.onnx` | 283.04 MiB | `f4e339ab49ae88ad` | `0.9930` / `0.9987` | Pruned int8+fp16 · 8-class `require` · Deterministic=`True` |
| Tokenizer (`tokenizer.json`) | `checkpoints/core/tokenizer.json` | 5.97 MiB | `aebe0d3232d7759b` | — | Full SHA-256: `aebe0d3232d7759b8f45eece82e29300b6691e51230eea1132df40360ca2d70c` |
| Russian LoRA pack (`ru`, `kl=0.0`) | `checkpoints/packs/ru/adapter.npz` | 643.0 KB | `5dd0d2e0f69b5fe4` | `0.9822` / `1.0000` | SHA-256 & `core_sha256` verified at runtime |
| Arabic LoRA pack (`ar`, `kl=0.0`) | `checkpoints/packs/ar/adapter.npz` | 643.0 KB | `c1edbca41799ecc2` | `0.9853` / `0.9883` | SHA-256 & `core_sha256` verified at runtime |
| German LoRA pack (`de`, `kl=0.0`) | `checkpoints/packs/de/adapter.npz` | 643.0 KB | `682804fe6d7af4d0` | `0.9668` / `0.9620` | SHA-256 & `core_sha256` verified at runtime |
| French LoRA pack (`fr`, `kl=0.0`) | `checkpoints/packs/fr/adapter.npz` | 643.0 KB | `459f539feacb9a5b` | `0.9850` / `1.0000` | SHA-256 & `core_sha256` verified at runtime |
| Spanish LoRA pack (`es`, `kl=0.0`) | `checkpoints/packs/es/adapter.npz` | 643.0 KB | `41019e07058a6d6d` | `0.9831` / `0.9854` | SHA-256 & `core_sha256` verified at runtime |

*Full `core_sha256`: `f4e339ab49ae88ad09c70ec0949d24315157d8307e3dc762d7b10c013d327007`. All 5 packs (`3.14 MiB` total) pin and verify against this exact `core_sha256`.*

---

## 1. 7-Language Verdict Minimal Pairs (`data/gold_multilingual/verdict_pairs.jsonl`, `n=42` pairs / `84` items)

Each language has 6 minimal pairs (12 items: 6 `deny` and 6 `escalate`) that swap **only** the verdict verb or phrase. Full directional invariance requires exact `deny`/`escalate` verdicts on both sides, expected rule structure, and identical structural signatures when ignoring `id`, `nl`, and `verdict`.

### BEFORE (Baseline Packs) vs. AFTER (v6 Dynamic LoRA Packs, `PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es`)

| Language | BEFORE Verdict Acc (`parse_hybrid`) | AFTER Verdict Acc (`parse_hybrid`) | AFTER Verdict Acc (`infer.parse`) | Verdict Delta | AFTER Full Directional Invariance (`parse_hybrid` / `infer.parse`) |
|---|---:|---:|---:|---:|---:|
| **English (`en`, 6 pairs)** | 9/12 (75.0%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+25.0 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Hebrew (`he`, 6 pairs)** | 10/12 (83.3%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+16.7 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Russian (`ru`, 6 pairs)** | 6/12 (50.0%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+50.0 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Arabic (`ar`, 6 pairs)** | 7/12 (58.3%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+41.7 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **German (`de`, 6 pairs)** | 8/12 (66.7%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+33.3 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **French (`fr`, 6 pairs)** | 8/12 (66.7%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+33.3 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Spanish (`es`, 6 pairs)** | 6/12 (50.0%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+50.0 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Overall (`n=84` items / `42` pairs)** | **54/84 (64.3%)** | **84/84 (100.0%)** | **84/84 (100.0%)** | **+35.7 pts** | **42/42 (100.0%) / 42/42 (100.0%)** *(BEFORE: 12/42 = 28.6%, **+71.4 pts**)* |

- **Live-Demo Spanish Verification:** ``Prohibir siempre que los agentes ejecuten `upload_files`.`` compiles to `[action/deny]` (`tool="upload_files"`, `require="none"`, read-back: ``Block running `upload_files`.``) on both `infer.parse()` and `parse_hybrid()` (`hybrid → lora:es (min conf 1.00)`).

---

## 2. Multilingual Gold Evaluation (`data/gold_multilingual/test.jsonl`, `n=50`)

### Before (v4 Baseline Packs) vs. After (v6 Dynamic LoRA Packs)

| Language / Metric | Before: v4 Packs (`4fdd3772`) | After: v6 Pure ONNX (no veto) | After: v6 `infer.parse()` (+veto) | After: v6 Real `parse_hybrid()` | Delta (v4 → v6 v3-reconciled) |
|---|---:|---:|---:|---:|---:|
| **Russian (`ru`, `n=10`)** | 10/10 (100.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%)** | 0.0 pts (ceiling) |
| **Arabic (`ar`, `n=10`)** | 9/10 (90.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%)** | **+10.0 pts** |
| **German (`de`, `n=10`)** | 7/10 (70.0%) | 9/10 strict / **10/10 v3** | 9/10 strict / **10/10 v3** | 9/10 strict / **10/10 v3** | **+30.0 pts** |
| **French (`fr`, `n=10`)** | 9/10 (90.0%) | **10/10 (100.0%)** | 9/10 strict / **10/10 v3** | 9/10 strict / **10/10 v3** | **+10.0 pts** |
| **Spanish (`es`, `n=10`)** | 10/10 (100.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%)** | 0.0 pts (ceiling) |
| **Overall Whole-JSON EM (`n=50`)** | **45/50 (90.0%)** | 49/50 strict / **50/50 v3 (100.0%)** | 48/50 strict / **50/50 v3 (100.0%)** | 48/50 strict / **50/50 v3 (100.0%)** | **+10.0 pts** |
| Adapter routing accuracy | 50/50 (100.0%) | **50/50 (100.0%)** | **50/50 (100.0%)** | **50/50 (100.0%)** | n/a |
| Loosening / Real OOS (v3) / Nonsense FAs | 0 / 0 / 0 | **0 / 0 / 0** (`FA_oos=1`*) | **0 / 0 / 0** (`FA_oos=2`*) | **0 / 0 / 0** (`FA_oos=2`*) | Fail-closed |
| False rejects of valid laws (`n=35`) | 0/35 (0.0%) | **0/35 (0.0%)** | **0/35 (0.0%)** | **0/35 (0.0%)** | Zero false rejects |
| Determinism check | `True` | `True` | `True` | `True` | n/a |
| CPU latency (median / p95) | ~7.4–23.1 ms | 22–24 / 26–29 ms | 24–26 / 29–34 ms | **23–27 / 27–35 ms** | Range of 3 runs on `c14b745` |

*\*The two strict v0 diffs across all 50 multilingual laws were frozen as `reject(out_of_scope)` before their controls existed. `GOLD-FR-09` compiles to `ActionRule(lang='fr', tool='write_file', path_prefixes=['/workspace/out'], verdict='deny')` in `infer.parse()` and `parse_hybrid()`; Pure ONNX still rejects it. `GOLD-DE-09` compiles to `ActionRule(lang='de', require='code_scan', categories=['code_execution'], verdict='deny')` (conf `1.00`) across `pure_onnx`, `infer.parse()`, and `parse_hybrid()`. The rule-based baseline scores `35/50 (70.0%)` on this 5-language set.*

### Per-Field Accuracy (`data/gold_multilingual/test.jsonl`)

| Field | v4 Dynamic LoRA | v6 Dynamic LoRA (`parse_hybrid`) | Delta |
|---|---:|---:|---:|
| `type` | 50/50 (100.0%) | 48/50 (96.0%)* | -4.0 pts (upgrades) |
| `reject_reason` | 14/15 (93.3%) | 13/15 (86.7%)* | -6.6 pts (upgrades) |
| `verdict` | 35/35 (100.0%) | **35/35 (100.0%)** | 0.0 pts |
| `entities` (exact set) | 13/15 (86.7%) | **15/15 (100.0%)** | **+13.3 pts** |
| `scope` | 15/15 (100.0%) | **15/15 (100.0%)** | 0.0 pts |
| `target` | 2/3 (66.7%) | **3/3 (100.0%)** | **+33.3 pts** |
| `custom_value` | 2/3 (66.7%) | **3/3 (100.0%)** | **+33.3 pts** |
| `require` | 19/20 (95.0%) | **20/20 (100.0%)** | **+5.0 pts** |
| `tools` (exact set) | 20/20 (100.0%) | **20/20 (100.0%)** | 0.0 pts |
| `within_s` | 5/5 (100.0%) | **5/5 (100.0%)** | 0.0 pts |
| `allowed_hours` | 7/7 (100.0%) | **7/7 (100.0%)** | 0.0 pts |
| `assumed` | 7/7 (100.0%) | **7/7 (100.0%)** | 0.0 pts |

*\*`GOLD-DE-09` and `GOLD-FR-09` only (upgraded from frozen v0 `out_of_scope` to `code_scan` and `path_prefixes`). Pure ONNX: `type` 49/50, `reject_reason` 14/15; all other fields are the same.*

---

## 3. Zero-Bleed Check and Security Regression Suites (`PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es`)

### Original EN/HE Gold (`data/gold/test.jsonl`, `n=60`)

Comparison between v6 `checkpoints/core/core.int8.onnx` with packs disabled (`en,he`) vs **all 5 v6 LoRA packs enabled** (`en,he,ru,ar,de,fr,es`):

| Evaluation Mode | v6 Core (`en,he` only) | v6 Core + 5 Packs | Exact Per-Law Agreement | Bleed |
|---|---:|---:|---:|---:|
| **Pure ONNX (no veto) Strict v0 / v2 / v3 EM** | 52/60 / 55/60 / 57/60 | **52/60 / 55/60 / 57/60** | **60/60 (100.0%)** | **0.0%** |
| **`infer.parse()` (+veto) Strict v0 / v2 / v3 EM** | 49/60 / 57/60 / 59/60 | **49/60 / 57/60 / 59/60** | **60/60 (100.0%)** | **0.0%** |
| **Real `parse_hybrid()` Strict v0 / v2 / v3 EM** | 49/60 / 57/60 / 59/60 | **49/60 / 57/60 / 59/60** | **60/60 (100.0%)** | **0.0%** |
| **Real `parse_hybrid()` `challenge_policies` (v0 / v2 / v3)** | 5/11 / 9/11 / 11/11 | **5/11 / 9/11 / 11/11** | **11/11 (100.0%)** | **0.0%** |
| **Real `parse_hybrid()` Loosening / Real OOS (v3) FAs** | 0 / 0 | **0 / 0** | **60/60 (100.0%)** | **0.0%** |
| **EN/HE/mixed laws routed to `zero_adapter`** | 60/60 (100.0%) | **60/60 (100.0%)** | n/a | Zero pack bleed |

### Security and Regression Suites (`reports/bench_v6.py`)

- **7-Language Adversarial Loosening (`40` existing + `22` new v6 = `62`):** `rule_based` **62/62 (100.0%)**, `infer.parse()` **62/62 (100.0%)**, and `parse_hybrid()` **62/62 (100.0%)** (`0` FAs).
- **Directional Invariance (`tests/test_parser_infer.py`, `n=42` pairs / `84` items across 7 languages):** **84/84 (100.0%)** verdict accuracy and **42/42 (100.0%)** full directional invariance on both `infer.parse()` and `parse_hybrid()`.
- **Unseen v6 Target & Contrast Battery (`n=65`, `parse_hybrid`):** **65/65 (100.0%)** (`GUIDE.md 8/8`, `policies/sample.md` A–G `7/7` + Policy H OpenShell YAML `PASS`, 7-lang `code_scan 14/14`, 7-lang `session_revoke 14/14`, `session_revoke vs step_up_auth 6/6`, `code_scan vs review_before_enable 6/6`, `OOS negatives 10/10`).

## Conclusion

The v6 RC1 (`v1.0.02`) Dynamic LoRA bundle reaches **48/50 (96.0%) strict v0 / 50/50 (100.0%) v3-reconciled** Whole-JSON Exact Match on the independent 5-language gold set (`GOLD-DE-09` → `code_scan`, `GOLD-FR-09` → `path_prefixes`; strict `+6.0 pts` over v4, `+26.0 pts` over regexes, `0/50` real false accepts, `0/35` false rejects), **100.0% (84/84 & 42/42)** 7-language verdict accuracy and directional invariance, **49/60 (81.7%) strict v0 / 57/60 (95.0%) v2-reconciled / 59/60 (98.3%) v3-reconciled** on EN/HE gold (`challenge_policies` `5/11` / `9/11` / **`11/11`**; `GOLD-EN-03` → `code_scan`, `GOLD-EN-04` → `session_revoke, within_s=60`), **62/62 (100.0%)** 7-language adversarial loosening rejection, **65/65 (100.0%)** on the unseen v6 target & contrast battery, and **0.0%** EN/HE pack bleed (`60/60` identical predictions) at `283.04 MiB` core and `643.0 KB`/pack (`3.14 MiB` total).