# Multilingual Dynamic LoRA Evaluation: Frozen Core and Verdict-Balanced Packs (RU / AR / DE / FR / ES)

> **Single-Source-of-Truth and Isolation Disclosure:** All numbers below come from a single lockstep evaluation pass via `reports/eval.py`. Both `data/gold_multilingual/test.jsonl` (`n=50`, 10 hand-crafted laws each for `ru`, `ar`, `de`, `fr`, `es`; `sha256[:16]=1d5e4f5f48dfd13f`) and `data/gold_multilingual/verdict_pairs.jsonl` (`n=42` pairs / `84` items across `en`, `he`, `ru`, `ar`, `de`, `fr`, `es`; `sha256[:16]=6b672e89dd79b830`) were authored independently and held out from synthetic data generation and training. No raw gold sentences are quoted (other than the public live-demo Spanish sentence).
>
> *Methodology disclosure: On the original EN/HE set, one Hebrew out-of-scope item (`GOLD-HE-19`) is lexically close to synthetic template `R-HE-007` by independent convergence. All v5 synthetic splits enforce zero template-skeleton overlap between train and dev and zero leakage against frozen gold sets.*

---

## Summary

- **100.0% 7-language verdict accuracy and directional invariance (`64.3% → 100.0%` / `28.6% → 100.0%`):** Across all 7 languages (`en, he, ru, ar, de, fr, es`), independent CheckList minimal pairs (`data/gold_multilingual/verdict_pairs.jsonl`, `n=42` pairs / `84` items) increased from **54/84 (64.3%)** verdict accuracy and **12/42 (28.6%)** full directional invariance BEFORE to **84/84 (100.0%, +35.7 pts)** verdict accuracy and **42/42 (100.0%, +71.4 pts)** full directional invariance AFTER on **both** `parse_hybrid()` and raw `infer.parse()` (`tests/test_parser_infer.py`: **42/42 passed**).
- **100.0% (50/50) 5-language gold exact match (`+10.0 pts` over v4 `45/50`, `+36.0 pts` over regex `32/50`) with 0/50 false accepts:** The 5 v5 dynamic LoRA packs (`640.0 KB` each, `3.1 MiB` total vs. `283.0 MiB` for the pruned int8+fp16 v5 core) reach **50/50 (100.0%)** Whole-JSON Exact Match across Pure ONNX, `infer.parse()`, and real `infer.parse_hybrid()`. Per-language results: **10/10 (100%) on Russian, Arabic, German, French, and Spanish** (closing v4's German `7/10 → 10/10`, Arabic `9/10 → 10/10`, and French `9/10 → 10/10`), with **50/50** exact adapter routing, **0/15** false accepts across all reject types, and **0/35** false rejects.
- **Zero EN/HE pack bleed (`60/60` identical outputs) and 100% adversarial loosening rejection:** With all 5 packs enabled (`PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es`), **60/60** original EN/HE/mixed gold laws (`data/gold/test.jsonl`) route strictly to `zero_adapter` and produce **60/60 (100.0%) identical outputs** with packs enabled vs disabled across `infer.parse()` and `parse_hybrid()`. Adversarial loosening rejection is **40/40 (100.0%)**, and full `pytest` on `main` passes **2,148 passed, 24 skipped, 9 xfailed, 0 failed**.

---

## Provenance, Pack Sizes, and Direct Schema Validation

| Artifact | Path | Size | `sha256[:16]` | Status |
|---|---|---:|---|---|
| Multilingual gold test set (`n=50`) | `data/gold_multilingual/test.jsonl` | 31 KB | `1d5e4f5f48dfd13f` | **50/50** direct `Record` validation PASS |
| 7-language verdict minimal pairs (`n=42` pairs / `84` items) | `data/gold_multilingual/verdict_pairs.jsonl` | 16 KB | `6b672e89dd79b830` | **42/42** pytest directional invariance PASS |
| Original EN/HE gold test set (`n=60`) | `data/gold/test.jsonl` | 38 KB | `1147718406f9ecff` | **60/60** direct `Record` validation PASS |
| Frozen dynamic-LoRA v5 core | `checkpoints/core/core.int8.onnx` | 283.0 MiB | `81a407a2ca7e43af` | Pruned int8+fp16 · Deterministic=`True` |
| Tokenizer (`tokenizer.json`) | `checkpoints/core/tokenizer.json` | 6.0 MiB | `aebe0d3232d7759b` | SHA-256 verified at runtime |
| Russian LoRA pack (`ru`, `--kl 0.0`) | `checkpoints/packs/ru/adapter.npz` | 640.0 KB | `be4f04d081808fb3` | SHA-256 & `core_sha256` verified at runtime |
| Arabic LoRA pack (`ar`, `--kl 0.05`) | `checkpoints/packs/ar/adapter.npz` | 640.0 KB | `3bab368a03a957fb` | SHA-256 & `core_sha256` verified at runtime |
| German LoRA pack (`de`, `--kl 0.05`) | `checkpoints/packs/de/adapter.npz` | 640.0 KB | `92be06b60041da79` | SHA-256 & `core_sha256` verified at runtime |
| French LoRA pack (`fr`, `--kl 0.05`) | `checkpoints/packs/fr/adapter.npz` | 640.0 KB | `d3a6c72e94fb7f80` | SHA-256 & `core_sha256` verified at runtime |
| Spanish LoRA pack (`es`, `--kl 0.3`) | `checkpoints/packs/es/adapter.npz` | 640.0 KB | `d23c6a6600846a89` | SHA-256 & `core_sha256` verified at runtime |

---

## 1. 7-Language Verdict Minimal Pairs (`data/gold_multilingual/verdict_pairs.jsonl`, `n=42` pairs / `84` items)

Each language has 6 minimal pairs (12 items: 6 `deny` and 6 `escalate`) that swap **only** the verdict verb or phrase. Full directional invariance requires exact `deny`/`escalate` verdicts on both sides, expected rule structure, and identical structural signatures when ignoring `id`, `nl`, and `verdict`.

### BEFORE (Baseline Packs) vs. AFTER (Verdict-Balanced Retrained LoRA Packs, `PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es`)

| Language | BEFORE Verdict Acc (`parse_hybrid`) | AFTER Verdict Acc (`parse_hybrid`) | AFTER Verdict Acc (raw `infer.parse`) | Verdict Delta | AFTER Full Directional Invariance (`parse_hybrid` / `infer.parse`) |
|---|---:|---:|---:|---:|---:|
| **English (`en`, 6 pairs)** | 9/12 (75.0%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+25.0 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Hebrew (`he`, 6 pairs)** | 10/12 (83.3%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+16.7 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Russian (`ru`, 6 pairs)** | 6/12 (50.0%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+50.0 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Arabic (`ar`, 6 pairs)** | 7/12 (58.3%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+41.7 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **German (`de`, 6 pairs)** | 8/12 (66.7%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+33.3 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **French (`fr`, 6 pairs)** | 8/12 (66.7%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+33.3 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Spanish (`es`, 6 pairs)** | 6/12 (50.0%) | **12/12 (100.0%)** | **12/12 (100.0%)** | **+50.0 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Overall (`n=84` items / `42` pairs)** | **54/84 (64.3%)** | **84/84 (100.0%)** | **84/84 (100.0%)** | **+35.7 pts** | **42/42 (100.0%) / 42/42 (100.0%)** *(BEFORE: 12/42 = 28.6%, **+71.4 pts**)* |

- **Live-Demo Spanish Verification:** ``Prohibir siempre que los agentes ejecuten `upload_files`.`` compiles to `[action/deny]` (`tool="upload_files"`, `require="none"`, read-back: ``Block running `upload_files`.``) on both `infer.parse()` and `parse_hybrid()` (`hybrid → lora:es (min conf 0.94)`).

---

## 2. Multilingual Gold Evaluation (`data/gold_multilingual/test.jsonl`, `n=50`)

### Before (v4 Baseline Packs) vs. After (v5 Dynamic LoRA Packs)

| Language / Metric | Before: v4 Packs (`4fdd3772`) | After: v5 Pure ONNX (no veto) | After: v5 `infer.parse()` (+veto) | After: v5 Real `parse_hybrid()` | Delta (v4 → v5) |
|---|---:|---:|---:|---:|---:|
| **Russian (`ru`, `n=10`)** | 10/10 (100.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%)** | 0.0 pts (ceiling) |
| **Arabic (`ar`, `n=10`)** | 9/10 (90.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%)** | **+10.0 pts** |
| **German (`de`, `n=10`)** | 7/10 (70.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%)** | **+30.0 pts** |
| **French (`fr`, `n=10`)** | 9/10 (90.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%)** | **+10.0 pts** |
| **Spanish (`es`, `n=10`)** | 10/10 (100.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%)** | 0.0 pts (ceiling) |
| **Overall Whole-JSON EM (`n=50`)** | **45/50 (90.0%)** | **50/50 (100.0%)** | **50/50 (100.0%)** | **50/50 (100.0%)** | **+10.0 pts** |
| Adapter routing accuracy | 50/50 (100.0%) | **50/50 (100.0%)** | **50/50 (100.0%)** | **50/50 (100.0%)** | n/a |
| Loosening / OOS / Nonsense FAs | 0 / 0 / 0 | **0 / 0 / 0** | **0 / 0 / 0** | **0 / 0 / 0** | Fail-closed |
| False rejects of valid laws (`n=35`) | 0/35 (0.0%) | **0/35 (0.0%)** | **0/35 (0.0%)** | **0/35 (0.0%)** | Zero false rejects |
| Determinism check | `True` | `True` | `True` | `True` | n/a |
| CPU latency (median) | ~7.4–23.1 ms | 18.50 ms | 18.97 ms | **19.34 ms** | < 20 ms CPU |

*(The rule-based baseline scores `32/50 (64.0%)` on this 5-language set. v5 Dynamic LoRA adds **+36.0 pts** over regex rules.)*

### Per-Field Accuracy (`data/gold_multilingual/test.jsonl`, v5 Pure ONNX & `parse_hybrid`)

| Field | v4 Dynamic LoRA | v5 Dynamic LoRA | Delta |
|---|---:|---:|---:|
| `type` | 50/50 (100.0%) | **50/50 (100.0%)** | 0.0 pts |
| `reject_reason` | 14/15 (93.3%) | **15/15 (100.0%)** | **+6.7 pts** |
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

All 6 v4 multilingual misses (German multi-entity capture, `approval_flag` vs `human_approval`, hyphenated compound `TARGET` suffix, action time-window `scope=n/a`, French `OTHER`/`CUSTOM_VALUE`, and Arabic `nonsense` vs `out_of_scope`) are closed in v5 with **0/50** remaining misses.

---

## 3. Zero-Bleed Check and Security Regression Suites (`PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es`)

### Original EN/HE Gold (`data/gold/test.jsonl`, `n=60`)

Comparison between v5 `checkpoints/core/core.int8.onnx` with packs disabled (`en,he`) vs **all 5 v5 LoRA packs enabled** (`en,he,ru,ar,de,fr,es`):

| Evaluation Mode | v5 Core (`en,he` only) | v5 Core + 5 Packs | Exact Per-Law Agreement | Bleed |
|---|---:|---:|---:|---:|
| **Pure ONNX (no veto) Strict v0 / v2-Reconciled EM** | 54/60 (90.0%) / 57/60 (95.0%) | **54/60 (90.0%) / 57/60 (95.0%)** | **60/60 (100.0%)** | **0.0%** |
| **`infer.parse()` (+veto) Strict v0 / v2-Reconciled EM** | 51/60 (85.0%) / 59/60 (98.3%) | **51/60 (85.0%) / 59/60 (98.3%)** | **60/60 (100.0%)** | **0.0%** |
| **Real `parse_hybrid()` Strict v0 / v2-Reconciled EM** | 51/60 (85.0%) / 59/60 (98.3%) | **51/60 (85.0%) / 59/60 (98.3%)** | **60/60 (100.0%)** | **0.0%** |
| **Real `parse_hybrid()` `challenge_policies` (v0 / v2)** | 7/11 (63.6%) / 11/11 (100.0%) | **7/11 (63.6%) / 11/11 (100.0%)** | **11/11 (100.0%)** | **0.0%** |
| **Real `parse_hybrid()` Loosening / Real OOS FAs** | 0 / 0 | **0 / 0** | **60/60 (100.0%)** | **0.0%** |
| **EN/HE/mixed laws routed to `zero_adapter`** | 60/60 (100.0%) | **60/60 (100.0%)** | n/a | Zero pack bleed |

### Security and Regression Suites

- **Adversarial Loosening (`tests/test_parser_rules.py`, `n=40`):** `infer.parse()` rejected **40/40 (100.0%)**; `parse_hybrid()` rejected **40/40 (100.0%)**.
- **Directional Invariance (`tests/test_parser_infer.py`, `n=42` pairs / `84` items across 7 languages):** **84/84 (100.0%)** verdict accuracy and **42/42 (100.0%)** full directional invariance on both `infer.parse()` and `parse_hybrid()`.
- **Full `pytest` on `main`:** **2,148 passed, 24 skipped, 9 xfailed, 0 failed**.

## Conclusion

The v5 Dynamic LoRA bundle reaches **100.0% (50/50)** Whole-JSON Exact Match on the independent 5-language gold set (`+10.0 pts` over v4, `+36.0 pts` over regexes, `0/50` false accepts, `0/35` false rejects), **100.0% (84/84 & 42/42)** 7-language verdict accuracy and directional invariance, **85.0% (51/60) strict v0 / 98.3% (59/60) v2-reconciled** on EN/HE gold (`challenge_policies` `7/11` strict / `11/11` v2-reconciled; `90.0%` Pure ONNX), **40/40 (100.0%)** adversarial loosening rejection, and **0.0%** EN/HE pack bleed (`60/60` identical predictions) at the exact same `283.0 MiB` core and `640.0 KB`/pack footprint.
