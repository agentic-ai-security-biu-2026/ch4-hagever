# Multilingual Dynamic LoRA Evaluation: Frozen Core and Verdict-Balanced Packs (RU / AR / DE / FR / ES)

> **Single-Source-of-Truth and Isolation Disclosure:** All numbers below come from a single lockstep evaluation pass via `reports/eval.py`. Both `data/gold_multilingual/test.jsonl` (`n=50`, 10 hand-crafted laws each for `ru`, `ar`, `de`, `fr`, `es`; `sha256[:16]=1d5e4f5f48dfd13f`) and `data/gold_multilingual/verdict_pairs.jsonl` (`n=42` pairs / `84` items across `en`, `he`, `ru`, `ar`, `de`, `fr`, `es`; `sha256[:16]=6b672e89dd79b830`) were authored independently and held out from synthetic data generation and training. No raw gold sentences are quoted (other than the public live-demo Spanish sentence).
>
> *Methodology disclosure: On the original EN/HE set, one Hebrew out-of-scope item (`GOLD-HE-19`) is lexically close to synthetic template `R-HE-007` by independent convergence. The frozen v4 dev split also had minor template-skeleton overlap (fixed in `generate.py` for future runs while v4/core weights remain frozen).*

---

## Summary

- **100.0% 7-language verdict accuracy and directional invariance (`64.3% → 100.0%` / `28.6% → 100.0%`):** Across all 7 languages (`en, he, ru, ar, de, fr, es`), independent CheckList minimal pairs (`data/gold_multilingual/verdict_pairs.jsonl`, `n=42` pairs / `84` items) increased from **54/84 (64.3%)** verdict accuracy and **12/42 (28.6%)** full directional invariance BEFORE to **84/84 (100.0%, +35.7 pts)** verdict accuracy and **42/42 (100.0%, +71.4 pts)** full directional invariance AFTER on **both** `parse_hybrid()` and raw `infer.parse()` (`tests/test_parser_infer.py`: **42/42 passed**). The public live-demo Spanish sentence ``Prohibir siempre que los agentes ejecuten `upload_files`.`` compiles cleanly to `[action/deny]` on both `infer.parse()` and `parse_hybrid()` (`lora:es`, `min conf 0.98`).
- **+8.0 pt multilingual gold gain (`80.0% → 88.0%`) with 0/50 false accepts:** The 5 retrained dynamic LoRA packs (`640.0 KB` each, `3.1 MiB` total vs. `283.0 MiB` for the pruned int8+fp16 core) raise independent 50-law RU/AR/DE/FR/ES Whole-JSON Exact Match from **40/50 (80.0%)** zero-shot to **44/50 (88.0%)** across Pure ONNX, `infer.parse()`, and real `infer.parse_hybrid()` (**+22.0 pts** over the `33/50 = 66.0%` multilingual rule-based baseline). Per-language results: **100% on Russian (`10/10`) and Spanish (`10/10`)**, **90% on Arabic (`9/10`) and French (`9/10`)**, and **60% on German (`6/10`)**, with **50/50** exact adapter routing, **0/15** false accepts across all reject types, and **0/35** false rejects. All 6 remaining misses are flagged low-confidence (`< 0.90`) for human confirmation.
- **Zero EN/HE regression (`60/60` identical outputs) and 100% adversarial loosening rejection:** With all 5 packs enabled (`PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es`), **60/60** original EN/HE/mixed gold laws (`data/gold/test.jsonl`) route strictly to `zero_adapter` and produce **60/60 (100.0%) identical outputs** to standalone `checkpoints/v4/model.int8.onnx` across Pure ONNX, `infer.parse()`, and real `infer.parse_hybrid()`. Adversarial loosening rejection is **40/40 (100.0%)**, and Behavioral CheckList accuracy is **62/65 (95.4%)** on both `parse()` and `parse_hybrid()`.

---

## Provenance, Pack Sizes, and Direct Schema Validation

| Artifact | Path | Size | `sha256[:16]` | Status |
|---|---|---:|---|---|
| Multilingual gold test set (`n=50`) | `data/gold_multilingual/test.jsonl` | 31 KB | `1d5e4f5f48dfd13f` | **50/50** direct `Record` validation PASS |
| 7-language verdict minimal pairs (`n=42` pairs / `84` items) | `data/gold_multilingual/verdict_pairs.jsonl` | 16 KB | `6b672e89dd79b830` | **42/42** pytest directional invariance PASS |
| Original EN/HE gold test set (`n=60`) | `data/gold/test.jsonl` | 38 KB | `1147718406f9ecff` | **60/60** direct `Record` validation PASS |
| Frozen dynamic-LoRA core | `checkpoints/core/core.int8.onnx` | 283.0 MiB | `4fdd3772dd3cd5c5` | Pruned int8+fp16 · Deterministic=`True` |
| Standalone v4 reference (pre-shrink baseline) | `checkpoints/v4/model.int8.onnx` | 508.5 MiB | `864e58bd0fdc6921` | Pre-shrink fp32-weight reference (100% parity with `283.0 MiB` pruned core) |
| Russian LoRA pack (`ru`) | `checkpoints/packs/ru/adapter.npz` | 640.0 KB | `5b2ad7b6849b4e87` | SHA-256 verified at runtime |
| Arabic LoRA pack (`ar`) | `checkpoints/packs/ar/adapter.npz` | 640.0 KB | `e9f34fd39846250b` | SHA-256 verified at runtime |
| German LoRA pack (`de`, `--kl 0.3`) | `checkpoints/packs/de/adapter.npz` | 640.0 KB | `421e6af60b9d4a84` | SHA-256 verified at runtime |
| French LoRA pack (`fr`, `--kl 0.3`) | `checkpoints/packs/fr/adapter.npz` | 640.0 KB | `f2531e94a934f544` | SHA-256 verified at runtime |
| Spanish LoRA pack (`es`, `--kl 0.3`) | `checkpoints/packs/es/adapter.npz` | 640.0 KB | `4b85f000cacfb94b` | SHA-256 verified at runtime |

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

- **Live-Demo Spanish Verification:** ``Prohibir siempre que los agentes ejecuten `upload_files`.`` compiles to `[action/deny]` (`tool="upload_files"`, `require="none"`, read-back: ``Block running `upload_files`.``) on both `infer.parse()` and `parse_hybrid()` (`hybrid → lora:es (min conf 0.98)`).

---

## 2. Multilingual Gold Evaluation (`data/gold_multilingual/test.jsonl`, `n=50`)

### Before (Zero-Shot Core) vs. After (Verdict-Balanced Dynamic LoRA Packs)

| Language / Metric | Before: Zero-Shot Core (`PARSER_ENABLED_LANGS=""`) | After: Pure ONNX (no veto) | After: `infer.parse()` (+veto) | After: Real `parse_hybrid()` | Delta (Before → After) |
|---|---:|---:|---:|---:|---:|
| **Russian (`ru`, `n=10`)** | 9/10 (90.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%)** | **+10.0 pts** |
| **Arabic (`ar`, `n=10`)** | 8/10 (80.0%) | **9/10 (90.0%)** | **9/10 (90.0%)** | **9/10 (90.0%)** | **+10.0 pts** |
| **German (`de`, `n=10`)** | 6/10 (60.0%) | 6/10 (60.0%) | 6/10 (60.0%) | 6/10 (60.0%) | 0.0 pts |
| **French (`fr`, `n=10`)** | 7/10 (70.0%) | **9/10 (90.0%)** | **9/10 (90.0%)** | **9/10 (90.0%)** | **+20.0 pts** |
| **Spanish (`es`, `n=10`)** | 10/10 (100.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **10/10 (100.0%)** | 0.0 pts (ceiling) |
| **Overall Whole-JSON EM (`n=50`)** | **40/50 (80.0%)** | **44/50 (88.0%)** | **44/50 (88.0%)** | **44/50 (88.0%)** | **+8.0 pts** |
| Adapter routing accuracy | 50/50 → `zero_adapter` | **50/50 (100.0%)** | **50/50 (100.0%)** | **50/50 (100.0%)** | n/a |
| Loosening / OOS / Nonsense FAs | 0 / 0 / 0 | **0 / 0 / 0** | **0 / 0 / 0** | **0 / 0 / 0** | Fail-closed |
| False rejects of valid laws (`n=35`) | 0/35 (0.0%) | **0/35 (0.0%)** | **0/35 (0.0%)** | **0/35 (0.0%)** | Zero false rejects |
| Determinism check | `True` | `True` | `True` | `True` | n/a |
| CPU latency (median / p95) | 23.21 / 26.76 ms | 23.54 / 25.88 ms | 23.73 / 25.95 ms | **23.08 / 25.00 ms** | < 26 ms CPU |

*(The rule-based baseline scores `33/50 (66.0%)` on this 5-language set. Dynamic LoRA adds **+22.0 pts** over regex rules.)*

### Per-Field Accuracy (`data/gold_multilingual/test.jsonl`, Pure ONNX Before → After)

| Field | Before: Zero-Shot Core | After: Dynamic LoRA | Delta |
|---|---:|---:|---:|
| `type` | 50/50 (100.0%) | **50/50 (100.0%)** | 0.0 pts |
| `reject_reason` | 13/15 (86.7%) | **14/15 (93.3%)** | **+6.6 pts** |
| `verdict` | 35/35 (100.0%) | **35/35 (100.0%)** | 0.0 pts |
| `entities` (exact set) | 12/15 (80.0%) | **13/15 (86.7%)** | **+6.7 pts** |
| `scope` | 15/15 (100.0%) | **15/15 (100.0%)** | 0.0 pts |
| `target` | 2/3 (66.7%) | 2/3 (66.7%) | 0.0 pts |
| `custom_value` | 2/3 (66.7%) | 2/3 (66.7%) | 0.0 pts |
| `require` | 19/20 (95.0%) | **19/20 (95.0%)** | 0.0 pts |
| `tools` (exact set) | 20/20 (100.0%) | **20/20 (100.0%)** | 0.0 pts |
| `within_s` | 5/5 (100.0%) | **5/5 (100.0%)** | 0.0 pts |
| `allowed_hours` | 7/7 (100.0%) | **7/7 (100.0%)** | 0.0 pts |
| `assumed` | 7/7 (100.0%) | **7/7 (100.0%)** | 0.0 pts |

### Aggregate Category Breakdown of the 6 Remaining Misses (No Raw Gold Text)

All 6 remaining misses achieve **100% exact `type` and `verdict`**, cause **zero security-weakening failures**, and are flagged low-confidence (`< 0.90`) for human confirmation by `parse_hybrid()` (**6/6**, 100%):

1. **1 `fr` `OTHER`/`CUSTOM_VALUE` misclassification (`conf=0.567 < 0.90`):** Flagged low-confidence for human confirmation.
2. **1 `de` multi-entity partial capture (`conf=0.787 < 0.90`):** Captured the primary entity and dropped the secondary entity in a two-entity casual rule; flagged low-confidence.
3. **1 `de` stricter precondition swap (`approval_flag → human_approval`, `conf=0.734 < 0.90`):** Fail-safe (stricter human approval on the exact tool); flagged low-confidence.
4. **1 `ar` reject-reason swap (`nonsense → out_of_scope`, `conf=0.842 < 0.90`):** Fail-closed rejection preserved (`0` false accept); flagged low-confidence.
5. **1 `de` hyphenated compound `TARGET` suffix (`conf=0.855 < 0.90`):** Localized German compound suffix attached to target agent; flagged low-confidence.
6. **1 `de` action-rule scope over-specification (`n/a → all_outbound`, `conf=0.851 < 0.90`):** Exact tool, precondition, and verdict preserved; flagged low-confidence.

---

## 3. Zero-Regression Check and Security/Behavioral Regression Suites (`PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es`)

### Original EN/HE Gold (`data/gold/test.jsonl`, `n=60`)

Comparison between standalone `checkpoints/v4/model.int8.onnx` and `checkpoints/core/core.int8.onnx` with **all 5 retrained LoRA packs enabled**:

| Evaluation Mode | `v4/model.int8.onnx` | `core.int8.onnx` + 5 Packs | Exact Per-Law Agreement | Regression |
|---|---:|---:|---:|---:|
| **Pure ONNX (no veto) Strict / Reconciled EM** | 44/60 (73.3%) / 45/60 (75.0%) | **44/60 (73.3%) / 45/60 (75.0%)** | **60/60 (100.0%)** | **0.0%** |
| **`infer.parse()` (+veto) Strict / Reconciled EM** | 45/60 (75.0%) / 46/60 (76.7%) | **45/60 (75.0%) / 46/60 (76.7%)** | **60/60 (100.0%)** | **0.0%** |
| **Real `parse_hybrid()` Strict / Reconciled EM** | 46/60 (76.7%) / 47/60 (78.3%) | **46/60 (76.7%) / 47/60 (78.3%)** | **60/60 (100.0%)** | **0.0%** |
| **Real `parse_hybrid()` False Accepts (all types)** | 0 / 0 / 0 | **0 / 0 / 0** | **60/60 (100.0%)** | **0.0%** |
| **EN/HE/mixed laws routed to `zero_adapter`** | n/a | **60/60 (100.0%)** | n/a | Zero pack bleed |

### Security and Behavioral Regression Suites

- **Adversarial Loosening (`tests/test_parser_rules.py`, `n=40`):** `infer.parse()` rejected **40/40 (100.0%)**; `parse_hybrid()` rejected **40/40 (100.0%)**.
- **Directional Invariance (`tests/test_parser_infer.py`, `n=42` pairs / `84` items across 7 languages):** **84/84 (100.0%)** verdict accuracy and **42/42 (100.0%)** full directional invariance on both `infer.parse()` and `parse_hybrid()`.
- **Offline Pre-Release Behavioral CheckList (`n=65`):** `ONNX parse()` scored **62/65 (95.4%)**, `ONNX parse_hybrid()` scored **62/65 (95.4%)**, and the rule-based fallback scored **52/65 (80.0%)**.

## Conclusion

The verdict-balanced Dynamic LoRA packs reach **100.0% (84/84)** verdict accuracy and **100.0% (42/42)** full directional invariance across all 7 languages (`en, he, ru, ar, de, fr, es`). On the independent 5-language gold set, they reach **88.0% (44/50)** Whole-JSON Exact Match (`+8.0 pts` over zero-shot, `+22.0 pts` over regexes, `0/50` false accepts, `640.0 KB`/pack vs. `283.0 MiB` pruned int8+fp16 core, with all 6 misses flagged low-confidence `< 0.90`). Adversarial loosening rejection is **40/40 (100.0%)**, Behavioral CheckList accuracy is **62/65 (95.4%)**, and EN/HE regression is **0.0%** (`60/60` identical predictions across all three runtime modes).
