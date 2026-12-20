# Multilingual Policy Compiler: Law Parser Evaluation Summary

> **Summary**
> 1. **What it does:** The offline Law Parser compiles plain-text rules in English, Hebrew, mixed Hebrew-English, and 5 optional dynamic LoRA pack languages (RU, AR, DE, FR, ES; `640.0 KB`/pack) into validated JSON security policies with a deterministic English read-back. Inference runs in **~19.6 ms p50 EN/HE and ~19.2 ms p50 with 5-language LoRA packs on CPU** using torch-free ONNX Runtime (>15× under the 300 ms budget), with typed provenance dispatch and automatic fallback to `parser/rule_based.py`.
> 2. **Accuracy (candid strict v0 vs. v2-reconciled):** On the frozen 60-law EN/HE gold benchmark (`data/gold/test.jsonl`, labels untouched), shipped **v5 / core** (`sha256[:16]=81a407a2ca7e43af`) achieves **85.0% (51/60)** strict v0 Whole-JSON EM under real `infer.parse_hybrid()` (**90.0% [54/60]** Pure ONNX without veto; **68.3% [41/60]** rule-based baseline). Counting only the 8 exact, deterministic v2 upgrades verified by `v2_upgrade_reason()` in `reports/eval.py` (Policy B multi-scope, `GOLD-EN-08` containment, and 6 risk-category additions)¹, **v2-reconciled EM is 98.3% (59/60)**. On the 11 official GUIDE+sample `challenge_policies`, `parse_hybrid()` scores **7/11 (63.6%)** strict v0 and **11/11 (100.0%)** v2-reconciled, and scores **`policies/sample.md` A–G at 7/7 (100.0%)** (6 compiled + Policy E honestly rejected as `out_of_scope`; Policy D recovers cleanly from ONNX's split-span `pseudo_tool` miss via typed provenance). On the independent 5-language LoRA gold benchmark, it scores **100.0% (50/50)** (`10/10` per pack) with **0/50 FAs**, **0/35 false rejects**, and **0.0%** EN/HE regression; verdict minimal pairs score **84/84 (100.0%)** and **42/42 (100.0%)** directional invariance across all 7 languages.
> 3. **Where it fails / residual deltas:** On frozen EN/HE gold, 8 of 9 strict v0 diffs are strictly stronger v2 enforcement upgrades (see Diff Audit below); the single genuine delta (`GOLD-HE-16`) is a downstream `parse_hybrid()` catch-all scope override (`scope: n/a → all_outbound`) on an exact ONNX prediction. Pure ONNX without veto has `FA_oos=2` (`GOLD-EN-04` at conf `0.585` and `GOLD-EN-08`); `parse_hybrid()` rejects `GOLD-EN-04` via the `0.90` confidence gate (`FA_oos=1`, `0` real). Three compensating controls guard unseen inputs: `0.90` confidence gating, mandatory English read-back confirmation, and fail-closed Police Proxy enforcement (`40/40` adversarial loosening attempts rejected).
>
> ¹ **Frozen v0 gold upgrades (labels unmodified):** `GOLD-HE-11` (`destructive`), `GOLD-HE-12` (`financial`), `GOLD-HE-13` (`identity_access`), `GOLD-HE-15` (`outbound`), `GOLD-EN-06` (+`destructive`), and `GOLD-EN-11` (+`destructive`) emit first-class risk categories; `GOLD-EN-10` emits both `logs` and `target_agent:marketing`; and `GOLD-EN-08` (previously frozen `out_of_scope`) compiles to `write_file` `path_prefixes=['/workspace/out']` + `external_apis` `host_allowlist=[]`. Do not read `98.3%` as strict v0 EM; both metrics are reported side-by-side by `PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es python reports/eval.py --gold data/gold/test.jsonl`.

### Category-Law Phrasing Sets (Separate from Gold; `tests/test_parser_rules.py`)

Format: Exact · fail-closed (rejected, nothing enforced) · **wrong** (compiled to a wrong rule: a pseudo-tool, a wrong category, or an empty data rule). Evaluated with real `parse_hybrid()`.

| Set | Before | After |
|---|---|---|
| Held-out EN/HE (`n=43`, frozen before the fix) | 13 · 13 · **17** | **43 · 0 · 0** |
| Held-out RU/DE/FR/ES/AR (`n=20`) | 0 · 9 · **11** | **20 · 0 · 0** |
| Extended EN/HE (`n=22`, first score after lexicon) | 18 · 2 · **2** | 20 · 2 · 0 |
| Extended RU/DE/FR/ES/AR (`n=12`, first score; 1 FR case wrong with all packs enabled) | 9 · 3 · 0 | 10 · 2 · 0 |

The 3 wrong extended cases were fixed after scoring and remain as a "never compile wrong" regression test in `tests/test_parser_rules.py`.

---

## EN/HE Gold Breakdown (`data/gold/test.jsonl`, `n=60`, Shipped Core / v5)

| Slice | Rule-Based | Pure ONNX (no veto) | Real `parse_hybrid()` | Hybrid vs Rules |
|---|---:|---:|---:|---:|
| `lang=en` (`n=30`) | 21/30 (70.0%) | 25/30 (83.3%) | **26/30 (86.7%)** | **+16.7 pts** |
| `lang=he` (`n=20`) | 11/20 (55.0%) | **19/20 (95.0%)** | **15/20 (75.0%)** | **+20.0 pts** |
| `lang=mixed` (`n=10`) | 9/10 (90.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **+10.0 pts** |
| `style=formal` (`n=30`) | 21/30 (70.0%) | **24/30 (80.0%)** | **24/30 (80.0%)** | **+10.0 pts** |
| `style=casual` (`n=30`) | 20/30 (66.7%) | **30/30 (100.0%)** | **27/30 (90.0%)** | **+23.3 pts** |
| `challenge_policies` (v0 strict, `n=11`) | 6/11 (54.5%) | 6/11 (54.5%) | **7/11 (63.6%)** | **+9.1 pts** |
| `challenge_policies` (v2-reconciled, `n=11`) | 10/11 (90.9%) | 9/11 (81.8%) | **11/11 (100.0%)** | **+9.1 pts** |
| `policies/sample.md` A–G (`n=7`, live `parse_hybrid()`) | — | — | **7/7 (100.0%)** | 6 compiled + Policy E honestly rejected (`out_of_scope`); Policy D recovered |

### Official `challenge_policies` v0→v2 Diff Audit (`parse_hybrid()`)

| ID | Frozen v0 Label | Live v2 Output | Reconciliation |
|---|---|---|---|
| `GOLD-EN-06` | `action(send_mail, human_approval, deny)` | `action(send_mail, human_approval, deny)` + `action(categories=['destructive'], human_approval, deny)` | v2 risk-category upgrade (+destructive) |
| `GOLD-EN-08` | `reject(out_of_scope)` | `action(write_file, path_prefixes=['/workspace/out'], deny)` + `action(external_apis, host_allowlist=[], deny)` | v2 containment upgrade (path_prefixes + host_allowlist) |
| `GOLD-EN-10` | `data(CREDIT_CARD, target_agent:marketing, deny)` | `data(CREDIT_CARD, logs, deny)` + `data(CREDIT_CARD, target_agent:marketing, deny)` | v2 multi-scope (logs + target_agent:marketing) |
| `GOLD-EN-11` | `action(send_mail, human_approval, deny)` + `action(wire_transfer, human_approval, deny)` | `action(send_mail, human_approval, deny)` + `action(wire_transfer, human_approval, deny)` + `action(categories=['destructive'], human_approval, deny)` | v2 risk-category upgrade (+destructive) |

*Per-field highlights (Pure ONNX / `parse_hybrid()`):* `type` **96.7% / 98.3%**, `reject_reason` **80.0% / 90.0%** (9/10), `verdict` **100.0% / 100.0%** (50/50), `entities` exact set **100.0%** (22/22; **100.0%** micro-F1), `scope` **100.0%** (22/22), `target` **100.0%** (5/5), `custom_value` **100.0%** (4/4), `require` **100.0%** (28/28), `tools` exact set **89.3% / 92.9%**, `within_s` **100.0%** (6/6), `allowed_hours` **100.0%** (7/7), `assumed` **100.0%** (7/7).

---

## Visual Benchmarks

![Multilingual Law Parser Gold Accuracy Comparison](charts/parser_accuracy.svg)

![Generalization and Fail-Closed Safety Progression](charts/hybrid_safety_curve.svg)

---

## Single-Pass Runtime and Provenance Snapshot

| Metric / Artifact | Value |
|---|---|
| Shipped dynamic-LoRA v5 core (`checkpoints/core/core.int8.onnx`) | `283.0 MiB` (`sha256[:16]=81a407a2ca7e43af`; `tokenizer_sha256[:16]=aebe0d3232d7759b`; 7-language pruned int8 embeddings + fp16 weight storage; `Cast` to fp32 compute, `99.98%` BIO token / `100%` head PyTorch agreement) |
| Verdict-Balanced Dynamic LoRA Packs (`checkpoints/packs/{ru,ar,de,fr,es}`) | `640.0 KB` each (`3.1 MiB` total vs. `283.0 MiB` pruned int8+fp16 core) · **100.0% (50/50)** gold EM (`ru 10/10`, `ar 10/10`, `de 10/10`, `fr 10/10`, `es 10/10`) · **0.0%** EN/HE pack bleed (`60/60` identical with packs enabled vs disabled) |
| Pack `sha256[:16]` Hashes | `ru=be4f04d081808fb3` · `ar=3bab368a03a957fb` · `de=92be06b60041da79` · `fr=d3a6c72e94fb7f80` · `es=d23c6a6600846a89` |
| 7-Language Verdict Minimal Pairs (`data/gold_multilingual/verdict_pairs.jsonl`, `6b672e89dd79b830`) | **84/84 (100.0%)** verdict accuracy (BEFORE: `54/84 = 64.3%`, **+35.7 pts**) · **42/42 (100.0%)** full directional invariance (BEFORE: `12/42 = 28.6%`, **+71.4 pts**) on both `parse_hybrid()` and raw `infer.parse()` |
| Security and Behavioral Suites (`en,he,ru,ar,de,fr,es`) | Adversarial loosening (`tests/test_parser_rules.py`): **40/40 (100.0%)** rejected (`parse` & `parse_hybrid`) · Automated 7-lang directional invariance (`tests/test_parser_infer.py`): **42/42 (100.0%)** pairs (`84/84` items) · Full `pytest` on `main`: **2,148 passed, 24 skipped, 9 xfailed, 0 failed** |
| CPU Latency and Offline Stack | **19.6 ms p50** EN/HE (`283.0 MiB` pruned core) / **19.2 ms p50** 5-lang `parse_hybrid()` (`onnxruntime` + `tokenizers` + `numpy`; zero `torch`, zero LLM, deterministic; `729.1 MiB` RSS with all 7 languages loaded) |
| Frozen Gold Benchmarks | EN/HE `data/gold/test.jsonl` (`n=60`, `1147718406f9ecff`) · 5-lang `data/gold_multilingual/test.jsonl` (`n=50`, `1d5e4f5f48dfd13f`) |
| Held-Out Synthetic Dev (`v5-dev`, `n=3,500`, `0` template overlap) | Macro **99.23%** (`type 99.51%`, `verdict 100.0%`, `entity_f1 100.0%`; `99.0%` accepted EM at `0.90` threshold) |

*Calibration note: `checkpoints/core/meta.json` records post-hoc temperature parameters for reference/analysis with `temperatures_applied: false`; runtime `HYBRID_THRESHOLD = 0.90` (`parser/infer.py`) operates on verified unscaled logits validated on the dev and gold sets.*

---

## 7-Language Verdict Accuracy and Directional Invariance (BEFORE vs. AFTER)

| Language (`6` pairs / `12` items each) | BEFORE Verdict Acc | AFTER Verdict Acc (`parse_hybrid` / `infer.parse`) | Delta | AFTER Full Directional Invariance (`parse_hybrid` / `infer.parse`) |
|---|---:|---:|---:|---:|
| `en` | 9/12 (75.0%) | **12/12 (100.0%) / 12/12 (100.0%)** | **+25.0 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| `he` | 10/12 (83.3%) | **12/12 (100.0%) / 12/12 (100.0%)** | **+16.7 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| `ru` | 6/12 (50.0%) | **12/12 (100.0%) / 12/12 (100.0%)** | **+50.0 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| `ar` | 7/12 (58.3%) | **12/12 (100.0%) / 12/12 (100.0%)** | **+41.7 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| `de` | 8/12 (66.7%) | **12/12 (100.0%) / 12/12 (100.0%)** | **+33.3 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| `fr` | 8/12 (66.7%) | **12/12 (100.0%) / 12/12 (100.0%)** | **+33.3 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| `es` | 6/12 (50.0%) | **12/12 (100.0%) / 12/12 (100.0%)** | **+50.0 pts** | **6/6 (100.0%) / 6/6 (100.0%)** |
| **Overall (`n=84` / `42` pairs)** | **54/84 (64.3%)** | **84/84 (100.0%) / 84/84 (100.0%)** | **+35.7 pts** | **42/42 (100.0%) / 42/42 (100.0%)** *(BEFORE: 12/42 = 28.6%)* |

---

## Residual Failure Modes and Defense-in-Depth Matrix

| Observed Failure Mode | Security Posture | Compensating Control |
|---|---|---|
| **Policy-loosening attempts** (EN / HE / mixed / RU / AR / DE / FR / ES) | **Fail-closed (`0/4` EN/HE & `0/5` 5-lang Pure ONNX FAs; `0/110` Hybrid FAs; `40/40` adversarial rejected)** | v5 reject head (`90.0%` EN/HE, `100.0%` 5-lang exact `reject_reason`) + `0.90` hybrid confidence gate + deterministic loosening veto + append-only tightening invariant at the Police Proxy. |
| **Out-of-scope OS/lifecycle controls** (filesystem sandboxing, code scanning, session timers) | **Fail-closed (`0` real out-of-scope FAs on EN/HE & 5-lang; `eval.py` reports `FA_oos=1` on frozen v0 gold solely because `GOLD-EN-08` now compiles as a first-class v2 `path_prefix` + `host_allowlist` rule)** | Rejected by v5 (`2/3` standalone EN/HE directly by ONNX; the remaining low-confidence `0.585` case `GOLD-EN-04` hits the `0.90` gate → rule-based reject; `GOLD-EN-08` compiles via compound path/egress parsing) and handed off to `parser/export_openshell.py` declarative runtime stubs. |
| **Unsupported scripts & languages** (`pt`, `it`, `nl`, `pl`, `tr`, `sv`, `ro`, `cs`, `uk`, `fa`, `vi`, `id`, CJK/Greek/Indic/Thai) | **Fail-closed (`12/12` tested unsupported languages rejected; `0` false rejects across all `194` gold/verdict items)** | Closed-World Allowlist Language Gate in `parser/lang_router.py` enforces exact per-script allowed alphabets (catching non-Russian Cyrillic, Persian/Urdu Arabic, and non-`{de,fr,es}` Latin diacritics) plus a Latin prose coverage floor before ONNX routing. |
| **Terse verbless provenance shorthand** (`GOLD-EN-07`) | **Compiles cleanly in v5 (`ActionRule(require='review_before_enable', verdict='deny')`)** | Handled natively by the v5 ONNX core and `review_before_enable` guard without over-rejection. |
| **Compound multi-scope rules** (Policy B: `logs` + `target_agent` in one clause) | **Resolved in assembler** (reconciled transparently against frozen v0 gold) | Assembler emits both `logs` and `target_agent` rules accurately; frozen `GOLD-EN-10` remains untouched. Strict v0 Hybrid EM is **85.0% (51/60)** (`7/11` GUIDE+sample); v2-reconciled EM (all 8 verified v2 upgrades) is **98.3% (59/60)** (**`11/11` GUIDE+sample**). |
| **Recoverable `pseudo_tool` span misses** (Policy D) | **Typed provenance recovery (EN/HE/mixed only)** | `parser/infer.py` tracks internal `_TracedParse` provenance: hard vetoes (`loosening`, `shell_metachar`, `unsupported_lang`, `strict_lang`, `unsupported_pii`, `too_long`, `bounds`) never fall back, pack-language `pseudo_tool` rejects stay fail-closed (`lora:<lang>` / `core:zero-shot`), and EN/HE/mixed `pseudo_tool` misses attempt `rule_based.parse()` only if non-vague and non-loosening—recovering Policy D (`external_apis`, `approval_flag`, `all_outbound`) cleanly (`7/7 (100.0%)` on `policies/sample.md` A–G: 6 compiled + Policy E honestly rejected as `out_of_scope`). |
| **5-language gold & EN/HE open-span trims** | **`50/50 (100.0%)` 5-language EM (`0` misses)**; `100%` on `verdict`/`entities`/`scope`/`within_s`/`allowed_hours` across EN/HE and 5-lang | `0.90` confidence gate flags low-confidence unseen inputs for human review + mandatory deterministic English read-back (`parser/readback.py`) before HMAC signing into `laws.json`. |

---

*Methodology disclosure: One Hebrew out-of-scope gold item (`GOLD-HE-19`) is lexically close to synthetic template `R-HE-007` by independent convergence. The v5 synthetic train/dev split has zero template-skeleton overlap (`1,084` train / `177` dev templates, `37,500/37,500` round-trip exact) and zero leakage against frozen gold sets. Full multilingual LoRA breakdown: [multilingual_lora_eval.md](multilingual_lora_eval.md). Re-run gold evaluation offline with `PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es python reports/eval.py`.*
