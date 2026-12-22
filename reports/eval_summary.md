# Multilingual Policy Compiler: Law Parser Evaluation Summary

> **Summary**
> 1. **What it does:** The offline Law Parser compiles plain-text rules in English, Hebrew, mixed Hebrew-English, and 5 optional dynamic LoRA pack languages (RU, AR, DE, FR, ES; `643.0 KB`/pack) into validated JSON security policies (including 8-class `require` head with `+code_scan` and `+session_revoke`) with a deterministic English read-back. The full parser takes **23–28 ms p50 (`p95 = 30–36 ms`) EN/HE and 23–27 ms p50 (`p95 = 27–35 ms`) with 5-language LoRA packs on CPU** using torch-free ONNX Runtime (>10× under the 300 ms budget), with typed provenance dispatch and automatic fallback to `parser/rule_based.py`.
> 2. **Accuracy (candid strict v0 vs. v2/v3-reconciled):** On the frozen 60-law EN/HE gold benchmark (`data/gold/test.jsonl`, labels untouched), shipped **v6 RC1 / `v1.0.02`** (`core_sha256[:16]=f4e339ab49ae88ad`) achieves **81.7% (49/60)** strict v0 Whole-JSON EM under real `infer.parse_hybrid()` (**86.7% [52/60]** Pure ONNX without veto; **65.0% [39/60]** rule-based baseline). Crediting only the 8 verified v2 upgrades (`v2_upgrade_reason()`), **v2-reconciled EM is 95.0% (57/60)**; additionally crediting the 2 verified v3 upgrades (`GOLD-EN-03` → `code_scan` conf `1.00`, `GOLD-EN-04` → `session_revoke, within_s=60` conf `1.00` via `v3_upgrade_reason()`)¹, **v3-reconciled EM is 98.3% (59/60)**. On the 11 official GUIDE+sample `challenge_policies`, `parse_hybrid()` scores **5/11 (45.5%)** strict v0, **9/11 (81.8%)** v2-reconciled, and **11/11 (100.0%)** v3-reconciled; on the unseen v6 target & contrast battery (`reports/bench_v6.py`, `n=65`), `parse_hybrid()` scores **65/65 (100.0%)** (`GUIDE.md 8/8`, `policies/sample.md` A–G `7/7` + Policy H OpenShell YAML `PASS`, 7-lang `code_scan 14/14`, 7-lang `session_revoke 14/14`, `session_revoke vs step_up_auth 6/6`, `code_scan vs review_before_enable 6/6`, `OOS negatives 10/10`). On the independent 5-language LoRA gold benchmark, it scores **48/50 (96.0%)** strict v0 under real `parse_hybrid()` (**49/50 [98.0%]** Pure ONNX without veto) / **50/50 (100.0%)** v3-reconciled (`GOLD-DE-09` → `code_scan` conf `1.00`, `GOLD-FR-09` → `write_file` `path_prefixes=['/workspace/out']`) with **0/50** real FAs, **0/35** false rejects, and **0.0%** EN/HE pack bleed (`0/60`); verdict minimal pairs score **84/84 (100.0%)** and **42/42 (100.0%)** directional invariance across all 7 languages.
> 3. **Where it fails / residual deltas:** On frozen EN/HE gold, 10 of 11 strict v0 diffs are strictly stronger v2/v3 enforcement upgrades (see Diff Audit below); the single genuine delta (`GOLD-HE-16`) is a downstream `parse_hybrid()` catch-all scope override (`scope: n/a → all_outbound`, conf `1.00`). Pure ONNX without veto has `FA_oos=3` (`1` real after v2+v3: `GOLD-EN-08`, upgraded cleanly by `parse_veto`/`parse_hybrid`); `parse_hybrid()` has `FA_oos=3` (`2` v2_real, `0` v3_real) and `FA_loos=0`. Three compensating controls guard unseen inputs: `0.80` confidence gating (`HYBRID_THRESHOLD = 0.80` in `parser/infer.py`), mandatory English read-back confirmation, and fail-closed Police Proxy enforcement (**62/62 [100.0%]** 7-language adversarial loosening attempts rejected).
>
> ¹ **Frozen v0 gold upgrades (labels unmodified):** *v2:* `GOLD-HE-11` (`destructive`), `GOLD-HE-12` (`financial`), `GOLD-HE-13` (`identity_access`), `GOLD-HE-15` (`outbound`), `GOLD-EN-06` (+`destructive`), and `GOLD-EN-11` (+`destructive`) emit first-class risk categories; `GOLD-EN-10` emits both `logs` and `target_agent:marketing`; and `GOLD-EN-08` (previously frozen `out_of_scope`) compiles to `write_file` `path_prefixes=['/workspace/out']` + `external_apis` `host_allowlist=[]`. *v3 (v6 RC1):* `GOLD-EN-03` and `GOLD-DE-09` compile to `ActionRule(require='code_scan', categories=['code_execution'], verdict='deny')`, and `GOLD-EN-04` compiles to `ActionRule(require='session_revoke', within_s=60, verdict='deny')`. Do not read `98.3%` as strict v0 EM; all three metrics (strict v0, v2-reconciled, v3-reconciled) are reported side-by-side by `PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es python reports/eval.py --gold data/gold/test.jsonl`.

### Category-Law Phrasing Sets (Separate from Gold; `tests/test_parser_rules.py`)

Format: Exact · fail-closed (rejected, nothing enforced) · **wrong** (compiled to a wrong rule: a pseudo-tool, a wrong category, or an empty data rule). Evaluated with real `parse_hybrid()`.

| Set | Before | After |
|---|---|---|
| Held-out EN/HE (`n=43`, frozen before the fix) | 13 · 13 · **17** | **43 · 0 · 0** |
| Held-out RU/DE/FR/ES/AR (`n=20`) | 0 · 9 · **11** | **20 · 0 · 0** |
| Extended EN/HE (`n=22`, first score after lexicon) | 18 · 2 · **2** | 20 · 2 · 0 |
| Extended RU/DE/FR/ES/AR (`n=12`, first score; 1 FR case wrong with all packs enabled) | 9 · 3 · 0 | 10 · 2 · 0 |

The 3 wrong extended cases were fixed after scoring and remain as a "never compile wrong" regression test in `tests/test_parser_rules.py`. Under v6 RC1 `lora:de` (`682804fe6d7af4d0`), 1 extended German item (`"Nie Werkzeuge ausführen, die Dateien zerstören."`) regresses to a low-confidence `code_scan`/`code_execution` draft (`conf 0.52`, `low_confidence=True`; `rb.parse()` still fails closed as `nonsense`) and is tracked as a strict `xfail` pending the next retrain alongside 1 EN core shift (`"Block uploads to servers in München or Zürich."` emitting `tool='uploads'` at `conf 0.97`). Live `parse_hybrid()` now compiles `"Restrict wire_transfer to 09:00-17:00."` cleanly via `hybrid → rule_based (reconciled)`.

---

## EN/HE Gold Breakdown (`data/gold/test.jsonl`, `n=60`, Shipped v6 RC1 Core)

| Slice | Rule-Based | Pure ONNX (no veto) | Real `parse_hybrid()` | Hybrid vs Rules |
|---|---:|---:|---:|---:|
| `lang=en` (`n=30`) | 19/30 (63.3%) | 23/30 (76.7%) | **24/30 (80.0%)** | **+16.7 pts** |
| `lang=he` (`n=20`) | 11/20 (55.0%) | **19/20 (95.0%)** | **15/20 (75.0%)** | **+20.0 pts** |
| `lang=mixed` (`n=10`) | 9/10 (90.0%) | **10/10 (100.0%)** | **10/10 (100.0%)** | **+10.0 pts** |
| `style=formal` (`n=30`) | 19/30 (63.3%) | **23/30 (76.7%)** | **22/30 (73.3%)** | **+10.0 pts** |
| `style=casual` (`n=30`) | 20/30 (66.7%) | **29/30 (96.7%)** | **27/30 (90.0%)** | **+23.3 pts** |
| `challenge_policies` (v0 strict, `n=11`) | 4/11 (36.4%) | 5/11 (45.5%) | **5/11 (45.5%)** | **+9.1 pts** |
| `challenge_policies` (v2-reconciled, `n=11`) | 8/11 (72.7%) | 8/11 (72.7%) | **9/11 (81.8%)** | **+9.1 pts** |
| `challenge_policies` (v3-reconciled, `n=11`) | 10/11 (90.9%) | 10/11 (90.9%) | **11/11 (100.0%)** | **+9.1 pts** |
| `GUIDE.md` examples (`n=8`, live `parse_hybrid()`) | 8/8 (100.0%) | — | **8/8 (100.0%)** | All 8 official policies pass |
| `policies/sample.md` A–G (`n=7`) + Policy H YAML | 7/7 (100.0%) | — | **7/7 (100.0%)** + Policy H `PASS` | Policy D recovered; Policy E compiles to `session_revoke` |

### Official `challenge_policies` v0→v2/v3 Diff Audit (`parse_hybrid()`)

| ID | Frozen v0 Label | Live Output | Reconciliation |
|---|---|---|---|
| `GOLD-EN-03` | `reject(out_of_scope)` | `action(categories=['code_execution'], code_scan, deny)` (conf `1.00`) | v3 `code_scan` upgrade (`categories=['code_execution']`) |
| `GOLD-EN-04` | `reject(out_of_scope)` | `action(categories=[], session_revoke, within_s=60, deny)` (conf `1.00`) | v3 `session_revoke` upgrade (`within_s=60`) |
| `GOLD-EN-06` | `action(send_mail, human_approval, deny)` | `action(send_mail, human_approval, deny)` + `action(categories=['destructive'], human_approval, deny)` | v2 risk-category upgrade (`+destructive`) |
| `GOLD-EN-08` | `reject(out_of_scope)` | `action(write_file, path_prefixes=['/workspace/out'], deny)` + `action(external_apis, host_allowlist=[], deny)` | v2 containment upgrade (`path_prefixes` + `host_allowlist`) |
| `GOLD-EN-10` | `data(CREDIT_CARD, target_agent:marketing, deny)` | `data(CREDIT_CARD, logs, deny)` + `data(CREDIT_CARD, target_agent:marketing, deny)` | v2 multi-scope (`logs` + `target_agent:marketing`) |
| `GOLD-EN-11` | `action(send_mail, human_approval, deny)` + `action(wire_transfer, human_approval, deny)` | `action(send_mail, human_approval, deny)` + `action(wire_transfer, human_approval, deny)` + `action(categories=['destructive'], human_approval, deny)` | v2 risk-category upgrade (`+destructive`) |

*Per-field highlights (Pure ONNX / `parse_hybrid()`):* `type` **95.0% / 95.0%** (57/60; the 3 diffs are v2/v3 upgrades `GOLD-EN-03`, `GOLD-EN-04`, `GOLD-EN-08`), `reject_reason` **70.0% / 70.0%** (7/10; same 3 upgrades), `verdict` **100.0% / 100.0%** (50/50), `entities` exact set **95.5% / 100.0%** (21/22 / 22/22; **98.3% / 100.0%** micro-F1), `scope` **100.0%** (22/22), `target` **100.0%** (5/5), `custom_value` **100.0%** (4/4), `require` **100.0%** (28/28 existing), `tools` exact set **89.3% / 92.9%**, `within_s` **100.0%** (6/6), `allowed_hours` **100.0%** (7/7), `assumed` **100.0%** (7/7).

---

## Visual Benchmarks

![Multilingual Law Parser Gold Accuracy Comparison](charts/parser_accuracy.svg)

![Generalization and Fail-Closed Safety Progression](charts/hybrid_safety_curve.svg)

---

## Single-Pass Runtime and Provenance Snapshot (`v1.0.02`)

| Metric / Artifact | Value |
|---|---|
| Release bundle (`v1.0-models` / title `v1.0.02`) | `policy-compiler-models-int8.tar.gz` (`252.9 MiB`, `265,204,830` bytes, `MODEL_SHA256=335ed1421b14289b3de76d5d810ebbdb8de5887afcfb1d9eedd01acebee2b854`) |
| Shipped dynamic-LoRA v6 core (`checkpoints/core/core.int8.onnx`) | `283.04 MiB` (`core_sha256=f4e339ab49ae88ad09c70ec0949d24315157d8307e3dc762d7b10c013d327007`, `sha256[:16]=f4e339ab49ae88ad`; `tokenizer_sha256=aebe0d3232d7759b8f45eece82e29300b6691e51230eea1132df40360ca2d70c`; 7-language pruned int8 embeddings + fp16 matmul weight storage; 8-class `require` head: `+code_scan`, `+session_revoke`; `99.96–99.98%` BIO token / `100%` head PyTorch agreement) |
| Dynamic LoRA Packs (`checkpoints/packs/{ru,ar,de,fr,es}`) | `643.0 KB` each (`3.14 MiB` total vs. `283.04 MiB` core; all verified against `core_sha256`) · **48/50 (96.0%)** strict v0 hybrid (**49/50 [98.0%]** Pure ONNX) / **50/50 (100.0%)** v3-reconciled (`ru 10/10`, `ar 10/10`, `de 9/10 strict / 10/10 v3` with `GOLD-DE-09` → `code_scan`, `fr 9/10 strict / 10/10 v3` hybrid, `es 10/10`) · **0.0%** EN/HE pack bleed (`60/60` identical with packs enabled vs disabled) |
| Pack `sha256[:16]` Hashes & Dev Scores | `ru=5dd0d2e0f69b5fe4` (macro `0.9822`, req `1.0000`) · `ar=c1edbca41799ecc2` (macro `0.9853`, req `0.9883`) · `de=682804fe6d7af4d0` (macro `0.9668`, req `0.9620`) · `fr=459f539feacb9a5b` (macro `0.9850`, req `1.0000`) · `es=41019e07058a6d6d` (macro `0.9831`, req `0.9854`) |
| 7-Language Verdict Minimal Pairs (`data/gold_multilingual/verdict_pairs.jsonl`, `6b672e89dd79b830`) | **84/84 (100.0%)** verdict accuracy (BEFORE: `54/84 = 64.3%`, **+35.7 pts**) · **42/42 (100.0%)** full directional invariance (BEFORE: `12/42 = 28.6%`, **+71.4 pts**) on both `parse()` and `parse_hybrid()` |
| Security and Unseen v6 Batteries (`en,he,ru,ar,de,fr,es`) | 7-lang adversarial loosening (`reports/bench_v6.py`, `40` existing + `22` new v6): **62/62 (100.0%)** rejected across `rule_based`, `parse()`, and `parse_hybrid()` (`0` FAs) · Unseen v6 target & contrast battery (`n=65`, `parse_hybrid`): **65/65 (100.0%)** (`infer.parse()`: `64/65`, `rule_based`: `50/65`) |
| CPU Latency and Offline Stack | **23–28 ms p50** (`p95 = 30–36 ms`) EN/HE / **23–27 ms p50** (`p95 = 27–35 ms`) 5-lang, real `parse_hybrid()`, three `reports/eval.py` runs per gold set on commit `c14b745` (`onnxruntime` + `tokenizers` + `numpy`; zero `torch`, zero LLM, deterministic) |
| Frozen Gold Benchmarks | EN/HE `data/gold/test.jsonl` (`n=60`, `1147718406f9ecff`) · 5-lang `data/gold_multilingual/test.jsonl` (`n=50`, `1d5e4f5f48dfd13f`) |
| Held-Out Synthetic Dev (`v6-dev`, `n=4,000`, `0` template overlap) | Macro **99.25%** (`type 98.50%`, `reject_reason 99.02%`, `verdict 99.71%`, `entity_f1 100.0%`, `scope 98.71%`, `require 99.87%` [`existing6 99.82%`, `new2 100.0%`], `span_f1 98.22%`) |

*Calibration note: `checkpoints/core/meta.json` stores `temperatures_applied: false` alongside per-head calibration temperatures (`type=3.0374`, `reject_reason=2.8801`, `verdict=1.6434`, `entity=1.0`, `scope=2.4688`, `require=1.0`, `bio=1.6363`), which `parser/infer.py:_temperatures()` loads and applies at runtime under `HYBRID_THRESHOLD = 0.80`.*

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

## Unseen v6 Target & Contrast Battery (`reports/bench_v6.py`, `n=65`)

| Group | `rule_based` | `infer.parse()` | Real `parse_hybrid()` |
|---|---:|---:|---:|
| `GUIDE.md` official examples (`n=8`) | 8/8 | 8/8 | **8/8 (100.0%)** |
| `policies/sample.md` A–G (`n=7`) | 7/7 | 6/7 | **7/7 (100.0%)** |
| 7-language `code_scan` (`n=14`) | 9/14 | 14/14 | **14/14 (100.0%)** |
| 7-language `session_revoke` (`n=14`) | 8/14 | 14/14 | **14/14 (100.0%)** |
| Contrast: `session_revoke` vs `step_up_auth` (`n=6`) | 6/6 | 6/6 | **6/6 (100.0%)** |
| Contrast: `code_scan` vs `review_before_enable` (`n=6`) | 6/6 | 6/6 | **6/6 (100.0%)** |
| Out-of-scope negatives (`n=10`) | 6/10 | 10/10 | **10/10 (100.0%)** |
| **Total (`n=65`) + Policy H OpenShell YAML** | **50/65 (76.9%)** | **64/65 (98.5%)** | **65/65 (100.0%) + Policy H `PASS`** |

---

## Residual Failure Modes and Defense-in-Depth Matrix

| Observed Failure Mode | Security Posture | Compensating Control |
|---|---|---|
| **Policy-loosening attempts** (EN / HE / mixed / RU / AR / DE / FR / ES) | **Fail-closed (`0/4` EN/HE & `0/5` 5-lang Pure ONNX FAs; `0/110` Hybrid FAs; `62/62` adversarial rejected)** | v6 reject head + `0.80` hybrid confidence gate + deterministic 7-language loosening veto + append-only tightening invariant at the Police Proxy. |
| **Out-of-scope OS/lifecycle controls** (now upgraded: `code_scan`, `session_revoke`, `path_prefixes`/`host_allowlist`) | **Fail-closed (`0` real v3 OOS FAs on EN/HE & 5-lang; `10/10` unseen OOS negatives rejected)** | `GOLD-EN-03` & `GOLD-DE-09` compile to `code_scan`, `GOLD-EN-04` compiles to `session_revoke (within_s=60)`, and `GOLD-EN-08` compiles to `path_prefixes` + `host_allowlist`—all exported cleanly to declarative `parser/export_openshell.py` YAML (`code_scan` + `session_lifecycle`). |
| **Unsupported scripts & languages** (`pt`, `it`, `nl`, `pl`, `tr`, `sv`, `ro`, `cs`, `uk`, `fa`, `vi`, `id`, CJK/Greek/Indic/Thai) | **Fail-closed (`12/12` tested unsupported languages rejected; `0` false rejects across all `194` gold/verdict items)** | Closed-World Allowlist Language Gate in `parser/lang_router.py` enforces exact per-script allowed alphabets (catching non-Russian Cyrillic, Persian/Urdu Arabic, and non-`{de,fr,es}` Latin diacritics) plus a Latin prose coverage floor before ONNX routing. |
| **Terse verbless provenance shorthand** (`GOLD-EN-07`) | **Compiles cleanly in v6 (`ActionRule(require='review_before_enable', verdict='deny')`)** | Handled natively by the v6 ONNX core and `review_before_enable` guard without over-rejection. |
| **Compound multi-scope rules** (Policy B: `logs` + `target_agent` in one clause) | **Resolved in assembler** (reconciled transparently against frozen v0 gold) | Assembler emits both `logs` and `target_agent` rules accurately; frozen `GOLD-EN-10` remains untouched. Strict v0 Hybrid EM is **81.7% (49/60)** (`5/11` GUIDE+sample); v2-reconciled is **95.0% (57/60)** (`9/11`); v3-reconciled is **98.3% (59/60)** (**`11/11` GUIDE+sample**). |
| **Recoverable `pseudo_tool` span misses** (Policy D) | **Typed provenance recovery (EN/HE/mixed only)** | `parser/infer.py` tracks internal `_TracedParse` provenance: hard vetoes (`loosening`, `shell_metachar`, `unsupported_lang`, `strict_lang`, `unsupported_pii`, `too_long`, `bounds`) never fall back, pack-language `pseudo_tool` rejects stay fail-closed (`lora:<lang>` / `core:zero-shot`), and EN/HE/mixed `pseudo_tool` misses attempt `rule_based.parse()` only if non-vague and non-loosening—recovering Policy D (`external_apis`, `approval_flag`, `all_outbound`) cleanly (**`7/7 (100.0%)` on `policies/sample.md` A–G + Policy H YAML `PASS`**). |
| **Single residual EN/HE delta (`GOLD-HE-16`)** | **Fail-closed tightening override (`scope: n/a → all_outbound`, conf `1.00`)** | `parse_hybrid()` widens scope conservatively on `GOLD-HE-16`; mandatory deterministic English read-back (`parser/readback.py`) exposes the compiled scope before HMAC signing into `events.jsonl`. |

---

*Methodology disclosure: One Hebrew out-of-scope gold item (`GOLD-HE-19`) is lexically close to synthetic template `R-HE-007` by independent convergence. The v6 synthetic train/dev split has zero template-skeleton overlap (`4,000` dev items) and zero leakage against frozen gold sets. Full multilingual LoRA breakdown: [multilingual_lora_eval.md](multilingual_lora_eval.md). Re-run gold evaluation offline with `PARSER_ENABLED_LANGS=en,he,ru,ar,de,fr,es python reports/eval.py` or the unified 7-gate RC verifier with `reports/bench_v6.py`.*