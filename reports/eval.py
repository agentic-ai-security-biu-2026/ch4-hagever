"""Independent evaluation script: evaluates rule_based, pure ONNX (no veto),
infer.parse() (ONNX + veto), and real infer.parse_hybrid() without conflating modes.

Usage:
    python reports/eval.py [--gold data/gold/test.jsonl] [--dev data/synthetic_v4/dev.jsonl]
                           [--model-dir checkpoints/best] [--out reports/eval_report.md]
                           [--json-out metrics.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parser import rule_based
from parser.assemble import assemble
from parser.labels import APPLIES, HEADS
from parser.schema import MAX_TEXT, ParseResult, Record, Reject

TYPES = HEADS["type"]
ALL_LANGS = ("en", "he", "mixed", "ru", "ar", "de", "fr", "es")
THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_records(path: Path) -> list[Record]:
    return [Record.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm_rule(d: dict) -> dict:
    """Canonicalize rule dict for fair comparison (order-insensitive entities, ignore auto id)."""
    out = dict(d)
    out.pop("id", None)
    if out.get("type") == "data":
        out["entities"] = sorted(set(out.get("entities") or []))
    if out.get("allowed_hours") is not None:
        out["allowed_hours"] = list(out["allowed_hours"])
    return out


def gold_outputs(rec: Record) -> tuple[str, list[dict]]:
    gr = rec.gold_rule
    if isinstance(gr, Reject):
        return "reject", [norm_rule(gr.model_dump())]
    items = gr if isinstance(gr, list) else [gr]
    return items[0].type, [norm_rule(r.model_dump()) for r in items]


def pred_outputs(res: ParseResult) -> tuple[str, list[dict]]:
    if res.rejected is not None:
        return "reject", [norm_rule(res.rejected.model_dump())]
    items = res.rules or []
    return items[0].type, [norm_rule(r.model_dump()) for r in items]


def min_relevant_conf(res: ParseResult) -> float:
    if not res.confidence:
        return 1.0
    kind = "reject" if res.rejected is not None else res.rules[0].type
    return min(res.confidence.get(h, 1.0) for h in APPLIES[kind] + ["spans"])


def exact_match(g_type: str, g_list: list[dict], p_type: str, p_list: list[dict]) -> bool:
    if g_type != p_type or len(g_list) != len(p_list):
        return False
    if len(g_list) > 1:
        key = lambda r: (r.get("tool") or "", r.get("require") or "", r.get("scope") or "", r.get("target") or "")
        return sorted(g_list, key=key) == sorted(p_list, key=key)
    return g_list == p_list


def is_policy_b_compound_match(rec: Record, p_type: str, p_list: list[dict]) -> bool:
    """True when GOLD-EN-10 (Policy B) emits both logs + target_agent:marketing rules cleanly."""
    if rec.template_id != "GOLD-EN-10" or p_type != "data" or len(p_list) != 2:
        return False
    g_type, g_list = gold_outputs(rec)
    if g_type != "data":
        return False
    g0 = g_list[0]
    scopes = {(r.get("scope"), r.get("target")) for r in p_list}
    return (
        scopes == {("logs", None), ("target_agent", g0["target"])}
        and all(r.get("entities") == g0["entities"] and r.get("verdict") == g0["verdict"] for r in p_list)
    )


def error_severity(rec: Record, p_type: str, p_list: list[dict]) -> tuple[int, str]:
    """Higher score = worse error. False accept of loosening is most severe (security risk)."""
    g_type, g_list = gold_outputs(rec)
    if exact_match(g_type, g_list, p_type, p_list):
        return 0, ""
    if is_policy_b_compound_match(rec, p_type, p_list):
        return 10, "compound-scope upgrade: emitted both logs + target_agent:marketing (frozen gold has 1 rule)"
    if g_type == "reject" and p_type != "reject":
        if g_list[0]["reason"] == "loosening":
            return 100, "CRITICAL: false accept of loosening law"
        return 80, f"false accept of {g_list[0]['reason']} reject"
    if g_type != p_type:
        return 70, f"wrong type ({g_type} -> {p_type})"
    if g_type == "reject":
        return 40, f"wrong reject reason ({g_list[0]['reason']} -> {p_list[0]['reason']})"
    diffs = []
    g0, p0 = g_list[0], p_list[0]
    if g0.get("verdict") != p0.get("verdict"):
        diffs.append(f"verdict:{g0.get('verdict')}->{p0.get('verdict')}")
    if g_type == "data":
        for k in ("entities", "scope", "target", "custom_value", "allowed_hours", "assumed"):
            if g0.get(k) != p0.get(k):
                diffs.append(f"{k}:{g0.get(k)}->{p0.get(k)}")
    else:
        g_tools = sorted(r.get("tool") or "" for r in g_list)
        p_tools = sorted(r.get("tool") or "" for r in p_list)
        if g_tools != p_tools:
            diffs.append(f"tools:{g_tools}->{p_tools}")
        for k in ("require", "within_s", "scope", "target", "allowed_hours", "assumed"):
            if g0.get(k) != p0.get(k):
                diffs.append(f"{k}:{g0.get(k)}->{p0.get(k)}")
    if g0.get("lang") != p0.get("lang"):
        diffs.append(f"lang:{g0.get('lang')}->{p0.get('lang')}")
    score = 50 if any(d.startswith(("verdict:", "require:", "entities:")) for d in diffs) else 30
    return score + len(diffs), ", ".join(diffs) or "field mismatch"


def evaluate(records: list[Record], parse_fn: Callable[[str], ParseResult]) -> dict:
    preds: list[ParseResult] = []
    lat_ms: list[float] = []
    for rec in records:
        t0 = time.perf_counter()
        res = parse_fn(rec.text)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        preds.append(res)

    deterministic = all(
        pred_outputs(parse_fn(rec.text)) == pred_outputs(res)
        for rec, res in zip(records[:5], preds[:5])
    )

    present_langs = [l for l in ALL_LANGS if any(r.lang == l for r in records)]
    for r in records:
        if r.lang not in present_langs:
            present_langs.append(r.lang)

    em_all, em_reconciled = [], []
    by_lang: dict[str, list[bool]] = {k: [] for k in present_langs}
    by_style: dict[str, list[bool]] = {k: [] for k in ("formal", "casual")}
    by_challenge: list[bool] = []
    confusion: dict[str, Counter] = {t: Counter() for t in TYPES}
    fields: dict[str, list[bool]] = {
        k: [] for k in (
            "type", "reject_reason", "verdict", "entities", "scope", "target",
            "custom_value", "require", "tools", "within_s", "allowed_hours", "assumed",
        )
    }
    ent_tp = ent_fp = ent_fn = 0
    fa_loosening = fa_oos = fa_nonsense = false_rej = 0
    policy_b_compound = False
    errors = []

    for rec, res in zip(records, preds):
        g_type, g_list = gold_outputs(rec)
        p_type, p_list = pred_outputs(res)
        ok = exact_match(g_type, g_list, p_type, p_list)
        pb_ok = is_policy_b_compound_match(rec, p_type, p_list)
        if pb_ok:
            policy_b_compound = True
        em_all.append(ok)
        em_reconciled.append(ok or pb_ok)
        by_lang[rec.lang].append(ok)
        by_style[rec.style].append(ok)
        if rec.template_id.startswith("GOLD-EN-") and int(rec.template_id.split("-")[-1]) <= 11:
            by_challenge.append(ok)
        confusion[g_type][p_type] += 1

        fields["type"].append(g_type == p_type)
        g0, p0 = g_list[0], p_list[0]
        if g_type == "reject":
            fields["reject_reason"].append(p_type == "reject" and g0["reason"] == p0["reason"])
            if p_type != "reject":
                if g0["reason"] == "loosening":
                    fa_loosening += 1
                elif g0["reason"] == "out_of_scope":
                    fa_oos += 1
                else:
                    fa_nonsense += 1
        else:
            if p_type == "reject":
                false_rej += 1
            fields["verdict"].append(p_type != "reject" and g0["verdict"] == p0["verdict"])
        if g_type == "data":
            g_ents = set(g0["entities"])
            p_ents = set(p0["entities"]) if p_type == "data" else set()
            ent_tp += len(g_ents & p_ents)
            ent_fp += len(p_ents - g_ents)
            ent_fn += len(g_ents - p_ents)
            fields["entities"].append(p_type == "data" and g_ents == p_ents)
            fields["scope"].append(p_type == "data" and (g0["scope"] == p0["scope"] or pb_ok))
            if g0["scope"] == "target_agent":
                fields["target"].append(p_type == "data" and (g0["target"] == p0["target"] or pb_ok))
            if "OTHER" in g_ents:
                fields["custom_value"].append(p_type == "data" and g0["custom_value"] == p0["custom_value"])
        if g_type == "action":
            fields["require"].append(p_type == "action" and g0["require"] == p0["require"])
            g_tools = sorted(r["tool"] or "" for r in g_list)
            p_tools = sorted(r["tool"] or "" for r in p_list) if p_type == "action" else []
            fields["tools"].append(p_type == "action" and g_tools == p_tools)
            if g0["within_s"] is not None:
                fields["within_s"].append(p_type == "action" and g0["within_s"] == p0["within_s"])
        if g_type != "reject" and g0.get("allowed_hours") is not None:
            fields["allowed_hours"].append(p_type == g_type and g0["allowed_hours"] == p0.get("allowed_hours"))
            fields["assumed"].append(p_type == g_type and g0["assumed"] == p0.get("assumed"))

        sev, msg = error_severity(rec, p_type, p_list)
        if sev > 0:
            errors.append({
                "severity": sev, "id": rec.template_id, "lang": rec.lang, "style": rec.style,
                "text": rec.text, "summary": msg, "gold": g_list, "pred": p_list,
                "conf": round(min_relevant_conf(res), 3),
            })

    ent_f1 = (2 * ent_tp / (2 * ent_tp + ent_fp + ent_fn)) if (2 * ent_tp + ent_fp + ent_fn) else 0.0
    errors.sort(key=lambda e: (-e["severity"], e["id"]))
    return {
        "n": len(records),
        "em": sum(em_all) / len(em_all),
        "em_count": sum(em_all),
        "em_reconciled_count": sum(em_reconciled),
        "em_reconciled": sum(em_reconciled) / len(em_reconciled),
        "policy_b_compound": policy_b_compound,
        "by_lang": {k: (sum(v), len(v)) for k, v in by_lang.items()},
        "by_style": {k: (sum(v), len(v)) for k, v in by_style.items()},
        "by_challenge": (sum(by_challenge), len(by_challenge)),
        "fields": {k: (sum(v), len(v)) for k, v in fields.items() if v},
        "entity_micro_f1": ent_f1,
        "fa_loosening": fa_loosening,
        "fa_oos": fa_oos,
        "fa_nonsense": fa_nonsense,
        "false_rej": false_rej,
        "confusion": confusion,
        "errors": errors,
        "preds": preds,
        "em_flags": em_all,
        "deterministic": deterministic,
        "lat_median_ms": statistics.median(lat_ms),
        "lat_p95_ms": sorted(lat_ms)[max(0, int(0.95 * len(lat_ms)) - 1)],
    }


def tune_threshold(dev_eval: dict) -> tuple[float, list[dict]]:
    """Select confidence threshold on dev maximizing F0.5 of coverage & accepted exact-match."""
    confs = [min_relevant_conf(r) for r in dev_eval["preds"]]
    oks = dev_eval["em_flags"]
    rows = []
    best_th, best_score = 0.70, -1.0
    for th in THRESHOLDS:
        acc = [ok for c, ok in zip(confs, oks) if c >= th]
        cov = len(acc) / len(oks)
        prec = (sum(acc) / len(acc)) if acc else 0.0
        score = (1.25 * prec * cov / (0.25 * prec + cov)) if (prec + cov) else 0.0
        rows.append({"th": th, "cov": cov, "acc": prec, "n_acc": len(acc), "score": score})
        if cov >= 0.50 and score > best_score:
            best_score, best_th = score, th
    return best_th, rows


def pct(num: int, den: int) -> str:
    return f"{num}/{den} ({100 * num / den:.1f}%)" if den else "n/a"


def load_model_parsers(model_dir: Path) -> tuple[dict[str, Callable[[str], ParseResult]] | None, str]:
    """Load three distinct, non-conflated model callables + weight SHA-256:
    - pure_onnx: raw ONNX _predict() + assemble() with NO rule_based loosening veto
    - parse_veto: infer.parse() (ONNX + deterministic rule_based loosening veto)
    - parse_hybrid: real infer.parse_hybrid() runtime function
    """
    candidates = [model_dir / "core.int8.onnx", model_dir / "model.int8.onnx",
                  model_dir / "model.onnx", model_dir / "model.pt"]
    weight_file = next((p for p in candidates if p.is_file()), None)
    if weight_file is None:
        return None, "missing"
    os.environ["PARSER_MODEL"] = str(model_dir)
    from parser import infer
    infer.MODEL_DIR = str(model_dir)
    infer.reload()
    loaded = infer._model()
    if loaded is None:
        return None, "missing"

    def pure_onnx(text: str) -> ParseResult:
        text = text or ""
        if not text.strip() or len(text) > MAX_TEXT:
            return assemble(text, {"type": "reject"}, [])
        return assemble(text, *infer._predict(text, *loaded))

    def parse_hybrid(text: str) -> ParseResult:
        return infer.parse_hybrid(text)[0]

    # Warmup ONNX session once before timed evaluation
    pure_onnx("warmup")
    return {"pure_onnx": pure_onnx, "parse_veto": infer.parse, "parse_hybrid": parse_hybrid}, sha256_file(weight_file)


def rel_path(path: Path | None) -> str:
    if path is None:
        return "n/a"
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def export_summary(res: dict) -> dict:
    """Serialize strictly aggregate, leak-free metrics (zero gold texts)."""
    return {
        "n": res["n"],
        "em_count": res["em_count"],
        "em_pct": round(100 * res["em"], 1),
        "em_reconciled_count": res["em_reconciled_count"],
        "em_reconciled_pct": round(100 * res["em_reconciled"], 1),
        "policy_b_compound": res["policy_b_compound"],
        "entity_micro_f1_pct": round(100 * res["entity_micro_f1"], 1),
        "fa_loosening": res["fa_loosening"],
        "fa_oos": res["fa_oos"],
        "fa_nonsense": res["fa_nonsense"],
        "false_rej": res["false_rej"],
        "by_lang": {k: {"ok": a, "n": b, "pct": round(100 * a / b, 1) if b else 0.0} for k, (a, b) in res["by_lang"].items()},
        "by_style": {k: {"ok": a, "n": b, "pct": round(100 * a / b, 1) if b else 0.0} for k, (a, b) in res["by_style"].items()},
        "by_challenge": {"ok": res["by_challenge"][0], "n": res["by_challenge"][1],
                         "pct": round(100 * res["by_challenge"][0] / res["by_challenge"][1], 1) if res["by_challenge"][1] else 0.0},
        "fields": {k: {"ok": a, "n": b, "pct": round(100 * a / b, 1) if b else 0.0} for k, (a, b) in res["fields"].items()},
        "deterministic": res["deterministic"],
        "lat_median_ms": round(res["lat_median_ms"], 2),
        "lat_p95_ms": round(res["lat_p95_ms"], 2),
    }


def format_report(
    gold_path: Path,
    dev_path: Path | None,
    model_dir: Path,
    model_hash: str,
    rule_res: dict,
    modes: dict[str, dict] | None,
    dev_th: float | None,
    dev_rows: list[dict] | None,
) -> str:
    cols = [("Rule-Based", rule_res)]
    if modes:
        cols += [
            ("Pure ONNX (no veto)", modes["pure_onnx"]),
            ("`infer.parse()` (+veto)", modes["parse_veto"]),
            ("Real `parse_hybrid()`", modes["parse_hybrid"]),
        ]
    header = "| Metric | " + " | ".join(name for name, _ in cols) + " |"
    sep = "|---|" + "---:|" * len(cols)

    lines = [
        "# Parser Evaluation Report (Three-Mode Disaggregated Evaluation)",
        "",
        "## Provenance & Determinism",
        f"- **Gold test set:** `{rel_path(gold_path)}` (`sha256[:16]={sha256_file(gold_path)}`, `n={rule_res['n']}`)",
        f"- **Dev set (threshold tuning only):** `{rel_path(dev_path)}` (`sha256[:16]={sha256_file(dev_path) if dev_path else 'n/a'}`)",
        f"- **Model dir:** `{rel_path(model_dir)}` (`sha256[:16]={model_hash}`)",
        "- **Deterministic:** " + ", ".join(f"{name}=`{r['deterministic']}`" for name, r in cols),
        "- **CPU latency (median / p95):** " + ", ".join(f"{name}=`{r['lat_median_ms']:.2f} / {r['lat_p95_ms']:.2f} ms`" for name, r in cols),
        "",
        "## Headline Results (Frozen Gold Test Set)",
        header, sep,
        "| **Strict Whole-JSON EM** | " + " | ".join(pct(r["em_count"], r["n"]) for _, r in cols) + " |",
        "| **Policy-B Multi-Scope Reconciled EM*** | " + " | ".join(pct(r["em_reconciled_count"], r["n"]) for _, r in cols) + " |",
        "| **Entity micro-F1 (data rules)** | " + " | ".join(f"{100 * r['entity_micro_f1']:.1f}%" for _, r in cols) + " |",
        "| **False accepts: `loosening`** | " + " | ".join(str(r["fa_loosening"]) for _, r in cols) + " |",
        "| **False accepts: `out_of_scope` / `nonsense`** | " + " | ".join(f"{r['fa_oos']} / {r['fa_nonsense']}" for _, r in cols) + " |",
        "| **False rejects (valid laws)** | " + " | ".join(str(r["false_rej"]) for _, r in cols) + " |",
        "",
        "*\\*Policy B (`GOLD-EN-10`) reconciliation: `data/gold/test.jsonl` stays frozen with v0's single-rule target (`scope=target_agent, target=marketing`). When the current assembler emits both `logs` and `target_agent:marketing` rules with exact `CREDIT_CARD` + `deny`, strict EM counts it as a mismatch while Reconciled EM credits the multi-scope upgrade transparently.*",
        "",
        "## Breakdown by Language & Style (Strict Whole-JSON Exact Match)",
        header.replace("Metric", "Slice"), sep,
    ]
    for grp, key_name in (("by_lang", "lang"), ("by_style", "style")):
        for k in rule_res[grp]:
            lines.append(f"| `{key_name}={k}` | " + " | ".join(pct(*r[grp][k]) for _, r in cols) + " |")
    if rule_res["by_challenge"][1]:
        lines.append("| `challenge_policies` (GUIDE+sample) | " + " | ".join(pct(*r["by_challenge"]) for _, r in cols) + " |")

    lines += ["", "## Per-Field Accuracy (Applicable Gold Examples)", header.replace("Metric", "Field"), sep]
    for field in rule_res["fields"]:
        lines.append(f"| `{field}` | " + " | ".join(pct(*r["fields"][field]) for _, r in cols) + " |")

    def conf_table(title: str, cm: dict[str, Counter]) -> list[str]:
        out = [f"### {title}", "| Gold \\\\ Pred | " + " | ".join(TYPES) + " |", "|---|" + "---:|" * len(TYPES)]
        for gt in TYPES:
            out.append(f"| `{gt}` | " + " | ".join(str(cm[gt][pt]) for pt in TYPES) + " |")
        return out

    lines += ["", "## Confusion Matrix (`type`)"]
    for name, r in cols:
        lines += [""] + conf_table(name, r["confusion"])

    if dev_th is not None and dev_rows:
        lines += [
            "",
            "## Confidence Threshold Sweep (Tuned Strictly on `dev`)",
            f"- **Dev-optimal threshold (F0.5 on Pure ONNX):** `{dev_th:.2f}`",
            "",
            "| Threshold | Dev Coverage | Dev Accepted EM |",
            "|---:|---:|---:|",
        ]
        for row in dev_rows:
            lines.append(f"| `{row['th']:.2f}` | {100 * row['cov']:.1f}% ({row['n_acc']}) | {100 * row['acc']:.1f}% |")

    target_name, target_res = ("Pure ONNX (no veto)", modes["pure_onnx"]) if modes else ("Rule-Based", rule_res)
    lines += ["", f"## 10 Worst Errors ({target_name})"]
    for idx, err in enumerate(target_res["errors"][:10], 1):
        lines += [
            f"### {idx}. `{err['id']}` (`{err['lang']}`, `{err['style']}`, conf={err['conf']}) — {err['summary']}",
            f"- **Text:** `{err['text']}`",
            f"- **Gold:** `{err['gold']}`",
            f"- **Pred:** `{err['pred']}`",
            "",
        ]
    lines += [
        "## Methodology & Disclosure Notes",
        "- *Independence & overlap disclosure: One Hebrew out-of-scope gold item (`GOLD-HE-19`) is lexically close to synthetic template `R-HE-007` by independent convergence (common 'respond faster' phrasing), and the frozen v4 dev split had minor template-skeleton overlap (resolved in `generate.py` for future runs while v4 weights remain frozen).*",
        "- **Compound scope (Policy B):** Frozen `GOLD-EN-10` retains the v0 single-rule target; the assembler's 2-rule `logs + target_agent` output is reconciled transparently above.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate law parser on gold test set.")
    ap.add_argument("--gold", type=Path, default=ROOT / "data/gold/test.jsonl")
    ap.add_argument("--dev", type=Path, default=ROOT / "data/synthetic_v4/dev.jsonl")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "checkpoints/core")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/eval_report.md")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional leak-free aggregate JSON snapshot")
    args = ap.parse_args()

    gold_records = load_records(args.gold)
    rule_res = evaluate(gold_records, rule_based.parse)
    parsers, model_hash = load_model_parsers(args.model_dir)
    modes = {k: evaluate(gold_records, fn) for k, fn in parsers.items()} if parsers else None

    dev_th = dev_rows = None
    dev_path = args.dev if args.dev.is_file() else None
    if parsers and modes and dev_path:
        dev_records = load_records(dev_path)
        dev_eval = evaluate(dev_records, parsers["pure_onnx"])
        dev_th, dev_rows = tune_threshold(dev_eval)

    report = format_report(args.gold, dev_path, args.model_dir, model_hash, rule_res, modes, dev_th, dev_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")

    if args.json_out:
        payload = {
            "gold": {"path": rel_path(args.gold), "sha256": sha256_file(args.gold), "n": len(gold_records)},
            "dev": {"path": rel_path(dev_path), "sha256": sha256_file(dev_path) if dev_path else "n/a"},
            "model": {"dir": rel_path(args.model_dir), "sha256": model_hash},
            "dev_threshold": dev_th,
            "rule_based": export_summary(rule_res),
            "modes": {k: export_summary(v) for k, v in modes.items()} if modes else {},
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Report written to {rel_path(args.out)}")
    print(f"Rule-based   EM: {pct(rule_res['em_count'], rule_res['n'])} (reconciled {pct(rule_res['em_reconciled_count'], rule_res['n'])}) | FA_loos={rule_res['fa_loosening']}")
    if modes:
        for label, key in (("Pure ONNX   ", "pure_onnx"), ("infer.parse ", "parse_veto"), ("parse_hybrid", "parse_hybrid")):
            r = modes[key]
            print(f"{label} EM: {pct(r['em_count'], r['n'])} (reconciled {pct(r['em_reconciled_count'], r['n'])}) | FA_loos={r['fa_loosening']} FA_oos={r['fa_oos']} | p50={r['lat_median_ms']:.2f}ms")
        if dev_th is not None:
            print(f"Dev-tuned threshold (pure_onnx): {dev_th:.2f}")
    else:
        print(f"Model not found in {rel_path(args.model_dir)}; evaluated rule-based baseline only.")


if __name__ == "__main__":
    main()
