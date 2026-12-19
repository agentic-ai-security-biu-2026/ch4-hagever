"""Effective Policy Composition & Static Conflict Analyzer.

Extends pairwise monotonicity to multi-law static analysis: computes effective composed
verdicts, tightest step-up/budget caps, exact minute-interval time-window intersections,
data scope subsumption, and structured conflict/redundancy diagnostics. Stdlib-only.

    python -m parser.analyze_laws <laws.json | policy.md> [--format json|md] [-o out]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from parser.schema import ActionRule, DataRule, Rule


def _to_min(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _fmt_min(mins: int) -> str:
    return f"{mins // 60:02d}:{mins % 60:02d}"


def _window_intervals(allowed: tuple[str, str]) -> list[tuple[int, int]]:
    """Represent half-open [start, end) allowed window as sorted non-empty minute segments in [0, 1440]."""
    s, e = _to_min(allowed[0]), _to_min(allowed[1])
    if s == e:
        return []
    return [(s, e)] if s < e else ([(0, e)] if e > 0 else []) + ([(s, 1440)] if s < 1440 else [])


def _intersect_intervals(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out = []
    for a0, a1 in a:
        for b0, b1 in b:
            lo, hi = max(a0, b0), min(a1, b1)
            if lo < hi:
                out.append((lo, hi))
    out.sort()
    merged: list[tuple[int, int]] = []
    for lo, hi in out:
        if merged and merged[-1][1] >= lo:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _format_intervals(segs: list[tuple[int, int]]) -> list[list[str]]:
    if len(segs) == 2 and segs[0][0] == 0 and segs[1][1] == 1440:
        return [[_fmt_min(segs[1][0]), _fmt_min(segs[0][1])]]  # single midnight-wrapping window
    return [[_fmt_min(lo), _fmt_min(hi)] for lo, hi in segs]


def _compose_windows(
    win_rules: list[tuple[str, tuple[str, str], str]],
    target: str,
    findings: list[dict],
) -> tuple[dict[str, dict], bool]:
    """Intersect allowed_hours rules grouped by timezone; report tightening or empty (always-deny) windows."""
    by_tz: dict[str, list[tuple[str, tuple[str, str]]]] = {}
    for lid, hrs, tz in win_rules:
        by_tz.setdefault(tz, []).append((lid, hrs))

    composed: dict[str, dict] = {}
    any_empty = False
    for tz in sorted(by_tz):
        items = by_tz[tz]
        cur = _window_intervals(items[0][1])
        indiv = [_window_intervals(hrs) for _, hrs in items]
        for segs in indiv[1:]:
            cur = _intersect_intervals(cur, segs)
        formatted = _format_intervals(cur)
        empty = len(cur) == 0
        any_empty = any_empty or empty
        composed[tz] = {
            "law_ids": [lid for lid, _ in items],
            "intervals": formatted,
            "allowed_hours": formatted[0] if len(formatted) == 1 else None,
            "unreachable_always_deny": empty,
        }
        if len(items) > 1:
            lids = [lid for lid, _ in items]
            if empty:
                findings.append({
                    "kind": "window_empty_always_deny",
                    "law_ids": lids,
                    "target": target,
                    "message": f"Disjoint allowed_hours windows in {tz} on {target} intersect to empty (always deny).",
                })
            elif any(cur != segs for segs in indiv):
                findings.append({
                    "kind": "window_tightened",
                    "law_ids": lids,
                    "target": target,
                    "message": f"Time windows in {tz} on {target} intersect to {formatted}.",
                })
    return composed, any_empty


def _action_signature(r: ActionRule) -> tuple:
    b = (r.budget.max_calls, r.budget.max_amount, r.budget.amount_field, r.budget.currency, r.budget.window) if r.budget else None
    return (r.tool, tuple(r.categories), r.scope, r.target, r.verdict, r.require, r.within_s, r.allowed_hours, r.tz if r.allowed_hours else None, b)


def _data_signature(r: DataRule) -> tuple:
    return (tuple(r.entities), r.custom_value, r.scope, r.target, r.verdict, r.allowed_hours, r.tz if r.allowed_hours else None, tuple(r.categories))


def _data_scopes_overlap(deny_r: DataRule, esc_r: DataRule) -> bool:
    """True when a deny DataRule's scope overlaps or subsumes an escalate DataRule's scope."""
    if deny_r.scope == "n/a" or esc_r.scope == "n/a":
        return True
    if (deny_r.scope, deny_r.target) == (esc_r.scope, esc_r.target):
        return True
    return deny_r.scope == "all_outbound" and esc_r.scope == "target_agent"


def analyze_laws(rules: list[Rule]) -> dict:
    """Statically compose all rules into effective tool/data policies and emit conflict diagnostics."""
    findings: list[dict] = []
    tool_groups: dict[str, list[ActionRule]] = {}
    data_groups: dict[str, list[DataRule]] = {}

    for r in rules:
        if isinstance(r, ActionRule):
            if r.tool:
                tool_groups.setdefault(r.tool, []).append(r)
            elif r.categories:
                for cat in r.categories:
                    tool_groups.setdefault(f"category:{cat}", []).append(r)
            else:
                tool_groups.setdefault("*", []).append(r)
        else:
            for ent in r.entities:
                key = f"OTHER:{r.custom_value}" if ent == "OTHER" else ent
                data_groups.setdefault(key, []).append(r)

    effective_tools: dict[str, dict] = {}
    for target in sorted(tool_groups):
        grp = tool_groups[target]
        lids = [r.id for r in grp]

        # Detect exact duplicates
        seen_sig: dict[tuple, str] = {}
        for r in grp:
            sig = _action_signature(r)
            if sig in seen_sig:
                findings.append({
                    "kind": "redundant_rule",
                    "law_ids": [seen_sig[sig], r.id],
                    "target": target,
                    "message": f"{r.id} is redundant with identical rule {seen_sig[sig]} on {target}.",
                })
            else:
                seen_sig[sig] = r.id

        # Verdict dominance per scope
        verdicts = {r.verdict for r in grp}
        eff_verdict = "deny" if "deny" in verdicts else "escalate"
        by_scope: dict[tuple[str, str | None], list[ActionRule]] = {}
        for r in grp:
            by_scope.setdefault((r.scope, r.target), []).append(r)
        for (_, _), sgrp in by_scope.items():
            denies = [r for r in sgrp if r.verdict == "deny"]
            escs = [r for r in sgrp if r.verdict == "escalate"]
            if denies and escs:
                uncond = [r for r in denies if r.require == "none" and r.budget is None]
                findings.append({
                    "kind": "verdict_dominated",
                    "law_ids": [r.id for r in denies + escs],
                    "target": target,
                    "message": f"deny ({', '.join(r.id for r in denies)}) dominates escalate "
                               f"({', '.join(r.id for r in escs)}) on {target}.",
                })
                if uncond:
                    findings.append({
                        "kind": "shadowed_rule",
                        "law_ids": [r.id for r in uncond + escs],
                        "target": target,
                        "message": f"Unconditional deny ({', '.join(r.id for r in uncond)}) shadows escalate "
                                   f"({', '.join(r.id for r in escs)}) on {target}.",
                    })

        # Requirements & tightest step-up window
        reqs = sorted({r.require for r in grp if r.require != "none"})
        step_up_s = [r.within_s for r in grp if r.require == "step_up_auth" and r.within_s is not None]
        tightest_step_up = min(step_up_s) if step_up_s else None

        # Time-window intersection
        win_items = [(r.id, r.allowed_hours, r.tz) for r in grp if r.allowed_hours is not None]
        windows, unreachable = _compose_windows(win_items, target, findings)

        # Cumulative budgets: tightest min(max_calls) & min(max_amount) per (window, amount_field, currency)
        budget_buckets: dict[str, list[tuple[str, ActionRule]]] = {}
        for r in grp:
            if r.budget is not None:
                bkey = f"{r.budget.window}:{r.budget.amount_field}:{r.budget.currency or '*'}"
                budget_buckets.setdefault(bkey, []).append((r.id, r))
        eff_budgets: dict[str, dict] = {}
        for bkey in sorted(budget_buckets):
            items = budget_buckets[bkey]
            calls = [(lid, r.budget.max_calls) for lid, r in items if r.budget.max_calls is not None]
            amts = [(lid, r.budget.max_amount) for lid, r in items if r.budget.max_amount is not None]
            sample = items[0][1].budget
            entry: dict = {"window": sample.window, "law_ids": [lid for lid, _ in items]}
            if calls:
                min_c = min(v for _, v in calls)
                entry["max_calls"] = min_c
                if len(calls) > 1 and len({v for _, v in calls}) > 1:
                    findings.append({
                        "kind": "budget_tightened",
                        "law_ids": [lid for lid, _ in calls],
                        "target": target,
                        "message": f"Call budget on {target} ({sample.window}) tightened to max {min_c} calls.",
                    })
            if amts:
                min_a = min(v for _, v in amts)
                entry["max_amount"] = min_a
                entry["amount_field"] = sample.amount_field
                if sample.currency is not None:
                    entry["currency"] = sample.currency
                if len(amts) > 1 and len({v for _, v in amts}) > 1:
                    curr = f"{sample.currency} " if sample.currency else ""
                    findings.append({
                        "kind": "budget_tightened",
                        "law_ids": [lid for lid, _ in amts],
                        "target": target,
                        "message": f"Amount budget on {target} ({sample.window}) tightened to max {curr}{min_a:g}.",
                    })
            eff_budgets[bkey] = entry

        effective_tools[target] = {
            "law_ids": lids,
            "verdict": eff_verdict,
            "requirements": reqs,
            "tightest_step_up_within_s": tightest_step_up,
            "time_windows": windows,
            "unreachable_always_deny": unreachable,
            "budgets": eff_budgets,
        }

    effective_data: dict[str, dict] = {}
    for entity in sorted(data_groups):
        grp = data_groups[entity]
        lids = [r.id for r in grp]

        seen_dsig: dict[tuple, str] = {}
        for r in grp:
            sig = _data_signature(r)
            if sig in seen_dsig:
                findings.append({
                    "kind": "redundant_rule",
                    "law_ids": [seen_dsig[sig], r.id],
                    "target": entity,
                    "message": f"{r.id} is redundant with identical data rule {seen_dsig[sig]} on {entity}.",
                })
            else:
                seen_dsig[sig] = r.id

        verdicts = {r.verdict for r in grp}
        eff_verdict = "deny" if "deny" in verdicts else "escalate"
        denies = [r for r in grp if r.verdict == "deny"]
        escs = [r for r in grp if r.verdict == "escalate"]
        dom_denies: list[str] = []
        dom_escs: list[str] = []
        for dr in denies:
            for er in escs:
                if _data_scopes_overlap(dr, er):
                    if dr.id not in dom_denies:
                        dom_denies.append(dr.id)
                    if er.id not in dom_escs:
                        dom_escs.append(er.id)
        if dom_denies and dom_escs:
            findings.append({
                "kind": "verdict_dominated",
                "law_ids": dom_denies + dom_escs,
                "target": entity,
                "message": f"deny ({', '.join(dom_denies)}) dominates escalate ({', '.join(dom_escs)}) on {entity}.",
            })

        all_out = [r for r in grp if r.scope == "all_outbound" and r.allowed_hours is None]
        targeted = [r for r in grp if r.scope == "target_agent"]
        subsumed_targets: set[str] = set()
        if all_out and targeted:
            all_out_deny = [r for r in all_out if r.verdict == "deny"]
            for tr in targeted:
                cover = all_out_deny if tr.verdict == "deny" else all_out
                if cover:
                    subsumed_targets.add(f"target_agent:{tr.target}")
                    findings.append({
                        "kind": "shadowed_rule",
                        "law_ids": [cover[0].id, tr.id],
                        "target": entity,
                        "message": f"all_outbound rule {cover[0].id} subsumes narrower target_agent:{tr.target} rule {tr.id} on {entity}.",
                    })

        raw_scopes = sorted({f"target_agent:{r.target}" if r.scope == "target_agent" else r.scope for r in grp})
        eff_scopes = [s for s in raw_scopes if s not in subsumed_targets]
        win_items = [(r.id, r.allowed_hours, r.tz or "Asia/Jerusalem") for r in grp if r.allowed_hours is not None]
        windows, unreachable = _compose_windows(win_items, entity, findings)

        effective_data[entity] = {
            "law_ids": lids,
            "verdict": eff_verdict,
            "scopes": raw_scopes,
            "effective_scopes": eff_scopes,
            "time_windows": windows,
            "unreachable_always_deny": unreachable,
        }

    return {
        "schema": "agentlaw-composition-analysis/v1",
        "laws_count": len(rules),
        "effective_tools": effective_tools,
        "effective_data": effective_data,
        "findings": findings,
    }


def format_analysis_markdown(report: dict) -> str:
    lines = [
        "# Effective Policy Composition Analysis",
        "",
        f"Analyzed laws: **{report['laws_count']}** | Findings: **{len(report['findings'])}**",
        "",
        "## Diagnostics & Conflicts",
        "",
    ]
    if report["findings"]:
        for f in report["findings"]:
            lines.append(f"- **`{f['kind']}`** (`{f['target']}`, laws {', '.join(f['law_ids'])}): {f['message']}")
    else:
        lines.append("- No conflicts, shadowing, or redundancies detected.")

    lines += ["", "## Effective Tool Policies", ""]
    if report["effective_tools"]:
        lines += [
            "| Target | Verdict | Requirements | Time Windows | Budgets | Always Deny? | Laws |",
            "|---|---|---|---|---|---|---|",
        ]
        for tgt, info in report["effective_tools"].items():
            reqs = ", ".join(info["requirements"]) or "none"
            if info["tightest_step_up_within_s"] is not None:
                reqs += f" (step-up <= {info['tightest_step_up_within_s']}s)"
            wins = ", ".join(
                f"{tz}:{'EMPTY' if w['unreachable_always_deny'] else w['intervals']}"
                for tz, w in info["time_windows"].items()
            ) or "-"
            buds = ", ".join(
                f"{b['window']}:" + "/".join(
                    p for p in (
                        f"{b['max_calls']} calls" if "max_calls" in b else "",
                        f"{b.get('currency', '')} {b['max_amount']:g}".strip() if "max_amount" in b else "",
                    ) if p
                )
                for b in info["budgets"].values()
            ) or "-"
            lines.append(
                f"| `{tgt}` | {info['verdict']} | {reqs} | {wins} | {buds} "
                f"| {'yes' if info['unreachable_always_deny'] else 'no'} | {', '.join(info['law_ids'])} |"
            )
    else:
        lines.append("- None")

    lines += ["", "## Effective Data Policies", ""]
    if report["effective_data"]:
        lines += [
            "| Entity | Verdict | Effective Scopes | Always Deny? | Laws |",
            "|---|---|---|---|---|",
        ]
        for ent, info in report["effective_data"].items():
            lines.append(
                f"| `{ent}` | {info['verdict']} | {', '.join(info['effective_scopes'])} "
                f"| {'yes' if info['unreachable_always_deny'] else 'no'} | {', '.join(info['law_ids'])} |"
            )
    else:
        lines.append("- None")

    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    from parser.export_openshell import _load

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=Path, help="signed laws.json, or a text/Markdown policy file")
    ap.add_argument("--format", choices=("json", "md"), default="md", help="output format (default: md)")
    ap.add_argument("-o", "--out", type=Path, help="output file (default: stdout)")
    a = ap.parse_args(argv)
    report = analyze_laws(_load(a.source))
    out = (json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
           if a.format == "json" else format_analysis_markdown(report))
    if a.out:
        a.out.write_text(out, encoding="utf-8")
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
