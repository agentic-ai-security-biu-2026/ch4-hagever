"""Export compiled rules as an asago-style OWASP LLM Top 10 / NIST AI RMF risk landscape.

Stdlib-only and deterministic: maps each DataRule/ActionRule to OWASP LLM (2025) risks,
NIST AI RMF functions, runtime enforcement hooks, and verifiable pytest proof prefixes.

    python -m parser.export_risk_map <laws.json | policy.md> [--format json|md] [-o out]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from parser.readback import readback
from parser.schema import ActionRule, DataRule, Rule

OWASP_ORDER = (
    "LLM01: Prompt Injection",
    "LLM02: Sensitive Information Disclosure",
    "LLM03: Supply Chain",
    "LLM06: Excessive Agency",
    "LLM10: Unbounded Consumption",
)
NIST_ORDER = ("GOVERN 1.2", "MAP 5.1", "MEASURE 2.5", "MANAGE 2.2")
HOOK_ORDER = (
    "enforcer.engine",
    "enforcer.detectors",
    "enforcer.window",
    "enforcer.registry",
    "enforcer.budgets",
    "enforcer.warrants",
)
OUTBOUND_SCOPES = ("all_outbound", "target_agent")


def _test_prefix(law_id: str) -> str:
    """Match enforcer/testgen.py's generated test function prefix (`test_<ID>_*`)."""
    tok = re.sub(r"[^A-Za-z0-9]+", "", law_id or "auto") or "rule"
    return f"test_{tok}_*"


def _classify(r: Rule) -> tuple[list[str], list[str], list[str]]:
    owasp: set[str] = set()
    nist: set[str] = {"GOVERN 1.2", "MANAGE 2.2"}
    hooks: set[str] = {"enforcer.engine"}

    if isinstance(r, DataRule):
        owasp.add("LLM02: Sensitive Information Disclosure")
        if r.scope in OUTBOUND_SCOPES:
            owasp.add("LLM01: Prompt Injection")
            hooks.add("enforcer.window")
        nist.update(("MAP 5.1", "MEASURE 2.5"))
        hooks.add("enforcer.detectors")
        if r.categories:
            hooks.add("enforcer.registry")
    else:
        owasp.add("LLM06: Excessive Agency")
        if r.require == "review_before_enable":
            owasp.add("LLM03: Supply Chain")
            nist.add("MAP 5.1")
            hooks.add("enforcer.registry")
        if r.budget is not None:
            owasp.add("LLM10: Unbounded Consumption")
            nist.add("MEASURE 2.5")
            hooks.add("enforcer.budgets")
        if r.categories:
            nist.add("MAP 5.1")
            hooks.add("enforcer.registry")
        if r.allowed_hours is not None:
            nist.add("MEASURE 2.5")
        if r.verdict == "escalate":
            hooks.add("enforcer.warrants")

    return (
        [c for c in OWASP_ORDER if c in owasp],
        [c for c in NIST_ORDER if c in nist],
        [h for h in HOOK_ORDER if h in hooks],
    )


def build_risk_map(rules: list[Rule]) -> dict:
    """Build deterministic risk-landscape mapping for a list of compiled rules."""
    entries = []
    owasp_counts: dict[str, int] = {}
    nist_counts: dict[str, int] = {}
    type_counts = {"action": 0, "data": 0}

    for r in rules:
        owasp, nist, hooks = _classify(r)
        for o in owasp:
            owasp_counts[o] = owasp_counts.get(o, 0) + 1
        for n in nist:
            nist_counts[n] = nist_counts.get(n, 0) + 1
        type_counts[r.type] = type_counts.get(r.type, 0) + 1
        entries.append({
            "law_id": r.id,
            "type": r.type,
            "verdict": r.verdict,
            "readback": readback(r),
            "nl": r.nl,
            "owasp_llm": owasp,
            "nist_ai_rmf": nist,
            "enforcement_hooks": hooks,
            "test_proof": _test_prefix(r.id),
        })

    return {
        "schema": "agentlaw-risk-map/v1",
        "laws_count": len(entries),
        "summary": {
            "by_owasp_llm": {k: owasp_counts[k] for k in OWASP_ORDER if k in owasp_counts},
            "by_nist_ai_rmf": {k: nist_counts[k] for k in NIST_ORDER if k in nist_counts},
            "by_type": type_counts,
        },
        "entries": entries,
    }


def to_risk_map_json(rules: list[Rule]) -> str:
    return json.dumps(build_risk_map(rules), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _md_cell(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def to_risk_map_markdown(rules: list[Rule]) -> str:
    data = build_risk_map(rules)
    lines = [
        "# Policy Risk Landscape (OWASP LLM Top 10 / NIST AI RMF)",
        "",
        f"Compiled laws mapped: **{data['laws_count']}** "
        f"({data['summary']['by_type']['data']} data, {data['summary']['by_type']['action']} action).",
        "",
        "## OWASP LLM Top 10 (2025) Coverage",
        "",
    ]
    if data["summary"]["by_owasp_llm"]:
        for cat, count in data["summary"]["by_owasp_llm"].items():
            lines.append(f"- **{cat}**: {count} rule{'s' if count != 1 else ''}")
    else:
        lines.append("- None")

    lines += [
        "",
        "## Rule-to-Control Traceability",
        "",
        "| Law ID | Type | Verdict | OWASP LLM | NIST AI RMF | Enforcement Hooks | Test Proof | Read-back |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in data["entries"]:
        lines.append(
            f"| {_md_cell(e['law_id'])} | {e['type']} | {e['verdict']} "
            f"| {_md_cell(', '.join(e['owasp_llm']))} "
            f"| {_md_cell(', '.join(e['nist_ai_rmf']))} "
            f"| {_md_cell(', '.join(e['enforcement_hooks']))} "
            f"| `{_md_cell(e['test_proof'])}` "
            f"| {_md_cell(e['readback'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    from parser.export_openshell import _load

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=Path, help="signed laws.json, or a text/Markdown policy file")
    ap.add_argument("--format", choices=("json", "md"), default="md", help="output format (default: md)")
    ap.add_argument("-o", "--out", type=Path, help="output file (default: stdout)")
    a = ap.parse_args(argv)
    rules = _load(a.source)
    out = to_risk_map_json(rules) if a.format == "json" else to_risk_map_markdown(rules)
    if a.out:
        a.out.write_text(out, encoding="utf-8")
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
