"""Export compiled rules as an OpenShell-shaped declarative sandbox YAML (sample.md Policy H).

Stdlib-only YAML emitter: deterministic, every string double-quoted, so the output loads the same in any
YAML 1.1/1.2 parser. The file is a declarative view for review and for sandboxes; enforcer/engine.py
remains the runtime authority. Each entry keeps its law_id and the original law text (nl).

    python -m parser.export_openshell <laws.json | policy.md> [-o out.yaml]
"""
from __future__ import annotations

import argparse
import math
import os
import posixpath
import sys
from pathlib import Path

from parser.schema import ActionRule, DataRule, Rule, _norm_host_entry

# Mirrors enforcer/engine.py (parser/ must not import enforcer/ at module level); a test keeps them equal.
INTERNAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
INTERNAL_HOST_SUFFIXES = (".internal", ".internal.example", ".local")

GATES = {"human_approval": "require_human", "step_up_auth": "require_step_up",
         "approval_flag": "require_approval_flag", "review_before_enable": "require_review_before_enable"}
OUTBOUND = ("all_outbound", "target_agent")
ANY_TOOL = "*"


def _q(s: str) -> str:
    """YAML double-quoted scalar. Escape quotes, backslashes and anything YAML may not print."""
    esc = lambda ch: ("\\" + ch if ch in '"\\' else ch if (ch.isprintable() and ch not in "\u2028\u2029\ufeff")
                      else f"\\u{ord(ch):04x}" if ord(ch) < 0x10000 else f"\\U{ord(ch):08x}")
    return '"' + "".join(esc(ch) for ch in s) + '"'


def _scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int) or (isinstance(v, float) and math.isfinite(v)):
        return repr(v) if isinstance(v, float) else str(v)
    if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
        return "[" + ", ".join(_q(x) for x in v) + "]"
    return _q(str(v))


def _dump(obj, indent: int = 0) -> list[str]:
    pad, lines = "  " * indent, []
    for k, v in obj.items():
        if isinstance(v, dict):
            lines += [f"{pad}{k}:", *_dump(v, indent + 1)]
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            lines.append(f"{pad}{k}:")
            for item in v:
                sub = _dump(item, indent + 2)
                lines += [f"{pad}  - {sub[0].lstrip()}", *sub[1:]]
        else:
            lines.append(f"{pad}{k}: {_scalar(v)}")
    return lines


def _budget_dict(b) -> dict:
    p = (("max_calls", b.max_calls), ("max_amount", b.max_amount), ("window", b.window),
         *((("amount_field", b.amount_field), ("currency", b.currency)) if b.max_amount is not None else ()))
    return {k: v for k, v in p if v is not None}


def _entry(r: Rule) -> dict:
    if isinstance(r, ActionRule):
        opts = (("tool", r.tool or ANY_TOOL), ("categories", list(r.categories) or None), ("within_s", r.within_s),
                ("budget", _budget_dict(r.budget) if r.budget is not None else None),
                ("path_prefixes", list(r.path_prefixes) or None), ("host_allowlist", list(r.host_allowlist) or None))
    else:
        opts = (("entities", list(r.entities)), ("custom_value", r.custom_value),
                ("categories", list(r.categories) or None))
    e = {"law_id": r.id, **{k: v for k, v in opts if v is not None}, "scope": r.scope}
    e |= {"target": r.target} if r.target is not None else {}
    e |= ({"allowed_hours": list(r.allowed_hours), "tz": r.tz, "assumed": r.assumed}
          if r.allowed_hours is not None else {})
    return e | {"verdict": r.verdict, "nl": r.nl}


def _intersect_host_allowlists(host_lists: list[list[str]]) -> list[str]:
    acc: dict[str, set[str | int]] | None = None
    for items in host_lists:
        cur: dict[str, set[str | int]] = {}
        for s in (_norm_host_entry(x) for x in items):
            h, p = (s[1:].split("]:", 1) if s.startswith("[") and "]:" in s
                    else s.split(":", 1) if s.count(":") == 1 else (s.strip("[]"), ""))
            cur.setdefault(h, set()).add("default" if not p else "*" if p == "*" else int(p))
        if acc is None:
            acc = cur
            continue
        def _pm(a, b):
            if a == "*" or (a == "default" and b in (80, 443)):
                return b
            return a if b in ("*", a) or (b == "default" and a in (80, 443)) else None
        acc = {h: ms for h in acc.keys() & cur.keys()
               if (ms := {m for a in acc[h] for b in cur[h] if (m := _pm(a, b)) is not None})}
    return sorted(
        h if p == "default" else f"[{h}]:{p}" if ":" in h else f"{h}:{p}"
        for h, ps in (acc or {}).items() for p in ps
    )


def _under(a: str, b: str) -> bool:
    return a == b or (b == "/" and a.startswith("/")) or a.startswith(b + "/")


def _intersect_path_prefixes(prefix_lists: list[list[str]]) -> list[str]:
    acc: list[str] | None = None
    for items in prefix_lists:
        cur = [posixpath.normpath(p) for p in items]
        acc = cur if acc is None else (
            [a for a in acc if any(_under(a, b) for b in cur)]
            + [b for b in cur if any(_under(b, a) for a in acc)]
        )
    return sorted({p for p in (acc or ()) if not any(q != p and _under(p, q) for q in acc)})


def build(rules: list[Rule]) -> dict:
    """Project rules orthogonally into every applicable sandbox section."""
    approvals = {name: [] for name in GATES.values()} | {"escalate_tools": []}
    deny, windows, budgets, egress, fs_write, guards = [], [], [], [], [], []
    code_scan_rules, session_revoke_rules = [], []
    hits_map = lambda r: [sec for cond, sec in (  # noqa: E731
        (r.require in GATES, approvals.get(GATES.get(r.require))),
        (r.require == "code_scan", code_scan_rules), (r.require == "session_revoke", session_revoke_rules),
        (r.budget is not None, budgets), (bool(r.path_prefixes), fs_write), (bool(r.host_allowlist), egress),
    ) if cond]
    for r in rules:
        e = _entry(r)
        if isinstance(r, DataRule):
            guards.append(e)
            continue
        hits = hits_map(r)
        if r.require == "time_window" and hits:
            hits.append(windows)
        if not hits:
            hits.append(egress if (r.scope in OUTBOUND or r.tool in ("external_api", "external_apis"))
                        else approvals["escalate_tools"] if r.verdict == "escalate"
                        else windows if r.require == "time_window" else deny)
        for sec in hits:
            sec.append(e)
    blanket = any(e["tool"] in (ANY_TOOL, "external_api", "external_apis") and "allowed_hours" not in e
                  and not ({"categories", "budget", "host_allowlist", "target"} & e.keys())
                  and e.get("scope") != "target_agent" and e["verdict"] == "deny" for e in egress)
    host_rules = [r for r in rules if isinstance(r, ActionRule) and r.host_allowlist]
    is_cond = lambda r: r.require != "none" or r.allowed_hours is not None or r.budget is not None  # noqa: E731
    uncond = [r.host_allowlist for r in host_rules if not is_cond(r)]
    raw_cond = sorted({h for r in host_rules if is_cond(r) for h in r.host_allowlist})
    allow_hosts = _intersect_host_allowlists(uncond or [r.host_allowlist for r in host_rules]) if host_rules else []
    cond_hosts = (sorted({x for h in raw_cond for x in _intersect_host_allowlists([allow_hosts, [h]])})
                  if uncond else raw_cond)
    gated_ext = any(isinstance(r, ActionRule) and r.require in GATES and r.tool in ("external_api", "external_apis")
                    and r.verdict == "deny" for r in rules)
    egress_doc = {
        "default": ("escalate" if egress and all(e["verdict"] == "escalate" for e in egress) else "deny_external"
                    if blanket else "deny" if host_rules else "deny_without_approval" if gated_ext else "allow"),
        "internal_hosts": sorted(INTERNAL_HOSTS) + [f"*{s}" for s in INTERNAL_HOST_SUFFIXES],
        "rules": egress, **({"allow_hosts": allow_hosts} if host_rules else {}),
        **({"conditional_allow_hosts": cond_hosts} if cond_hosts else {})}
    sandbox = {"credentials": {"provider_keys_in_agent": False}, "approvals": approvals,
               "tools": {"deny": deny, "time_windows": windows, "budgets": budgets},
               "egress": egress_doc, "data_guards": guards}
    if fs_write:
        fs_all = [r for r in rules if isinstance(r, ActionRule) and r.path_prefixes]
        ap = _intersect_path_prefixes(
            [r.path_prefixes for r in fs_all if not is_cond(r)] or [r.path_prefixes for r in fs_all])
        sandbox["filesystem"] = {"write": {
            "default": "escalate" if all(e["verdict"] == "escalate" for e in fs_write) else "deny",
            "allow_prefixes": ap, "rules": fs_write}}
    if code_scan_rules:
        sandbox["code_scan"] = {
            "required": True, "rules": code_scan_rules,
            "on_failure": "deny" if any(e["verdict"] == "deny" for e in code_scan_rules) else "escalate"}
    if session_revoke_rules:
        delays = [e["within_s"] for e in session_revoke_rules if e.get("within_s") is not None]
        sandbox["session_lifecycle"] = {"revoke_on_end": True, "max_revoke_delay_s": min(delays) if delays else None,
                                        "rules": session_revoke_rules}
    return {"sandbox": sandbox}


def to_openshell_yaml(rules: list[Rule]) -> str:
    head = ["# OpenShell-shaped sandbox policy, compiled by policy-compiler (deterministic).",
            "# allowed_hours = the window when the action IS allowed. The runtime enforcer is authoritative.",
            f"# laws: {len(rules)}"]
    return "\n".join(head + _dump(build(rules))) + "\n"


def _load(path: Path) -> list[Rule]:
    if path.suffix == ".json":  # signed store: verify before export, fail closed
        from enforcer.store import LawStore
        key = os.environ.get("ENFORCER_HMAC_KEY", "")
        if not key:
            sys.exit("ENFORCER_HMAC_KEY is not set: cannot verify the signed law file")
        return LawStore(path, key.encode()).load()
    from parser import rule_based
    from parser.infer import parse_hybrid
    rules = []
    for law in rule_based.split_laws(path.read_text(encoding="utf-8")):
        res, _ = parse_hybrid(law)
        if res.rejected:
            print(f"skipped ({res.rejected.reason}): {law[:80]!r}", file=sys.stderr)
            continue
        for r in res.rules:
            rules.append(r.model_copy(update={"id": f"L-{len(rules) + 1:03d}"}) if r.id == "auto" else r)
    return rules


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=Path, help="signed laws.json, or a text/Markdown policy file")
    ap.add_argument("-o", "--out", type=Path, help="output file (default: stdout)")
    a = ap.parse_args(argv)
    text = to_openshell_yaml(_load(a.source))
    a.out.write_text(text, encoding="utf-8") if a.out else sys.stdout.write(text)


if __name__ == "__main__":
    main()
