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


def _escape_yaml_char(ch: str) -> str:
    if ch in '"\\':
        return "\\" + ch
    if ch.isprintable() and ch not in "\u2028\u2029\ufeff":
        return ch
    code = ord(ch)
    return f"\\u{code:04x}" if code < 0x10000 else f"\\U{code:08x}"


def _q(s: str) -> str:
    """YAML double-quoted scalar. Escape quotes, backslashes and anything YAML may not print."""
    return '"' + "".join(_escape_yaml_char(ch) for ch in s) + '"'


_READ_PATH_TOKENS = frozenset({
    "cat", "check", "describe", "dir", "doc", "docs", "document", "file", "files", "find",
    "get", "head", "inspect", "list", "lookup", "ls", "open", "read", "record",
    "records", "search", "show", "stat", "tail", "text", "view",
})
_WRITE_EXEC_PATH_TOKENS = frozenset({
    "append", "bash", "chmod", "chown", "copy", "cp", "create", "delete", "dump",
    "edit", "eval", "exec", "export", "mkdir", "modify", "move", "mutate", "mv",
    "overwrite", "patch", "persist", "put", "remove", "rm", "run", "save", "script",
    "set", "shell", "touch", "unlink", "update", "write",
})


def _format_float(v: float) -> str:
    """Format finite floats so YAML 1.1 (PyYAML) and 1.2 both parse them as float, never str."""
    s = repr(v)
    if "e" in s or "E" in s:
        sep = "e" if "e" in s else "E"
        mant, exp = s.split(sep, 1)
        if "." not in mant:
            mant = mant + ".0"
        return f"{mant}e{exp}"
    return s


def _scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and math.isfinite(v):
        return _format_float(v)
    if isinstance(v, int):
        return str(v)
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


def _port_match(a: str | int, b: str | int) -> str | int | None:
    if a == "*" or (a == "default" and b in (80, 443)):
        return b
    if b in ("*", a) or (b == "default" and a in (80, 443)):
        return a
    return None


def _intersect_host_allowlists(host_lists: list[list[str]]) -> list[str]:
    acc: dict[str, set[str | int]] | None = None
    for items in host_lists:
        cur: dict[str, set[str | int]] = {}
        for raw in items:
            s = _norm_host_entry(raw)
            if s.startswith("[") and "]:" in s:
                h, p = s[1:].split("]:", 1)
            elif s.count(":") == 1:
                h, p = s.split(":", 1)
            else:
                h, p = s.strip("[]"), ""
            port_key: str | int = "default" if not p else "*" if p == "*" else int(p)
            cur.setdefault(h, set()).add(port_key)
        if acc is None:
            acc = cur
            continue
        next_acc: dict[str, set[str | int]] = {}
        for h in acc.keys() & cur.keys():
            matched: set[str | int] = set()
            for a in acc[h]:
                for b in cur[h]:
                    port = _port_match(a, b)
                    if port is not None:
                        matched.add(port)
            if matched:
                next_acc[h] = matched
        acc = next_acc
    return sorted(
        h if p == "default" else f"[{h}]:{p}" if ":" in h else f"{h}:{p}"
        for h, ps in (acc or {}).items()
        for p in ps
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


def _is_conditional(r: ActionRule) -> bool:
    return r.require != "none" or r.allowed_hours is not None or r.budget is not None


def _cond_key(r: ActionRule) -> tuple:
    budget_key = tuple(sorted(_budget_dict(r.budget).items())) if r.budget is not None else ()
    return (r.require, r.allowed_hours, r.tz, budget_key)


def _is_read_path_rule(r: ActionRule) -> bool:
    if not r.tool:
        return False
    toks = {t for t in r.tool.lower().replace("-", "_").split("_") if t}
    return bool(toks) and toks <= _READ_PATH_TOKENS and not (toks & _WRITE_EXEC_PATH_TOKENS)


def _conditional_constraint(r: ActionRule, items: list[str], key: str = "allow_hosts") -> dict:
    entry: dict = {"law_id": r.id, key: list(items)}
    if r.require != "none":
        entry["require"] = r.require
    if r.allowed_hours is not None:
        entry["allowed_hours"] = list(r.allowed_hours)
        entry["tz"] = r.tz
    if r.budget is not None:
        entry["budget"] = _budget_dict(r.budget)
    return entry


def _target_sections(
    r: ActionRule,
    approvals: dict[str, list],
    code_scan_rules: list,
    session_revoke_rules: list,
    budgets: list,
    fs_write: list,
    fs_read: list,
    egress: list,
) -> list[list]:
    hits: list[list] = []
    gate = GATES.get(r.require)
    if gate is not None:
        hits.append(approvals[gate])
    if r.require == "code_scan":
        hits.append(code_scan_rules)
    if r.require == "session_revoke":
        hits.append(session_revoke_rules)
    if r.budget is not None:
        hits.append(budgets)
    if r.path_prefixes:
        hits.append(fs_read if _is_read_path_rule(r) else fs_write)
    if r.host_allowlist:
        hits.append(egress)
    return hits


def _resolve_egress_allowlists(
    host_rules: list[ActionRule],
) -> tuple[list[str], list[str], list[dict], list[dict]]:
    """Compute sound unconditional/conditional host allowlists and explicit conflict markers."""
    if not host_rules:
        return [], [], [], []
    uncond = [r.host_allowlist for r in host_rules if not _is_conditional(r)]
    cond_rules = [r for r in host_rules if _is_conditional(r)]
    if not cond_rules:
        return _intersect_host_allowlists(uncond), [], [], []

    # Under deny-overrides conjunction, any active conditional host rule gates all egress.
    allow_hosts: list[str] = []
    cond_hosts = _intersect_host_allowlists([r.host_allowlist for r in host_rules])
    constraints: list[dict] = []
    conflicts: list[dict] = []

    if not uncond:
        constraints = [_conditional_constraint(r, list(r.host_allowlist)) for r in cond_rules]
        groups: dict[tuple, list[ActionRule]] = {}
        for r in cond_rules:
            groups.setdefault(_cond_key(r), []).append(r)
        for grp in groups.values():
            if len(grp) >= 2 and not _intersect_host_allowlists([r.host_allowlist for r in grp]):
                conflicts.append({
                    "law_ids": [r.id for r in grp],
                    "hosts": sorted({h for r in grp for h in r.host_allowlist}),
                    "reason": "unsatisfiable: empty intersection across conditional host_allowlist rules",
                })
        if len(cond_rules) >= 2 and not cond_hosts and not conflicts:
            conflicts.append({
                "law_ids": [r.id for r in cond_rules],
                "hosts": sorted({h for r in cond_rules for h in r.host_allowlist}),
                "reason": "unsatisfiable: empty joint intersection across conditional host_allowlist rules",
            })
        return allow_hosts, cond_hosts, constraints, conflicts

    uncond_inter = _intersect_host_allowlists(uncond)
    satisfiable: list[tuple[ActionRule, list[str]]] = []
    for r in cond_rules:
        r_inter = _intersect_host_allowlists([uncond_inter, r.host_allowlist])
        constraints.append(_conditional_constraint(r, r_inter))
        if not r_inter:
            conflicts.append({
                "law_ids": [r.id],
                "hosts": list(r.host_allowlist),
                "reason": "unsatisfiable: empty intersection with unconditional host_allowlist",
            })
        else:
            satisfiable.append((r, r_inter))
    groups_sat: dict[tuple, list[tuple[ActionRule, list[str]]]] = {}
    for pair in satisfiable:
        groups_sat.setdefault(_cond_key(pair[0]), []).append(pair)
    for grp in groups_sat.values():
        grp_inter = _intersect_host_allowlists([ri for _, ri in grp])
        if len(grp) >= 2 and not grp_inter:
            conflicts.append({
                "law_ids": [r.id for r, _ in grp],
                "hosts": sorted({h for _, ri in grp for h in ri}),
                "reason": "unsatisfiable: empty intersection across conditional host_allowlist rules",
            })
    if len(satisfiable) >= 2 and not _intersect_host_allowlists([ri for _, ri in satisfiable]) and not conflicts:
        conflicts.append({
            "law_ids": [r.id for r, _ in satisfiable],
            "hosts": sorted({h for _, ri in satisfiable for h in ri}),
            "reason": "unsatisfiable: empty joint intersection across conditional host_allowlist rules",
        })
    return allow_hosts, cond_hosts, constraints, conflicts


def _resolve_path_prefixes(
    fs_rules: list[ActionRule],
) -> tuple[list[str], list[str], list[dict], list[dict]]:
    """Compute sound unconditional/conditional path prefixes and conflict markers."""
    if not fs_rules:
        return [], [], [], []
    uncond = [r.path_prefixes for r in fs_rules if not _is_conditional(r)]
    cond_rules = [r for r in fs_rules if _is_conditional(r)]
    if not cond_rules:
        return _intersect_path_prefixes(uncond), [], [], []

    allow_prefixes: list[str] = []
    cond_prefixes = _intersect_path_prefixes([r.path_prefixes for r in fs_rules])
    constraints: list[dict] = []
    conflicts: list[dict] = []

    if not uncond:
        constraints = [_conditional_constraint(r, list(r.path_prefixes), "allow_prefixes") for r in cond_rules]
        if len(cond_rules) >= 2 and not cond_prefixes:
            conflicts.append({
                "law_ids": [r.id for r in cond_rules],
                "prefixes": sorted({p for r in cond_rules for p in r.path_prefixes}),
                "reason": "unsatisfiable: empty joint intersection across conditional path_prefixes rules",
            })
        return allow_prefixes, cond_prefixes, constraints, conflicts

    uncond_inter = _intersect_path_prefixes(uncond)
    for r in cond_rules:
        r_inter = _intersect_path_prefixes([uncond_inter, r.path_prefixes])
        constraints.append(_conditional_constraint(r, r_inter, "allow_prefixes"))
        if not r_inter:
            conflicts.append({
                "law_ids": [r.id],
                "prefixes": list(r.path_prefixes),
                "reason": "unsatisfiable: empty intersection with unconditional path_prefixes",
            })
    if len(cond_rules) >= 2 and not cond_prefixes and not conflicts:
        conflicts.append({
            "law_ids": [r.id for r in cond_rules],
            "prefixes": sorted({p for r in cond_rules for p in r.path_prefixes}),
            "reason": "unsatisfiable: empty joint intersection across conditional path_prefixes rules",
        })
    return allow_prefixes, cond_prefixes, constraints, conflicts


def _build_fs_section(fs_rules: list[ActionRule], fs_entries: list[dict]) -> dict:
    allow_prefixes, cond_prefixes, cond_constraints, conflicts = _resolve_path_prefixes(fs_rules)
    sec: dict = {
        "default": "escalate" if all(e["verdict"] == "escalate" for e in fs_entries) else "deny",
        "allow_prefixes": allow_prefixes,
        "rules": fs_entries,
    }
    if cond_prefixes:
        sec["conditional_allow_prefixes"] = cond_prefixes
    if cond_constraints:
        sec["conditional_constraints"] = cond_constraints
    if conflicts:
        sec["path_conflicts"] = conflicts
    return sec


def build(rules: list[Rule]) -> dict:
    """Project rules orthogonally into every applicable sandbox section."""
    approvals = {name: [] for name in GATES.values()} | {"escalate_tools": []}
    deny, windows, budgets, egress, fs_write, fs_read, guards = [], [], [], [], [], [], []
    code_scan_rules, session_revoke_rules = [], []
    for r in rules:
        e = _entry(r)
        if isinstance(r, DataRule):
            guards.append(e)
            continue
        hits = _target_sections(
            r, approvals, code_scan_rules, session_revoke_rules, budgets, fs_write, fs_read, egress
        )
        if r.require == "time_window" and hits:
            hits.append(windows)
        if not hits:
            if r.scope in OUTBOUND or r.tool in ("external_api", "external_apis"):
                hits.append(egress)
            elif r.verdict == "escalate":
                hits.append(approvals["escalate_tools"])
            elif r.require == "time_window":
                hits.append(windows)
            else:
                hits.append(deny)
        for sec in hits:
            sec.append(e)
    blanket = any(
        e["tool"] in (ANY_TOOL, "external_api", "external_apis")
        and "allowed_hours" not in e
        and not ({"categories", "budget", "host_allowlist", "target"} & e.keys())
        and e.get("scope") != "target_agent"
        and e["verdict"] == "deny"
        for e in egress
    )
    host_rules = [r for r in rules if isinstance(r, ActionRule) and r.host_allowlist]
    allow_hosts, cond_hosts, conditional_constraints, egress_conflicts = _resolve_egress_allowlists(host_rules)
    gated_ext = any(
        isinstance(r, ActionRule)
        and r.require in GATES
        and r.tool in ("external_api", "external_apis")
        and r.verdict == "deny"
        for r in rules
    )
    if egress and all(e["verdict"] == "escalate" for e in egress):
        egress_default = "escalate"
    elif blanket:
        egress_default = "deny_external"
    elif host_rules:
        egress_default = "deny"
    elif gated_ext:
        egress_default = "deny_without_approval"
    else:
        egress_default = "allow"
    egress_doc: dict = {
        "default": egress_default,
        "internal_hosts": sorted(INTERNAL_HOSTS) + [f"*{s}" for s in INTERNAL_HOST_SUFFIXES],
        "rules": egress,
    }
    if host_rules:
        egress_doc["allow_hosts"] = allow_hosts
    if cond_hosts:
        egress_doc["conditional_allow_hosts"] = cond_hosts
    if conditional_constraints:
        egress_doc["conditional_constraints"] = conditional_constraints
    if egress_conflicts:
        egress_doc["egress_conflicts"] = egress_conflicts
    sandbox = {
        "credentials": {"provider_keys_in_agent": False},
        "approvals": approvals,
        "tools": {"deny": deny, "time_windows": windows, "budgets": budgets},
        "egress": egress_doc,
        "data_guards": guards,
    }
    fs_doc: dict = {}
    if fs_write:
        fs_write_rules = [
            r for r in rules if isinstance(r, ActionRule) and r.path_prefixes and not _is_read_path_rule(r)
        ]
        fs_doc["write"] = _build_fs_section(fs_write_rules, fs_write)
    if fs_read:
        fs_read_rules = [
            r for r in rules if isinstance(r, ActionRule) and r.path_prefixes and _is_read_path_rule(r)
        ]
        fs_doc["read"] = _build_fs_section(fs_read_rules, fs_read)
    if fs_doc:
        sandbox["filesystem"] = fs_doc
    if code_scan_rules:
        sandbox["code_scan"] = {
            "required": True,
            "rules": code_scan_rules,
            "on_failure": "deny" if any(e["verdict"] == "deny" for e in code_scan_rules) else "escalate",
        }
    if session_revoke_rules:
        delays = [e["within_s"] for e in session_revoke_rules if e.get("within_s") is not None]
        sandbox["session_lifecycle"] = {
            "revoke_on_end": True,
            "max_revoke_delay_s": min(delays) if delays else None,
            "rules": session_revoke_rules,
        }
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
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
