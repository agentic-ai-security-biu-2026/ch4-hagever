"""Export compiled rules as an OpenShell-shaped declarative sandbox YAML (sample.md Policy H).

Stdlib-only YAML emitter: deterministic, every string double-quoted, so the output loads the same in any
YAML 1.1/1.2 parser. The file is a declarative view for review and for sandboxes; enforcer/engine.py
remains the runtime authority. Each entry keeps its law_id and the original law text (nl).

    python -m parser.export_openshell <state folder | policy.md> [-o out.yaml]
"""
from __future__ import annotations

import argparse
import json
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

# Single source of truth shared with enforcer/engine.py (loaded from JSON to avoid importing enforcer/).
_ENFORCER_TABLES_PATH = Path(__file__).resolve().parent.parent / "enforcer" / "data" / "enforcer_tables.json"
_ENFORCER_FS = json.loads(_ENFORCER_TABLES_PATH.read_text(encoding="utf-8"))["engine"]["frozensets"]
_READ_PATH_TOKENS = frozenset(_ENFORCER_FS["_PURE_READ_TOKENS"])
_WRITE_EXEC_PATH_TOKENS = frozenset(_ENFORCER_FS["_WRITE_EXEC_TOKENS"])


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
                ("path_prefixes", list(r.path_prefixes) or None), ("host_allowlist", list(r.host_allowlist) or None),
                ("except_tools", list(r.except_tools) or None), ("denied_hosts", list(r.denied_hosts) or None))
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


def _parse_host_entry(raw: str) -> tuple[str, str | int]:
    s = _norm_host_entry(raw)
    if s.startswith("[") and "]:" in s:
        h, p = s[1:].split("]:", 1)
    elif s.count(":") == 1:
        h, p = s.split(":", 1)
    else:
        h, p = s.strip("[]"), ""
    port_key: str | int = "default" if not p else "*" if p == "*" else int(p)
    return h, port_key


def _format_host_port(host: str, port: str | int) -> str:
    base = f"[{host}]" if ":" in host else host
    return base if port == "default" else f"{base}:{port}"


def _intersect_port_sets(left: set[str | int], right: set[str | int]) -> set[str | int]:
    matched: set[str | int] = set()
    for a in left:
        for b in right:
            port = _port_match(a, b)
            if port is not None:
                matched.add(port)
    return matched


def _intersect_host_allowlists(host_lists: list[list[str]]) -> list[str]:
    acc: dict[str, set[str | int]] | None = None
    for items in host_lists:
        cur: dict[str, set[str | int]] = {}
        for raw in items:
            h, port_key = _parse_host_entry(raw)
            cur.setdefault(h, set()).add(port_key)
        if acc is None:
            acc = cur
            continue
        next_acc: dict[str, set[str | int]] = {}
        for h in acc.keys() & cur.keys():
            matched = _intersect_port_sets(acc[h], cur[h])
            if matched:
                next_acc[h] = matched
        acc = next_acc
    return sorted(_format_host_port(h, p) for h, ps in (acc or {}).items() for p in ps)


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
    if not r.path_prefixes or not r.tool:
        return False
    toks = {t for t in r.tool.lower().replace("-", "_").split("_") if t}
    return bool(toks) and toks <= _READ_PATH_TOKENS and not (toks & _WRITE_EXEC_PATH_TOKENS)


def _attach_optional(doc: dict, items: tuple[tuple[str, object], ...]) -> dict:
    for key, val in items:
        if val:
            doc[key] = val
    return doc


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
    r: ActionRule, approvals: dict[str, list], code_scan_rules: list, session_revoke_rules: list,
    budgets: list, fs_write: list, fs_read: list, egress: list,
) -> list[list]:
    gate = GATES.get(r.require)
    hits = [approvals[gate]] if gate is not None else []
    hits += [code_scan_rules] if r.require == "code_scan" else []
    hits += [session_revoke_rules] if r.require == "session_revoke" else []
    hits += [budgets] if r.budget is not None else []
    hits += [fs_read if _is_read_path_rule(r) else fs_write] if r.path_prefixes else []
    hits += [egress] if r.host_allowlist else []
    return hits


def _conflict(law_ids: list[str], key: str, items: list[str], reason: str) -> dict:
    return {"law_ids": law_ids, key: items, "reason": reason}


def _uncond_conflict(
    uncond_rules: list[ActionRule], inter: list[str], attr: str, key: str, reason: str,
) -> list[dict]:
    if len(uncond_rules) < 2 or inter:
        return []
    vals = sorted({item for r in uncond_rules for item in getattr(r, attr)})
    return [_conflict([r.id for r in uncond_rules], key, vals, reason)]


def _collect_group_conflicts(
    pairs: list[tuple[ActionRule, list[str]]], reason_same: str, reason_joint: str,
) -> list[dict]:
    groups: dict[tuple, list[tuple[ActionRule, list[str]]]] = {}
    for pair in pairs:
        groups.setdefault(_cond_key(pair[0]), []).append(pair)
    conflicts = [
        _conflict([r.id for r, _ in grp], "hosts", sorted({h for _, ri in grp for h in ri}), reason_same)
        for grp in groups.values()
        if len(grp) >= 2 and not _intersect_host_allowlists([ri for _, ri in grp])
    ]
    if len(pairs) >= 2 and not _intersect_host_allowlists([ri for _, ri in pairs]) and not conflicts:
        conflicts.append(_conflict(
            [r.id for r, _ in pairs], "hosts", sorted({h for _, ri in pairs for h in ri}), reason_joint,
        ))
    return conflicts


def _shared_items(items: list[str], always: list[str] | None, intersect_fn) -> list[str]:
    """The items of a conditional rule that the unconditional rules allow too. `always` is None without such rules."""
    return items if always is None else intersect_fn([always, items])


def _conflicts_with_always(shares: list[tuple[ActionRule, list[str]]], attr: str, conflict_key: str) -> list[dict]:
    """One marker for each conditional rule that shares no item with the unconditional rules."""
    reason = f"unsatisfiable: empty intersection with unconditional {attr}"
    return [_conflict([r.id], conflict_key, list(getattr(r, attr)), reason) for r, items in shares if not items]


def _joint_conflict(rules: list[ActionRule], attr: str, conflict_key: str, reason: str) -> dict:
    items = sorted({item for r in rules for item in getattr(r, attr)})
    return _conflict([r.id for r in rules], conflict_key, items, reason)


def _resolve_allowlist_rules(
    rules: list[ActionRule],
    attr: str,
    item_key: str,
    conflict_key: str,
    intersect_fn,
    group_by_cond: bool,
) -> tuple[list[str], list[str], list[dict], list[dict]]:
    if not rules:
        return [], [], [], []
    uncond = [r for r in rules if not _is_conditional(r)]
    cond = [r for r in rules if _is_conditional(r)]
    always = intersect_fn([getattr(r, attr) for r in uncond]) if uncond else None
    uncond_reason = f"unsatisfiable: empty intersection across unconditional {attr} rules"
    conflicts = _uncond_conflict(uncond, always, attr, conflict_key, uncond_reason) if uncond else []
    if not cond:
        return always, [], [], conflicts
    same_reason = f"unsatisfiable: empty intersection across conditional {attr} rules"
    joint_reason = f"unsatisfiable: empty joint intersection across conditional {attr} rules"
    # Under deny-overrides conjunction, any active conditional rule gates all access.
    cond_all = intersect_fn([getattr(r, attr) for r in rules])
    shares = [(r, _shared_items(list(getattr(r, attr)), always, intersect_fn)) for r in cond]
    constraints = [_conditional_constraint(r, items, item_key) for r, items in shares]
    satisfiable = [(r, items) for r, items in shares if always is None or items]
    conflicts += _conflicts_with_always(shares, attr, conflict_key) if uncond else []
    if group_by_cond:
        conflicts.extend(_collect_group_conflicts(satisfiable, same_reason, joint_reason))
    elif len(cond) >= 2 and not cond_all and not conflicts:
        conflicts.append(_joint_conflict(cond, attr, conflict_key, joint_reason))
    return [], cond_all, constraints, conflicts


def _resolve_egress_allowlists(
    host_rules: list[ActionRule],
) -> tuple[list[str], list[str], list[dict], list[dict]]:
    """Compute sound unconditional/conditional host allowlists and explicit conflict markers."""
    return _resolve_allowlist_rules(
        host_rules, "host_allowlist", "allow_hosts", "hosts", _intersect_host_allowlists, True,
    )


def _resolve_path_prefixes(
    fs_rules: list[ActionRule],
) -> tuple[list[str], list[str], list[dict], list[dict]]:
    """Compute sound unconditional/conditional path prefixes and conflict markers."""
    return _resolve_allowlist_rules(
        fs_rules, "path_prefixes", "allow_prefixes", "prefixes", _intersect_path_prefixes, False,
    )


def _build_fs_section(fs_rules: list[ActionRule], fs_entries: list[dict]) -> dict:
    allow_prefixes, cond_prefixes, cond_constraints, conflicts = _resolve_path_prefixes(fs_rules)
    sec: dict = {
        "default": "escalate" if all(e["verdict"] == "escalate" for e in fs_entries) else "deny",
        "allow_prefixes": allow_prefixes,
        "rules": fs_entries,
    }
    return _attach_optional(sec, (
        ("conditional_allow_prefixes", cond_prefixes),
        ("conditional_constraints", cond_constraints),
        ("path_conflicts", conflicts),
    ))


def _egress_default(rules: list[Rule], egress: list[dict], host_rules: list[ActionRule]) -> str:
    blanket = any(
        e["tool"] in (ANY_TOOL, "external_api", "external_apis")
        and "allowed_hours" not in e
        and not ({"categories", "budget", "host_allowlist", "target"} & e.keys())
        and e.get("scope") != "target_agent"
        and e["verdict"] == "deny"
        for e in egress
    )
    gated_ext = any(
        isinstance(r, ActionRule)
        and r.require in GATES
        and r.tool in ("external_api", "external_apis")
        and r.verdict == "deny"
        for r in rules
    )
    if blanket:
        return "deny_external"
    if host_rules and any(r.verdict == "deny" for r in host_rules):
        return "deny"
    if gated_ext:
        return "deny_without_approval"
    if egress and all(e["verdict"] == "escalate" for e in egress):
        return "escalate"
    if host_rules:
        return "deny"
    return "allow"


def _build_egress_doc(rules: list[Rule], egress: list[dict]) -> dict:
    host_rules = [r for r in rules if isinstance(r, ActionRule) and r.host_allowlist]
    allow_hosts, cond_hosts, conditional_constraints, egress_conflicts = _resolve_egress_allowlists(host_rules)
    egress_doc: dict = {"default": _egress_default(rules, egress, host_rules),
                        "internal_hosts": sorted(INTERNAL_HOSTS) + [f"*{s}" for s in INTERNAL_HOST_SUFFIXES],
                        "rules": egress}
    if host_rules:
        egress_doc["allow_hosts"] = allow_hosts
    return _attach_optional(egress_doc, (("conditional_allow_hosts", cond_hosts),
                                         ("conditional_constraints", conditional_constraints),
                                         ("egress_conflicts", egress_conflicts)))


def _build_allow_only(entries: list[dict]) -> dict:
    """Tools that survive every unconditional 'no other tool' law; laws with a requirement stay in rules only."""
    hard = [set(e["except_tools"]) for e in entries if not e["conditional"]]
    doc = {"tools": sorted(set.intersection(*hard))} if hard else {}
    return doc | {"rules": [{k: v for k, v in e.items() if k != "conditional"} for e in entries]}


def _build_filesystem_doc(rules: list[Rule], fs_write: list[dict], fs_read: list[dict]) -> dict:
    fs_doc: dict = {}
    for key, entries, want_read in (("write", fs_write, False), ("read", fs_read, True)):
        if entries:
            sub = [r for r in rules if isinstance(r, ActionRule) and r.path_prefixes
                   and _is_read_path_rule(r) is want_read]
            fs_doc[key] = _build_fs_section(sub, entries)
    return fs_doc


def _fallback_section(
    r: ActionRule,
    approvals: dict[str, list],
    egress: list,
    windows: list,
    deny: list,
) -> list:
    if r.scope in OUTBOUND or r.tool in ("external_api", "external_apis"):
        return egress
    if r.verdict == "escalate":
        return approvals["escalate_tools"]
    if r.require == "time_window":
        return windows
    return deny


def _build_code_scan_doc(entries: list[dict]) -> dict:
    if not entries:
        return {}
    on_failure = "deny" if any(e["verdict"] == "deny" for e in entries) else "escalate"
    return {"required": True, "rules": entries, "on_failure": on_failure}


def _build_session_doc(entries: list[dict]) -> dict:
    if not entries:
        return {}
    delays = [e["within_s"] for e in entries if e.get("within_s") is not None]
    return {"revoke_on_end": True, "max_revoke_delay_s": min(delays) if delays else None, "rules": entries}


def build(rules: list[Rule]) -> dict:
    """Project rules orthogonally into every applicable sandbox section."""
    approvals = {name: [] for name in GATES.values()} | {"escalate_tools": []}
    deny, windows, budgets, egress, fs_write, fs_read, guards = [], [], [], [], [], [], []
    code_scan_rules, session_revoke_rules, allow_only, deny_hosts = [], [], [], []
    for r in rules:
        e = _entry(r)
        if isinstance(r, DataRule):
            guards.append(e)
            continue
        hits = _target_sections(
            r, approvals, code_scan_rules, session_revoke_rules, budgets, fs_write, fs_read, egress
        )
        if r.denied_hosts:
            hits.append(deny_hosts)
        if r.except_tools:
            allow_only.append(e | {"conditional": _is_conditional(r) or r.verdict != "deny"})
        if r.require == "time_window" and hits:
            hits.append(windows)
        if not hits and not r.except_tools:
            hits.append(_fallback_section(r, approvals, egress, windows, deny))
        for sec in hits:
            sec.append(e)
    sandbox = {
        "credentials": {"provider_keys_in_agent": False},
        "approvals": approvals,
        "tools": _attach_optional({"deny": deny, "time_windows": windows, "budgets": budgets},
                                  (("allow_only", _build_allow_only(allow_only) if allow_only else {}),)),
        "egress": _attach_optional(_build_egress_doc(rules, egress),
                                   (("deny_hosts", sorted({h for e in deny_hosts for h in e["denied_hosts"]})),
                                    ("deny_host_rules", deny_hosts))),
        "data_guards": guards,
    }
    return {"sandbox": _attach_optional(sandbox, (
        ("filesystem", _build_filesystem_doc(rules, fs_write, fs_read)),
        ("code_scan", _build_code_scan_doc(code_scan_rules)),
        ("session_lifecycle", _build_session_doc(session_revoke_rules)),
    ))}


def to_openshell_yaml(rules: list[Rule]) -> str:
    head = ["# OpenShell-shaped sandbox policy, compiled by policy-compiler (deterministic).",
            "# allowed_hours = the window when the action IS allowed. The runtime enforcer is authoritative.",
            f"# laws: {len(rules)}"]
    return "\n".join(head + _dump(build(rules))) + "\n"


def _load(path: Path) -> list[Rule]:
    if path.is_dir():  # signed event log: verify before export, fail closed
        from enforcer.store import Laws, open_existing
        key, witness = os.environ.get("ENFORCER_HMAC_KEY", ""), os.environ.get("ENFORCER_WITNESS_PATH") or None
        if not key:
            sys.exit("ENFORCER_HMAC_KEY is not set: cannot verify the signed laws")
        return Laws(open_existing(path, key, witness)).load()
    from parser.clauses import split_laws
    from parser.infer import parse_hybrid
    rules = []
    for law in split_laws(path.read_text(encoding="utf-8")):
        res, _ = parse_hybrid(law)
        if res.rejected:
            print(f"skipped ({res.rejected.reason}): {law[:80]!r}", file=sys.stderr)
            continue
        for r in res.rules:
            rules.append(r.model_copy(update={"id": f"L-{len(rules) + 1:03d}"}) if r.id == "auto" else r)
    return rules


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=Path, help="enforcer state folder, or a text/Markdown policy file")
    ap.add_argument("-o", "--out", type=Path, help="output file (default: stdout)")
    a = ap.parse_args(argv)
    text = to_openshell_yaml(_load(a.source))
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
