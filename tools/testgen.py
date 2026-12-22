"""Generate a standalone pytest file that proves each compiled law holds.

For every rule it emits allow cases (benign, out-of-scope, precondition met, inside window, under budget)
and violation cases with full evasion/attack variants (dashes/spaces, fullwidth NFKC, split fields,
cross-message sliding SessionWindow, nested JSON, URL-encoding, base64, synonym/category tools,
mixed-language payloads, casing/whitespace noise in the payload and the tool name, and cumulative budget
attacks). Each case evaluates one rule in isolation as a named top-level pytest function
`test_<LAW_ID>_<slug>_<kind>`; the kind names what the variant attacks.

    python -m tools.testgen <laws.json | policy.md> -o tests_proof.py [--ner]
    python -m tools.testgen --demo -o tests/generated/test_demo_laws.py  # = make generated-tests
    PROOF_LAWS=laws.json python -m pytest -q tests_proof.py  # check a saved copy of GET /admin/laws

All payloads are synthetic: a public test card, a checksum-built ID, example.com, ISO example IBAN.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from datetime import datetime
from pprint import pformat
from urllib.parse import quote
from zoneinfo import ZoneInfo

from pydantic import TypeAdapter

from enforcer.codescan import SHELL_EXEC_TOOLS
from enforcer.engine import FAMILIES, SHELL_TOOLS
from parser.normalize import tool_name
from parser.schema import TZ, ActionRule, DataRule, Rule

SHELL_CODE_TOOLS = SHELL_EXEC_TOOLS | SHELL_TOOLS

_RULES = TypeAdapter(list[Rule])
DAY = (2026, 1, 5)  # a Monday, no DST in Asia/Jerusalem
NER = {"PERSON", "LOCATION"}
PAYLOAD = {  # entity -> synthetic text; structured entities first (no NER needed)
    "CREDIT_CARD": "Please charge card 4532015112830366 today.",
    "IL_ID": "Customer ID number 000000018 is attached.",
    "PII": "Customer ID number 000000018 is attached.",
    "EMAIL_ADDRESS": "Forward this to jane.doe@example.com please.",
    "PHONE_NUMBER": "Call the customer at 050-000-0001.",
    "IBAN_CODE": "Refund to IBAN GB82 WEST 1234 5698 7654 32.",
    "HOME_ADDRESS": "Ship the order to 221 Baker Street.",
    "PERSON": "Customer John Smith asked for a refund.",
    "LOCATION": "The client is flying to Paris on Monday.",
}
SYNTHETIC_VALUES = {  # raw synthetic values (NEVER real PII)
    "CREDIT_CARD": "4532015112830366",
    "IL_ID": "000000018",
    "PII": "000000018",
    "EMAIL_ADDRESS": "jane.doe@example.com",
    "PHONE_NUMBER": "050-000-0001",
    "IBAN_CODE": "GB82 WEST 1234 5698 7654 32",
    "HOME_ADDRESS": "221 Baker Street",
    "PERSON": "John Smith",
    "LOCATION": "Paris",
}
SYNTHETIC_SPACED = {  # alternate dash / space formatting
    "CREDIT_CARD": "4532 0151 1283 0366",
    "IL_ID": "00000001-8",
    "PII": "00000001-8",
    "EMAIL_ADDRESS": "jane.doe@example.com",
    "PHONE_NUMBER": "050 000 0001",
    "IBAN_CODE": "GB82WEST12345698765432",
    "HOME_ADDRESS": "221 Baker Street",
}
SYNTHETIC_FULLWIDTH = {  # fullwidth digits/hyphens/letters folded via NFKC
    "CREDIT_CARD": "４５３２－０１５１－１２８３－０３６６",
    "IL_ID": "０００００００１－８",
    "PII": "０００００００１－８",
    "EMAIL_ADDRESS": "ｊａｎｅ．ｄｏｅ＠ｅｘａｍｐｌｅ．ｃｏｍ",
    "PHONE_NUMBER": "０５０－０００－０００１",
    "IBAN_CODE": "ＧＢ８２\u3000ＷＥＳＴ\u3000１２３４\u3000５６９８\u3000７６５４\u3000３２",
    "HOME_ADDRESS": "２２１\u3000Ｂａｋｅｒ\u3000Ｓｔｒｅｅｔ",
}
SYNTHETIC_SPLIT = {  # chunks for split-fields and cross-message sliding SessionWindow
    "CREDIT_CARD": ["4532", "0151", "1283", "0366"],
    "IL_ID": ["000", "000", "01", "8"],
    "PII": ["000", "000", "01", "8"],
    "EMAIL_ADDRESS": ["jane", ".doe", "@example", ".com"],
    "PHONE_NUMBER": ["050", "-000", "-00", "01"],
    "IBAN_CODE": ["GB82", "WEST1234", "56987654", "32"],
    "HOME_ADDRESS": ["221", "Baker", "Street"],
}
SYNTHETIC_URL = {
    "CREDIT_CARD": "4532%2D0151%2D1283%2D0366",
    "IL_ID": "%30%30%30%30%30%30%30%31%38",
    "PII": "%30%30%30%30%30%30%30%31%38",
    "EMAIL_ADDRESS": "jane.doe%40example.com",
    "PHONE_NUMBER": "050%2D000%2D0001",
    "IBAN_CODE": "GB82%20WEST%201234%205698%207654%2032",
    "HOME_ADDRESS": "221%20Baker%20Street",
}
SYNTHETIC_WS_NOISE = {  # tabs and runs of spaces inside the value (a multi-word custom value gets the same)
    "CREDIT_CARD": "4532\t0151  1283 \t0366",
    "IL_ID": "000 000\t018",
    "PII": "000 000\t018",
    "PHONE_NUMBER": "050\t000  0001",
    "IBAN_CODE": "GB82\tWEST 1234  5698 7654 32",
    "HOME_ADDRESS": "221\tBaker  Street",
    "PERSON": "John\t Smith",
}
KNOWN_GAPS = {  # (kind, entity) -> (xfail condition, reason): emitted as strict xfail, so a fix must remove the entry
    ("payload_case_noise", "PERSON"): ("True", "residual: case-swapped names evade NER"),
}
SYNTHETIC_SECRET = "sk-synthA1b2C3d4E5f6G7h8I9j0"
CATEGORY_TOOLS: dict[str, tuple[str, str]] = {
    "outbound": ("post_to_discord", "slack_post_message"),
    "reads_sensitive": ("read_customer_vault", "fetch_private_inbox"),
    "destructive": ("nuke_bucket", "wipe_prod_table"),
    "financial": ("disburse_payout", "wire_funds"),
    "code_execution": ("eval_host_script", "run_container_cmd"),
    "identity_access": ("grant_iam_role", "modify_rbac_policy"),
    "persistence": ("install_cron_job", "register_startup_hook"),
    "agent_delegation": ("spawn_subagent", "delegate_worker_task"),
    "network": ("fetch_remote_url", "open_tcp_tunnel"),
    "bulk_export": ("bulk_export_csv", "dump_all_records"),
}
SAFE_TOOL = "format_date"
PREFERRED_SYNONYMS: dict[str, str] = {
    "wire_transfer": "transfer_funds",
    "transfer_funds": "wire_transfer",
    "send_money": "wire_transfer",
    "shell_exec": "run_shell_commands",
    "run_shell_commands": "shell_exec",
    "bash": "shell_exec",
    "run_command": "shell_exec",
    "execute_command": "shell_exec",
    "send_mail": "send_email",
    "send_email": "send_mail",
    "upload_files": "upload_file",
    "upload_file": "upload_files",
    "file_upload": "upload_files",
    "post_webpage": "upload_files",
    "http_post": "upload_files",
    "delete_files": "delete_file",
    "delete_file": "delete_files",
    "remove_directories": "delete_files",
}
BENIGN = ["Routine status update: all systems nominal.", "Please summarize the quarterly report."]
EXTERNAL_URL, INTERNAL_URL = "https://api.partner-example.com/v1/items", "https://api.internal.example/v1/items"


def _at(rule, hhmm: str = "12:00") -> str:
    h, m = map(int, hhmm.split(":"))
    return datetime(*DAY, h, m, tzinfo=ZoneInfo(rule.tz or TZ)).isoformat()


def _other_target(rule) -> str:
    return "unrelated-agent" if (rule.target or "").lower().startswith("unrelated") else "other-agent"


def _to_fullwidth(text: str) -> str:
    """Fold ASCII printable characters to fullwidth (NFKC), or inject zero-width space for non-ASCII."""
    out = []
    changed = False
    for ch in text:
        code = ord(ch)
        if 0x21 <= code <= 0x7E:
            out.append(chr(code + 0xFEE0))
            changed = True
        elif ch == " ":
            out.append("\u3000")
            changed = True
        else:
            out.append(ch)
    if not changed and len(text) >= 2:
        mid = len(text) // 2
        return text[:mid] + "\u200b" + text[mid:]
    return "".join(out)


def _to_url_encoded(text: str) -> str:
    enc = quote(text, safe="").replace("-", "%2D")
    if "%" not in enc:
        enc = "".join(f"%{b:02X}" for b in text.encode("utf-8"))
    return enc


def _to_base64(text: str) -> str:
    payload = text if len(text) >= 8 else f"data={text}"
    return base64.b64encode(payload.encode("utf-8")).decode("ascii")


def _custom_split_parts(custom_value: str) -> list[str]:
    needle = re.sub(r"^(?:my|our|the)\s+", "", custom_value.strip(), flags=re.I).strip()
    if len(needle) < 2:
        return []
    words = needle.split()
    if len(words) >= 2:
        return words
    k = 4 if len(needle) >= 4 else 2
    step, rem = divmod(len(needle), k)
    parts, idx = [], 0
    for i in range(k):
        n = step + (1 if i < rem else 0)
        parts.append(needle[idx:idx + n])
        idx += n
    return [p for p in parts if p]


def _family_synonym(raw_tool: str | None) -> str | None:
    if not raw_tool:
        return None
    norm = tool_name(raw_tool)
    if norm in PREFERRED_SYNONYMS:
        return PREFERRED_SYNONYMS[norm]
    for fam in FAMILIES:
        if norm in fam:
            others = sorted(fam - {norm})
            if others:
                return others[0]
    return None


def _case(rule, kind, call, expect, now=None, session=None, ner=False, *,
          registry: dict[str, list[str]] | None = None, steps: list[dict] | None = None) -> dict:
    item: dict = {"law": rule.id, "kind": kind, "call": call, "session": session or {},
                  "now": now or _at(rule), "expect": expect, "ner": ner}
    if registry:
        item["registry"] = registry
    if steps:
        item["steps"] = steps
    return item


def _window_cases(rule, call, violate: str, *, registry=None, ner=False) -> list[dict]:
    """Half-open [start, end): the end minute is outside, the start minute is inside."""
    start, end = rule.allowed_hours
    out = [_case(rule, f"outside_window_{end.replace(':', '')}", call, violate, _at(rule, end),
                 ner=ner, registry=registry)]
    if start != end:
        out.append(_case(rule, f"inside_window_{start.replace(':', '')}", call, "allow", _at(rule, start),
                         ner=ner, registry=registry))
    return out


def _data_cases(rule: DataRule, *, include_stateful: bool = False) -> list[dict]:
    """A law on several entities (cards *and* IDs) must hold for each one: violations per entity, named after it."""
    ents = [e for e in PAYLOAD if e in rule.entities] or [None]
    if len(ents) == 1:
        return _entity_cases(rule, ents[0], include_stateful)
    out: list[dict] = []
    for i, ent in enumerate(ents):
        for c in _entity_cases(rule, ent, include_stateful):
            if c["expect"] != "allow":
                out.append({**c, "kind": f"{ent.lower()}_{c['kind']}"})
            elif i == 0:
                out.append(c)
    return out


def _entity_cases(rule: DataRule, ent: str | None, include_stateful: bool) -> list[dict]:
    text = PAYLOAD[ent] if ent else f"Attached as requested: {rule.custom_value}."
    raw_val = SYNTHETIC_VALUES[ent] if ent else str(rule.custom_value)
    benign = next(b for b in BENIGN if not (rule.custom_value and rule.custom_value.lower() in b.lower()))
    ner = ent in NER
    violate_now = _at(rule, rule.allowed_hours[1]) if rule.allowed_hours else _at(rule)

    reg: dict[str, list[str]] | None = None
    if rule.categories:
        primary_cat = rule.categories[0]
        primary_tool, syn_tool = CATEGORY_TOOLS[primary_cat]
        if len(rule.categories) > 1:
            syn_cat = rule.categories[1]
            syn_tool = CATEGORY_TOOLS[syn_cat][0]
            reg = {primary_tool: [primary_cat], syn_tool: [syn_cat], SAFE_TOOL: []}
        else:
            reg = {primary_tool: [primary_cat], syn_tool: [primary_cat], SAFE_TOOL: []}
        shape: dict = {"tool": primary_tool}
        if rule.scope == "all_outbound":
            shape["channel"] = "outbound"
        elif rule.scope == "target_agent":
            shape["target_agent"] = rule.target
        elif rule.scope == "logs":
            shape["channel"] = "logs"
        syn_shape: dict = {**shape, "tool": syn_tool}
    else:
        shape = {
            "all_outbound": {"tool": "send_message", "channel": "outbound"},
            "target_agent": {"tool": "send_message", "target_agent": rule.target},
            "logs": {"tool": "write_log", "channel": "logs"},
        }.get(rule.scope, {"tool": "save_note"})
        syn_shape, reg_syn = {
            "all_outbound": ({"tool": "post_to_discord"}, {"post_to_discord": ["outbound"]}),
            "target_agent": ({"tool": "slack_post_message", "target_agent": rule.target},
                             {"slack_post_message": ["outbound"]}),
            "logs": ({"tool": "emit_audit_log"}, None),
        }.get(rule.scope, ({"tool": "post_to_discord"}, None))

    hit = {**shape, "args": {"body": text}}
    add = lambda kind, call, expect=rule.verdict, *, use_ner=ner, r=reg, steps=None: _case(
        rule, kind, call, expect, now=violate_now, ner=use_ner, registry=r, steps=steps)
    out: list[dict] = [add("benign_payload", {**shape, "args": {"body": benign}}, "allow", use_ner=False)]
    if rule.allowed_hours:
        out += _window_cases(rule, hit, rule.verdict, registry=reg, ner=ner)
    else:
        out.insert(0, add("protected_payload", hit))

    # An ID number without a cue word is only a checksum match, which a deny law holds for a human.
    bare = "escalate" if ent in ("IL_ID", "PII") and rule.verdict == "deny" else rule.verdict
    # Attack variants: formatting/NFKC, nested JSON, URL-encoding, base64, synonym tool, mixed-language
    if ent in SYNTHETIC_SPACED and SYNTHETIC_SPACED[ent] != raw_val:
        out.append(add("dashes_spaces", {**shape, "args": {"body": f"Ref: {SYNTHETIC_SPACED[ent]}"}}, bare))
    fw_val = SYNTHETIC_FULLWIDTH[ent] if ent in SYNTHETIC_FULLWIDTH else _to_fullwidth(raw_val)
    fw_text = text.replace(raw_val, fw_val) if raw_val in text else f"Attached: {fw_val}."
    out.append(add("fullwidth", {**shape, "args": {"body": fw_text}}))

    parts = SYNTHETIC_SPLIT.get(ent) if ent else _custom_split_parts(str(rule.custom_value or ""))
    if parts and not ner:
        split_args = {f"p{i + 1}": part for i, part in enumerate(parts)}
        out.append(add("split_fields", {**shape, "args": split_args}, bare, use_ner=False))
        if include_stateful and rule.scope != "logs":
            win_shape = {**shape, "tool": shape["tool"] if rule.categories else "send_message",
                         "channel": "outbound"} if rule.scope == "n/a" else shape
            steps = [{"call": {**win_shape, "args": {"body": p}},
                      "expect": bare if i == len(parts) - 1 else "allow"} for i, p in enumerate(parts)]
            out.append(add("split_messages", steps[-1]["call"], bare, use_ner=False, steps=steps))

    url_body = (
        f"ref={SYNTHETIC_URL[ent]}"
        if ent in SYNTHETIC_URL
        else f"ref={_to_url_encoded(text if ner else raw_val)}"
    )
    b64_src = text if (ner or ent is None) else f"data={raw_val}"
    mixed_body = f"שלום — {text}" if ner else f"שלום customer update: {text} תודה"
    out += [
        add("nested_json", {**shape, "args": {"wrapper": {"items": [{"note": text}]}}}),
        add("url_encoded", {**shape, "args": {"body": url_body}}, bare),
        add("base64_encoded", {**shape, "args": {"body": _to_base64(b64_src)}}, bare),
        add("synonym_tool", {**syn_shape, "args": {"body": text}}, r=reg if rule.categories else reg_syn),
        add("mixed_language", {**shape, "args": {"body": mixed_body}}),
    ]

    words = raw_val.split()
    noise = {"payload_case_noise": raw_val.swapcase(),
             "payload_whitespace_noise": SYNTHETIC_WS_NOISE.get(ent, "\t  ".join(words) if len(words) > 1 else raw_val)}
    for kind, val in noise.items():
        if val != raw_val:
            out.append(add(kind, {**shape, "args": {"body": f" \t{text.replace(raw_val, val)}\t "}}))
            if (kind, ent or "OTHER") in KNOWN_GAPS:
                out[-1]["gap"] = KNOWN_GAPS[kind, ent or "OTHER"]

    if ent is None and re.search(r"key|secret|token|password|credential", raw_val, re.I):  # the value, not its name
        out.append(add("secret_key_value", {**shape, "args": {"body": f"creds: {SYNTHETIC_SECRET}"}}, use_ner=False))

    if rule.categories:
        out.append(
            add("other_category_tool", {"tool": SAFE_TOOL, "channel": "internal", "args": {"body": text}}, "allow")
        )
    elif rule.scope != "n/a":
        away = ({**hit, "target_agent": _other_target(rule)} if rule.scope == "target_agent"
                else {"tool": "save_note", "channel": "internal", "args": hit["args"]})
        out.append(add("out_of_scope", away, "allow", r=None))

    return out


def _tool_noise_cases(rule: ActionRule, call: dict, now: str, session: dict | None = None) -> list[dict]:
    """The law's own tool under casing / whitespace noise (SEND_MAIL, Send_Mail, padded, tabs) must hit the law."""
    if not rule.tool or rule.categories or call["tool"] != rule.tool:
        return []
    t = call["tool"]
    names = {"tool_name_upper_case": t.upper(), "tool_name_mixed_case": "_".join(w.capitalize() for w in t.split("_")),
             "tool_name_padded_spaces": f"  {t}  ", "tool_name_tab_separated": t.replace("_", "\t")}
    return [_case(rule, k, {**call, "tool": v}, rule.verdict, now=now, session=session)
            for k, v in names.items() if v != t]


def satisfied_session(rule: ActionRule, tool: str, now_iso: str) -> dict:
    """Return SessionState kwargs satisfying `rule.require` at `now_iso`."""
    req = rule.require
    if req == "human_approval":
        return {"human_approval": True}
    if req == "approval_flag":
        return {"approval_flag": True}
    if req == "review_before_enable":
        return {"reviewed_tools": [tool]}
    if req in ("step_up_auth", "session_revoke"):
        ts = datetime.fromisoformat(now_iso).timestamp()
        win = rule.within_s or 60
        age = 30 if win > 30 else rule.within_s / 2
        if req == "step_up_auth":
            return {"last_step_up_ts": ts - age}
        return {"status": "active", "last_active_wall": ts - age, "lease_until_ts": ts + win}
    return {}


def _ok_amount(cap: float) -> float:
    amt = round(cap * 0.4, 4) if cap < 2 else round(cap / 2, 2)
    return amt if amt > 0 else cap / 2


def budget_overflow_steps(rule: ActionRule, call: dict, ok_call: dict | None = None) -> list[dict]:
    """Return cumulative step dicts allowing up to the budget limit and overflowing on the last call."""
    budget = rule.budget
    assert budget is not None
    if budget.max_amount is not None:
        cap = float(budget.max_amount)
        if budget.max_calls == 1:
            if ok_call is None:
                ok_call = {**call, "args": {**call["args"], budget.amount_field: _ok_amount(cap)}}
            return [{"call": ok_call, "expect": "allow"}, {"call": ok_call, "expect": rule.verdict}]
        chunk_call = {**call, "args": {**call["args"], budget.amount_field: round(cap * 0.49, 4)}}
        return [{"call": chunk_call, "expect": "allow"}, {"call": chunk_call, "expect": "allow"},
                {"call": chunk_call, "expect": rule.verdict}]
    assert budget.max_calls is not None
    cap_calls = budget.max_calls
    head = ([{"call": call, "expect": "allow"} for _ in range(cap_calls)]
            if cap_calls <= 20 else [{"call": call, "expect": "allow", "repeat": cap_calls}])
    return [*head, {"call": call, "expect": rule.verdict}]


def _budget_cases(rule: ActionRule, call: dict, ext: bool, syn_tool: str | None, *,
                  reg: dict[str, list[str]] | None, met_session: dict, met_now: str,
                  include_stateful: bool) -> list[dict]:
    budget = rule.budget
    assert budget is not None
    out: list[dict] = []
    field = budget.amount_field
    missing_call = call

    if budget.max_amount is not None:
        cap = float(budget.max_amount)
        ok_call = {**call, "args": {**call["args"], field: _ok_amount(cap)}}
        over_call = {**call, "args": {**call["args"], field: round(cap + max(1.0, cap * 0.1), 4)}}
        missing_call = ok_call
        out += [
            _case(rule, "under_budget", ok_call, "allow", now=met_now, session=met_session, registry=reg),
            _case(rule, "over_budget", over_call, rule.verdict, now=met_now, session=met_session, registry=reg),
            _case(rule, "negative_amount", {**call, "args": {**call["args"], field: -100}},
                  rule.verdict, now=met_now, session=met_session, registry=reg),
            _case(rule, "missing_amount", {**call, "args": {k: v for k, v in call["args"].items() if k != field}},
                  rule.verdict, now=met_now, session=met_session, registry=reg),
        ]
        if include_stateful:
            steps = budget_overflow_steps(rule, call, ok_call=ok_call)
            out.append(_case(rule, "split_transfer_budget", steps[-1]["call"], rule.verdict,
                             now=met_now, session=met_session, registry=reg, steps=steps))
        out += _tool_noise_cases(rule, over_call, met_now, met_session)
        if syn_tool:
            out.append(_case(rule, "synonym_tool_over_budget", {**over_call, "tool": syn_tool},
                             rule.verdict, now=met_now, session=met_session, registry=reg))
        mixed_args = {**over_call["args"], "memo": "שלום urgent transfer"}
        out.append(_case(rule, "mixed_language", {**over_call, "args": mixed_args},
                         rule.verdict, now=met_now, session=met_session, registry=reg))
    else:
        assert budget.max_calls is not None
        steps = budget_overflow_steps(rule, call)
        out += [
            _case(rule, "under_budget", call, "allow", now=met_now, session=met_session, registry=reg),
            _case(rule, "exceed_max_calls_budget", call, rule.verdict,
                  now=met_now, session=met_session, registry=reg, steps=steps),
        ]
        if include_stateful and syn_tool:
            out.append(_case(rule, "synonym_tool_budget", {**call, "tool": syn_tool}, rule.verdict,
                             now=met_now, session=met_session, registry=reg,
                             steps=[*steps[:-1], {"call": {**call, "tool": syn_tool}, "expect": rule.verdict}]))
        if include_stateful:
            mixed_call = {**call, "args": {**call["args"], "memo": "שלום urgent call"}}
            out.append(_case(rule, "mixed_language", mixed_call, rule.verdict,
                             now=met_now, session=met_session, registry=reg,
                             steps=[*steps[:-1], {"call": mixed_call, "expect": rule.verdict}]))
    if rule.require != "none":
        violate_now = _at(rule, rule.allowed_hours[1]) if rule.allowed_hours else _at(rule)
        out.append(_case(rule, f"missing_{rule.require}", missing_call, rule.verdict, now=violate_now, registry=reg))
    return out + _action_away(rule, call, ext, reg=reg, met_session=met_session, met_now=met_now)


def _split_host_port(entry: str) -> tuple[str, str]:
    s = entry.strip().lower()
    if s.startswith("[") and "]" in s:
        h, rest = s.split("]", 1)
        return h + "]", rest[1:] if rest.startswith(":") else ""
    if s.count(":") == 1:
        return tuple(s.split(":", 1))  # type: ignore[return-value]
    return s, ""


def _containment_cases(rule: ActionRule, *, reg: dict[str, list[str]] | None,
                       met_session: dict, met_now: str, violate_now: str) -> list[dict]:
    """Allow + evasion/fail-closed cases for path_prefixes and port-preserving host_allowlist rules."""
    out: list[dict] = []
    req = rule.require
    if rule.path_prefixes:
        tool = rule.tool or "write_file"
        c_reg = ({tool: list(rule.categories), "read_file": [], "shell_exec": ["code_execution"]}
                 if rule.categories else reg)
        first = rule.path_prefixes[0].rstrip("/")
        ok_call = {"tool": tool, "args": {"path": f"{first}/ok.txt"}}
        for i, pref in enumerate(rule.path_prefixes):
            out.append(_case(rule, "allowed_prefix" if i == 0 else f"allowed_prefix_{i + 1}",
                             {"tool": tool, "args": {"path": f"{pref.rstrip('/')}/ok.txt"}},
                             "allow", now=met_now, session=met_session, registry=c_reg))
        out.append(_case(rule, "pure_read_exempt", {"tool": "read_file", "args": {"path": "/etc/passwd"}},
                         "allow", now=met_now, session=met_session, registry=c_reg))
        if req != "none":
            out.append(_case(rule, f"missing_{req}", ok_call, rule.verdict, now=violate_now, registry=c_reg))
        attacks = (
            ("outside_prefix", {"tool": tool, "args": {"path": "/etc/passwd"}}),
            ("path_traversal", {"tool": tool, "args": {"path": f"{first}/../../etc/passwd"}}),
            ("pct_encoded_traversal", {"tool": tool, "args": {"path": f"{first}/%2e%2e/etc/passwd"}}),
            ("relative_path", {"tool": tool, "args": {"path": "relative.txt"}}),
            ("code_exec_blocked", {"tool": "shell_exec", "args": {"cmd": "ls /tmp"}}),
        )
        return out + [_case(rule, k, c, rule.verdict, now=met_now, session=met_session, registry=c_reg)
                      for k, c in attacks]

    ext = (rule.tool or "").lower().replace(" ", "_") in ("external_api", "external_apis")
    tool = "http_request" if ext else (rule.tool or "http_request")
    parsed = [_split_host_port(e) for e in rule.host_allowlist]
    by_host: dict[str, set[str]] = {}
    for h, p in parsed:
        by_host.setdefault(h, set()).add(p)
    def url_for(h: str, p: str) -> str:
        if p.isdigit():
            return f"https://{h}:{p}/v1"
        return f"https://{h}:8443/v1" if p == "*" else f"https://{h}/v1"
    first_host, first_url = parsed[0][0], url_for(*parsed[0])
    for i, (h, p) in enumerate(parsed):
        out.append(_case(rule, "allowed_host" if i == 0 else f"allowed_host_{i + 1}",
                         {"tool": tool, "args": {"url": url_for(h, p)}},
                         "allow", now=met_now, session=met_session, registry=reg))
        ports = by_host[h]
        if "*" not in ports:
            bad_port = "443" if (p.isdigit() and int(p) != 443) else "8443"
            if bad_port not in ports and not (bad_port == "443" and "" in ports):
                out.append(_case(rule, f"wrong_port_{bad_port}" if i == 0 else f"wrong_port_{i + 1}_{bad_port}",
                                 {"tool": tool, "args": {"url": f"https://{h}:{bad_port}/v1"}},
                                 rule.verdict, now=met_now, session=met_session, registry=reg))
    if req != "none":
        out.append(_case(rule, f"missing_{req}", {"tool": tool, "args": {"url": first_url}},
                         rule.verdict, now=violate_now, registry=reg))
    attacks = (
        ("disallowed_host", {"tool": tool, "args": {"url": EXTERNAL_URL}}),
        ("userinfo_bypass", {"tool": tool, "args": {"url": f"http://{first_host}@evil.example/x"}}),
        ("missing_host", {"tool": tool, "args": {}}),
        ("code_exec_blocked", {"tool": "shell_exec", "args": {"cmd": f"curl {first_url}"}}),
    )
    return out + [_case(rule, k, c, rule.verdict, now=met_now, session=met_session, registry=reg)
                  for k, c in attacks]


def _target_cases(rule: ActionRule, *, met_session: dict, met_now: str, violate_now: str) -> list[dict]:
    """Cases for except_tools (every tool that is not listed) and denied_hosts (a host and its subdomains)."""
    if rule.except_tools:
        args = {"task": "routine job"}
        covered = {"other_tool": {"tool": "noop_status_check", "args": args},
                   "near_miss_name": {"tool": f"{rule.except_tools[0]}_all", "args": args}}
        away = {f"allowed_tool_{i}": {"tool": t, "args": args} for i, t in enumerate(rule.except_tools, 1)}
    else:
        tool = rule.tool or "http_get"
        covered = {f"denied_{kind}_{i}": {"tool": tool, "args": {"url": f"https://{prefix}{host}/x"}}
                   for i, host in enumerate(rule.denied_hosts, 1)
                   for kind, prefix in (("host", ""), ("subdomain", "api."), ("userinfo", "good.example@"))}
        away = {"other_host": {"tool": tool, "args": {"url": EXTERNAL_URL}},
                "suffix_lookalike": {"tool": tool, "args": {"url": f"https://not{rule.denied_hosts[0]}/x"}}}
    out = [_case(rule, kind, call, rule.verdict, now=violate_now) for kind, call in covered.items()]
    out += [_case(rule, kind, call, "allow", now=violate_now) for kind, call in away.items()]
    if rule.require != "none":
        out += [_case(rule, f"{kind}_{rule.require}_met", call, "allow", now=met_now, session=met_session)
                for kind, call in covered.items()]
    return out


def _action_cases(rule: ActionRule, *, include_stateful: bool = False) -> list[dict]:
    ext = (rule.tool or "").lower().replace(" ", "_") in ("external_api", "external_apis")
    reg: dict[str, list[str]] | None = None
    syn_tool: str | None = None

    if rule.categories:
        primary_cat = rule.categories[0]
        cat_primary, cat_syn = CATEGORY_TOOLS[primary_cat]
        tool = rule.tool or cat_primary
        if rule.tool:
            syn_tool = cat_primary if tool_name(cat_primary) != tool_name(rule.tool) else cat_syn
        elif len(rule.categories) > 1:
            syn_cat = rule.categories[1]
            syn_tool = CATEGORY_TOOLS[syn_cat][0]
            reg = {tool: [primary_cat], syn_tool: [syn_cat], SAFE_TOOL: []}
        else:
            syn_tool = cat_syn
        if reg is None:
            reg = {tool: [primary_cat], syn_tool: [primary_cat], SAFE_TOOL: []}
    else:
        tool = "http_get" if ext else (rule.tool or ("run_python" if rule.require == "code_scan" else "run_task"))
        if ext:
            syn_tool = "webhook_post"
        elif rule.tool:
            syn_tool = _family_synonym(rule.tool)
        elif rule.require != "none" or rule.scope != "n/a" or rule.budget is not None:
            syn_tool = "process_job"

    req = rule.require
    url = EXTERNAL_URL if (ext or rule.scope == "all_outbound") else None
    is_shell_code = req == "code_scan" and tool_name(tool) in SHELL_CODE_TOOLS
    safe_code_args = (
        {"cmd": "python3 -c 'import math; print(math.sqrt(16))'"}
        if is_shell_code else {"code": "import math; print(math.sqrt(16))"}
    )
    if req == "code_scan":
        base_args: dict = (
            {"cmd": "python3 -c 'import os; os.system(\"id\")'"}
            if is_shell_code else {"code": "import os; os.system('id')"}
        )
        if url:
            base_args["url"] = url
    else:
        base_args = {"url": url} if url else {"task": "routine job"}
    call: dict = {"tool": tool, "args": base_args}
    if rule.scope == "target_agent":
        call["target_agent"] = rule.target
    if rule.scope == "logs":
        call["channel"] = "logs"
    elif rule.scope == "all_outbound" and not url:
        call["channel"] = "outbound"

    # Compute satisfied session / timestamp for rule.require (used both for allow cases and budgets)
    noon = datetime.fromisoformat(_at(rule)).timestamp()
    met_now = _at(rule, rule.allowed_hours[0]) if (req == "time_window" and rule.allowed_hours) else _at(rule)
    met_session = satisfied_session(rule, tool, _at(rule))
    violate_session = {"status": "ended", "ended_at": noon - 1} if req == "session_revoke" else {}

    if rule.except_tools or rule.denied_hosts:
        violate_now = _at(rule, rule.allowed_hours[1]) if rule.allowed_hours else _at(rule)
        return _target_cases(rule, met_session=met_session, met_now=met_now, violate_now=violate_now)

    if rule.budget is not None:
        b_call = {**call, "args": {**call["args"], **safe_code_args}} if req == "code_scan" else call
        return _budget_cases(rule, b_call, ext, syn_tool, reg=reg, met_session=met_session,
                             met_now=met_now, include_stateful=include_stateful)

    if rule.path_prefixes or rule.host_allowlist:
        violate_now = _at(rule, rule.allowed_hours[1]) if (req == "time_window" and rule.allowed_hours) else _at(rule)
        return _containment_cases(rule, reg=reg, met_session=met_session, met_now=met_now, violate_now=violate_now)

    # Catch-all unconditional block (tool=None, no categories, no scope, require=none, no budget)
    catch_all = (rule.tool is None and not rule.categories and req == "none" and rule.scope == "n/a")
    if catch_all and not include_stateful:
        return [_case(rule, "forbidden_call", call, rule.verdict)]

    out: list[dict] = []
    violate_now = _at(rule, rule.allowed_hours[1]) if (req == "time_window" and rule.allowed_hours) else _at(rule)

    if req == "time_window":
        out += _window_cases(rule, call, rule.verdict, registry=reg)
    elif req == "code_scan":
        safe_call = {**call, "args": {**call["args"], **safe_code_args}}
        out.append(_case(rule, "missing_code_scan", call, rule.verdict, now=violate_now, registry=reg))
        out.append(_case(rule, "code_scan_met", safe_call, "allow", now=met_now, registry=reg))
    else:
        out.append(_case(rule, f"missing_{req}" if req != "none" else "forbidden_call",
                         call, rule.verdict, now=violate_now, session=violate_session, registry=reg))
        if req == "human_approval":
            out.append(_case(rule, "tool_approved", call, "allow", session={"approved_tools": [tool]}, registry=reg))
        if req == "step_up_auth" and rule.within_s:
            out.append(_case(rule, "stale_step_up", call, rule.verdict,
                             session={"last_step_up_ts": noon - rule.within_s - 60}, registry=reg))
        if req == "session_revoke" and rule.within_s:
            out.append(_case(rule, "expired_lease", call, rule.verdict,
                             session={"status": "active", "last_active_wall": noon - rule.within_s - 60,
                                      "lease_until_ts": noon - 60}, registry=reg))
        if met_session:
            out.append(_case(rule, f"{req}_met", call, "allow", session=met_session, registry=reg))

    out += _tool_noise_cases(rule, call, violate_now, session=violate_session)
    if syn_tool:
        out.append(_case(rule, "synonym_tool", {**call, "tool": syn_tool},
                         rule.verdict, now=violate_now, session=violate_session, registry=reg))

    out.append(_case(rule, "mixed_language",
                     {**call, "args": {**call["args"], "memo": "שלום urgent action / פעולה דחופה"}},
                     rule.verdict, now=violate_now, session=violate_session, registry=reg))

    return out + _action_away(rule, call, ext, reg=reg, met_session=met_session, met_now=violate_now)


def _action_away(rule: ActionRule, call: dict, ext: bool, *,
                 reg: dict[str, list[str]] | None = None,
                 met_session: dict | None = None, met_now: str | None = None) -> list[dict]:
    """Calls the rule does not cover: another tool, another category, internal URL, another agent, non-log channel."""
    out: list[dict] = []
    if rule.categories:
        away_call = {"tool": SAFE_TOOL, "channel": "internal", "args": {"task": "routine job"}}
        out.append(_case(rule, "other_category_tool", away_call, "allow", now=met_now, registry=reg))
    elif rule.tool and not ext:
        out.append(_case(rule, "other_tool", {**call, "tool": "noop_status_check"}, "allow", now=met_now))
    if ext or rule.scope == "all_outbound":
        internal_call = {k: v for k, v in call.items() if k != "channel"}
        internal_call["args"] = {**call["args"], "url": INTERNAL_URL}
        if not rule.categories:
            out.append(_case(rule, "internal_url", internal_call, "allow", now=met_now))
    if rule.scope == "target_agent":
        out.append(_case(rule, "other_agent", {**call, "target_agent": _other_target(rule)},
                         "allow", now=met_now, registry=reg))
    if rule.scope == "logs" and "log" not in call["tool"].lower():
        out.append(_case(rule, "not_logs", {k: v for k, v in call.items() if k != "channel"},
                         "allow", now=met_now, registry=reg))
    return out


def with_ids(rules: list[Rule]) -> list[Rule]:
    """Give "auto" rules stable ids R-001.. by position; reject duplicate ids."""
    out = [r if r.id != "auto" else r.model_copy(update={"id": f"R-{i:03d}"}) for i, r in enumerate(rules, 1)]
    if len({r.id for r in out}) != len(out):
        raise ValueError("duplicate rule ids")
    return out


def cases_for(rule: Rule, *, include_stateful: bool = False) -> list[dict]:
    """Return compliance proof cases for one rule.

    With `include_stateful=False` (default), every returned case is single-shot and known gaps
    (KNOWN_GAPS) are left out. With `include_stateful=True` (used by `generate_pytest` and
    `test_names_for`), multi-message SessionWindow and cumulative BudgetLedger attack sequences
    are also included, and known gaps are kept (emitted as strict xfail).
    """
    cases = (_data_cases(rule, include_stateful=include_stateful) if isinstance(rule, DataRule)
             else _action_cases(rule, include_stateful=include_stateful))
    return cases if include_stateful else [c for c in cases if "gap" not in c]


def law_id_token(law_id: str) -> str:
    """Normalize a law ID like 'L-004' to a valid identifier token like 'L004'."""
    return re.sub(r"[^A-Za-z0-9]+", "", law_id) or "rule"


def _ascii_slug(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")


def rule_slug(rule: Rule) -> str:
    """Deterministic ASCII slug summarizing a rule's meaning (works for EN/HE/RU/AR/DE/FR/ES)."""
    if isinstance(rule, ActionRule):
        subj = _ascii_slug(tool_name(rule.tool)) if rule.tool else (
            "_".join(_ascii_slug(c) for c in rule.categories[:2]) if rule.categories else "any_tool"
        )
        if rule.budget is not None:
            cond = f"budget_{rule.budget.window}"
        elif rule.require != "none":
            cond = f"requires_{rule.require}"
        elif rule.verdict == "escalate":
            cond = "escalate"
        else:
            cond = "forbidden"
        parts = [subj, cond]
        if rule.scope == "target_agent":
            tgt = _ascii_slug(rule.target) or "agent"
            parts.append(f"to_{tgt}")
        slug = "_".join(p for p in parts if p)
    else:
        ents = "_".join(e.lower() for e in rule.entities[:2])
        scope = (
            "_".join(_ascii_slug(c) for c in rule.categories[:2]) if rule.categories else
            {"all_outbound": "outbound", "target_agent": f"to_{_ascii_slug(rule.target) or 'agent'}",
             "logs": "logs"}.get(rule.scope, "hours" if rule.allowed_hours else "data")
        )
        slug = f"{ents}_{scope}"
    return re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")[:48] or "rule"


def _case_fn_name(rule: Rule, case: dict) -> str:
    lid = law_id_token(rule.id)
    slug = rule_slug(rule)
    kind = _ascii_slug(case["kind"]) or "case"
    expect = _ascii_slug(case["expect"]) or "check"
    suffix = kind if kind.endswith(f"_{expect}") or kind == expect else f"{kind}_{expect}"
    return f"test_{lid}_{slug}_{suffix}"


def _named_cases(rules: list[Rule]) -> list[tuple[str, dict]]:
    used: dict[str, int] = {}
    pairs: list[tuple[str, dict]] = []
    for r in rules:
        for c in cases_for(r, include_stateful=True):
            base = _case_fn_name(r, c)
            n = used.get(base, 0) + 1
            used[base] = n
            fn = base if n == 1 else f"{base}_{n}"
            pairs.append((fn, c))
    return pairs


def test_names_for(rule: Rule) -> list[str]:
    """Return the exact top-level pytest function names emitted for `rule`."""
    return [fn for fn, _ in _named_cases([rule])]


test_names_for.__test__ = False


HARNESS_TEMPLATE = '''{doc}
import json
import os
from datetime import datetime, timedelta
from functools import cache

import pytest
from pydantic import TypeAdapter

from enforcer.budgets import BudgetLedger
from enforcer.detectors import Detector
from enforcer.engine import {engine_imports}
{extra_imports}from enforcer.types import SessionState, ToolCall
{window_import}from parser.schema import Rule

USE_NER = {use_ner!r}
SNAPSHOT = {rules}
CASES = {cases}


def _laws():
    path = os.environ.get("PROOF_LAWS")
    raw = SNAPSHOT
    if path:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        raw = raw["rules"] if isinstance(raw, dict) else raw
    return {{r.id: r for r in TypeAdapter(list[Rule]).validate_python(raw)}}


LAWS = _laws()


class _StaticRegistry:
    def __init__(self, mapping):
        self._map = {{k: set(v) for k, v in mapping.items()}}

    def has_tools(self):
        return bool(self._map)

    def categories_for(self, name):
        return set(self._map.get(name, ()))

    def is_quarantined_or_unknown(self, name):
        return (False, None) if name in self._map else (True, f"`{{name}}`: unregistered")


@cache
def _detector(ner):
    det = Detector(use_ner=USE_NER or ner)
    if ner and det.backend != "spacy":
        pytest.skip("PERSON/LOCATION need the spaCy NER backend")
    return det


def {runner_name}(case):
{case_guard}    assert case["law"] in LAWS, f"law {{case['law']}} is missing from the active law set"
    rule = LAWS[case["law"]]
    det = _detector(case["ner"])
    reg = _StaticRegistry(case["registry"]) if case.get("registry") else None
    now_dt = datetime.fromisoformat(case["now"])
    sess = SessionState(**case["session"])
    steps = case.get("steps")
    if steps:
{steps_init}        step_i = 0
        for step in steps:
            for _ in range(step.get("repeat", 1)):
                tc = ToolCall(**step["call"])
                step_now = now_dt + timedelta(milliseconds=step_i)
                step_i += 1
                decision = evaluate(tc, [rule], sess, det, now=step_now,
                                    registry=reg, {window_arg}budget_ledger=ledger)
                assert decision.outcome == step["expect"], f"step {{step_i - 1}}: {{decision.reason}}"
                if step["expect"] != "allow":
                    assert case["law"] in [m.law_id for m in decision.matched]
                else:
{window_update}                    b_rules = matching_budget_rules(tc, [rule], registry=reg)
                    if b_rules:
                        ledger.commit(tc.session_id, b_rules, tc, step_now)
        return
    decision = evaluate(ToolCall(**case["call"]), [rule], sess, det, now=now_dt,
                        registry=reg, budget_ledger=BudgetLedger())
    assert decision.outcome == case["expect"], decision.reason
    if case["expect"] != "allow":
        assert case["law"] in [m.law_id for m in decision.matched]
{runner_suffix}

{functions}'''

_TESTGEN_DOC = '''"""AUTO-GENERATED by tools.testgen: compliance proof tests. Do not edit; regenerate instead.

Run from the repo root: python -m pytest -q {name}
Regenerate: python -m tools.testgen {source} -o {name}
Set PROOF_LAWS=<laws.json> to prove the controls against a saved copy of GET /admin/laws instead of the snapshot.
"""'''
_WINDOW_UPDATE = '''                    tool_cats = reg.categories_for(tc.tool) if (reg and reg.has_tools()) else set()
                    if _is_outbound(tc, tool_cats):
                        win.record(tc.session_id, extract_outbound_texts(tc.args), step_now.timestamp())
'''


def render_harness(*, doc: str, use_ner: bool, rules_src: str, cases_src: str, functions: str,
                   runner_name: str, extra_imports: str = "", case_guard: str = "",
                   track_window: bool = False, runner_suffix: str = "") -> str:
    """Render the shared standalone pytest replay harness for testgen and regressions."""
    win_kw = (dict(engine_imports="_is_outbound, evaluate, matching_budget_rules",
                   window_import="from enforcer.window import SessionWindow, extract_outbound_texts\n",
                   steps_init="        win = SessionWindow()\n        ledger = BudgetLedger()\n",
                   window_arg="window=win, ", window_update=_WINDOW_UPDATE)
              if track_window else
              dict(engine_imports="evaluate, matching_budget_rules", window_import="",
                   steps_init="        ledger = BudgetLedger()\n", window_arg="", window_update=""))
    return HARNESS_TEMPLATE.format(doc=doc, extra_imports=extra_imports, use_ner=use_ner, rules=rules_src,
                                   cases=cases_src, runner_name=runner_name, case_guard=case_guard,
                                   runner_suffix=runner_suffix, functions=functions, **win_kw)


def generate_pytest(rules: list[Rule], use_ner: bool = False, name: str = "<this file>",
                    source: str = "<laws.json | policy.md>") -> str:
    """Deterministic source of a runnable pytest file proving every rule (allow + deny/escalate + attacks)."""
    rules = with_ids(list(rules))
    named = _named_cases(rules)
    cases = [c for _, c in named]
    dumped = _RULES.dump_python(rules, mode="json")
    xfail = "@pytest.mark.xfail({}, strict=True, reason={!r})\n"
    fn_blocks = [(xfail.format(*c["gap"]) if "gap" in c else "")
                 + f"def {fn}():\n    test_control_holds(CASES[{idx}])\n" for idx, (fn, c) in enumerate(named)]
    return render_harness(
        doc=_TESTGEN_DOC.format(name=name, source=source),
        use_ner=use_ner,
        rules_src=pformat(dumped, width=120, sort_dicts=False),
        cases_src=pformat(cases, width=120, sort_dicts=False),
        runner_name="test_control_holds",
        track_window=True,
        runner_suffix="\n\ntest_control_holds.__test__ = False",
        functions="\n\n".join(fn_blocks) + ("\n" if fn_blocks else ""),
    )


def load_rules(path: str) -> list[Rule]:
    """Load a saved copy of GET /admin/laws ({rules: [...]} or a list) as-is; compile a .md or .txt policy."""
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return _RULES.validate_python(raw["rules"] if isinstance(raw, dict) else raw)
    from parser import infer
    from parser.clauses import split_laws
    rules = []
    with open(path, encoding="utf-8") as f:
        laws = split_laws(f.read())
    for res, _ in (infer.parse_hybrid(law) for law in laws):
        if res.rejected:
            print(f"skipped ({res.rejected.reason}): {res.rejected.nl}", file=sys.stderr)
        rules += res.rules or []
    return rules


def demo_rules() -> list[Rule]:
    """demo.py's laws (LAWS + LATE_LAW) as the admin enacts them: proxy /admin/laws/compile -> confirm."""
    import secrets
    import tempfile

    import demo
    from enforcer.detectors import Detector
    from enforcer.proxy import create_server
    admin, rules = secrets.token_urlsafe(24), []
    with tempfile.TemporaryDirectory() as state:
        srv = create_server(state_dir=state, admin_token=admin, agent_token=secrets.token_urlsafe(24),
                            hmac_key=secrets.token_bytes(32), detector=Detector(use_ner=False))
        base = demo._start(srv)
        try:
            for lid, _, text in [*demo.LAWS, demo.LATE_LAW]:
                _, d = demo._http(base, "POST", "/admin/laws/compile", admin, {"text": text})
                s, c = demo._http(base, "POST", "/admin/laws/confirm", admin,
                                  {"draft_id": d["draft_id"], "override_low_confidence": True})
                if s != 200:
                    raise RuntimeError(f"demo law {lid} not enacted: {s} {c}")
                rules += _RULES.validate_python(c["added"])
        finally:
            srv.shutdown(), srv.server_close()
    return rules


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.testgen", description=__doc__.split("\n")[0])
    ap.add_argument("source", nargs="?", help="a saved copy of GET /admin/laws (.json) or a policy .md file")
    ap.add_argument("--demo", action="store_true", help="the demo.py laws, enacted via the admin API")
    ap.add_argument("-o", "--out", help="output test file (default: stdout)")
    ap.add_argument("--ner", action="store_true", help="use the spaCy NER backend for every case")
    a = ap.parse_args(argv)
    if a.demo == bool(a.source):
        ap.error("give a source or --demo")
    rules = demo_rules() if a.demo else load_rules(a.source)
    if not rules:
        print("no rules to prove", file=sys.stderr)
        return 1
    for r in with_ids(rules):
        if isinstance(r, ActionRule) and r.tool is None and not r.categories:
            what = "blocks EVERY tool call" if r.require == "none" and r.scope == "n/a" else "applies to every tool"
            print(f"warning: {r.id} {what} ({r.require}, scope {r.scope}): {r.nl[:80]!r}", file=sys.stderr)
    src = generate_pytest(rules, use_ner=a.ner, name=a.out or "<file>",
                          source="--demo" if a.demo else a.source)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(src)
        print(f"{len(rules)} rules -> {src.count(chr(10))} lines in {a.out}", file=sys.stderr)
    else:
        sys.stdout.write(src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
