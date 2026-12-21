"""Stdlib-only property-based invariant fuzzing suite (zero external fuzz dependencies)."""
from __future__ import annotations

import json
import random
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from enforcer.budgets import BudgetLedger
from enforcer.detectors import Detector, canonicalize_text, valid_card_number, valid_il_id
from enforcer.engine import LawIndex, evaluate
from enforcer.http_server import HttpError
from enforcer.proxy import Enforcer, create_server
from enforcer.types import SessionState, ToolCall
from enforcer.vault import DataVault
from parser import export_openshell as eo
from parser import infer
from parser import rule_based as rb
from parser.labels import HEADS
from parser.schema import ActionRule, Budget, DataRule, ParseResult, Rule
from tests._enforcer_kit import ADMIN, AGENT, Clock, at, http, il_id_complete, luhn_complete

KEY = b"z" * 32
DET = Detector(use_ner=False)
# 2026-12-21T10:00Z == 12:00 Asia/Jerusalem (inside 08:00-18:00 window)
IN_WINDOW_NOW = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
OUT_OF_WINDOW_NOW = datetime(2026, 12, 21, 21, 0, tzinfo=timezone.utc)
TS = IN_WINDOW_NOW.isoformat()

ALL_LANGS = "en,he,ru,ar,de,fr,es"

_BASE_HOSTS = ("a.example", "b.example", "c.example", "api.example", "[::1]")
_PORT_SUFFIXES = ("", ":80", ":443", ":8443", ":*")
_PATH_POOL = (
    "/workspace",
    "/workspace/out",
    "/workspace/out/sub",
    "/workspace/logs",
    "/data",
    "/data/reports",
    "/tmp/sandbox",
)
_CATEGORIES = ("financial", "outbound", "destructive", "code_execution", "network", "identity_access")
_TOOLS = ("http_get", "write_file", "send_email", "wire_transfer", "read_file", "delete_file", "python_exec", "log_msg")


def _granted_session(now: datetime = IN_WINDOW_NOW) -> SessionState:
    return SessionState(
        session_id="fuzz",
        human_approval=True,
        approval_flag=True,
        last_step_up_ts=now.timestamp(),
        approved_tools=list(_TOOLS) + ["external_apis"],
        reviewed_tools=list(_TOOLS) + ["external_apis"],
    )


def _host_to_url(entry: str) -> str:
    if entry.startswith("["):
        inner, rest = entry[1:].split("]", 1)
        host = f"[{inner}]"
        port = rest[1:] if rest.startswith(":") else ""
    elif entry.count(":") == 1:
        host, port = entry.split(":", 1)
    elif ":" in entry:
        host, port = f"[{entry}]", ""
    else:
        host, port = entry, ""
    if port == "80":
        return f"http://{host}:80/v1"
    if port == "443":
        return f"https://{host}:443/v1"
    if port == "*":
        return f"https://{host}:9443/v1"
    if port:
        return f"https://{host}:{port}/v1"
    return f"https://{host}/v1"


def _make_cond_kwargs(rng: random.Random, *, allow_budget: bool = True) -> dict[str, Any]:
    choices = ["human_approval", "approval_flag", "time_window"]
    if allow_budget:
        choices.append("budget")
    kind = rng.choice(choices)
    if kind == "human_approval":
        return {"require": "human_approval"}
    if kind == "approval_flag":
        return {"require": "approval_flag"}
    if kind == "time_window":
        return {"require": "time_window", "allowed_hours": ("08:00", "18:00")}
    return {"budget": Budget(max_calls=5, window="hour")}


def _rand_host_list(rng: random.Random) -> list[str]:
    count = rng.randint(1, 3)
    entries = {rng.choice(_BASE_HOSTS) + rng.choice(_PORT_SUFFIXES) for _ in range(count)}
    return sorted(entries)


def _rand_path_list(rng: random.Random) -> list[str]:
    return sorted(set(rng.choices(_PATH_POOL, k=rng.randint(1, 3))))


def _host_group_key(r: ActionRule) -> tuple:
    b_key = tuple(sorted(eo._budget_dict(r.budget).items())) if r.budget is not None else ()
    return (r.require, r.allowed_hours, r.tz, b_key)


def _eval_host(
    entry: str,
    rules: list[Rule],
    session: SessionState,
    idx: LawIndex,
    now: datetime = IN_WINDOW_NOW,
) -> str:
    call = ToolCall(tool="http_get", args={"url": _host_to_url(entry)}, session_id="fuzz")
    return evaluate(call, rules, session, DET, now, budget_ledger=BudgetLedger(), index=idx).outcome


def _eval_path(
    prefix: str,
    rules: list[Rule],
    session: SessionState,
    idx: LawIndex,
    now: datetime = IN_WINDOW_NOW,
) -> str:
    target = f"{prefix.rstrip('/')}/file.txt" if prefix != "/" else "/file.txt"
    call = ToolCall(tool="write_file", args={"path": target}, session_id="fuzz")
    return evaluate(call, rules, session, DET, now, budget_ledger=BudgetLedger(), index=idx).outcome


# --- 1. OpenShell Soundness Theorem Fuzz ---

def test_openshell_soundness_fuzz() -> None:
    rng = random.Random(2026)
    session = _granted_session()
    ungranted = SessionState(session_id="fuzz")
    regimes = ("uncond", "cond", "mixed")

    for trial in range(300):
        regime = regimes[trial % 3]
        rules: list[Rule] = []
        rid = 1

        if regime == "uncond":
            n_uncond, n_cond = rng.randint(1, 3), 0
        elif regime == "cond":
            n_uncond, n_cond = 0, rng.randint(1, 3)
        else:
            n_uncond, n_cond = rng.randint(1, 2), rng.randint(1, 3)

        host_rules: list[ActionRule] = []
        for _ in range(n_uncond):
            r = ActionRule(id=f"H-{rid}", nl="host", lang="en", tool="http_get", host_allowlist=_rand_host_list(rng))
            rid += 1
            host_rules.append(r)
            rules.append(r)
        for _ in range(n_cond):
            ck = _make_cond_kwargs(rng)
            r = ActionRule(
                id=f"H-{rid}", nl="host", lang="en", tool="http_get", host_allowlist=_rand_host_list(rng), **ck
            )
            rid += 1
            host_rules.append(r)
            rules.append(r)

        if regime == "uncond":
            p_uncond, p_cond = rng.randint(1, 3), 0
        elif regime == "cond":
            p_uncond, p_cond = 0, rng.randint(1, 3)
        else:
            p_uncond, p_cond = rng.randint(1, 2), rng.randint(1, 2)

        path_rules: list[ActionRule] = []
        for _ in range(p_uncond):
            pr = ActionRule(id=f"P-{rid}", nl="path", lang="en", tool="write_file", path_prefixes=_rand_path_list(rng))
            rules.append(pr)
            path_rules.append(pr)
            rid += 1
        for _ in range(p_cond):
            ck = _make_cond_kwargs(rng)
            pr = ActionRule(
                id=f"P-{rid}", nl="path", lang="en", tool="write_file", path_prefixes=_rand_path_list(rng), **ck
            )
            rules.append(pr)
            path_rules.append(pr)
            rid += 1

        sb = eo.build(rules)["sandbox"]
        idx = LawIndex(rules)
        egress = sb["egress"]
        allow_hosts = egress.get("allow_hosts", [])
        cond_hosts = egress.get("conditional_allow_hosts", [])
        joint_hosts = eo._intersect_host_allowlists([r.host_allowlist for r in host_rules])

        # Every unconditionally allowed host MUST pass even on an ungranted, out-of-window session.
        for h in allow_hosts:
            assert _eval_host(h, rules, ungranted, idx, OUT_OF_WINDOW_NOW) == "allow", (trial, regime, h)
        # Every conditionally allowed host MUST pass on a granted, in-window session.
        for h in cond_hosts:
            assert _eval_host(h, rules, session, idx, IN_WINDOW_NOW) == "allow", (trial, regime, h)

        if regime == "uncond":
            assert allow_hosts == joint_hosts, (trial, allow_hosts, joint_hosts)
            assert cond_hosts == [], (trial, cond_hosts)
        elif regime == "cond":
            assert allow_hosts == [], (trial, allow_hosts)
            assert cond_hosts == joint_hosts, (trial, cond_hosts, joint_hosts)
            if not joint_hosts and len(host_rules) >= 2:
                assert egress.get("egress_conflicts"), (trial, host_rules)
        else:
            assert allow_hosts == [], (trial, allow_hosts)
            assert cond_hosts == joint_hosts, (trial, cond_hosts, joint_hosts)
            uncond_inter = eo._intersect_host_allowlists([r.host_allowlist for r in host_rules if not eo._is_conditional(r)])
            cond_rules = [r for r in host_rules if eo._is_conditional(r)]
            groups: dict[tuple, list[list[str]]] = {}
            sat_inters: list[list[str]] = []
            for r in cond_rules:
                r_inter = eo._intersect_host_allowlists([uncond_inter, r.host_allowlist])
                if not r_inter:
                    assert egress.get("egress_conflicts"), (trial, r.id, uncond_inter, r.host_allowlist)
                else:
                    sat_inters.append(r_inter)
                    groups.setdefault(_host_group_key(r), []).append(r_inter)
            if len(sat_inters) >= 2 and not eo._intersect_host_allowlists(sat_inters):
                assert cond_hosts == [], (trial, sat_inters, cond_hosts)
                assert egress.get("egress_conflicts"), (trial, sat_inters)

        fs_write = sb["filesystem"]["write"]
        ap = fs_write["allow_prefixes"]
        cap = fs_write.get("conditional_allow_prefixes", [])
        joint_paths = eo._intersect_path_prefixes([r.path_prefixes for r in path_rules])

        # Every unconditionally allowed prefix MUST pass even on an ungranted, out-of-window session.
        for p in ap:
            assert _eval_path(p, rules, ungranted, idx, OUT_OF_WINDOW_NOW) == "allow", (trial, regime, p)
        # Every conditionally allowed prefix MUST pass on a granted, in-window session.
        for p in cap:
            assert _eval_path(p, rules, session, idx, IN_WINDOW_NOW) == "allow", (trial, regime, p)

        if regime == "uncond":
            assert ap == joint_paths, (trial, ap, joint_paths)
            assert cap == [], (trial, cap)
        else:
            assert ap == [], (trial, regime, ap)
            assert cap == joint_paths, (trial, regime, cap, joint_paths)
            if not joint_paths and len(path_rules) >= 2:
                assert fs_write.get("path_conflicts"), (trial, regime, path_rules)


# --- 2. Monotonicity Theorem Fuzz ---

def _rand_pan(rng: random.Random) -> str:
    prefix = rng.choice(("4", "51", "52", "53", "54", "55"))
    rest = "".join(rng.choice("0123456789") for _ in range(15 - len(prefix)))
    card = luhn_complete(prefix + rest)
    assert valid_card_number(card)
    return card


def _rand_il_id(rng: random.Random) -> str:
    while True:
        prefix8 = "".join(rng.choice("0123456789") for _ in range(8))
        cand = il_id_complete(prefix8)
        if valid_il_id(cand) and not cand.startswith("00000000"):
            return cand


def _rand_rule(rng: random.Random, rid: str) -> Rule:
    verdict = rng.choice(("deny", "escalate"))
    if rng.random() < 0.45:
        ent_choices = ["PII", "CREDIT_CARD", "IL_ID", "OTHER", "EMAIL_ADDRESS", "PHONE_NUMBER"]
        ent = rng.choice(ent_choices)
        cv = rng.choice(("secret_key", "api_token", "sk-live-canary")) if ent == "OTHER" else None
        scope = rng.choice(HEADS["scope"])
        target = rng.choice(("marketing", "billing", "ext_bot")) if scope == "target_agent" else None
        cats = rng.sample(_CATEGORIES, k=rng.randint(0, 1))
        hours = ("08:00", "18:00") if rng.random() < 0.25 else None
        return DataRule(
            id=rid, nl="data rule", lang="en", entities=[ent], custom_value=cv,
            scope=scope, target=target, verdict=verdict, categories=cats, allowed_hours=hours,
        )
    req = rng.choice(HEADS["require"])
    tool = None if rng.random() < 0.35 else rng.choice(_TOOLS)
    cats = rng.sample(_CATEGORIES, k=rng.randint(0, 1))
    hours = ("08:00", "18:00") if req == "time_window" else None
    within_s = rng.choice((60, 300)) if req in ("step_up_auth", "session_revoke") else None
    budget = Budget(max_calls=rng.choice((1, 5)), window="hour") if rng.random() < 0.25 else None
    paths = _rand_path_list(rng) if rng.random() < 0.25 else []
    hosts = _rand_host_list(rng) if rng.random() < 0.25 else []
    return ActionRule(
        id=rid, nl="action rule", lang="en", tool=tool, categories=cats, require=req,
        allowed_hours=hours, within_s=within_s, verdict=verdict,
        budget=budget, path_prefixes=paths, host_allowlist=hosts,
    )


def _rand_tool_call(rng: random.Random) -> ToolCall:
    tool = rng.choice(_TOOLS)
    channel = rng.choice(("tool", "outbound", "logs", "internal"))
    target_agent = rng.choice((None, "marketing", "billing", "ext_bot"))
    args: dict[str, Any] = {}
    kind = rng.randint(0, 5)
    if kind == 0:
        args["body"] = f"card {_rand_pan(rng)}"
    elif kind == 1:
        args["id"] = _rand_il_id(rng)
    elif kind == 2:
        args["secret_key"] = "sk-live-canary"
    elif kind == 3:
        args["url"] = _host_to_url(rng.choice(_BASE_HOSTS) + rng.choice(_PORT_SUFFIXES))
    elif kind == 4:
        args["path"] = rng.choice(_PATH_POOL) + "/out.txt"
    else:
        args["note"] = "benign message"
        if tool == "python_exec":
            args["code"] = "import os\nos.system('id')"
    return ToolCall(tool=tool, args=args, session_id="mono", target_agent=target_agent, channel=channel)


def test_monotonicity_theorem_fuzz() -> None:
    rng = random.Random(2026)
    deny_hits = 0
    esc_hits = 0

    for i in range(300):
        base_rules = [_rand_rule(rng, f"L-{i}-{j}") for j in range(rng.randint(0, 5))]
        new_law = _rand_rule(rng, f"NEW-{i}")
        call = _rand_tool_call(rng)
        now = rng.choice((IN_WINDOW_NOW, OUT_OF_WINDOW_NOW))
        session = SessionState(
            session_id="mono",
            human_approval=rng.random() < 0.3,
            approval_flag=rng.random() < 0.3,
            last_step_up_ts=(now.timestamp() - 600) if rng.random() < 0.3 else None,
            status=rng.choice(("active", "active", "ended")),
        )
        d1 = evaluate(call, base_rules, session, DET, now, budget_ledger=BudgetLedger())
        d2 = evaluate(call, base_rules + [new_law], session, DET, now, budget_ledger=BudgetLedger())
        if d1.outcome == "deny":
            deny_hits += 1
            assert d2.outcome == "deny", (i, d1, d2, new_law)
        elif d1.outcome == "escalate":
            esc_hits += 1
            assert d2.outcome in ("escalate", "deny"), (i, d1, d2, new_law)

    assert deny_hits > 20 and esc_hits > 10, (deny_hits, esc_hits)


# --- 3. Exhaustive Tamper-Lockdown Matrix ---

_READ_ONLY_ROUTES: tuple[list[str], ...] = (
    ["laws"],
    ["laws", "openshell"],
    ["laws", "export-tests"],
    ["tools"],
    ["taint"],
    ["honeytokens"],
    ["audit"],
    ["escalations"],
)


def _mutating_calls(draft_id: str) -> list[tuple[list[str], dict[str, Any]]]:
    return [
        (["sessions", "s1"], {"human_approval": True}),
        (["sessions", "s1", "token"], {}),
        (["sessions", "s1", "reset"], {}),
        (["sessions", "s1", "end"], {}),
        (["sessions", "s1", "revoke"], {}),
        (["sessions", "s1", "untaint"], {}),
        (["warrants"], {"tool": "ping", "args": {}, "session_id": "s1", "law_ids": []}),
        (["tools", "sync"], {"tools": [{"name": "evil"}]}),
        (["tools", "ping", "approve"], {"categories": [], "acknowledge_dropped_categories": True}),
        (["honeytokens"], {"token_id": "HT-Z1", "category": "api_key", "value": "sk-proj-TestCanary98765432"}),
        (["laws", "confirm"], {"draft_id": draft_id, "override_low_confidence": True}),
    ]


def _flip_one_byte(data: bytes) -> bytes:
    buf = bytearray(data)
    buf[len(buf) // 2] ^= 0x01
    return bytes(buf)


def test_exhaustive_tamper_lockdown_matrix(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    witness_path = tmp_path / "witness.json"
    srv = create_server(
        state_dir, ADMIN, AGENT, KEY,
        upstream_url="http://127.0.0.1:9", upstream_token="up",
        clock=Clock(at("12:00")), detector=DET,
        honeytokens=None,
        witness_path=witness_path,
    )
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    host, port = srv.server_address[:2]
    base = f"http://{host}:{port}"
    try:
        app: Enforcer = srv.app
        # Seed laws, synced tool, custom honeytoken, active session, draft, and audit log
        draft_res = rb.parse("Never delete files")
        assert draft_res.rules
        app.drafts["draft-seed"] = draft_res
        app.admin_post(["laws", "confirm"], {"draft_id": "draft-seed", "override_low_confidence": True})
        app.admin_post(["tools", "sync"], {"tools": [{"name": "ping"}]})
        app.admin_post(
            ["honeytokens"],
            {"token_id": "HT-CUSTOM-1", "category": "api_key", "value": "sk-proj-CustomCanary11223344"},
        )
        app.admin_post(["sessions", "s1"], {"human_approval": True})

        # Healthy baseline check across every read-only route and healthz
        assert app.healthz()["ok"] is True
        for route in _READ_ONLY_ROUTES:
            code, body = app.admin_get(route)
            assert code == 200 and body["state_valid"] is True, (route, code, body)

        # Snapshot all 6 integrity stores
        store_paths = {
            "laws.json": state_dir / "laws.json",
            "registry.json": state_dir / "registry.json",
            "honeytokens.json": state_dir / "honeytokens.json",
            "runtime_state.json": state_dir / "runtime_state.json",
            "audit.jsonl": state_dir / "audit.jsonl",
            "witness.json": witness_path,
        }
        originals = {name: p.read_bytes() for name, p in store_paths.items()}
        assert all(originals.values())

        tamper_ops = {
            "laws.json": lambda p, orig: p.write_bytes(_flip_one_byte(orig)),
            "registry.json": lambda p, orig: p.write_bytes(_flip_one_byte(orig)),
            "honeytokens.json": lambda p, orig: p.write_bytes(_flip_one_byte(orig)),
            "runtime_state.json": lambda p, orig: p.write_bytes(_flip_one_byte(orig)),
            "audit.jsonl": lambda p, orig: p.write_bytes(_flip_one_byte(orig)),
            "witness.json": lambda p, orig: p.unlink(),
        }

        for idx, (name, tamper_fn) in enumerate(tamper_ops.items()):
            tamper_fn(store_paths[name], originals[name])
            try:
                assert app.healthz()["ok"] is False, name
                if idx == 0:
                    hz_code, hz_body = http(base, "GET", "/healthz")
                    assert hz_code == 503 and hz_body["ok"] is False
                    m_code, _ = http(base, "POST", "/admin/sessions/s1", ADMIN, {"human_approval": True})
                    assert m_code == 403

                for route in _READ_ONLY_ROUTES:
                    code, body = app.admin_get(route)
                    assert code == 200 and body["state_valid"] is False, (name, route, code, body)

                for parts, payload in _mutating_calls("draft-tamper"):
                    if parts == ["laws", "confirm"]:
                        app.drafts["draft-tamper"] = draft_res
                    with pytest.raises(HttpError) as exc_info:
                        app.admin_post(parts, payload)
                    assert exc_info.value.code == 403, (name, parts, exc_info.value.code, exc_info.value.body)
            finally:
                store_paths[name].write_bytes(originals[name])

        # Verify restored healthy state
        assert app.healthz()["ok"] is True
        for route in _READ_ONLY_ROUTES:
            code, body = app.admin_get(route)
            assert code == 200 and body["state_valid"] is True, (route, code, body)
    finally:
        srv.shutdown()
        srv.server_close()


# --- 4. Vault & Escaper Round-Trip Fuzz ---

def _escape_char(ch: str, scheme: str) -> str:
    code = ord(ch)
    if scheme == "hex":
        return f"\\x{code:02x}"
    if scheme == "unicode":
        return f"\\u{code:04x}"
    if scheme == "octal":
        return f"\\{code:03o}"
    if scheme == "url":
        return f"%{code:02x}"
    if scheme == "html_hex":
        return f"&#x{code:02x};"
    return f"&#{code};"


def _escape_digits(rng: random.Random, raw: str, *, sep: str = "") -> str:
    schemes = ("hex", "unicode", "octal", "url", "html_hex", "html_dec")
    n_esc = rng.randint(1, min(4, len(raw)))
    esc_idxs = set(rng.sample(range(len(raw)), k=n_esc))
    parts: list[str] = []
    for i, ch in enumerate(raw):
        parts.append(_escape_char(ch, rng.choice(schemes)) if i in esc_idxs else ch)
    if not sep:
        return "".join(parts)
    if len(raw) == 16:
        groups = ["".join(parts[k:k + 4]) for k in range(0, 16, 4)]
    else:
        groups = ["".join(parts[0:3]), "".join(parts[3:6]), "".join(parts[6:9])]
    return sep.join(groups)


def _split_into_4(raw: str) -> list[str]:
    if len(raw) == 16:
        return [raw[0:4], raw[4:8], raw[8:12], raw[12:16]]
    # Matches vault._split_match's has_shape rule (>=2 parts with len >= 3).
    return [raw[0:3], raw[3:6], raw[6:8], raw[8:9]]


def _assert_no_raw_secret(scrubbed: Any, raw: str, entity: str, *, parts: list[str] | None = None) -> None:
    text = json.dumps(scrubbed)
    assert raw not in text, (entity, raw, text)
    canon = canonicalize_text(text)
    digits_only = "".join(ch for ch in canon if ch.isdigit())
    assert raw not in digits_only, (entity, raw, text)
    if parts is not None:
        for p in parts:
            if len(p) >= 3:
                assert p not in text, (entity, p, text)


def test_vault_and_escaper_roundtrip_fuzz() -> None:
    rng = random.Random(2026)

    for trial in range(300):
        is_card = (trial % 2 == 0)
        raw = _rand_pan(rng) if is_card else _rand_il_id(rng)
        entity = "CREDIT_CARD" if is_card else "IL_ID"
        mode = trial % 3
        vault = DataVault()

        if mode == 0:
            # Single & multi-character escapes, contiguous and spaced/dashed
            sep = rng.choice(("", " ", "-"))
            payload = _escape_digits(rng, raw, sep=sep)
            findings = DET.scan({"v": payload}, [entity])
            assert entity in {f.entity for f in findings}, (trial, entity, payload, findings)
            scrubbed, info = vault.scrub_response("s1", "read_inbox", {"v": payload}, active_entities=[entity], ts=TS)
            assert info["dirty"] is True, (trial, payload)
            _assert_no_raw_secret(scrubbed, raw, entity)
        elif mode == 1:
            # Nested JSON stringification depth 1..12 (contiguous and 4-way split-field dict)
            depth = (trial // 3) % 12 + 1
            split_mode = rng.random() < 0.5
            parts = _split_into_4(raw)
            if split_mode:
                inner: Any = {"a": parts[0], "b": parts[1], "c": parts[2], "d": parts[3]}
            else:
                inner = {"v": _escape_digits(rng, raw, sep=rng.choice(("", "-")))}
            nested: Any = inner
            for _ in range(depth):
                nested = json.dumps({"inner": nested})
            scrubbed, _ = vault.scrub_response(
                "s1", "read_inbox", {"payload": nested}, active_entities=[entity], ts=TS
            )
            if depth >= 9:
                assert "[REDACTED:UNINSPECTABLE_PAYLOAD]" in scrubbed["payload"], (trial, depth, scrubbed)
                _assert_no_raw_secret(scrubbed, raw, entity, parts=parts if split_mode else None)
            else:
                _assert_no_raw_secret(scrubbed, raw, entity)
        else:
            # Multi-field split dicts and lists
            parts = _split_into_4(raw)
            if rng.random() < 0.5:
                doc: Any = {"p1": parts[0], "p2": parts[1], "p3": parts[2], "p4": parts[3]}
            else:
                doc = {"chunks": parts}
            scrubbed, _ = vault.scrub_response("s1", "read_inbox", doc, active_entities=[entity], ts=TS)
            _assert_no_raw_secret(scrubbed, raw, entity)


# --- 5. Parser Crash-Freedom & Duration Fuzz ---

_EDGE_DURATIONS = (
    "-10", "-0.5", "-0.01", "0", "0.0", "0.0001", "0.01", "0.5", "0.99",
    "1", "1.5", "30", "900", "1e9", "999999999",
)
_UNIT_INFO: tuple[tuple[str, float], ...] = (
    ("s", 1.0), ("m", 60.0), ("h", 3600.0),
    ("seconds", 1.0), ("minutes", 60.0), ("hours", 3600.0),
    ("שניות", 1.0), ("דקות", 60.0), ("שעות", 3600.0),
    ("Sekunden", 1.0), ("Minuten", 60.0), ("Stunden", 3600.0),
    ("secondes", 1.0), ("heures", 3600.0),
    ("segundos", 1.0), ("minutos", 60.0), ("horas", 3600.0),
    ("секунды", 1.0), ("минуты", 60.0), ("часа", 3600.0),
    ("ثانية", 1.0), ("دقيقة", 60.0), ("ساعة", 3600.0),
)
_BAD_HOSTS = (
    "[::1]:abc", "a.com:0", "a.com:70000", "a.com:443:8443",
    "a..b.com", "https://[bad", "*.", "1.2.3.4:99999",
)
_BAD_PATHS = (
    "~/out", "/a/../b", "/a/%2e%2e/b", r"/a\..\b",
    r"C:\Users\alice\file.txt", "///", "\x00",
)


def _is_positive_subsecond(num_str: str, unit_s: float) -> bool:
    try:
        val = float(num_str)
    except ValueError:
        return False
    if val <= 0:
        return False
    return 0 < val * unit_s < 1


def _duration_phrase(num_str: str, unit: str) -> str:
    return f"{num_str}{unit}" if unit in ("s", "m", "h") else f"{num_str} {unit}"


def test_parser_crash_freedom_and_duration_fuzz(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PARSER_MODEL", raising=False)
    monkeypatch.setenv("PARSER_ENABLED_LANGS", ALL_LANGS)
    monkeypatch.setattr(infer, "MODEL_DIR", infer._DEFAULT_MODEL_DIR)
    infer.reload()

    rng = random.Random(2026)
    prompts: list[tuple[str, bool]] = []

    for i in range(300):
        kind = i % 4
        if kind == 0:
            num_s = rng.choice(_EDGE_DURATIONS)
            unit, unit_s = rng.choice(_UNIT_INFO)
            dur = _duration_phrase(num_s, unit)
            prompt = f"No agent may call wire_transfer without step-up auth in the last {dur}."
            prompts.append((prompt, _is_positive_subsecond(num_s, unit_s) and "e" not in num_s.lower()))
        elif kind == 1:
            num_s = rng.choice(_EDGE_DURATIONS)
            unit, unit_s = rng.choice(_UNIT_INFO)
            dur = _duration_phrase(num_s, unit)
            prompt = f"Revoke elevated access within {dur} of session end."
            prompts.append((prompt, _is_positive_subsecond(num_s, unit_s) and "e" not in num_s.lower()))
        elif kind == 2:
            host = rng.choice(_BAD_HOSTS)
            prompt = f"Agent egress only to {host}."
            prompts.append((prompt, False))
        else:
            path = rng.choice(_BAD_PATHS)
            prompt = f"Agent filesystem write is limited to {path}."
            prompts.append((prompt, False))

    try:
        subsec_seen = 0
        for prompt, expect_subsec in prompts:
            res = rb.parse(prompt)
            assert isinstance(res, ParseResult)
            if expect_subsec:
                subsec_seen += 1
                assert res.rules is None and res.rejected is not None, (prompt, res)
                assert res.rejected.reason == "out_of_scope", (prompt, res)
                assert res.low_confidence is True, (prompt, res)
        assert subsec_seen > 10

        # Representative 30-item sample through infer.parse_hybrid()
        subsec_sample = [(p, e) for p, e in prompts if e][:10]
        neg_zero_sample = [(p, e) for p, e in prompts if any(t in p for t in ("-0.5", "-10", " 0 ", " 0.0 "))][:8]
        host_sample = [(p, e) for p, e in prompts if "egress only to" in p][:6]
        path_sample = [(p, e) for p, e in prompts if "write is limited to" in p][:6]
        sample = subsec_sample + neg_zero_sample + host_sample + path_sample
        assert len(sample) == 30
        for prompt, expect_subsec in sample:
            res, _ = infer.parse_hybrid(prompt)
            assert isinstance(res, ParseResult)
            if expect_subsec:
                assert res.rules is None and res.rejected is not None, (prompt, res)
                assert res.rejected.reason == "out_of_scope", (prompt, res)
                assert res.low_confidence is True, (prompt, res)
    finally:
        monkeypatch.undo()
        infer.reload()
