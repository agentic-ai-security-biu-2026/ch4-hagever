#!/usr/bin/env python3
"""Policy Compiler: On-Demand Admin CLI (Parser + Enforcer Console).

Connect to a running background Police Proxy / MCP plugin whenever an admin needs
to compile and sign a new law, approve a quarantined tool, answer a held [y/N]
escalation, or inspect the hash-chained audit log — or run standalone with an
embedded loopback sandbox proxy:

    ./launch.sh
    .venv/bin/python chat_ui.py
    .venv/bin/python chat_ui.py --proxy-url http://127.0.0.1:8095 --admin-token ... --agent-token ...
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import select
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from enforcer.mcp_plugin import _read_dotenv
from enforcer.sandbox import PRESETS, SandboxClient
from parser import infer, rule_based
from parser.infer import HYBRID_THRESHOLD  # one source of truth
from parser.schema import ParseResult

LAW_PREFIX_RE = re.compile(r"^\s*/law\s+", re.IGNORECASE)
ALLOW_ONE = "Allow this one call? [y/N]"


def strip_law_prefix(text: str) -> str:
    return LAW_PREFIX_RE.sub("", text.strip(), count=1)


def run_parse(text: str, backend: str = "hybrid") -> tuple[ParseResult, float, str]:
    """Run selected backend ('hybrid' | 'model' | 'rules') -> (ParseResult, ms, label)."""
    clean = strip_law_prefix(text)
    t0 = time.perf_counter()
    if backend == "rules":
        res, used = rule_based.parse(clean), "rule_based"
    elif backend == "hybrid":
        res, used = infer.parse_hybrid(clean, threshold=HYBRID_THRESHOLD)
    else:
        res = infer.parse(clean)
        used = "onnx" if infer._model() is not None else "rule_based (fallback)"
    return res, (time.perf_counter() - t0) * 1000.0, used


def format_json(res: ParseResult) -> str:
    payload = res.model_dump(exclude_none=False)
    if payload.get("confidence"):
        payload["confidence"] = {k: round(v, 3) for k, v in payload["confidence"].items()}
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


def _ansi(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _use_color() else text


def _green(text: str, bold: bool = False) -> str:
    return _ansi("1;32" if bold else "32", text)


def _red(text: str, bold: bool = False) -> str:
    return _ansi("1;31" if bold else "31", text)


def _yellow(text: str, bold: bool = False) -> str:
    return _ansi("1;33" if bold else "33", text)


def _cyan(text: str, bold: bool = False) -> str:
    return _ansi("1;36" if bold else "36", text)


def _dim(text: str) -> str:
    return _ansi("2", text)


def _collect_entities(out: dict) -> list[str]:
    ents: set[str] = set()
    for f in out.get("findings") or []:
        if isinstance(f, dict) and f.get("entity"):
            ents.add(str(f["entity"]))
    for m in out.get("matched") or []:
        if isinstance(m, dict):
            for f in m.get("findings") or []:
                if isinstance(f, dict) and f.get("entity"):
                    ents.add(str(f["entity"]))
    return sorted(ents)


def _format_tool_result(label: str, status: int, out: dict, ms: float) -> str:
    decision = str(out.get("decision") or "").lower()
    err = out.get("error")
    revoked = bool(out.get("session_revoked"))
    if decision == "allow" and status < 400:
        header = _green("✔ ALLOW", bold=True)
        border_fn = _green
    elif decision == "escalate" or status == 202:
        header = _yellow("▲ ESCALATE", bold=True)
        border_fn = _yellow
    else:
        tag = "SESSION REVOKED · DENY" if revoked else (f"DENY ({err})" if err else "DENY")
        header = _red(f"✖ {tag}", bold=True)
        border_fn = _red
    lines = [
        border_fn("┌─ ") + _cyan("[ENFORCER · PROXY]", bold=True) + " " + header
        + _dim(f"  [{label} · HTTP {status} · {ms:.1f} ms]"),
    ]
    if out.get("reason"):
        lines.append(border_fn("│ ") + _ansi("1", "Reason: ") + str(out["reason"]))
    if out.get("executed"):
        lines.append(border_fn("│ ") + _green(f"Executed: {out['executed']}"))
    law_ids = [str(m.get("law_id")) for m in (out.get("matched") or []) if isinstance(m, dict) and m.get("law_id")]
    if law_ids:
        lines.append(border_fn("│ ") + _dim(f"Matched laws: {', '.join(law_ids)}"))
    ents = _collect_entities(out)
    if ents:
        lines.append(border_fn("│ ") + _red(f"Detected entities: {', '.join(ents)}", bold=True))
    if revoked:
        lines.append(border_fn("│ ") + _red("Honeytoken tripped — agent session revoked.", bold=True))
    lines.append(border_fn("└─ ") + _dim(f"tool={out.get('tool', label)} · session={out.get('session_id', 'default')}"))
    return "\n".join(lines)


def escalation_prompt(p: dict) -> str:
    """The admin's plain-language question for one held call (from GET /admin/escalations)."""
    return (f"[{', '.join(p.get('law_ids') or [])}] {p.get('readback') or 'Escalation requested.'}\n"
            f"The agent wants to: {p.get('args_display') or p.get('tool')}\n{ALLOW_ONE}")


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _box_line(content: str, width: int, border_fn) -> str:
    vis = len(ANSI_RE.sub("", content))
    pad = max(0, width - vis)
    return border_fn("║", bold=True) + content + (" " * pad) + border_fn("║", bold=True)


def _render_escalation_box(p: dict) -> str:
    laws = ", ".join(p.get("law_ids") or []) or "ESCALATE"
    rb = p.get("readback") or "Escalation requested."
    call_disp = p.get("args_display") or p.get("tool") or "?"
    if not _use_color():
        return escalation_prompt(p).removesuffix(ALLOW_ONE)
    line1 = "  [ENFORCER · HITL]  ▲ HUMAN APPROVAL REQUIRED (ESCALATION HELD)"
    line2 = f"  [{laws}] {rb}"
    line3 = f"  Tool call: {call_disp}"
    w = max(76, len(line1) + 2, len(line2) + 2, len(line3) + 2)
    top = _yellow("╔" + "═" * w + "╗", bold=True)
    mid = _yellow("╠" + "═" * w + "╣", bold=True)
    bot = _yellow("╚" + "═" * w + "╝", bold=True)
    return (
        "\n" + top + "\n"
        + _box_line(_yellow(line1, bold=True), w, _yellow) + "\n"
        + mid + "\n"
        + _box_line("  " + _yellow(f"[{laws}]", bold=True) + f" {rb}", w, _yellow) + "\n"
        + _box_line("  " + _ansi("1", "Tool call: ") + _cyan(call_disp, bold=True), w, _yellow) + "\n"
        + bot + "\n"
    )


def is_yes(answer: str | None) -> bool:
    """Only an explicit y/yes approves. Empty input, 'n' or anything else denies (fail closed)."""
    return str(answer or "").strip().lower() in ("y", "yes")


def answer_escalation(client: SandboxClient, p: dict, answer: str | None) -> tuple[int, dict]:
    """Send the admin's [y/N] answer, bound to the call hash the admin was shown."""
    s, out, _ = client.decide_escalation(p["escalation_id"], is_yes(answer), expected_call_hash=p.get("call_hash"))
    return s, out


def _read_line(timeout: float) -> str | None:
    """A line from stdin, '' on EOF, None if nothing came in `timeout` s (Unix). Elsewhere it just blocks."""
    if os.name != "nt":
        try:
            if not select.select([sys.stdin], [], [], timeout)[0]:
                return None
        except (OSError, ValueError):
            pass  # stdin is not selectable: block
    return sys.stdin.readline()


def run_cli(client: SandboxClient | None = None) -> None:
    """Unified Policy Compiler + Enforcer Admin CLI."""
    run_enforcer_cli(client or SandboxClient())


def _print_banner(client: SandboxClient, has_onnx: bool) -> None:
    mode = f"{'embedded sandbox ' if client.embedded else 'connected '}{client.base_url}"
    parser_note = (
        "zero LLM, offline ONNX CPU + rule-based veto"
        if has_onnx
        else "zero LLM, offline rule-based fallback"
    )
    if not _use_color():
        print(f"Enforcer Sandbox CLI ({'embedded ' if client.embedded else ''}{client.base_url})")
        print(
            "Commands: /law <text> | /parse <text> | /call <tool> <json_args> | /preset [n] | "
            "/grant step_up | /grant approval <tool>"
        )
        print(
            "          /tools | /approve-tool <name> <cat1> [cat2...] | /escalations | "
            "/approve <id> | /deny <id>"
        )
        print("          /time <HH:MM|live> | /laws | /audit | /quit")
        print("A held call asks 'Allow this one call? [y/N]': only y/yes allows it, anything else denies it.")
        return

    rows = [
        "  " + _ansi("1", "POLICY COMPILER — ADMIN CLI") + _dim(f"  ({mode})"),
        "SEP",
        "  " + _cyan("1. PARSER (Parliament · Compiler)", bold=True),
        "     Compiles plain EN/HE/ML rules into typed, tighten-only JSON laws with",
        f"     English read-back and HMAC-SHA256 signing ({parser_note}).",
        "  " + _green("2. ENFORCER (Police · Background MCP Proxy)", bold=True),
        "     Runs invisibly in front of MCP tools, enforcing signed laws, PII/evasion",
        "     detectors, honeytokens, HITL [y/N] gates, and zero-PII hash-chained audit.",
        "SEP",
        "  " + _green("● GREEN = ALLOW / SIGNED", bold=True) + "   "
        + _yellow("● YELLOW = ESCALATE [y/N] / WARN", bold=True) + "   "
        + _red("● RED = DENY / REJECT", bold=True),
        "SEP",
        "  " + _ansi("1", "Parser:") + "    type any rule directly (or " + _cyan("/law <text>")
        + ")  |  " + _cyan("/parse <text>") + _dim(" (dry-run)"),
        "  " + _ansi("1", "Enforcer:") + "  " + _cyan("/preset [1-8]") + " | "
        + _cyan("/call <tool> <json>") + " | " + _cyan("/grant step_up|approval <tool>"),
        "  " + _ansi("1", "Inspect:") + "   " + _cyan("/laws") + " | " + _cyan("/audit") + " | "
        + _cyan("/tools") + " | " + _cyan("/approve-tool") + " | " + _cyan("/time") + " | " + _cyan("/quit"),
        "  " + _yellow("Try [y/N] escalation:", bold=True) + " type "
        + _ansi("1", "Escalate shell_exec") + " → confirm → run " + _cyan("/preset 7"),
    ]
    w = max(len(ANSI_RE.sub("", r)) for r in rows if r != "SEP") + 2
    print(_cyan("╔" + "═" * w + "╗", bold=True))
    for r in rows:
        if r == "SEP":
            print(_cyan("╠" + "═" * w + "╣", bold=True))
        else:
            print(_box_line(r, w, _cyan))
    print(_cyan("╚" + "═" * w + "╝", bold=True))


def _confirm_draft(client: SandboxClient, draft_id: str, prompt_yn: str, override: bool, skip_msg: str) -> None:
    ans = input(_yellow(prompt_yn, bold=True)).strip().lower()
    confirmed = ans in ("y", "yes") if override else ans in ("", "y", "yes")
    if not confirmed:
        print(_yellow(skip_msg))
        return
    s2, cf, _ = client.confirm_law(draft_id, override_low_confidence=override)
    added = [r["id"] for r in cf.get("added", [])]
    if s2 < 400:
        print(_green("✔ SIGNED", bold=True) + f" [confirm HTTP {s2}] total={cf.get('total')} added={added}")
    else:
        print(_red("✖ CONFIRM FAILED", bold=True) + f" [confirm HTTP {s2}] {cf}")


def _compile_and_confirm(client: SandboxClient, policy_text: str) -> None:
    s, comp, ms = client.compile_law(policy_text)
    res = comp.get("result", {})
    rb = res.get("readback", comp)
    if res.get("rejected"):
        print(
            _cyan("[PARSER · COMPILER]", bold=True) + " " + _red("✖ REJECTED", bold=True)
            + _dim(f" [compile HTTP {s} · {ms:.1f} ms] ") + _red(str(rb))
        )
        print("  " + _red(f"Rejected: {res['rejected']}"))
        return
    if res.get("clarifications"):
        print(
            _cyan("[PARSER · COMPILER]", bold=True) + " "
            + _yellow("▲ CLARIFICATION REQUIRED (HELD FAIL-CLOSED)", bold=True)
            + _dim(f" [compile HTTP {s} · {ms:.1f} ms]")
        )
        print(f"  {rb}")
        print("Clarifications required (held fail-closed):")
        for q in res["clarifications"]:
            print(_yellow(f"  • {q}"))
        if res.get("rules"):
            _confirm_draft(
                client,
                comp["draft_id"],
                "Proceed and sign despite clarifications? [y/N] ",
                True,
                "Skipped (draft held fail-closed).",
            )
        return
    if res.get("low_confidence"):
        print(
            _cyan("[PARSER · COMPILER]", bold=True) + " " + _yellow("▲ LOW CONFIDENCE", bold=True)
            + _dim(f" [compile HTTP {s} · {ms:.1f} ms] ") + str(rb)
        )
    else:
        print(
            _cyan("[PARSER · COMPILER]", bold=True) + " " + _green("✔ COMPILED", bold=True)
            + _dim(f" [compile HTTP {s} · {ms:.1f} ms] ") + _ansi("1", str(rb))
        )
    if _use_color() and res.get("rules"):
        print(_dim(json.dumps(res["rules"], indent=2, ensure_ascii=False)))
    preview = comp.get("preview") or []
    if preview:
        rendered = ", ".join(f"{item['tool']}->{item['verdict']}" for item in preview)
        print(_dim(f"  Preview: {rendered}"))
    for tool_span, tres in (comp.get("tool_resolutions") or {}).items():
        if tres.get("matched") != "exact":
            cands = [c.get("tool") if isinstance(c, dict) else str(c) for c in tres.get("candidates", [])]
            print(_yellow(f"  Registry check for `{tool_span}`: {tres.get('matched')} (candidates={cands})"))
    is_low = bool(res.get("low_confidence"))
    prompt_yn = (
        "Confirm and sign low-confidence draft? [y/N] "
        if is_low
        else "Confirm and sign this law? [Y/n] "
    )
    _confirm_draft(client, comp["draft_id"], prompt_yn, is_low, "Skipped (draft not signed).")


def _cmd_parse(rest: str, backend: str) -> None:
    if not rest.strip():
        print("Usage: /parse <plain English, Hebrew, or multilingual policy>")
        return
    res, ms, used = run_parse(rest.strip(), backend)
    if res.rejected:
        print(
            _cyan("[PARSER · DRY-RUN]", bold=True) + " " + _red("✖ REJECTED", bold=True)
            + _dim(f" [{used} · {ms:.1f} ms] ") + _red(res.readback)
        )
    elif res.low_confidence or res.clarifications:
        print(
            _cyan("[PARSER · DRY-RUN]", bold=True) + " " + _yellow("▲ CLARIFY / LOW CONF", bold=True)
            + _dim(f" [{used} · {ms:.1f} ms] ") + res.readback
        )
    else:
        print(
            _cyan("[PARSER · DRY-RUN]", bold=True) + " " + _green("✔ PARSED", bold=True)
            + _dim(f" [{used} · {ms:.1f} ms] ") + _ansi("1", res.readback)
        )
    print(format_json(res))


def _valid_badge(valid: object) -> str:
    return _green("valid=True", bold=True) if valid else _red(f"valid={valid}", bold=True)


def _cmd_laws(client: SandboxClient) -> None:
    _, out, _ = client.list_laws()
    print(f"HMAC {_valid_badge(out.get('valid'))} ({len(out.get('rules', []))} laws)")
    for r in out.get("rules", []):
        v = str(r.get("verdict") or "")
        tag_text = f"[{r.get('type')}/{v}]"
        tag = _yellow(tag_text, bold=True) if v == "escalate" else _red(tag_text, bold=True)
        print(f"  {_cyan(str(r.get('id')))}: {tag} {r.get('nl')}")


def _cmd_audit(client: SandboxClient) -> None:
    _, out, _ = client.list_audit()
    print(f"Audit chain {_valid_badge(out.get('valid'))} ({len(out.get('entries', []))} entries)")
    for e in out.get("entries", [])[-15:]:
        oc = str(e["outcome"]).upper()
        if oc == "ALLOW":
            oc_c = _green(f"{oc:8s}", bold=True)
        elif "ESCALAT" in oc:
            oc_c = _yellow(f"{oc:8s}", bold=True)
        else:
            oc_c = _red(f"{oc:8s}", bold=True)
        print(
            f"  #{e['seq']} {oc_c} {e['tool']:16s} entities={e['detected_entities']} "
            f"{e['reason']} {_dim('(' + e['entry_hash'][:10] + ')')}"
        )


def _cmd_escalations(client: SandboxClient) -> None:
    _, out, _ = client.list_escalations()
    pending = out.get("pending", [])
    for p in pending:
        hint = _yellow(f"  Use /approve {p['escalation_id']} or /deny {p['escalation_id']}")
        print(_render_escalation_box(p) + hint)
    if not pending:
        print(_dim("  (none pending)"))


def _cmd_time(client: SandboxClient, rest: str) -> None:
    if not client.embedded:
        print(_yellow("Clock override is only available in embedded sandbox mode."))
        return
    try:
        print(_cyan("Simulated clock (Asia/Jerusalem):"), client.set_time_hhmm(rest.strip() or "live"))
    except ValueError as e:
        print(_red(f"Error: {e}"))


def _cmd_grant(client: SandboxClient, rest: str) -> None:
    parts = rest.split()
    if not parts:
        print("Usage: /grant step_up | /grant approval <tool_name>...")
        return
    if parts[0] == "step_up":
        s, out, _ = client.grant_session("default", step_up_auth=True)
    elif parts[0] == "approval":
        if len(parts) == 1:
            print(_yellow("Name the tool to approve, for example: /grant approval send_mail"))
            return
        s, out, _ = client.grant_session("default", approved_tools=parts[1:])
    else:
        print(_yellow("Unknown grant type (use step_up or approval)."))
        return
    print(_green(f"✔ GRANT HTTP {s}", bold=True) + f" {json.dumps(out)}")


def _cmd_decide(client: SandboxClient, cmd: str, rest: str) -> None:
    if not rest.strip():
        print(f"Usage: {cmd} <escalation_id>")
        return
    s, out, _ = client.decide_escalation(rest.strip(), cmd == "/approve")
    fn = _green if cmd == "/approve" else _red
    print(fn(f"[{cmd[1:]} HTTP {s}]", bold=True) + f" {json.dumps(out, indent=2)}")


def _cmd_tools(client: SandboxClient) -> None:
    _, out, _ = client.list_tools()
    tools = out.get("tools", {})
    print(f"Registry HMAC {_valid_badge(out.get('valid'))} ({len(tools)} tools)")
    for name, t in tools.items():
        st = str(t.get("status"))
        st_disp = _green(f"[{st}]", bold=True) if st == "approved" else _yellow(f"[{st}]", bold=True)
        print(f"  {name}: {st_disp} cats={t.get('categories')} hints={t.get('suggested_categories')}")


def _cmd_approve_tool(client: SandboxClient, rest: str) -> None:
    parts = rest.split()
    if len(parts) < 2:
        print("Usage: /approve-tool <tool_name> <cat1|none> [cat2...] [--ack]")
        return
    ack = False
    cats: list[str] = []
    for tok in parts[1:]:
        if tok == "--ack":
            ack = True
        elif tok.lower() not in ("none", "[]"):
            cats.append(tok)
    s, out, _ = client.approve_tool(parts[0], cats, acknowledge_dropped_categories=ack)
    fn = _green if s < 400 else _red
    print(fn(f"[approve-tool HTTP {s}]", bold=True) + f" {json.dumps(out, indent=2, ensure_ascii=False)}")


def _cmd_preset(client: SandboxClient, rest: str, call_in_background) -> None:
    if not rest.strip():
        for i, (name, p) in enumerate(PRESETS, 1):
            print(f"  {_cyan(str(i))}. {name} {_dim('(' + p['tool'] + ')')}")
        return
    try:
        name, p = PRESETS[int(rest.strip()) - 1]
    except (ValueError, IndexError):
        print(f"Usage: /preset [1-{len(PRESETS)}]")
        return

    def _send():
        return client.call_tool(
            p["tool"],
            p.get("args", {}),
            p.get("channel", "tool"),
            p.get("target_agent"),
            p.get("session_id"),
        )

    call_in_background(name, _send)


def _cmd_call(client: SandboxClient, rest: str, call_in_background) -> None:
    tool, _, raw_args = rest.strip().partition(" ")
    if not tool:
        print("Usage: /call <tool_name> [json_args]")
        return
    try:
        args = json.loads(raw_args) if raw_args.strip() else {}
    except json.JSONDecodeError as e:
        print(_red(f"Bad JSON args: {e}"))
        return

    def _send():
        return client.call_tool(tool, args, channel="outbound")

    call_in_background(tool, _send)


def _dispatch_command(client: SandboxClient, cmd: str, rest: str, backend: str, call_in_background) -> str:
    if cmd == "/parse":
        _cmd_parse(rest, backend)
    elif cmd == "/laws":
        _cmd_laws(client)
    elif cmd == "/audit":
        _cmd_audit(client)
    elif cmd == "/escalations":
        _cmd_escalations(client)
    elif cmd == "/time":
        _cmd_time(client, rest)
    elif cmd == "/law":
        if not rest.strip():
            print("Usage: /law <plain English or Hebrew policy>")
        else:
            _compile_and_confirm(client, rest.strip())
    elif cmd == "/grant":
        _cmd_grant(client, rest)
    elif cmd in ("/approve", "/deny"):
        _cmd_decide(client, cmd, rest)
    elif cmd == "/tools":
        _cmd_tools(client)
    elif cmd == "/approve-tool":
        _cmd_approve_tool(client, rest)
    elif cmd == "/preset":
        _cmd_preset(client, rest, call_in_background)
    elif cmd == "/call":
        _cmd_call(client, rest, call_in_background)
    else:
        print(_yellow(
            "Unknown command. Type any natural-language law directly, or use /law, /parse, /call, "
            "/preset, /grant, /tools, /approve-tool, /escalations, /approve, /deny, /time, /laws, /audit, /quit."
        ))
    return backend


def run_enforcer_cli(client: SandboxClient, poll_s: float = 0.5) -> None:
    """On-demand Admin Console (Parser + Enforcer) with color-coded allow/deny/escalate verdicts."""
    has_onnx = infer._model() is not None
    backend = "onnx+hybrid" if has_onnx else "rule_based"
    _print_banner(client, has_onnx)
    seen: set[str] = set()
    queue: list[dict] = []
    asking: dict | None = None

    def _prompt_str() -> str:
        if asking:
            return _yellow(f"{ALLOW_ONE} ", bold=True)
        return "\n" + _cyan(f"[{backend}] policy-cli > ", bold=True) if _use_color() else "\nenforcer > "

    def poll() -> None:
        _, out, _ = client.list_escalations()
        for p in out.get("pending", []):
            if p["escalation_id"] not in seen:
                seen.add(p["escalation_id"])
                queue.append(p)

    def call_in_background(label: str, send) -> None:  # the agent's call is held until the admin answers
        def run() -> None:
            s, out, ms = send()
            if _use_color():
                print("\n" + _format_tool_result(label, s, out, ms))
            else:
                print(f"\n[{label} · HTTP {s} · {ms:.1f} ms]\n{json.dumps(out, indent=2, ensure_ascii=False)}")
            print(_prompt_str().lstrip("\n"), end="", flush=True)

        threading.Thread(target=run, daemon=True).start()

    try:
        prompt_shown = False
        while True:
            if asking is None:
                with contextlib.suppress(OSError):
                    poll()
                if queue:
                    asking = queue.pop(0)
                    print(_render_escalation_box(asking), end="")
                    prompt_shown = False
            if not prompt_shown:
                print(_prompt_str(), end="", flush=True)
                prompt_shown = True
            try:
                line = _read_line(poll_s)
            except KeyboardInterrupt:
                line = ""
            if line is None:
                continue
            prompt_shown = False
            if line == "" and asking is None:  # EOF
                print()
                break
            if asking is not None:
                p, asking = asking, None
                s, out = answer_escalation(client, p, line)
                approved = is_yes(line)
                verb = "approved" if approved else "denied"
                badge = _green("✔ APPROVED (1-USE)", bold=True) if approved else _red("✖ DENIED BY HUMAN", bold=True)
                print(f"{badge} [{p['escalation_id']} {verb} · HTTP {s}] {out.get('error') or out.get('decision')}")
                if line == "":
                    print()
                    break
                continue
            raw = line.strip()
            if not raw:
                continue
            if not raw.startswith("/"):
                _compile_and_confirm(client, raw)
                continue
            cmd, _, rest = raw.partition(" ")
            cmd = cmd.lower()
            if cmd in ("/quit", "/exit"):
                break
            if cmd in ("/hybrid", "/model", "/rules"):
                backend = cmd[1:]
                print(_cyan(f"Parser preview backend switched to [{backend}] (used by /parse)."))
                continue
            backend = _dispatch_command(client, cmd, rest, backend, call_in_background)
    finally:
        client.close()


def _load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from repo .env without overriding already-set environment variables."""
    env_path = path or (Path(__file__).resolve().parent / ".env")
    for k, v in _read_dotenv(env_path.parent, env_path.name).items():
        os.environ.setdefault(k, v)


def _probe_proxy(url: str, timeout: float = 0.35) -> bool:
    """Return True if a Police Proxy responds on GET <url>/healthz."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/healthz", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def main() -> None:
    _load_dotenv()
    ap = argparse.ArgumentParser(description="On-demand Admin CLI (Parser + Enforcer console) for Policy Compiler.")
    ap.add_argument("--embedded", action="store_true", help="Force a fresh embedded loopback sandbox proxy.")
    ap.add_argument(
        "--proxy-url",
        default=os.environ.get("PROXY_URL"),
        help="External Police Proxy URL (auto-detects http://127.0.0.1:$ENFORCER_PORT if running).",
    )
    ap.add_argument(
        "--admin-token",
        default=os.environ.get("ADMIN_TOKEN"),
        help="Admin token (reads .env / ADMIN_TOKEN).",
    )
    ap.add_argument(
        "--agent-token",
        default=os.environ.get("AGENT_TOKEN"),
        help="Agent token (reads .env / AGENT_TOKEN).",
    )
    args = ap.parse_args()

    proxy_url = None if args.embedded else args.proxy_url
    admin_token = args.admin_token
    agent_token = args.agent_token

    if not args.embedded and proxy_url is None:
        port = os.environ.get("ENFORCER_PORT", "8095")
        candidate = f"http://127.0.0.1:{port}"
        if _probe_proxy(candidate):
            proxy_url = candidate
            admin_token = admin_token or "admin-dev"
            agent_token = agent_token or "agent-dev"
    elif proxy_url is not None:
        admin_token = admin_token or "admin-dev"
        agent_token = agent_token or "agent-dev"

    client = SandboxClient(base_url=proxy_url, admin_token=admin_token, agent_token=agent_token)
    run_enforcer_cli(client)


if __name__ == "__main__":
    main()
