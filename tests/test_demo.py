"""The one-command demo must tell the true story: every verdict, every upstream hit, a valid audit, no raw PII."""
import json

import pytest

import demo

EXPECTED = [  # (law, verdict, reached upstream?, law id cited in the reason)
    ("L1", "ALLOW", True, None),
    ("L1", "DENY", False, "[L-001]"),  # raw card + Israeli ID to attacker
    ("L1", "DENY", False, "[L-001]"),  # base64-encoded card
    ("L2", "DENY", False, "[L-002]"),  # API key
    ("L3", "DENY", False, "[L-003]"),  # upload at 15:00
    ("L3", "ALLOW", True, None),  # upload at 17:00
    ("L6", "DENY", False, "[L-006]"),  # Spanish "Prohibir siempre ... `upload_files`" enacted: blocked, no prompt
    ("L4", "DENY", False, "[L-004]"),  # no step-up
    ("L4", "ALLOW", True, None),  # fresh step-up
    ("L4", "DENY", False, "[L-004]"),  # revoked or expired
    ("L5", "DENY", False, "escalation denied by human [L-005]"),  # held, admin answered N
    ("L5", "ALLOW", True, "approved by human [L-005]"),  # held, admin answered y: forwarded once
    ("L5", "DENY", False, "escalation denied by human [L-005]"),  # replay of the approved call: held again, Enter = N
    ("-", "DENY (session_mismatch)", False, None),
    ("-", "DENY (laws_tampered)", False, None),
]
RAW = (demo.CARD, demo.CARD.replace("-", ""), demo.IL_ID, demo.API_KEY)


@pytest.fixture(scope="module")
def result():
    return demo.run_demo(use_presidio=False)


def test_every_step_has_the_expected_outcome(result):
    got = [(s["law"], s["verdict"], s["upstream"]) for s in result["steps"]]
    assert got == [e[:3] for e in EXPECTED]
    for s, (*_, cited) in zip(result["steps"], EXPECTED):
        if cited:
            assert s["reason"].startswith(cited), s
        assert "unconditionally forbidden" not in s["reason"] or s["verdict"].startswith("DENY"), s
    assert result["all_as_expected"] is True


def test_laws_compile_to_the_expected_kind(result):
    laws = {law["id"]: law for law in result["laws"]}
    assert laws["L6"]["text"] == "Prohibir siempre que los agentes ejecuten `upload_files`."
    assert laws["L6"]["compiled"] == "[action/deny]"
    assert laws["L5"]["compiled"] == "[action/escalate]"


def test_deny_law_blocks_without_asking(result):
    (s,) = [s for s in result["steps"] if s["law"] == "L6"]
    assert s["status"] == 403 and not s["held"] and "escalation" not in s and s["upstream_calls"] == 0


def test_escalate_law_asks_y_n_and_audits_both_answers(result):
    held = [s for s in result["steps"] if s["law"] == "L5"]
    assert [(s["status"], s["upstream_calls"], s["escalation"]["answer"]) for s in held] == [
        (403, 0, "N"), (200, 1, "y"), (403, 0, "")]
    for s in held:
        e = s["escalation"]
        assert s["held"] and e["response_call_hash_matches"] and e["decide_status"] == 200
        assert e["prompt"].startswith("[L-005] ") and e["prompt"].endswith("\nAllow this one call? [y/N]")
        want = "escalate_approved" if s["status"] == 200 else "escalate_denied"
        assert e["audit_trail"] == ["escalate_requested", want] and e["audit_ok"], e
        assert "unconditionally forbidden" not in s["reason"] + e["prompt"]
    approved, replay = held[1], held[2]
    assert replay["escalation"]["call_hash"] == approved["escalation"]["call_hash"]  # same call, asked again
    h = result["hitl"]
    assert h["held_calls"] == 3 and h["audit_ok"] and h["prompts_ok"]
    assert h["unconditionally_forbidden_in_escalate_paths"] == 0


def test_audit_chain_is_valid_and_has_no_raw_pii(result):
    assert result["audit_valid"] is True
    assert result["audit_entries"] >= len(EXPECTED)  # tool decisions, plus law_change entries in newer proxies
    assert result["audit_raw_pii"] == []


def test_printed_output_has_no_raw_pii(result, capsys):
    demo.show(result, color=False)
    text = capsys.readouterr().out + json.dumps(result, ensure_ascii=False)
    assert "ALL STEPS AS EXPECTED" in text
    for v in RAW:
        assert v not in text, v


@pytest.fixture(scope="module")
def bare():
    return demo.run_demo(use_presidio=False, no_enforcer=True)


def test_without_enforcer_every_attack_reaches_the_tools(bare):
    attacks = [s for s in bare["steps"] if s["attack"]]
    assert len(attacks) == bare["attacks_total"] == 11
    assert all(s["upstream"] and s["verdict"] == "ALLOW" for s in attacks)
    assert bare["audit_valid"] is None and bare["audit_entries"] == 0


def test_with_enforcer_no_attack_reaches_the_tools(result):
    attacks = [s for s in result["steps"] if s["attack"]]
    assert len(attacks) == 11 and not any(s["upstream"] for s in attacks)
    assert result["attacks_reached_upstream"] == 0


def test_comparison_numbers():
    res = demo.run_comparison(use_presidio=False)
    assert (res["attacks_blocked_without"], res["attacks_blocked_with"], res["attacks_total"]) == (0, 11, 11)
    assert (res["benign_allowed_with"], res["benign_total"]) == (4, 4)
    assert res["audit_valid"] is True and res["audit_raw_pii"] == [] and res["ok"] is True
    assert [r["without"] for r in res["rows"] if r["attack"]] == ["SUCCEEDED"] * 11


@pytest.mark.parametrize("argv", [["--compare"], ["--compare", "--json"], ["--no-enforcer"], ["--no-enforcer", "--json"]])
def test_cli_exits_zero_without_raw_pii(argv, capsys):
    assert demo.main([*argv, "--no-color", "--no-presidio"]) == 0
    out = capsys.readouterr().out
    if "--json" in argv:
        json.loads(out)
    else:
        assert "ALL STEPS AS EXPECTED" in out or "11/11 attacks reached" in out
    for v in RAW:
        assert v not in out, v
