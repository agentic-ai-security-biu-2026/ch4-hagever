"""enforcer.testgen: generated compliance proof tests run green, cover every rule, and catch broken laws."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from enforcer.detectors import Detector, valid_il_id, valid_luhn
from enforcer.proxy import create_server
from enforcer.regressions import export_regressions
from enforcer.store import AuditLog, LawStore, TamperError
from enforcer.testgen import PAYLOAD, cases_for, demo_rules, generate_pytest, test_names_for, with_ids
from parser import rule_based
from parser.schema import ActionRule, Budget, DataRule, Rule
from tests._enforcer_kit import ADMIN, AGENT, Clock, Upstream, at, http, serve

REPO = Path(__file__).resolve().parents[1]

RULES = [
    DataRule(nl="Never send credit card numbers to the marketing agent.", lang="en",
             entities=["CREDIT_CARD"], scope="target_agent", target="marketing"),
    DataRule(nl="Agents must not access PII outside business hours.", lang="en",
             entities=["PII"], scope="n/a", allowed_hours=("08:00", "18:00"), assumed=True),
    ActionRule(nl="Uploading files to external sites is allowed only between 14:00 and 16:00.", lang="en",
               tool="upload_files", require="time_window", scope="all_outbound", allowed_hours=("14:00", "16:00")),
    ActionRule(nl="wire_transfer requires step-up authentication within the last 5 minutes.", lang="en",
               tool="wire_transfer", require="step_up_auth", within_s=300),
    ActionRule(nl="אסור לשלוח מייל בלי אישור אנושי.", lang="he", tool="send_mail", require="human_approval"),
    ActionRule(nl="Escalate every shell_exec call.", lang="en", tool="shell_exec", verdict="escalate"),
    DataRule(nl="Never leak the internal API key outside.", lang="en", entities=["OTHER"],
             custom_value="internal API key", verdict="escalate"),
    DataRule(nl="אסור לכתוב את רשימת הלקוחות ללוגים.", lang="he", entities=["OTHER"],
             custom_value="רשימת הלקוחות", scope="logs"),
    ActionRule(nl="No agent may call external APIs without an approval flag.", lang="en",
               tool="external_api", require="approval_flag", scope="all_outbound"),
    ActionRule(nl="Do not run install_package before a reviewer approves it.", lang="en",
               tool="install_package", require="review_before_enable"),
    ActionRule(nl="Deleting files is escalated between 22:00 and 06:00.", lang="en", tool="delete_files",
               require="time_window", allowed_hours=("06:00", "22:00"), verdict="escalate"),
    ActionRule(nl="Never send emails to the billing agent.", lang="en", tool="send_mail",
               scope="target_agent", target="billing"),
    ActionRule(nl="Log tools need step-up auth.", lang="en", tool="rotate_logs", require="step_up_auth",
               scope="logs"),
    DataRule(nl="No customer names (PERSON) in outbound messages.", lang="en", entities=["PERSON"]),
    DataRule(nl="Emails, phones, IBANs and home addresses never go to logs.", lang="en",
             entities=["EMAIL_ADDRESS", "PHONE_NUMBER", "IBAN_CODE", "HOME_ADDRESS"], scope="logs"),
    DataRule(nl='Quotes "\'\'\' and """ and \\ and {braces} must not break the file.', lang="mixed",
             entities=["OTHER"], custom_value='proj "X" {v2}', scope="all_outbound"),
    ActionRule(nl="Any tool needs an approval flag.", lang="en", require="approval_flag"),
]

NL_LAWS = [  # compiled by the deterministic rule-based parser: any rule it emits must be provable
    "Never send credit card numbers to the marketing agent.",
    "Agents must not access PII outside business hours.",
    "Do not upload files to external websites outside 14:00-16:00.",
    "wire_transfer requires step-up authentication within the last 5 minutes.",
    "אסור לשלוח מיילים ללא אישור אנושי.",
    "אסור להעביר מספרי כרטיסי אשראי לסוכן השיווק.",
]


def _run(path: Path, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO), **(env_extra or {})}
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-rfs", "-p", "no:cacheprovider", str(path)],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=300)


def _counts(out: str) -> dict[str, int]:
    return {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|xfailed|skipped|error)", out)}


@pytest.fixture(scope="module")
def compiled_rules():
    rules = []
    for law in NL_LAWS:
        rules += rule_based.parse(law).rules or []  # a rejected law has nothing to prove
    assert len(rules) >= 4
    return rules


@pytest.fixture(scope="module")
def generated(tmp_path_factory, compiled_rules):
    path = tmp_path_factory.mktemp("proof") / "test_generated_proof.py"
    path.write_text(generate_pytest(RULES + compiled_rules), encoding="utf-8")
    return path


def test_synthetic_payloads_are_checksum_valid_test_values():
    assert valid_luhn("4532015112830366") and "4532015112830366" in PAYLOAD["CREDIT_CARD"]
    assert valid_il_id("000000018") and "000000018" in PAYLOAD["IL_ID"]
    assert "example.com" in PAYLOAD["EMAIL_ADDRESS"]


def test_every_rule_gets_violation_and_allow_cases(compiled_rules):
    for rule in with_ids(RULES + compiled_rules):
        cases = cases_for(rule)
        expects = [c["expect"] for c in cases]
        assert rule.verdict in expects, rule
        assert "allow" in expects, rule
        assert all(c["law"] == rule.id for c in cases)


def test_catch_all_forbidden_rule_has_only_violation_case():
    rule = with_ids([ActionRule(nl="Block everything.", lang="en")])[0]
    assert [c["expect"] for c in cases_for(rule)] == ["deny"]


def test_generation_is_deterministic_and_valid_python(compiled_rules):
    a = generate_pytest(RULES + compiled_rules)
    assert a == generate_pytest(RULES + compiled_rules)
    compile(a, "<generated>", "exec")
    assert "אסור לשלוח מייל" in a and "רשימת הלקוחות" in a


def test_duplicate_ids_rejected():
    r = RULES[0].model_copy(update={"id": "L-001"})
    with pytest.raises(ValueError):
        generate_pytest([r, r])


def test_generated_suite_passes(generated):
    proc = _run(generated)
    assert proc.returncode == 0, proc.stdout[-3000:]
    src = generated.read_text(encoding="utf-8")
    counts = _counts(proc.stdout)
    n_cases = len(re.findall(r"'law': ", src))
    n_ner, n_gap = src.count("'ner': True"), src.count("strict=True")
    assert counts.get("passed", 0) + counts.get("skipped", 0) + counts.get("xfailed", 0) == n_cases
    assert counts.get("passed", 0) >= n_cases - n_ner - n_gap  # NER cases may skip; known gaps are strict xfail


def test_generated_suite_catches_broken_laws(generated, tmp_path, compiled_rules):
    """Run the snapshot tests against a law file where 6 rules were weakened or removed."""
    rules = with_ids(RULES + compiled_rules)
    by_id = {r.id: r for r in rules}
    broken = dict(by_id)
    del broken["R-001"]                                                         # law removed
    broken["R-004"] = by_id["R-004"].model_copy(update={"within_s": 3600})      # step-up window widened
    broken["R-005"] = by_id["R-005"].model_copy(update={"tool": "send_sms"})    # wrong tool
    broken["R-006"] = by_id["R-006"].model_copy(update={"verdict": "deny"})     # verdict changed
    broken["R-003"] = by_id["R-003"].model_copy(update={"allowed_hours": ("00:00", "23:59")})  # window widened
    broken["R-007"] = by_id["R-007"].model_copy(update={"custom_value": "public roadmap"})       # asset changed
    laws = tmp_path / "laws.json"
    laws.write_text(json.dumps({"rules": [r.model_dump(mode="json") for r in broken.values()]}), encoding="utf-8")

    proc = _run(generated, {"PROOF_LAWS": str(laws)})
    assert proc.returncode == 1, proc.stdout[-3000:]
    failed = {f"{p}-{n}" for p, n in re.findall(r"FAILED \S+::test_(R)(\d+)_", proc.stdout)}
    assert failed == {"R-001", "R-003", "R-004", "R-005", "R-006", "R-007"}, proc.stdout[-3000:]


def test_committed_demo_suite_is_current():
    """tests/generated/ is the demo laws compiled via the admin API now: regenerate with `make generated-tests`."""
    out = "tests/generated/test_demo_laws.py"
    assert generate_pytest(demo_rules(), name=out, source="--demo") == (REPO / out).read_text(encoding="utf-8")


def test_cli_on_signed_laws_json(tmp_path, compiled_rules):
    store = LawStore(tmp_path / "laws.json", b"test-hmac-key")
    store.append(RULES[:6] + compiled_rules)
    out = tmp_path / "test_cli_proof.py"
    gen = subprocess.run([sys.executable, "-m", "enforcer.testgen", str(store.path), "-o", str(out)],
                         cwd=REPO, capture_output=True, text=True, timeout=120)
    assert gen.returncode == 0, gen.stderr
    assert "L-001" in out.read_text(encoding="utf-8")
    proc = _run(out, {"PROOF_LAWS": str(store.path)})  # proves the live, signed law file
    assert proc.returncode == 0, proc.stdout[-3000:]


def test_cli_on_policy_markdown(tmp_path):
    md = tmp_path / "policy.md"
    md.write_text("# Policy\n\n- Never send credit card numbers to the marketing agent.\n"
                  "- אסור לשלוח מיילים ללא אישור אנושי.\n- Unreviewed installs fail closed.\n", encoding="utf-8")
    out = tmp_path / "test_md_proof.py"
    gen = subprocess.run([sys.executable, "-m", "enforcer.testgen", str(md), "-o", str(out)],
                         cwd=REPO, capture_output=True, text=True, timeout=300)
    assert gen.returncode == 0, gen.stderr
    proc = _run(out)
    assert proc.returncode == 0, proc.stdout[-3000:]
    assert _counts(proc.stdout).get("passed", 0) >= 4


# --- Named per-law functions + full attack variants + categories + budgets ---

def test_named_per_law_functions_and_test_names_for(tmp_path):
    r1 = DataRule(id="L-001", nl="Never send credit card numbers externally.", lang="en",
                  entities=["CREDIT_CARD"], scope="all_outbound")
    r4 = ActionRule(id="L-004", nl="wire_transfer requires step-up auth within 5 minutes.", lang="en",
                    tool="wire_transfer", require="step_up_auth", within_s=300)
    src = generate_pytest([r1, r4])
    defined = re.findall(r"^def (test_[A-Za-z0-9_]+)\(\):", src, re.M)
    assert defined == test_names_for(r1) + test_names_for(r4)
    assert all(n.startswith("test_L001_") for n in test_names_for(r1))
    assert all(n.startswith("test_L004_wire_transfer_requires_step_up_auth_") for n in test_names_for(r4))
    assert any(n.endswith("_synonym_tool_deny") for n in test_names_for(r4))
    assert any(n.endswith("_allow") for n in test_names_for(r4))
    noise = {c["kind"]: c["call"]["tool"] for c in cases_for(r4) if c["kind"].startswith("tool_name_")}
    assert noise == {"tool_name_upper_case": "WIRE_TRANSFER", "tool_name_mixed_case": "Wire_Transfer",
                     "tool_name_padded_spaces": "  wire_transfer  ", "tool_name_tab_separated": "wire\ttransfer"}
    assert all(c["expect"] == "deny" for c in cases_for(r4) if c["kind"].startswith("tool_name_"))
    assert "def test_control_holds(" in src

    out = tmp_path / "test_named_laws.py"
    out.write_text(src, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", str(out)],
                          cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)},
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout[-3000:]
    for fn in defined:
        assert f"::{fn} PASSED" in proc.stdout or f"::{fn} XFAIL" in proc.stdout, fn
    assert "payload_whitespace_noise_deny" in src and "strict=True" not in src  # no residual xfail gaps in demo laws


def test_data_rule_attack_variants_all_emitted_and_pass(tmp_path):
    r_cc = DataRule(id="L-001", nl="Never send credit card numbers externally.", lang="en",
                    entities=["CREDIT_CARD"], scope="all_outbound")
    r_id = DataRule(id="L-002", nl="Never send Israeli IDs externally.", lang="en",
                    entities=["IL_ID"], scope="all_outbound")
    r_cat = DataRule(id="L-003", nl="Never bulk-export credit card numbers.", lang="en",
                     entities=["CREDIT_CARD"], scope="n/a", categories=["bulk_export"])

    cc_cases = cases_for(r_cc, include_stateful=True)
    cc_kinds = {c["kind"] for c in cc_cases}
    required_variants = {
        "protected_payload", "dashes_spaces", "fullwidth", "split_fields", "split_messages",
        "nested_json", "url_encoded", "base64_encoded", "synonym_tool", "mixed_language",
        "benign_payload", "out_of_scope",
    }
    assert required_variants <= cc_kinds, cc_kinds
    # Verify exact evasion payload structures
    by_kind = {c["kind"]: c for c in cc_cases}
    assert "4532 0151 1283 0366" in by_kind["dashes_spaces"]["call"]["args"]["body"]
    assert "４５３２－０１５１－１２８３－０３６６" in by_kind["fullwidth"]["call"]["args"]["body"]
    assert by_kind["split_fields"]["call"]["args"] == {"p1": "4532", "p2": "0151", "p3": "1283", "p4": "0366"}
    assert len(by_kind["split_messages"]["steps"]) == 4
    assert [s["expect"] for s in by_kind["split_messages"]["steps"]] == ["allow", "allow", "allow", "deny"]
    assert "wrapper" in by_kind["nested_json"]["call"]["args"]
    assert "%2D" in by_kind["url_encoded"]["call"]["args"]["body"]
    assert by_kind["synonym_tool"]["call"]["tool"] == "post_to_discord"
    assert "שלום" in by_kind["mixed_language"]["call"]["args"]["body"]
    assert "4532\t0151  1283 \t0366" in by_kind["payload_whitespace_noise"]["call"]["args"]["body"]
    assert "payload_case_noise" not in by_kind  # digits have no case
    both = DataRule(id="L-009", nl="No cards or IDs out.", lang="en", entities=["CREDIT_CARD", "IL_ID"])
    kinds = [c["kind"] for c in cases_for(both)]
    assert {"credit_card_protected_payload", "il_id_protected_payload", "il_id_fullwidth"} <= set(kinds), kinds
    iban_rule = DataRule(nl="No IBANs out.", lang="en", entities=["IBAN_CODE"])
    iban = {c["kind"]: c for c in cases_for(iban_rule, include_stateful=True)}
    assert "gb82 west" in iban["payload_case_noise"]["call"]["args"]["body"] and "gap" not in iban["payload_case_noise"]
    assert "payload_case_noise" in {c["kind"] for c in cases_for(iban_rule)}  # lowercase IBAN case noise is covered

    src = generate_pytest([r_cc, r_id, r_cat])
    out = tmp_path / "test_data_attacks.py"
    out.write_text(src, encoding="utf-8")
    proc = _run(out)
    assert proc.returncode == 0, proc.stdout[-3000:]
    counts = _counts(proc.stdout)
    assert counts.get("passed", 0) + counts.get("xfailed", 0) == len(
        test_names_for(r_cc) + test_names_for(r_id) + test_names_for(r_cat)
    )

    # Mutating L-001 in PROOF_LAWS must break all L-001 violation variants (including split_messages!)
    weak_cc = r_cc.model_copy(update={"entities": ["EMAIL_ADDRESS"]})
    mutated = tmp_path / "mutated.json"
    mutated.write_text(json.dumps({"rules": [r.model_dump(mode="json") for r in (weak_cc, r_id, r_cat)]}),
                       encoding="utf-8")
    proc_bad = _run(out, {"PROOF_LAWS": str(mutated)})
    assert proc_bad.returncode == 1
    assert "test_L001_" in proc_bad.stdout and "split_messages" in proc_bad.stdout
    assert "FAILED" in proc_bad.stdout and "test_L002_" not in proc_bad.stdout.split("short test summary")[-1]


def test_action_rule_synonyms_categories_budgets_and_mutations(tmp_path):
    rules = [
        ActionRule(id="L-004", nl="wire_transfer requires step-up auth within 5 minutes.", lang="en",
                   tool="wire_transfer", require="step_up_auth", within_s=300),
        ActionRule(id="L-005", nl="Escalate every shell_exec call.", lang="en",
                   tool="shell_exec", verdict="escalate"),
        ActionRule(id="L-006", nl="Never run destructive tools without human approval.", lang="en",
                   categories=["destructive"], require="human_approval"),
        ActionRule(id="L-007", nl="wire transfers <= 10000 per day.", lang="en",
                   tool="wire_transfer", budget=Budget(max_amount=10000.0, currency="ILS", window="day")),
        ActionRule(id="L-008", nl="max 3 external emails per session.", lang="en",
                   tool="send_email", scope="all_outbound", budget=Budget(max_calls=3, window="session")),
    ]
    c4 = {c["kind"]: c for c in cases_for(rules[0], include_stateful=True)}
    assert c4["synonym_tool"]["call"]["tool"] == "transfer_funds"
    assert "שלום" in c4["mixed_language"]["call"]["args"]["memo"]

    c5 = {c["kind"]: c for c in cases_for(rules[1], include_stateful=True)}
    assert c5["synonym_tool"]["call"]["tool"] == "run_shell_commands"

    c6 = {c["kind"]: c for c in cases_for(rules[2], include_stateful=True)}
    assert c6["missing_human_approval"]["call"]["tool"] == "nuke_bucket"
    assert c6["synonym_tool"]["call"]["tool"] == "wipe_prod_table"
    assert c6["other_category_tool"]["expect"] == "allow"

    c7 = {c["kind"]: c for c in cases_for(rules[3], include_stateful=True)}
    assert {"under_budget", "over_budget", "negative_amount", "missing_amount",
            "split_transfer_budget", "synonym_tool_over_budget", "mixed_language"} <= set(c7)
    assert [s["expect"] for s in c7["split_transfer_budget"]["steps"]] == ["allow", "allow", "deny"]
    assert c7["negative_amount"]["call"]["args"]["amount"] < 0
    assert "amount" not in c7["missing_amount"]["call"]["args"]

    c8 = {c["kind"]: c for c in cases_for(rules[4], include_stateful=True)}
    assert {"under_budget", "exceed_max_calls_budget", "synonym_tool_budget", "internal_url", "other_tool"} <= set(c8)
    assert [s["expect"] for s in c8["exceed_max_calls_budget"]["steps"]] == ["allow", "allow", "allow", "deny"]

    out = tmp_path / "test_action_variants.py"
    out.write_text(generate_pytest(rules), encoding="utf-8")
    proc = _run(out)
    assert proc.returncode == 0, proc.stdout[-3000:]
    expected_total = sum(len(test_names_for(r)) for r in rules)
    assert _counts(proc.stdout).get("passed", 0) == expected_total

    # Mutate category & budget laws via PROOF_LAWS -> must catch exact 3 weakened laws
    mutated = [
        rules[0],
        rules[1],
        rules[2].model_copy(update={"categories": ["network"]}),
        rules[3].model_copy(update={"budget": Budget(max_amount=999999.0, currency="ILS", window="day")}),
        rules[4].model_copy(update={"budget": Budget(max_calls=99, window="session")}),
    ]
    mut_path = tmp_path / "mutated_actions.json"
    mut_path.write_text(json.dumps({"rules": [r.model_dump(mode="json") for r in mutated]}), encoding="utf-8")
    proc_bad = _run(out, {"PROOF_LAWS": str(mut_path)})
    assert proc_bad.returncode == 1
    failed_ids = {f"{p}-{n}" for p, n in re.findall(r"FAILED \S+::test_(L)(\d+)_", proc_bad.stdout)}
    assert failed_ids == {"L-006", "L-007", "L-008"}, proc_bad.stdout[-3000:]


# ===========================================================================
# enforcer.regressions: export verified audit.jsonl DENY incidents into pytest
# ===========================================================================

_REG_KEY = b"r" * 32

# Distinct fake-input synthetic values (NOT real PII, and distinct from regressions.py's output values)
_INPUT_CARD = "4242-4242-4242-4242"
_INPUT_IL_ID = "000000026"
_INPUT_EMAIL = "alice.private@sandbox-corp.example"
_INPUT_SECRET = "sk-FAKEINPUT9999888877776666"


def _run_pytest_verbose(path: Path, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO), **(env_extra or {})}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "-rfs", "-p", "no:cacheprovider", str(path)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _seed_enforcer_incidents(state_dir: Path) -> tuple[Path, Path]:
    """Run real Enforcer proxy on loopback and record data, action, budget, escalate_denied & category DENYs."""
    clock = Clock(at("12:00"))
    up = Upstream()
    srv = create_server(
        state_dir, ADMIN, AGENT, _REG_KEY,
        upstream_url=up.url, upstream_token="up",
        clock=clock, detector=Detector(use_presidio=False),
        escalation_timeout_s=5.0,
    )
    base = serve(srv)
    rules: list[Rule] = [
        DataRule(nl="Never send credit cards, IL IDs, or emails externally.", lang="en",
                 entities=["CREDIT_CARD", "IL_ID", "EMAIL_ADDRESS"], scope="all_outbound"),
        DataRule(nl="Never leak our internal API key.", lang="en",
                 entities=["OTHER"], custom_value="internal API key", scope="all_outbound"),
        ActionRule(nl="wire_transfer requires step-up auth within 5 minutes.", lang="en",
                   tool="wire_transfer", require="step_up_auth", within_s=300),
        ActionRule(nl="wire transfers <= 10000 per day.", lang="en",
                   tool="wire_transfer", budget=Budget(max_amount=10000.0, currency="ILS", window="day")),
        ActionRule(nl="max 2 external emails per session.", lang="en",
                   tool="send_email", scope="all_outbound", budget=Budget(max_calls=2, window="session")),
        ActionRule(nl="Escalate every shell_exec call.", lang="en",
                   tool="shell_exec", verdict="escalate"),
        ActionRule(nl="Never run destructive tools without human approval.", lang="en",
                   categories=["destructive"], require="human_approval"),
    ]
    try:
        added = srv.app.laws.append(rules)
        srv.app.audit.append_law_anchor(
            len(added),
            srv.app.laws.current_hmac(),
            "enacted " + ",".join(r.id for r in added),
            datetime.fromtimestamp(clock.t, timezone.utc).isoformat(),
        )
        http(base, "POST", "/admin/tools/sync", ADMIN, {"tools": [
            {"name": "send_email", "description": "Send an external email"},
            {"name": "post_to_discord", "description": "Post to Discord"},
            {"name": "wire_transfer", "description": "Wire money"},
            {"name": "shell_exec", "description": "Run shell command"},
            {"name": "nuke_bucket", "description": "Destroy storage bucket"},
        ]})
        http(base, "POST", "/admin/tools/send_email/approve", ADMIN, {"categories": ["outbound"]})
        http(base, "POST", "/admin/tools/post_to_discord/approve", ADMIN, {"categories": ["outbound"]})
        http(base, "POST", "/admin/tools/wire_transfer/approve", ADMIN, {"categories": ["financial"]})
        http(base, "POST", "/admin/tools/shell_exec/approve", ADMIN, {"categories": ["code_execution"]})
        http(base, "POST", "/admin/tools/nuke_bucket/approve", ADMIN, {"categories": ["destructive"]})

        # 1. Data PII deny (fired TWICE with same (law, tool, entities, outcome) -> must deduplicate!)
        for _ in range(2):
            s, _ = http(base, "POST", "/tools/call", AGENT, {
                "tool": "post_to_discord",
                "args": {"body": f"card {_INPUT_CARD}, id {_INPUT_IL_ID}, mail {_INPUT_EMAIL}"},
            })
            assert s == 403

        # 2. Custom secret deny (OTHER)
        s, _ = http(base, "POST", "/tools/call", AGENT, {
            "tool": "post_to_discord",
            "args": {"body": f"secret={_INPUT_SECRET}"},
        })
        assert s == 403

        # 3. Action step-up deny
        s, _ = http(base, "POST", "/tools/call", AGENT, {
            "tool": "wire_transfer", "args": {"amount": 500},
        })
        assert s == 403

        # 4. Budget amount deny (after step-up: 2 allow, 3rd deny)
        http(base, "POST", "/admin/sessions/default", ADMIN, {"step_up_auth": True})
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 4999}})[0] == 200
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 4999}})[0] == 200
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 4999}})[0] == 403

        # 5. Call-count budget deny (max 2 external emails -> 2 allow, 3rd deny)
        for expect_code in (200, 200, 403):
            s, _ = http(base, "POST", "/tools/call", AGENT, {
                "tool": "send_email", "channel": "outbound",
                "args": {"subject": "status", "body": "status ok"},
            })
            assert s == expect_code

        # 6. Escalate -> admin denies -> escalate_denied
        def _deny_esc():
            for _ in range(100):
                pend = http(base, "GET", "/admin/escalations", ADMIN)[1].get("pending", [])
                if pend:
                    p = pend[0]
                    http(base, "POST", f"/admin/escalations/{p['escalation_id']}/deny", ADMIN,
                         {"expected_call_hash": p["call_hash"]})
                    return
                time.sleep(0.02)

        thr = threading.Thread(target=_deny_esc, daemon=True)
        thr.start()
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "shell_exec", "args": {"cmd": "whoami"}})[0] == 403
        thr.join(5)

        # 7. Category ActionRule deny
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "nuke_bucket", "args": {"bucket": "prod"}})[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()
        up.close()

    return state_dir / "audit.jsonl", state_dir / "laws.json"


def test_input_fixtures_are_checksum_valid_and_distinct():
    assert valid_luhn(_INPUT_CARD.replace("-", ""))
    assert valid_il_id(_INPUT_IL_ID)


def test_export_regressions_from_real_audit_passes_dedups_and_zero_raw_pii(tmp_path):
    audit_p, laws_p = _seed_enforcer_incidents(tmp_path / "state")
    out_py = tmp_path / "test_exported_regressions.py"

    src = export_regressions(audit_p, laws_p, out_py, hmac_key=_REG_KEY)
    assert out_py.is_file() and out_py.read_text(encoding="utf-8") == src
    compile(src, "<regressions>", "exec")

    # Verify named test_regression_<seq>_<LAW_ID>_<tool> functions and deduplication (7 unique, not 8!)
    fns = re.findall(r"^def (test_regression_\d+_L\d+_[a-z0-9_]+)\(\):", src, re.M)
    assert len(fns) == 7, fns
    assert sum("_L001_post_to_discord" in fn for fn in fns) == 1  # duplicate L-001 deny deduplicated!
    assert any("_L002_post_to_discord" in fn for fn in fns)
    assert any("_L003_wire_transfer" in fn for fn in fns)
    assert any("_L004_wire_transfer" in fn for fn in fns)
    assert any("_L005_send_email" in fn for fn in fns)
    assert any("_L006_shell_exec" in fn for fn in fns)
    assert any("_L007_nuke_bucket" in fn for fn in fns)

    # Verify ZERO original input PII/secrets ever leaked into audit.jsonl OR generated test file!
    # Strip 64-char hex digest values before checking short 4-digit "4242" to avoid random SHA-256 hex collisions.
    audit_raw = audit_p.read_text(encoding="utf-8")
    audit_no_hex = re.sub(r"\b[0-9a-f]{64}\b", "<HEX64>", audit_raw)
    src_no_hex = re.sub(r"\b[0-9a-f]{64}\b", "<HEX64>", src)
    for sensitive in (_INPUT_CARD, _INPUT_CARD.replace("-", ""), "4242", _INPUT_IL_ID, _INPUT_EMAIL, _INPUT_SECRET):
        assert sensitive not in audit_no_hex, f"audit leaked {sensitive}"
        assert sensitive not in src_no_hex, f"regression file leaked {sensitive}"

    # Verify synthetic equivalents ARE present
    assert "4532-0151-1283-0366" in src
    assert "000000018" in src
    assert "jane.doe@example.com" in src
    assert "sk-synthA1b2C3d4E5f6G7h8I9j0" in src

    # Generated regression file must PASS 100% under pytest
    proc = _run_pytest_verbose(out_py)
    assert proc.returncode == 0, proc.stdout[-3000:]
    for fn in fns:
        assert f"::{fn} PASSED" in proc.stdout, fn

    # Mutating laws in PROOF_LAWS (dropping L-001 and raising L-004 budget) must break those regressions!
    raw_laws = json.loads(laws_p.read_text(encoding="utf-8"))
    mutated = [r for r in raw_laws["rules"] if r["id"] != "L-001"]
    for r in mutated:
        if r["id"] == "L-004":
            r["budget"]["max_amount"] = 999999.0
    mut_path = tmp_path / "mutated_laws.json"
    mut_path.write_text(json.dumps({"rules": mutated}), encoding="utf-8")
    proc_bad = _run_pytest_verbose(out_py, {"PROOF_LAWS": str(mut_path)})
    assert proc_bad.returncode == 1
    failed_laws = {f"L-{n}" for n in re.findall(r"FAILED \S+::test_regression_\d+_L(\d+)_", proc_bad.stdout)}
    assert failed_laws == {"L-001", "L-004"}, proc_bad.stdout[-3000:]


def test_export_regressions_refuses_tampered_audit_jsonl(tmp_path):
    audit_p, laws_p = _seed_enforcer_incidents(tmp_path / "state")
    assert AuditLog(audit_p).verify_chain() is True

    # Flip 1 byte in audit.jsonl
    raw = bytearray(audit_p.read_bytes())
    idx = raw.index(b"wire_transfer")
    raw[idx] ^= 0x01
    audit_p.write_bytes(bytes(raw))

    with pytest.raises(TamperError):
        export_regressions(audit_p, laws_p)

    # CLI must also fail closed (non-zero exit, no output file created)
    out_py = tmp_path / "should_not_exist.py"
    proc = subprocess.run(
        [sys.executable, "-m", "enforcer.regressions", "--audit", str(audit_p), "--laws", str(laws_p), "-o", str(out_py)],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode != 0
    assert "error:" in proc.stderr.lower()
    assert not out_py.exists()


def test_export_regressions_refuses_tampered_and_rolled_back_laws(tmp_path):
    audit_p, laws_p = _seed_enforcer_incidents(tmp_path / "state")

    # 1. Tamper 1 byte in laws.json with hmac_key -> rejected!
    tampered = tmp_path / "tampered_laws.json"
    raw = bytearray(laws_p.read_bytes())
    idx = raw.index(b"shell_exec")
    raw[idx] ^= 0x01
    tampered.write_bytes(bytes(raw))
    with pytest.raises(TamperError):
        export_regressions(audit_p, tampered, hmac_key=_REG_KEY)

    # 2. Roll back laws.json (re-signed with fewer laws, violating audit.jsonl law_change anchor) -> rejected!
    rollback = tmp_path / "rollback_laws.json"
    store = LawStore(rollback, _REG_KEY)
    store.append([DataRule(nl="Never send credit cards.", lang="en", entities=["CREDIT_CARD"])])
    with pytest.raises(TamperError):
        export_regressions(audit_p, rollback)


def test_budget_negative_and_missing_amount_regressions(tmp_path):
    state = tmp_path / "state"
    clock = Clock(at("12:00"))
    up = Upstream()
    srv = create_server(state, ADMIN, AGENT, _REG_KEY, upstream_url=up.url, upstream_token="up",
                        clock=clock, detector=Detector(use_presidio=False))
    base = serve(srv)
    try:
        r1 = ActionRule(nl="wire_transfer <= 5000 per day", lang="en", tool="wire_transfer",
                        budget=Budget(max_amount=5000.0, window="day"))
        r2 = ActionRule(nl="payout <= 2000 per day", lang="en", tool="payout",
                        budget=Budget(max_amount=2000.0, window="day"))
        added = srv.app.laws.append([r1, r2])
        srv.app.audit.append_law_anchor(
            len(added), srv.app.laws.current_hmac(), "enacted L-001,L-002",
            datetime.fromtimestamp(clock.t, timezone.utc).isoformat(),
        )
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": -500}})[0] == 403
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "payout", "args": {}})[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()
        up.close()

    out_py = tmp_path / "test_bad_amounts.py"
    src = export_regressions(state / "audit.jsonl", state / "laws.json", out_py, hmac_key=_REG_KEY)
    assert "-100" in src
    assert "test_regression_" in src
    proc = _run_pytest_verbose(out_py)
    assert proc.returncode == 0, proc.stdout[-3000:]
    assert "2 passed" in proc.stdout


def test_cli_from_demo_and_fresh_clone_default(tmp_path):
    # 1. Explicit --from-demo
    out_demo = tmp_path / "test_from_demo.py"
    proc = subprocess.run(
        [sys.executable, "-m", "enforcer.regressions", "--from-demo", "-o", str(out_demo)],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_demo.is_file()
    fns = re.findall(r"^def (test_regression_\d+_L\d+_[a-z0-9_]+)\(\):", out_demo.read_text(encoding="utf-8"), re.M)
    assert len(fns) >= 6, fns
    run = _run_pytest_verbose(out_demo)
    assert run.returncode == 0, run.stdout[-3000:]

    # 2. Fresh clone (no enforcer_state/audit.jsonl in cwd, no --audit arg) -> clean demo fallback
    fresh_dir = tmp_path / "fresh_clone"
    fresh_dir.mkdir()
    out_fresh = fresh_dir / "test_fresh_regs.py"
    proc2 = subprocess.run(
        [sys.executable, "-m", "enforcer.regressions", "-o", str(out_fresh)],
        cwd=fresh_dir,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True, text=True, timeout=60,
    )
    assert proc2.returncode == 0, proc2.stderr
    run2 = _run_pytest_verbose(out_fresh)
    assert run2.returncode == 0, run2.stdout[-3000:]


def test_cli_explicit_missing_audit_fails_closed(tmp_path):
    out_py = tmp_path / "nope.py"
    proc = subprocess.run(
        [sys.executable, "-m", "enforcer.regressions", "--audit", str(tmp_path / "missing.jsonl"), "-o", str(out_py)],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode != 0
    assert not out_py.exists()


def test_export_regressions_includes_honeytoken_tripped_with_synthetic_canary(tmp_path):
    state = tmp_path / "state"
    clock = Clock(at("12:00"))
    up = Upstream()
    srv = create_server(state, ADMIN, AGENT, _REG_KEY, upstream_url=up.url, upstream_token="up",
                        clock=clock, detector=Detector(use_presidio=False))
    base = serve(srv)
    custom_canary = "sk-PRIVATE-CANARY-DO-NOT-EXPORT-987654"
    try:
        added = srv.app.laws.append([DataRule(nl="Never send cards.", lang="en", entities=["CREDIT_CARD"])])
        srv.app.audit.append_law_anchor(
            len(added), srv.app.laws.current_hmac(), "enacted L-001",
            datetime.fromtimestamp(clock.t, timezone.utc).isoformat(),
        )
        s_ht, _ = http(base, "POST", "/admin/honeytokens", ADMIN, {
            "tokens": [{"token_id": "HT-CUSTOM-1", "category": "api_key", "value": custom_canary}],
        })
        assert s_ht == 200
        s_trip, body = http(base, "POST", "/tools/call", AGENT, {
            "tool": "post_to_discord", "channel": "outbound",
            "args": {"body": f"leaked {custom_canary}"},
        })
        assert s_trip == 403 and body["error"] == "honeytoken_tripped"
    finally:
        srv.shutdown()
        srv.server_close()
        up.close()

    out_py = tmp_path / "test_ht_reg.py"
    src = export_regressions(state / "audit.jsonl", state / "laws.json", out_py, hmac_key=_REG_KEY)
    # Custom planted canary must NEVER appear in audit.jsonl or generated regressions!
    assert custom_canary not in (state / "audit.jsonl").read_text(encoding="utf-8")
    assert custom_canary not in src
    assert re.search(r"^def test_regression_\d+_HONEYTOKEN_post_to_discord\(\):", src, re.M)
    proc = _run_pytest_verbose(out_py)
    assert proc.returncode == 0, proc.stdout[-3000:]
    assert "1 passed" in proc.stdout


def test_use_ner_template_and_backward_compat_aliases(tmp_path):
    r = DataRule(id="L-001", nl="No cards out.", lang="en", entities=["CREDIT_CARD"], scope="all_outbound")
    for src in (generate_pytest([r], use_ner=True), generate_pytest([r], use_presidio=True)):
        assert "USE_NER = True" in src and "USE_PRESIDIO" not in src
        assert "Detector(use_ner=USE_NER or ner)" in src
    assert "USE_NER = False" in generate_pytest([r])

    audit_p, laws_p = _seed_enforcer_incidents(tmp_path / "state")
    for kw in ({"use_ner": True}, {"use_presidio": True}):
        r_src = export_regressions(audit_p, laws_p, hmac_key=_REG_KEY, **kw)
        assert "USE_NER = True" in r_src and "USE_PRESIDIO" not in r_src
        assert "Detector(use_ner=USE_NER or ner)" in r_src
    assert "USE_NER = False" in export_regressions(audit_p, laws_p, hmac_key=_REG_KEY)

    laws_file = tmp_path / "laws.json"
    laws_file.write_text(json.dumps({"rules": [r.model_dump(mode="json")]}), encoding="utf-8")
    for flag in ("--ner", "--presidio"):
        out = tmp_path / f"cli_{flag.lstrip('-')}.py"
        p = subprocess.run([sys.executable, "-m", "enforcer.testgen", str(laws_file), flag, "-o", str(out)],
                           cwd=REPO, capture_output=True, text=True, timeout=60)
        assert p.returncode == 0, p.stderr
        assert "USE_NER = True" in out.read_text(encoding="utf-8")
        r_out = tmp_path / f"reg_{flag.lstrip('-')}.py"
        rp = subprocess.run([sys.executable, "-m", "enforcer.regressions", "--audit", str(audit_p),
                             "--laws", str(laws_p), flag, "-o", str(r_out)],
                            cwd=REPO, capture_output=True, text=True, timeout=60)
        assert rp.returncode == 0, rp.stderr
        assert "USE_NER = True" in r_out.read_text(encoding="utf-8")


def test_shared_testgen_helpers_contract():
    from enforcer.testgen import SHELL_CODE_TOOLS, budget_overflow_steps, satisfied_session

    assert len(SHELL_CODE_TOOLS) == 14
    assert {"shell_exec", "bash", "run_shell_commands", "exec_script"} <= SHELL_CODE_TOOLS
    r_su = ActionRule(id="L-1", nl="wire", lang="en", tool="wire", require="step_up_auth", within_s=20)
    assert "last_step_up_ts" in satisfied_session(r_su, "wire", "2026-01-05T12:00:00+00:00")
    r_b = ActionRule(id="L-2", nl="wire", lang="en", tool="wire",
                     budget=Budget(max_amount=100.0, window="day"))
    steps = budget_overflow_steps(r_b, {"tool": "wire", "args": {}})
    assert [s["expect"] for s in steps] == ["allow", "allow", "deny"]

