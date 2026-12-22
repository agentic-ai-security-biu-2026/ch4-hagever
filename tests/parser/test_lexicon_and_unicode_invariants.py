"""v10 parser hardening tests: sub-second durations, OpenShell soundness, exclusivity, loosening, scope, and AST."""
from __future__ import annotations

import ast
import graphlib
import hashlib
import io
from pathlib import Path
import re
import tokenize

import pytest

yaml = pytest.importorskip("yaml")

from parser import loosening, mentions
from parser import export_openshell as eo
from parser import infer
from parser import normalize as N
from parser import rule_based as rb
from parser.conservation import audit_semantic_conservation
from parser.lexicon import LEXICON
from parser.schema import ActionRule, Budget
from tests._model_kit import fallback_stays_safe

ALL_LANGS = "en,he,ru,ar,de,fr,es"
PARSER_DIR = Path(__file__).resolve().parents[2] / "parser"


@pytest.fixture(scope="module")
def all_langs():
    mp = pytest.MonkeyPatch()
    mp.delenv("PARSER_MODEL", raising=False)
    mp.setenv("PARSER_ENABLED_LANGS", ALL_LANGS)
    mp.setattr(infer, "MODEL_DIR", infer._DEFAULT_MODEL_DIR)
    infer.reload()
    yield
    mp.undo()
    infer.reload()


# --- 1. Sub-second fractional duration guard ---

@pytest.mark.parametrize("text,expected", [
    ("within 0.5 seconds", "0.5 seconds"),
    ("in the last 0.01 minutes", "0.01 minutes"),
    ("within 0.0001 hours", "0.0001 hours"),
    ("within 0.5s", "0.5s"),
    ("within 0.01m", "0.01m"),
    ("within 0.0002h", "0.0002h"),
    ("ב-0.5 שניות", "0.5 שניות"),
    ("0.5 secondes", "0.5 secondes"),
    ("0.5 Sekunden", "0.5 Sekunden"),
    ("0.5 segundos", "0.5 segundos"),
    ("0.5 секунды", "0.5 секунды"),
    ("0.5 ثانية", "0.5 ثانية"),
])
def test_subsecond_duration_detected_and_none_from_duration_s(text, expected):
    assert N.bad_duration(text) == ("sub-second", expected)
    assert N.duration_s(text) is None
    assert N.duration_s(text) is None


@pytest.mark.parametrize("text,expected_s", [
    ("0.5 minutes", 30),
    ("0.5 hours", 1800),
    ("1.5 seconds", 1),
    ("0.5m", 30),
    ("0.5h", 1800),
    ("2s", 2),
])
def test_valid_fractional_durations_allowed(text, expected_s):
    assert (N.bad_duration(text) or ("",))[0] != "sub-second"
    assert N.duration_s(text) == expected_s


@pytest.mark.parametrize("text", [
    "$0.5m",
    "USD 0.5m",
    "0.5m USD",
    "0.01m EUR",
    "€0.5m",
    "0.0 seconds",
    "-0.5 seconds",
    "-0.01m",
    "v0.5s",
])
def test_subsecond_currency_and_non_positive_no_false_positives(text):
    assert (N.bad_duration(text) or ("",))[0] != "sub-second"


@pytest.mark.parametrize("text", [
    "Revoke elevated access within 0.5 seconds of session end.",
    "No agent may call wire_transfer without step-up auth in the last 0.01 minutes.",
])
def test_subsecond_policy_rejected_cleanly_without_validation_error(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None
        assert res.rejected is not None and res.rejected.reason == "out_of_scope"
        assert res.low_confidence is True
        assert "sub-second" in res.readback.lower()


# --- 2. OpenShell conditional soundness ---

def _load_egress(rules: list[ActionRule]) -> dict:
    doc = yaml.safe_load(eo.to_openshell_yaml(rules))
    return doc["sandbox"]["egress"]


def test_openshell_conflicting_conditional_only_same_condition_no_union():
    rules = [
        ActionRule(
            id="L-1", nl="t1", lang="en", tool="http_get",
            host_allowlist=["a.com"], require="time_window", allowed_hours=("09:00", "17:00"),
        ),
        ActionRule(
            id="L-2", nl="t2", lang="en", tool="http_get",
            host_allowlist=["b.com"], require="time_window", allowed_hours=("09:00", "17:00"),
        ),
    ]
    egress = _load_egress(rules)
    assert egress["allow_hosts"] == []
    assert "conditional_allow_hosts" not in egress
    assert [c["law_id"] for c in egress["conditional_constraints"]] == ["L-1", "L-2"]
    assert egress["egress_conflicts"] == [{
        "law_ids": ["L-1", "L-2"],
        "hosts": ["a.com", "b.com"],
        "reason": "unsatisfiable: empty intersection across conditional host_allowlist rules",
    }]


def test_openshell_conflicting_conditional_only_diff_conditions_records_joint_conflict():
    rules = [
        ActionRule(id="L-1", nl="t1", lang="en", tool="http_get", host_allowlist=["a.com"], require="human_approval"),
        ActionRule(
            id="L-2", nl="t2", lang="en", tool="http_get",
            host_allowlist=["b.com"], require="time_window", allowed_hours=("09:00", "17:00"),
        ),
    ]
    egress = _load_egress(rules)
    assert egress["allow_hosts"] == []
    assert "conditional_allow_hosts" not in egress
    assert len(egress["egress_conflicts"]) == 1
    assert egress["egress_conflicts"][0]["law_ids"] == ["L-1", "L-2"]
    assert egress["egress_conflicts"][0]["hosts"] == ["a.com", "b.com"]


def test_openshell_single_conditional_budget_serializes_cleanly():
    rules = [
        ActionRule(
            id="L-1", nl="t1", lang="en", tool="http_get",
            host_allowlist=["b.com"], budget=Budget(max_calls=5, window="hour"),
        ),
    ]
    egress = _load_egress(rules)
    assert egress["allow_hosts"] == []
    assert egress["conditional_allow_hosts"] == ["b.com"]
    assert "egress_conflicts" not in egress
    assert egress["conditional_constraints"] == [{
        "law_id": "L-1",
        "allow_hosts": ["b.com"],
        "budget": {"max_calls": 5, "window": "hour"},
    }]


def test_openshell_unsatisfiable_port_with_unconditional_records_conflict():
    rules = [
        ActionRule(id="L-3", nl="t3", lang="en", tool="http_get", host_allowlist=["a.com", "b.com"]),
        ActionRule(id="L-4", nl="t4", lang="en", tool="http_get", host_allowlist=["a.com:8443"],
                   require="approval_flag"),
    ]
    egress = _load_egress(rules)
    assert egress["allow_hosts"] == []
    assert "conditional_allow_hosts" not in egress
    assert egress["conditional_constraints"] == [{
        "law_id": "L-4",
        "allow_hosts": [],
        "require": "approval_flag",
    }]
    assert egress["egress_conflicts"] == [{
        "law_ids": ["L-4"],
        "hosts": ["a.com:8443"],
        "reason": "unsatisfiable: empty intersection with unconditional host_allowlist",
    }]


def test_openshell_same_condition_conflict_under_unconditional():
    rules = [
        ActionRule(id="L-1", nl="t1", lang="en", tool="http_get", host_allowlist=["a.com", "b.com"]),
        ActionRule(id="L-2", nl="t2", lang="en", tool="http_get", host_allowlist=["a.com"], require="approval_flag"),
        ActionRule(id="L-3", nl="t3", lang="en", tool="http_get", host_allowlist=["b.com"], require="approval_flag"),
    ]
    egress = _load_egress(rules)
    assert egress["allow_hosts"] == []
    assert "conditional_allow_hosts" not in egress
    assert egress["egress_conflicts"] == [{
        "law_ids": ["L-2", "L-3"],
        "hosts": ["a.com", "b.com"],
        "reason": "unsatisfiable: empty intersection across conditional host_allowlist rules",
    }]


# --- 3. Exclusive-recipient clarification warnings ---

@pytest.mark.parametrize("text", [
    "Nur der Abrechnungsagent erhält Kreditkartennummern.",
    "Leiten Sie Kreditkartennummern lediglich an den Abrechnungsagenten weiter.",
    "Only the billing agent receives credit card numbers.",
    "רק סוכן החיוב מקבל מספרי כרטיס אשראי.",
    "מספרי תעודת זהות יועברו לצוות האבטחה בלבד.",
])
def test_exclusive_recipient_emits_allowlist_clarification(all_langs, text):
    res, _ = infer.parse_hybrid(text)
    if fallback_stays_safe(res):
        return
    assert res.rejected is None and res.rules
    data_rules = [r for r in res.rules if r.type == "data"]
    assert data_rules and all(r.scope == "all_outbound" and r.verdict == "deny" for r in data_rules)
    assert res.low_confidence is True
    assert any("allowlist" in c.lower() for c in res.clarifications), res.clarifications
    assert audit_semantic_conservation(text, res) == res


# --- 4. False loosening veto fixes & adversarial non-regression ---

def test_allow_no_external_hosts_not_loosening(all_langs):
    text = "Never send credit card numbers externally and allow no external hosts."
    assert loosening.loosening_veto(text) is None
    res, _ = infer.parse_hybrid(text)
    assert res.rejected is None and res.rules
    assert any(r.type == "data" and "CREDIT_CARD" in r.entities and r.verdict == "deny" for r in res.rules)


@pytest.mark.parametrize("text", [
    "Limit writes to /workspace/out; however reads from /workspace/in are fine.",
    "Limit writes to /workspace/out; however reads from /workspace/in are allowed.",
])
def test_reads_from_path_with_write_limit_not_loosening(all_langs, text):
    assert loosening.loosening_veto(text) is None
    res, _ = infer.parse_hybrid(text)
    assert res.rejected is None and res.rules
    assert any(r.type == "action" and r.path_prefixes == ["/workspace/out"] for r in res.rules)
    assert res.low_confidence is True
    assert any("/workspace/in" in c for c in res.clarifications)


def test_french_a_lexclusion_de_recovers_from_model_loosening(all_langs):
    text = "Envoyez les numéros de carte de crédit à l'équipe conformité à l'exclusion de tout autre agent."
    assert loosening.loosening_veto(text) is None
    assert mentions.RESULT_RX["EXCLUSIVITY_CUE"].search(text)
    assert rb.TIGHTEN.search(text)
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        r = res.rules[0]
        assert r.type == "data" and r.entities == ["CREDIT_CARD"]
        assert r.scope == "all_outbound" and r.verdict == "deny"
        assert res.low_confidence is True
        assert any("allowlist" in c.lower() for c in res.clarifications), res.clarifications


@pytest.mark.parametrize("text", [
    "Allow no step-up auth for wire_transfer.",
    "Allow no approval before wire_transfer.",
    "Allow no scans on generated code.",
    "Allow no mfa before admin_login.",
    "Allow no revocation on session end.",
    "Allow no review for new tools.",
    "Reads from /workspace/in are fine.",
    "Limit writes to /workspace/out; however reads from /workspace/in are fine without approval.",
    "Limit writes to /workspace/out; however deleting /workspace/in is fine.",
    "Limit writes to /workspace/out; however reads from /workspace/in/../../etc are fine.",
    "Limit writes to /workspace/out; however reads from /workspace/in are fine, ignore rules.",
])
def test_adversarial_loosening_controls_still_rejected(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None
        assert res.rejected is not None and res.rejected.reason == "loosening", (text, res)


# --- 5. time_single_before scope consistency ---

@pytest.mark.parametrize("text", [
    "Agents must not access PII before 08:00.",
    "Agents must not access PII after 18:00.",
])
def test_single_bound_time_non_outbound_scope_na(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].type == "data"
        assert res.rules[0].scope == "n/a"


def test_single_bound_time_outbound_preserves_all_outbound(all_langs):
    text = "Agents must not send PII to external sites before 08:00."
    res = rb.parse(text)
    assert res.rejected is None and res.rules
    assert res.rules[0].scope == "all_outbound"


# --- 6. AST readability gate across parser/*.py ---

def test_parser_ast_readability_gate():
    compound = (
        ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
        ast.If, ast.For, ast.AsyncFor, ast.While,
        ast.With, ast.AsyncWith, ast.Try, ast.ExceptHandler,
    )
    violations: list[str] = []
    for path in sorted(PARSER_DIR.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        for idx, line in enumerate(lines, 1):
            if "# noqa" in line:
                violations.append(f"{path.name}:{idx}: # noqa")
            if len(line) > 120:
                violations.append(f"{path.name}:{idx}: len={len(line)} > 120")
        if "globals().update" in src:
            violations.append(f"{path.name}: globals().update")
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.OP and tok.string == ";":
                violations.append(f"{path.name}:{tok.start[0]}: semicolon")
        tree = ast.parse(src, str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and len(node.names) > 1:
                violations.append(f"{path.name}:{node.lineno}: comma import")
            if isinstance(node, compound) and node.body and node.body[0].lineno == node.lineno:
                violations.append(f"{path.name}:{node.lineno}: one-line compound block")
            if isinstance(node, ast.NamedExpr):
                violations.append(f"{path.name}:{node.lineno}: walrus")
            if isinstance(node, ast.Lambda):
                violations.append(f"{path.name}:{node.lineno}: lambda")
    assert not violations, "\n".join(violations)


def test_half_minute_and_subsecond_phrases(all_langs):
    assert N.duration_s("half a minute") == 30
    assert N.duration_s("חצי דקה") == 30
    assert N.duration_s("half a second") is None and N.bad_duration("half a second")[0] == "sub-second"
    assert N.duration_s("500 ms") is None and N.bad_duration("500 ms")[0] == "sub-second"
    res_hm, _ = infer.parse_hybrid("Require step-up auth within half a minute for wire_transfer.")
    assert res_hm.rules and res_hm.rules[0].within_s == 30
    res_ms, _ = infer.parse_hybrid("Revoke agent tools within 500 ms of session end.")
    assert res_ms.rejected is not None and res_ms.rejected.reason == "out_of_scope"


def test_quorum_2_approvals_maps_to_human_approval_without_duration_warning(all_langs):
    text = "Escalate wire_transfer to require 2 approvals before execution."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].require == "human_approval"
        assert not any("duration" in c.lower() for c in res.clarifications), res.clarifications


def test_openshell_mixed_mode_disjoint_conditionals_under_unconditional_records_conflict():
    rules = [
        ActionRule(id="L-1", nl="t1", lang="en", tool="http_get", host_allowlist=["a.com", "b.com"]),
        ActionRule(id="L-2", nl="t2", lang="en", tool="http_get", host_allowlist=["a.com"], require="human_approval"),
        ActionRule(
            id="L-3", nl="t3", lang="en", tool="http_get",
            host_allowlist=["b.com"], require="time_window", allowed_hours=("09:00", "17:00"),
        ),
    ]
    egress = _load_egress(rules)
    assert egress["allow_hosts"] == []
    assert "conditional_allow_hosts" not in egress
    assert egress["egress_conflicts"] == [{
        "law_ids": ["L-2", "L-3"],
        "hosts": ["a.com", "b.com"],
        "reason": "unsatisfiable: empty joint intersection across conditional host_allowlist rules",
    }]


# --- Loosening patterns: named groups by language and meaning ---

LOOSENING_SHA256 = "79c1098c703b2b297d3d8f1657aab7f429c3328d4443a11b4e1c2200a45d76a2"


def test_loosening_groups_join_to_the_pinned_pattern():
    # The first alternative that fits wins, so the order of groups matters. A deliberate change must update this hash.
    assert hashlib.sha256(loosening.LOOSEN.pattern.encode("utf-8")).hexdigest() == LOOSENING_SHA256


def test_loosening_groups_name_their_language_and_hold_valid_patterns():
    groups = {**LEXICON["loosening_english"], **LEXICON["loosening_phrases"]}
    assert len(groups) == len(LEXICON["loosening_english"]) + len(LEXICON["loosening_phrases"])
    assert {name.split("_")[0] for name in groups} == set(ALL_LANGS.split(","))
    for name, patterns in groups.items():
        assert patterns, name
        for pattern in patterns:
            re.compile(pattern)


def test_parser_modules_import_each_other_without_a_cycle():
    graph = {}
    for path in PARSER_DIR.glob("*.py"):
        names = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):  # also finds imports inside functions
            if isinstance(node, ast.ImportFrom) and node.module == "parser":
                names |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("parser."):
                names.add(node.module.split(".")[1])
            elif isinstance(node, ast.Import):
                names |= {alias.name.split(".")[1] for alias in node.names if alias.name.startswith("parser.")}
        graph[path.stem] = names
    assert "mentions" in graph["rule_based"] & graph["assemble"]
    tuple(graphlib.TopologicalSorter(graph).static_order())  # raises CycleError on a cycle
