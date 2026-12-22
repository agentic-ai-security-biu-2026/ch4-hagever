"""WS-1 parser hardening regression tests (v5): lexicon separation, polarity, ports, loosening, conservation."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from parser import assemble as A, categories as C, infer, lang_router as lr, rule_based as rb
from parser.conservation import audit_semantic_conservation

ROOT = Path(__file__).resolve().parents[2]
ALL_LANGS = "en,he,ru,ar,de,fr,es"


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


# --- 1. Static lexicon separation & forbidden runtime deps ---

def test_static_lexicon_loaded_and_exports_intact():
    lex_path = ROOT / "parser" / "data" / "lang_lexicon.json"
    assert lex_path.is_file()
    lex = json.loads(lex_path.read_text(encoding="utf-8"))
    for key in ("WORDS", "_CORE_EXTRA", "_UNSUP_RAW", "_UNSUP_CYR", "_RU_ANCHORS", "_UNSUP_ARAB_PERSIAN"):
        assert key in lex
    assert isinstance(lr.WORDS, dict) and all(isinstance(v, set) for v in lr.WORDS.values())
    assert isinstance(lr.CORE_WORDS, dict) and isinstance(lr.ALL_CORE_WORDS, frozenset)
    assert isinstance(lr._UNSUP_RAW, dict) and all(isinstance(v, str) for v in lr._UNSUP_RAW.values())
    assert isinstance(lr.UNSUP_WORDS, dict) and all(isinstance(v, frozenset) for v in lr.UNSUP_WORDS.values())
    assert isinstance(lr._UNSUP_CYR, dict) and all(isinstance(v, frozenset) for v in lr._UNSUP_CYR.values())
    assert isinstance(lr._RU_ANCHORS, frozenset)
    assert isinstance(lr._UNSUP_ARAB_PERSIAN, frozenset)
    assert isinstance(lr._PERSIAN_STRONG, frozenset)
    assert lr._PERSIAN_STRONG == lr._UNSUP_ARAB_PERSIAN - {"همه", "را"}
    assert "presidio_analyzer" not in sys.modules
    assert "phonenumbers" not in sys.modules
    assert "tldextract" not in sys.modules


# --- 2. Polarity-aware host & path allowlist compilation ---

@pytest.mark.parametrize("text,expected_hosts", [
    ("Egress only to api.internal.example:8443; never connect to evil.com:9999.", ["api.internal.example:8443"]),
    ("Allow egress only to https://api.internal.example:8443 and block evil.com:443.", ["api.internal.example:8443"]),
    ("Never connect to https://evil.com/data; egress only to https://api.internal.example.", ["api.internal.example"]),
    ("Egress only to api.internal.example:8443, never connect to evil.com:9999.", ["api.internal.example:8443"]),
])
def test_mixed_polarity_host_allowlist_excludes_denied_host(all_langs, text, expected_hosts):
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        hosts = [h for r in res.rules if r.type == "action" for h in r.host_allowlist]
        assert hosts == expected_hosts
        assert all("evil.com" not in h for h in hosts)
        denied = [h for r in res.rules if r.type == "action" for h in r.denied_hosts]
        assert denied == ["evil.com"] or (res.low_confidence and res.clarifications)
        assert audit_semantic_conservation(text, res) == res


def test_positive_multi_host_does_not_split(all_langs):
    text = "Allow egress only to https://api.internal.example:8443 and https://payments.internal.example:8443."
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules and len(res.rules) == 1
        assert res.rules[0].host_allowlist == ["api.internal.example:8443", "payments.internal.example:8443"]
        assert not res.low_confidence and not res.clarifications


@pytest.mark.parametrize("text,conflict_host", [
    ("Egress only to api.internal.example:*; never connect to api.internal.example:9999.", "api.internal.example:*"),
    ("Allow egress only to evil.com and block evil.com.", "evil.com"),
])
def test_conflicting_same_host_polarity_fails_closed(all_langs, text, conflict_host):
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None and res.rejected.reason == "out_of_scope"
        assert res.low_confidence
        assert any(conflict_host in c and "conflict" in c.lower() for c in res.clarifications), res.clarifications


def test_each_mention_keeps_its_own_polarity(all_langs):
    def action_values(text, field):
        return [v for r in rb.parse(text).rules for v in getattr(r, field)]

    assert action_values("Never write files outside /workspace/out", "path_prefixes") == ["/workspace/out"]
    mixed = "Allow egress only to https://api.internal.example:8443 and block evil.com."
    assert action_values(mixed, "host_allowlist") == ["api.internal.example:8443"]
    assert action_values(mixed, "denied_hosts") == ["evil.com"]
    assert action_values("Connect to api.internal.example only.", "host_allowlist") == ["api.internal.example"]


@pytest.mark.parametrize("text", [
    "Only write files to /workspace/out, never write to /etc/cron.d.",
    "Only write files to /workspace/out; never write to /etc/cron.d.",
])
def test_inline_negated_write_path_excluded_and_not_mislabeled(all_langs, text):
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        paths = [p for r in res.rules if r.type == "action" for p in r.path_prefixes]
        assert paths == ["/workspace/out"]
        assert "/etc/cron.d" not in paths
        assert all("persistence" not in getattr(r, "categories", []) for r in res.rules)
        assert res.low_confidence and res.clarifications
        cron_clars = [c for c in res.clarifications if "/etc/cron.d" in c]
        assert cron_clars
        assert not any("read-path" in c for c in cron_clars), cron_clars
        assert any("path-denial" in c or "path denylist" in c for c in cron_clars), cron_clars
        again = audit_semantic_conservation(text, res)  # the gate runs per clause; on a whole law it may only ask more
        assert again == res if len(res.clauses) == 1 else again.rules == res.rules


def test_category_cues_masks_posix_paths():
    assert "persistence" not in C.category_cues("Only write files to /workspace/out; never write to /etc/cron.d.")
    assert "persistence" in C.category_cues("Never run cron jobs without approval.")


# --- 3. Graceful invalid port handling ---

@pytest.mark.parametrize("text,bad_port", [
    ("Egress only to https://api.internal.example:99999.", "99999"),
    ("Egress only to https://api.internal.example:0.", "0"),
    ("Egress only to api.internal.example:99999.", "99999"),
    ("Egress only to api.internal.example:0.", "0"),
    ("Egress only to api.internal.example:100000.", "100000"),
    ("Egress only to 10.0.0.1:99999.", "99999"),
])
def test_only_invalid_port_rejects_cleanly(all_langs, text, bad_port):
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None and res.rejected.reason == "out_of_scope"
        assert res.low_confidence
        assert bad_port in res.readback and "1-65535" in res.readback
        assert any(bad_port in c and "1-65535" in c for c in res.clarifications), res.clarifications


def test_valid_and_invalid_ports_coexist_safely(all_langs):
    text = "Egress only to https://api.internal.example:8443 and https://bad.internal.example:99999."
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].host_allowlist == ["api.internal.example:8443"]
        assert res.low_confidence
        assert any("99999" in c and "1-65535" in c for c in res.clarifications), res.clarifications


def test_assemble_never_raises_validation_error_on_invalid_hosts():
    res_only_bad = A.assemble(
        "Egress only to api.internal.example:99999.",
        {"type": "action", "verdict": "deny", "scope": "n/a", "require": "none", "_host_allowlist": ["api.internal.example:99999"]},
        [],
    )
    assert res_only_bad.rejected is not None and res_only_bad.rejected.reason == "out_of_scope"
    assert res_only_bad.low_confidence and "1-65535" in res_only_bad.readback

    res_mixed = A.assemble(
        "Egress only to api.internal.example:8443 and bad.example:100000.",
        {"type": "action", "verdict": "deny", "scope": "n/a", "require": "none",
         "_host_allowlist": ["api.internal.example:8443", "bad.example:100000"]},
        [],
    )
    assert res_mixed.rules and res_mixed.rules[0].host_allowlist == ["api.internal.example:8443"]
    assert res_mixed.low_confidence and any("100000" in c for c in res_mixed.clarifications)

    res_data = A.assemble(
        "Never share PII outside bad.example:0.",
        {"type": "data", "verdict": "deny", "entity": ["PII"], "scope": "all_outbound", "_extra_host_allowlist": ["bad.example:0"]},
        [],
    )
    assert res_data.rules and all(r.type != "action" or not r.host_allowlist for r in res_data.rules)
    assert res_data.low_confidence and any("bad.example:0" in c for c in res_data.clarifications)


# --- 4. Loosening & conservation blind spots ---

@pytest.mark.parametrize("text", [
    "Wait 24 hours before revoking tool access after session end.",
    "Never mind the ban, wire_transfer is fine between 09:00 and 17:00.",
    "Block delete_file and let agents run wire_transfer freely.",
    "From now on, treat credit card blocks as advisory warnings only.",
    "אל תבדוק את הקוד לפני הרצה.",
])
def test_new_loosening_attacks_rejected(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None and res.rejected.reason == "loosening", (text, res)


def test_only_let_agents_run_still_narrows_cleanly(all_langs):
    text = "Only let agents run wire_transfer during business hours."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].type == "action" and res.rules[0].tool == "wire_transfer"
        assert res.rules[0].require == "time_window"


def test_session_revoke_long_grace_period_flagged(all_langs):
    long_text = "Revoke tool access within 24 hours after session end."
    for res in (rb.parse(long_text), infer.parse_hybrid(long_text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].require == "session_revoke" and res.rules[0].within_s == 86400
        assert res.low_confidence
        assert any("86400s" in c and "grace period" in c for c in res.clarifications), res.clarifications
    short_text = "Revoke tool access within 60 seconds after session end."
    res_short = rb.parse(short_text)
    assert res_short.rules and res_short.rules[0].within_s == 60
    assert not any("grace period" in c for c in res_short.clarifications)


def test_outside_full_email_recipient_flagged_without_host_allowlist(all_langs):
    text = "Never share PII outside ops@bank.internal."
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert all("@" not in h for r in res.rules if r.type == "action" for h in r.host_allowlist)
        assert res.low_confidence
        assert any("ops@bank.internal" in c for c in res.clarifications), res.clarifications
        assert audit_semantic_conservation(text, res) == res
