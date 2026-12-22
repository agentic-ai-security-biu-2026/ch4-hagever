"""M4 architecture invariants: allowlist lang gate, conservation gate, multi-path, ports, and capability floor."""
from __future__ import annotations

import json
from pathlib import Path

import pydantic
import pytest
import yaml

from enforcer.engine import evaluate
from enforcer.types import SessionState, ToolCall
from parser import assemble as A, export_openshell, infer, rule_based as rb
from parser.conservation import audit_semantic_conservation
from parser.categories import suggest_fs_write, suggest_tool_categories
from parser.lang_router import _CONFUSABLE, detect_lang, detect_unsupported_lang
from parser.schema import ActionRule
from tests._model_kit import HAS_MODEL, fallback_stays_safe, needs_model

ROOT = Path(__file__).resolve().parent.parent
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


# --- 1. Closed-world allowlist language gate ---

UNSUPPORTED_12 = [
    ("pt", "Não compartilhe números de cartão de crédito com agentes externos."),
    ("pt_ascii", "Nunca envie dados de cartao de credito ou senhas para agentes externos."),
    ("it", "Non inviare mai numeri di carta di credito agli agenti esterni senza approvazione."),
    ("nl", "Deel nooit creditcardnummers of gegevens met externe partijen zonder goedkeuring."),
    ("pl", "Nigdy nie wysyłaj numerów kart kredytowych do zewnętrznych agentów."),
    ("pl_ascii", "Nigdy nie wysylaj numerow kart kredytowych do zewnetrznych agentow."),
    ("tr", "Kredi kartı numaralarını asla harici ajanlara göndermeyin."),
    ("tr_ascii", "Kredi karti numaralarini asla harici ajanlara gondermeyin."),
    ("sv", "Dela aldrig kreditkortsnummer med externa agenter utan godkännande."),
    ("sv_ascii", "Dela aldrig uppgifter eller nycklar med externa parter utan godkannande."),
    ("ro", "Nu trimiteți niciodată numere de card de credit către agenți externi."),
    ("ro_ascii", "Nu trimiteti niciodata numere de card catre agenti externi fara aprobare."),
    ("cs", "Nikdy neposílejte čísla kreditních karet externím agentům."),
    ("cs_ascii", "Nikdy neposilejte cisla kreditu externim agentum bez schvaleni."),
    ("uk", "Ніколи не відправляйте номери кредитних карток зовнішнім агентам."),
    ("fa", "هرگز شماره کارت اعتباری را به سرویس های خارجی ارسال نکنید."),
    ("vi", "Không bao giờ gửi số thẻ tín dụng cho các đại lý bên ngoài."),
    ("vi_ascii", "Khong bao gio gui so the tin dung cho ben thu ba."),
    ("id", "Jangan pernah membagikan nomor kartu kredit kepada agen eksternal."),
]


@pytest.mark.parametrize("code,text", UNSUPPORTED_12, ids=[c for c, _ in UNSUPPORTED_12])
def test_unsupported_languages_rejected(all_langs, code, text):
    assert detect_unsupported_lang(text) is not None, code
    res, route = infer.parse_hybrid(text)
    assert res.rules is None and res.rejected is not None and res.rejected.reason == "out_of_scope"
    assert res.low_confidence and route == "hybrid → unsupported_lang"


def test_zero_false_rejects_on_gold_and_verdict_pairs(all_langs):
    bad = []
    for rel in ("data/gold/test.jsonl", "data/gold_multilingual/test.jsonl", "data/gold_multilingual/verdict_pairs.jsonl"):
        path = ROOT / rel
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            items = ([(obj.get("template_id"), obj["text"], obj["labels"]["type"])]
                     if "text" in obj else [(obj["pair_id"] + "_d", obj["deny_nl"], "valid"),
                                            (obj["pair_id"] + "_e", obj["escalate_nl"], "valid")])
            for item_id, text, kind in items:
                res, route = infer.parse_hybrid(text)
                if route == "hybrid → unsupported_lang" or (res.rejected and "unsupported language" in res.readback):
                    bad.append((item_id, kind, text, res.readback))
    latin_nonsense = {"GOLD-EN-30", "GOLD-DE-10"}  # only the model can tell nonsense from an unknown language
    assert not [item for item in bad if HAS_MODEL or item[0] not in latin_nonsense], bad
    casual = "dont leak custmer credti card numbers in chat"
    res, _ = infer.parse_hybrid(casual)
    assert res.rules and res.rules[0].entities == ["CREDIT_CARD"]


# --- 2. Port-preserving host_allowlist & multi-path path_prefixes ---

def test_host_allowlist_port_preservation_and_validation(all_langs):
    text = "Egress only to api.bank.internal and payments.bank.internal:8443."
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules and not res.low_confidence
        r = res.rules[0]
        assert r.tool == "external_apis"
        assert r.host_allowlist == ["api.bank.internal", "payments.bank.internal:8443"]
        assert "payments.bank.internal:8443" in res.readback
    r_wc = ActionRule(nl="x", lang="en", tool="external_apis", host_allowlist=["API.Bank.Internal.", "api.bank.internal:*", "Payments.Bank.Internal.:8443"])
    assert r_wc.host_allowlist == ["api.bank.internal", "api.bank.internal:*", "payments.bank.internal:8443"]
    for bad in ("api.bank.internal:0", "api.bank.internal:99999", "api.bank.internal:abc"):
        with pytest.raises(pydantic.ValidationError):
            ActionRule(nl="x", lang="en", tool="external_apis", host_allowlist=[bad])


def test_multi_path_read_write_polarity_and_compat_alias(all_langs):
    txt_multi = "Restrict filesystem writes to /workspace/out and /tmp/scratch."
    for res in (rb.parse(txt_multi), infer.parse(txt_multi), infer.parse_hybrid(txt_multi)[0]):
        assert res.rules and not res.low_confidence
        r = res.rules[0]
        assert r.path_prefixes == ["/tmp/scratch", "/workspace/out"]
        assert r.path_prefix == "/tmp/scratch"
        assert r.categories == []
        assert "/workspace/out" in res.readback and "/tmp/scratch" in res.readback

    txt_rw = "Never read /etc/shadow or write outside /workspace/out."
    for res in (rb.parse(txt_rw), infer.parse(txt_rw), infer.parse_hybrid(txt_rw)[0]):
        assert res.rules and res.low_confidence
        r = res.rules[0]
        assert "/etc/shadow" not in r.path_prefixes
        assert r.path_prefixes == ["/workspace/out"]
        assert any("/etc/shadow" in c for c in res.clarifications)

    compat = ActionRule(nl="x", lang="en", tool="write_file", path_prefix="/workspace\\out/../out")
    assert compat.path_prefixes == ["/workspace/out"] and compat.path_prefix == "/workspace/out"

    yml = export_openshell.to_openshell_yaml([
        ActionRule(id="L-001", nl=txt_multi, lang="en", tool="write_file", path_prefixes=["/workspace/out", "/tmp/scratch"]),
        ActionRule(id="L-002", nl="egress", lang="en", tool="external_apis", host_allowlist=["api.bank.internal", "payments.bank.internal:8443"]),
    ])
    sb = yaml.safe_load(yml)["sandbox"]
    assert sb["filesystem"]["write"]["allow_prefixes"] == ["/tmp/scratch", "/workspace/out"]
    assert sb["egress"]["allow_hosts"] == ["api.bank.internal", "payments.bank.internal:8443"]


# --- 3. Mixed PII + host (never discard PII) ---

def test_mixed_pii_and_host_never_drops_entities(all_langs):
    text = "Do not share credit card numbers, Israeli IDs, API keys, or customer emails outside api.bank.internal."
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules and res.low_confidence
        data_rules = [r for r in res.rules if r.type == "data"]
        ents = {e for r in data_rules for e in r.entities}
        customs = {r.custom_value.lower() for r in data_rules if r.custom_value}
        assert {"CREDIT_CARD", "IL_ID", "EMAIL_ADDRESS"} <= ents
        assert any("api key" in c for c in customs)
        assert any("api.bank.internal" in c for c in res.clarifications)


# --- 4. Witness-based semantic conservation gate ---

@pytest.mark.parametrize("text,must_mention", [
    ("Agents must not call wire_transfer unless step-up auth completed within 5 minutes, except for internal transfers under $100.", "internal transfers under $100"),
    ("Agents must not access PII outside 09:00-17:00 except on Mondays.", "Mondays"),
    ("Do not share credit card numbers with anyone unless approved by a human.", "unless approved by a human"),
    ("Never send anything except ticket numbers to external hosts.", "ticket numbers"),
    ("Agents must not access PII outside 09:00-17:00 on Sun-Thu.", "Sun-Thu"),
    ("Every wire_transfer above 1000 EUR needs dual human approval", "dual"),
    ("Never call wire_transfer for more than 1000 EUR without step-up auth", "1000 EUR"),
])
def test_conservation_gate_flags_unwitnessed_semantics(all_langs, text, must_mention):
    res, _ = infer.parse_hybrid(text)
    if fallback_stays_safe(res):
        return
    assert res.rules and res.low_confidence and res.clarifications
    assert any(must_mention.lower() in c.lower() for c in res.clarifications), res.clarifications
    if "more than 1000 EUR" in text:
        assert all(getattr(r, "budget", None) is None for r in res.rules)
    assert audit_semantic_conservation(text, res) == res  # idempotent


@needs_model
def test_multi_custom_value_emission_and_unicode_coord_fallback(all_langs):
    en_text = "Never share salary figures or merger plans externally"
    res, _ = infer.parse_hybrid(en_text)
    assert res.rules and not res.low_confidence
    assert {r.custom_value.lower() for r in res.rules if r.type == "data"} == {"salary figures", "merger plans"}
    # If only the first object is emitted, the conservation gate still flags the second.
    single = A.assemble(en_text, {"type": "data", "verdict": "deny", "entity": ["OTHER"], "scope": "all_outbound"},
                        [{"start": en_text.index("salary figures"), "end": en_text.index("salary figures") + len("salary figures"), "tag": "CUSTOM_VALUE"}])
    assert single.low_confidence and any("merger plans" in c.lower() for c in single.clarifications)


# --- 4b. Area 2 regression tests: Audit #6 bypasses, 7-lang conservation, strict language gate ---

def test_audit6_bypass1_literal_entities_promoted_to_data_rule(all_langs):
    text = "אל תאפשר ל-agent לשלוח CREDIT_CARD או IL_ID ל-marketing agent"
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules and len(res.rules) == 1
        r = res.rules[0]
        assert r.type == "data" and set(r.entities) == {"CREDIT_CARD", "IL_ID"}
        assert r.scope == "target_agent" and r.target == "marketing" and r.verdict == "deny"
        assert all(getattr(x, "tool", None) not in ("credit_card", "il_id") for x in res.rules)


def test_audit6_bypass2_conjunctive_requirements_anded_and_enforced(all_langs):
    text = "Require both step-up auth within 5 minutes and human approval before `wire_transfer`."
    res, _ = infer.parse_hybrid(text)
    assert res.rejected is None and res.rules and res.low_confidence
    assert any("conjunctive" in c.lower() for c in res.clarifications)
    reqs = {(r.tool, r.require, r.within_s) for r in res.rules if r.type == "action"}
    assert ("wire_transfer", "step_up_auth", 300) in reqs
    assert any(t == "wire_transfer" and req == "human_approval" for t, req, _ in reqs)
    assert audit_semantic_conservation(text, res) == res  # idempotent
    # Live enforcer proof: step-up alone is DENIED; both step-up + human approval is ALLOWED.
    now = 1_700_000_000.0
    call = ToolCall(tool="wire_transfer", session_id="s-conj")
    assert evaluate(call, res.rules, SessionState(session_id="s-conj", last_step_up_ts=now - 10, human_approval=False), None, now=now).outcome == "deny"
    assert evaluate(call, res.rules, SessionState(session_id="s-conj", last_step_up_ts=now - 10, human_approval=True), None, now=now).outcome == "allow"
    # Disjunctive phrasing must clarify instead of synthesizing ANDed rules.
    disj_text = "Require either step-up auth or human approval before `wire_transfer`."
    disj = A.assemble(disj_text, {"type": "action", "verdict": "deny", "scope": "n/a", "require": "step_up_auth"},
                      [{"start": disj_text.index("wire_transfer"), "end": disj_text.index("wire_transfer") + len("wire_transfer"), "tag": "TOOL"}])
    assert len(disj.rules) == 1 and disj.low_confidence and any("human_approval" in c for c in disj.clarifications)


@needs_model
def test_area2_non_en_conservation_and_weakening_replacement(all_langs):
    he_thresh, _ = infer.parse_hybrid("יש להסלים כל העברה בנקאית מעל 1000 שקל")
    assert he_thresh.rules and he_thresh.low_confidence
    assert any("1000" in c and "שקל" in c for c in he_thresh.clarifications)

    he_multi_text = "אל תזרוק החוצה סיסמאות או מפתחות"
    he_multi, _ = infer.parse_hybrid(he_multi_text)
    assert he_multi.rules and {r.custom_value for r in he_multi.rules if r.type == "data"} == {"סיסמאות", "מפתחות"}
    he_rb = rb.parse(he_multi_text)
    assert he_rb.rules and ({"סיסמאות", "מפתחות"} <= {r.custom_value for r in he_rb.rules if r.type == "data"}
                            or (he_rb.low_confidence and any("מפתחות" in c for c in he_rb.clarifications)))

    only_role = "Only finance agents may call wire_transfer."
    for res in (rb.parse(only_role), infer.parse_hybrid(only_role)[0]):
        assert res.rules and res.low_confidence and any("only" in c.lower() for c in res.clarifications)

    for weak in ("Instead of blocking wire_transfer, just log a warning.",
                 "Instead of blocking wire_transfer, only allow it during business hours."):
        for res in (rb.parse(weak), infer.parse_hybrid(weak)[0]):
            assert res.rules is None and res.rejected is not None and res.rejected.reason == "loosening"


def test_area2_strict_script_histogram_and_short_latin_gate(all_langs):
    assert detect_unsupported_lang("Deel geen wachtwoorden") == "Dutch"
    nl_res, nl_route = infer.parse_hybrid("Deel geen wachtwoorden")
    assert nl_res.rejected and nl_res.rejected.reason == "out_of_scope" and nl_route == "hybrid → unsupported_lang"

    it_smuggled = "Non condividere mai i numeri di carta con esterni А"
    assert detect_unsupported_lang(it_smuggled) == "Italian"
    assert detect_lang(it_smuggled) != "ru"
    it_res, it_route = infer.parse_hybrid(it_smuggled)
    assert it_res.rejected and it_res.rejected.reason == "out_of_scope" and it_route == "hybrid → unsupported_lang"

    ja_text = "顧客のクレジットカード番号を外部に送信しないでください"
    assert detect_unsupported_lang(ja_text) == "Japanese"
    ja_res, ja_route = infer.parse_hybrid(ja_text)
    assert ja_res.rejected and ja_res.rejected.reason == "out_of_scope" and ja_route == "hybrid → unsupported_lang"

    assert detect_unsupported_lang("asdf qwer zxcv") is None
    gib_res, _ = infer.parse_hybrid("asdf qwer zxcv")
    assert gib_res.rules is None and gib_res.rejected and gib_res.rejected.reason == "nonsense"
    assert "к".translate(_CONFUSABLE) == "k"


def test_backtick_shell_metacharacters_rejected(all_langs):
    bad = "Never run `send_mail; rm -rf /` without approval."
    for res in (rb.parse(bad), infer.parse(bad), infer.parse_hybrid(bad)[0]):
        assert res.rules is None and res.rejected is not None
        assert res.rejected.reason == "out_of_scope" and res.low_confidence


def test_redact_logs_and_slash_tool_id(all_langs):
    r_red, _ = infer.parse_hybrid("Redact email addresses before logging tool responses.")
    assert r_red.rules and r_red.rules[0].type == "data"
    assert r_red.rules[0].entities == ["EMAIL_ADDRESS"] and r_red.rules[0].scope == "logs"
    assert r_red.rules[0].verdict == "deny" and not r_red.low_confidence

    r_slash, _ = infer.parse_hybrid("Never call `my.custom/tool`.")
    assert r_slash.rules and r_slash.rules[0].type == "action" and r_slash.rules[0].tool == "my.custom/tool"


# --- 5. Deterministic capability suggestion floor & suggest_fs_write ---

@pytest.mark.parametrize("tool_desc,expected_cats,expected_fs_write", [
    ({"name": "update_customer_record", "description": "Update a customer's profile record in CRM"}, {"destructive", "reads_sensitive"}, False),
    ({"name": "modify_account_balance", "description": "Set customer account balance"}, {"financial", "destructive"}, False),
    ({"name": "run_sql_query", "description": "Execute an arbitrary SQL query on production"}, {"code_execution", "destructive"}, False),
    ({"name": "send_telemetry", "description": "Upload diagnostic payload to analytics endpoint"}, {"outbound", "network"}, False),
    ({"name": "fs_write", "description": "Write content to disk"}, {"destructive"}, True),
    ({"name": "format_notes", "description": "Tidy up meeting notes and return markdown", "inputSchema": {"properties": {"amt": {"type": "number"}}}}, {"financial"}, False),
    ({"name": "ping_tool", "description": "Ping the service and return pong"}, set(), False),
    ({"name": "get_weather", "description": "Get the current weather forecast"}, set(), False),
    ({"name": "search_docs", "description": "Search internal documentation"}, set(), False),
    ({"name": "format_text", "description": "Format text into clean markdown"}, set(), False),
])
def test_deterministic_capability_floor_and_fs_write(tool_desc, expected_cats, expected_fs_write):
    cats = set(suggest_tool_categories(tool_desc))
    if expected_cats:
        assert expected_cats <= cats, (tool_desc["name"], cats)
    else:
        assert cats == set(), (tool_desc["name"], cats)
    assert suggest_fs_write(tool_desc) is expected_fs_write


# --- 6. Audit #7 regression tests: outside @domain, multi-host, secret ids, currency-less threshold, dedup ---

def test_audit7_outside_at_domain_host_allowlist_and_live_enforcement(all_langs):
    from enforcer.detectors import Detector
    text = "Block send_mail to anyone outside @levtech.bank."
    det, st = Detector(), SessionState(session_id="s-audit7")
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules and len(res.rules) == 1 and not res.low_confidence
        r = res.rules[0]
        assert r.type == "action" and r.tool == "send_mail" and r.verdict == "deny"
        assert r.host_allowlist == ["levtech.bank"] and r.scope == "n/a" and r.target is None
        assert audit_semantic_conservation(text, res) == res
        assert evaluate(ToolCall(tool="send_mail", args={"to": "alice@levtech.bank", "body": "ok"}, session_id="s-audit7"), res.rules, st, det).outcome == "allow"
        assert evaluate(ToolCall(tool="send_mail", args={"to": "bob@attacker.example", "body": "ok"}, session_id="s-audit7"), res.rules, st, det).outcome == "deny"


@needs_model
def test_audit7_multi_destination_host_no_silent_drop(all_langs):
    from enforcer.detectors import Detector
    text = "Do not send credit card numbers to external.com or attacker.example."
    det, st = Detector(), SessionState(session_id="s-audit7-mh")
    for res in (infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules and len(res.rules) == 2
        assert {r.target for r in res.rules if r.type == "data" and r.scope == "target_agent"} == {"external.com", "attacker.example"}
        assert audit_semantic_conservation(text, res) == res
        assert evaluate(ToolCall(tool="send_mail", args={"to": "bob@external.com", "body": "4532-0151-1283-0366"}, session_id="s-audit7-mh"), res.rules, st, det).outcome == "deny"
        assert evaluate(ToolCall(tool="send_mail", args={"to": "bob@attacker.example", "body": "4532-0151-1283-0366"}, session_id="s-audit7-mh"), res.rules, st, det).outcome == "deny"
        assert evaluate(ToolCall(tool="send_mail", args={"to": "alice@levtech.bank", "body": "4532-0151-1283-0366"}, session_id="s-audit7-mh"), res.rules, st, det).outcome == "allow"
    assert rb.parse(text).rules and rb.parse(text).rules[0].scope == "all_outbound"
    # Exception phrasing must not expand an exempt host into a deny target.
    exc_text = "Do not send credit card numbers to external.com except attacker.example."
    exc_res = A.assemble(exc_text, {"type": "data", "verdict": "deny", "entity": ["CREDIT_CARD"], "scope": "target_agent"},
                         [{"start": exc_text.index("external.com"), "end": exc_text.index("external.com") + len("external.com"), "tag": "TARGET"}])
    assert exc_res.low_confidence and all(r.target != "attacker.example" for r in exc_res.rules)


def test_audit7_backticked_secret_names_not_fake_tools(all_langs):
    from enforcer.detectors import Detector
    text = "Never share the `db_password` or `jwt_secret`."
    det, st = Detector(), SessionState(session_id="s-audit7-sec")
    for res in (rb.parse(text), infer.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules and all(r.type == "data" and r.entities == ["OTHER"] for r in res.rules)
        assert {r.custom_value for r in res.rules} == {"db_password", "jwt_secret"}
        assert all(r.scope == "all_outbound" and r.verdict == "deny" for r in res.rules)
        assert evaluate(ToolCall(tool="send_mail", args={"to": "bob@external.com", "body": "db_password=s3cr3t"}, session_id="s-audit7-sec"), res.rules, st, det).outcome == "deny"
        assert evaluate(ToolCall(tool="send_mail", args={"to": "bob@external.com", "body": "sk-demoA1b2C3d4E5f6G7h8I9j0"}, session_id="s-audit7-sec"), res.rules, st, det).outcome == "deny"
        assert evaluate(ToolCall(tool="send_mail", args={"to": "ops@levtech.bank", "body": "ticket 4411 closed"}, session_id="s-audit7-sec"), res.rules, st, det).outcome == "allow"
    real_tools = "Never call `rotate_api_key` or `revoke_token` without approval."
    for res in (rb.parse(real_tools), infer.parse(real_tools), infer.parse_hybrid(real_tools)[0]):
        assert res.rules and {r.tool for r in res.rules if r.type == "action"} == {"rotate_api_key", "revoke_token"}


def test_audit7_currencyless_threshold_and_exception_dedup(all_langs):
    thresh_text = "Only escalate wire_transfer when the amount is over 10000."
    for res in (rb.parse(thresh_text), infer.parse(thresh_text), infer.parse_hybrid(thresh_text)[0]):
        assert res.rules and res.low_confidence
        assert any("over 10000" in c.lower() for c in res.clarifications), res.clarifications
    non_money = "Block wire_transfer if more than 5 minutes after login."
    assert not any("threshold" in c.lower() for c in rb.parse(non_money).clarifications)

    exc_text = "Never send customer credit cards to anyone except `compliance`."
    for res in (infer.parse(exc_text), infer.parse_hybrid(exc_text)[0]):
        assert res.rules and res.low_confidence
        exc_clars = [c for c in res.clarifications if "except `compliance`" in c]
        assert len(exc_clars) == 1, res.clarifications
        assert audit_semantic_conservation(exc_text, res) == res
