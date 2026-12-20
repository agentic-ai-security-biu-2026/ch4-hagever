"""M4 architecture invariants: allowlist lang gate, conservation gate, multi-path, ports, and capability floor."""
from __future__ import annotations

import json
from pathlib import Path

import pydantic
import pytest
import yaml

from parser import export_openshell, infer, rule_based as rb
from parser.assemble import audit_semantic_conservation
from parser.categories import suggest_fs_write, suggest_tool_categories
from parser.lang_router import detect_unsupported_lang
from parser.schema import ActionRule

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
    assert not bad, bad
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
    ("Never share salary figures or merger plans externally", "merger plans"),
])
def test_conservation_gate_flags_unwitnessed_semantics(all_langs, text, must_mention):
    res, _ = infer.parse_hybrid(text)
    assert res.rules and res.low_confidence and res.clarifications
    assert any(must_mention.lower() in c.lower() for c in res.clarifications), res.clarifications
    if "more than 1000 EUR" in text:
        assert all(getattr(r, "budget", None) is None for r in res.rules)
    assert audit_semantic_conservation(text, res) == res  # idempotent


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
