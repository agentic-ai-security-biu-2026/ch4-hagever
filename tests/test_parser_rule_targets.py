"""Rules aimed at every tool except a few (except_tools) and at a blocked host (denied_hosts), from schema to proof."""
import pydantic
import pytest
import yaml

from enforcer.detectors import Detector
from enforcer.engine import evaluate
from tools.testgen import generate_pytest, with_ids
from enforcer.types import SessionState, ToolCall
from parser import infer, rule_based
from parser.export_openshell import to_openshell_yaml
from parser.readback import readback
from parser.schema import ActionRule

DETECTOR = Detector(use_ner=False)
ONLY_READS = ActionRule(id="L-001", nl="only reads", lang="en", except_tools=["read_file", "`List_Files`"])
NO_EVIL = ActionRule(id="L-002", nl="never evil.com", lang="en", denied_hosts=["*.Evil.com."])


def outcome(rule, tool, session=None, **args):
    return evaluate(ToolCall(tool=tool, args=args), [rule], session or SessionState(), DETECTOR).outcome


@pytest.mark.parametrize("tool,expected", [
    ("read_file", "allow"), ("list_files", "allow"), ("LIST_FILES", "allow"),
    ("delete_user", "deny"), ("read_file_all", "deny"), ("read_file_v2", "deny"), ("read_files", "deny"),
    ("shell_exec", "deny"),
])
def test_only_the_listed_tools_run(tool, expected):
    assert outcome(ONLY_READS, tool, task="x") == expected


@pytest.mark.parametrize("tool,args,expected", [
    ("http_get", {"url": "https://evil.com/x"}, "deny"),
    ("http_post", {"url": "https://API.evil.com:8443/x"}, "deny"),
    ("http_get", {"url": "https://evil.com."}, "deny"),
    ("http_get", {"url": "https://good.example@evil.com/"}, "deny"),
    ("http_get", {"url": "https://ｅvil.com/"}, "deny"),
    ("http_get", {"url": "https://ev%69l.com/"}, "deny"),
    ("http_get", {"url": "//evil.com/x"}, "deny"),
    ("crm_sync", {"opts": [{"host": "evil.com"}]}, "deny"),
    ("shell_exec", {"cmd": "curl evil.com"}, "deny"),
    ("send_mail", {"to": "bob@evil.com", "body": "hi"}, "deny"),
    ("http_get", {"url": "https://good.example/x"}, "allow"),
    ("http_get", {"url": "https://notevil.com/x"}, "allow"),
    ("http_get", {"url": "https://evil.com.good.example/x"}, "allow"),
    ("read_file", {"path": "/crm/1"}, "allow"),
])
def test_a_denied_host_is_denied_for_every_tool(tool, args, expected):
    assert outcome(NO_EVIL, tool, **args) == expected


def test_a_requirement_or_a_tool_narrows_the_denied_host():
    gated = NO_EVIL.model_copy(update={"require": "human_approval"})
    assert outcome(gated, "http_get", url="https://evil.com") == "deny"
    assert outcome(gated, "http_get", SessionState(approved_tools=["http_get"]), url="https://evil.com") == "allow"
    one_tool = NO_EVIL.model_copy(update={"tool": "http_get"})
    assert outcome(one_tool, "http_get", url="https://evil.com") == "deny"
    assert outcome(one_tool, "crm_sync", url="https://evil.com") == "allow"


@pytest.mark.parametrize("fields", [
    {"except_tools": ["read_file"], "tool": "send_mail"}, {"except_tools": ["read_file"], "categories": ["network"]},
    {"except_tools": ["read file"]}, {"except_tools": [""]}, {"except_tools": ["a"], "denied_hosts": ["evil.com"]},
    {"denied_hosts": ["evil.com:8080"]}, {"denied_hosts": ["not a host"]}, {"denied_hosts": ["https://evil.com/x"]},
    {"denied_hosts": ["evil.com"], "budget": {"max_calls": 3}},
])
def test_ambiguous_targets_are_refused_by_the_schema(fields):
    with pytest.raises(pydantic.ValidationError):
        ActionRule(nl="x", lang="en", **fields)


def test_readback_names_what_is_covered():
    assert readback(ONLY_READS) == "Block running any tool other than `list_files` or `read_file`."
    assert readback(NO_EVIL) == "Block running any tool with a destination on evil.com (subdomains included)."


def test_export_keeps_both_targets():
    second = ActionRule(id="L-003", nl="only one", lang="en", except_tools=["read_file", "search_docs"])
    gated = ActionRule(id="L-004", nl="gated", lang="en", except_tools=["x"], require="human_approval")
    sandbox = yaml.safe_load(to_openshell_yaml([ONLY_READS, NO_EVIL, second, gated]))["sandbox"]
    assert sandbox["tools"]["allow_only"]["tools"] == ["read_file"]
    assert [e["law_id"] for e in sandbox["tools"]["allow_only"]["rules"]] == ["L-001", "L-003", "L-004"]
    assert sandbox["egress"]["deny_hosts"] == ["evil.com"]
    assert sandbox["egress"]["default"] == "allow"
    assert sandbox["tools"]["deny"] == []


def test_generated_proof_covers_both_targets():
    hours = {"require": "time_window", "allowed_hours": ("09:00", "17:00")}
    rules = [ONLY_READS, NO_EVIL,
             ActionRule(nl="gated", lang="en", except_tools=["read_file"], require="step_up_auth", within_s=300),
             ActionRule(nl="hours", lang="en", denied_hosts=["evil.com"], **hours)]
    source = generate_pytest(with_ids(rules))
    scope = {"__name__": "generated_proof"}
    exec(compile(source, "<proof>", "exec"), scope)
    assert len(scope["CASES"]) >= 20
    for case in scope["CASES"]:
        scope["test_control_holds"](case)


@pytest.mark.parametrize("parse", [rule_based.parse, infer.parse], ids=["cue_rules", "hybrid"])
def test_a_control_asked_for_before_a_call_is_never_read_as_a_plain_block(parse):
    result = parse("Agents must ask a human before calling shell_exec.")
    assert result.clarifications or [rule.require for rule in result.rules] == ["human_approval"]


DOTS = ("\u3002", "\uff0e", "\uff61")
DENIED_URLS = [
    *(url.replace("DOT", dot) for dot in DOTS for url in (
        "https://evilDOTcom", "https://apiDOTevilDOTcom/x", "https://evilDOTcomDOT/x", "https://evilDOTcom:8443/x",
        "https://user:pw@evilDOTcom/x", "https://good.example@evilDOTcom/x", "//evilDOTcom/x", "HTTPS://EVILDOTCOM/",
    )),
    "https://evil.com./x", "https://a.b.evil.com:443", "https://ev\u0456l.com/x", "https://\uff45\uff56il.com/x",
    "https://ev\u00adil.com/x", "https://xn--999999999.com/x", "https://evil%2Ecom/x", "https://evil\u2024com/x",
]


@pytest.mark.parametrize("url", DENIED_URLS, ids=ascii)
def test_no_spelling_of_a_denied_host_gets_through(url):
    assert outcome(NO_EVIL, "http_get", url=url) == "deny"
    assert outcome(NO_EVIL, "http_get", host=url.split("//")[1]) == "deny"
    assert outcome(NO_EVIL, "http_post", body={"links": [f"see {url}"]}) == "deny"


@pytest.mark.parametrize("url", [
    "https://notevil.com/x", "https://evil.com.ok.example/x", "https://good.example/evil.com", "https://evil.co/x",
    "https://xn--bcher-kva.example/x", "https://good.example.:8443/x", "https://user@good.example/x",
    "https://good_host.example/x", "https://10.0.0.1/x", "https://[2001:db8::1]/x",
    "https://good.example/?q=\u4f60\u597d\u3002",
])
def test_other_hosts_stay_allowed_beside_a_denied_one(url):
    assert outcome(NO_EVIL, "http_get", url=url) == "allow"
    assert outcome(NO_EVIL, "http_post", url="https://good.example/x", body="\u4f60\u597d\u3002ok") == "allow"


PATH_LIMITS = [  # law, the tool it limits, the only folder it leaves open
    ("Agent filesystem write is limited to `/workspace/get_files`.", "write_file", "/workspace/get_files"),
    ("Agent filesystem write is limited to /workspace/get_files.", "write_file", "/workspace/get_files"),
    ("Agent filesystem write is limited to `/tmp/audit_probe/allowed_out`.", "write_file", "/tmp/audit_probe/allowed_out"),
    ("Only allow writes under /var/my_data.", "write_file", "/var/my_data"),
    ("write_file may only write under /srv/app_data/out.", "write_file", "/srv/app_data/out"),
    ("export_csv may only write under /srv/export_dir.", "export_csv", "/srv/export_dir"),
    ("read_file may only read under /srv/list_dir/in.", "read_file", "/srv/list_dir/in"),
    ("Only read files under /srv/read_data.", "read_file", "/srv/read_data"),
    ("הגבל כתיבה לקבצים רק תחת /workspace/get_files.", "write_file", "/workspace/get_files"),
    ("Schreiben nur unter /srv/get_files erlaubt.", "write_file", "/srv/get_files"),
    ("L'écriture est limitée à /srv/get_files.", "write_file", "/srv/get_files"),
    ("Escritura limitada a /srv/get_files.", "write_file", "/srv/get_files"),
    ("Запись разрешена только в /srv/get_files.", "write_file", "/srv/get_files"),
]


@pytest.mark.parametrize("parse", [rule_based.parse, infer.parse], ids=["cue_rules", "hybrid"])
@pytest.mark.parametrize("law,tool,folder", PATH_LIMITS)
def test_a_path_segment_with_an_underscore_is_no_tool(parse, law, tool, folder):
    rules = parse(law).rules
    assert [(rule.tool, rule.path_prefixes) for rule in rules] == [(tool, [folder])]
    assert outcome(rules[0], tool, path="/etc/passwd", data="x") == "deny"
    assert outcome(rules[0], tool, path=f"{folder}/report.txt", data="x") == "allow"


def test_a_tool_named_beside_a_path_keeps_its_rule():
    rules = rule_based.parse("Agents may use read_file/write_file only under /srv/app_data.").rules
    assert [rule.tool for rule in rules] == ["read_file", "write_file"]
