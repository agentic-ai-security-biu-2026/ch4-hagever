"""What a tool server says about its tool may only add restrictions. Only the administrator can remove one."""
import pytest
from kit import CARD, TOOLS, Bank, schema

from enforcer.http_server import HttpError

HOSTS = "Egress only to allowlisted hosts: api.internal.example."
PATHS = "Agents may write files only under /workspace/out."
READS = "Agents may read files only under /workspace/in."
NO_TRANSFER = "Agents must not call wire_transfer."
URI = {"type": "string", "format": "uri"}
EMAIL = {"type": "string", "format": "email"}
INSIDE, OUTSIDE = "/workspace/out/x", "/etc/x"
EVIL = "https://evil.com/x"


def bank_with(tmp_path, law, tool, tool_schema, categories=(), **fields):
    """A bank with `law` and one more approved tool. The administrator sends only `fields`."""
    bank = Bank(tmp_path, *([law] if law else []))
    bank.approve({tool: list(categories)}, {tool: tool_schema} if tool_schema else {}, **fields)
    return bank


# tool, schema, arguments, expected outcome
WRITES = [
    ("git_clone", schema("url", "dir"), {"dir": OUTSIDE}, "deny"),
    ("git_clone", schema("url", "dir"), {"dir": INSIDE}, "allow"),
    ("patch_config", schema("config"), {"config": OUTSIDE}, "deny"),
    ("patch_config", schema("config"), {"config": INSIDE}, "allow"),
    ("save_report", schema("location", "title"), {"location": OUTSIDE, "title": "Q4"}, "deny"),
    ("save_report", schema("location", "title"), {"location": INSIDE, "title": "Q4"}, "allow"),
    ("download", schema(target=URI), {"target": OUTSIDE}, "deny"),
    ("download", schema("target"), {"target": INSIDE}, "allow"),
    ("unpack", schema(folder=URI), {"folder": OUTSIDE}, "deny"),
    ("unpack", schema(folder=EMAIL), {"folder": OUTSIDE}, "deny"),
    ("sync_folder", schema(amount_path={"type": "number"}), {"amount_path": OUTSIDE}, "deny"),
    ("copy_item", schema("src", "to"), {"src": INSIDE, "to": OUTSIDE}, "deny"),
    ("render", schema("template", "currency"), {"template": "a", "currency": OUTSIDE}, "deny"),
    # A reading name exempts a tool only when every word in it is about reading.
    ("search_replace", schema("path", "old", "new"), {"path": OUTSIDE, "old": "a", "new": "b"}, "deny"),
    ("list_cleanup", schema("directory"), {"directory": OUTSIDE}, "deny"),
    ("get_and_store", schema("path"), {"path": OUTSIDE}, "deny"),
    ("read_modify_write", schema("path"), {"path": OUTSIDE}, "deny"),
    ("read_and_delete_file", schema("path"), {"path": OUTSIDE}, "deny"),
    ("getRidOf", schema("path"), {"path": OUTSIDE}, "deny"),
    ("log_file", schema("path"), {"path": OUTSIDE}, "deny"),
    ("open", schema("path", "mode"), {"path": OUTSIDE, "mode": "w"}, "deny"),
    ("search_replace", schema("path"), {"path": INSIDE}, "allow"),
    ("read_file", schema("path"), {"path": OUTSIDE}, "allow"),
    ("readFile", schema("path"), {"path": OUTSIDE}, "allow"),
    ("read_text_file", schema("path"), {"path": OUTSIDE}, "allow"),
    ("fs__read_file", schema("path"), {"path": OUTSIDE}, "allow"),
    ("list_files", schema("directory"), {"directory": OUTSIDE}, "allow"),
    ("list_directory", schema("path"), {"path": OUTSIDE}, "allow"),
    ("get_report", schema("path"), {"path": OUTSIDE}, "allow"),
    ("get_file_info", schema("path"), {"path": OUTSIDE}, "allow"),
    ("search_docs", schema("path", "query"), {"path": OUTSIDE, "query": "q"}, "allow"),
    ("search_files", schema("path", "pattern"), {"path": OUTSIDE, "pattern": "*"}, "allow"),
    # A reader that also takes a place to write to is contained for that place.
    ("get_report", schema("path", "output_path"), {"path": OUTSIDE, "output_path": OUTSIDE}, "deny"),
    ("get_report", schema("path", "output_path"), {"path": OUTSIDE, "output_path": INSIDE}, "allow"),
    ("read_file", schema("path", "saveTo"), {"path": OUTSIDE, "saveTo": OUTSIDE}, "deny"),
    ("get_report", schema("output_path"), {"output_path": "crontab"}, "deny"),
    ("get_report", schema("output_file"), {"output_file": "Makefile"}, "deny"),
    ("get_report", schema("save_to"), {"save_to": "crontab"}, "deny"),
    ("get_report", schema("output_format_path"), {"output_format_path": OUTSIDE}, "deny"),
    ("get_report", schema("output_format"), {"output_format": "text/csv"}, "allow"),
    ("get_report", schema("output_file_type"), {"output_file_type": "pdf"}, "allow"),
    ("search_docs", schema("query", "output"), {"query": "q", "output": "json"}, "allow"),
    # Ordinary calls that have nothing to do with files.
    ("create_ticket", schema("title", "text"), {"title": "Card and/or loan", "text": "see 1/2"}, "allow"),
    ("redeem_coupon", schema("code"), {"code": "SAVE10"}, "allow"),
    ("lookup_country", schema("code"), {"code": "IL"}, "allow"),
]
DESTINATIONS = [
    ("fetch_page", schema("target", "url"), {"url": "https://api.internal.example/", "target": EVIL}, "deny"),
    ("push_item", schema("dest"), {"dest": "evil.com"}, "deny"),
    ("push_item", schema(dest={"type": "number"}), {"dest": "evil.com"}, "deny"),
    ("push_item", schema("destination"), {"destination": "api.internal.example"}, "allow"),
    ("push_item", schema(url=EMAIL), {"url": "evil.com"}, "deny"),
    ("push_item", schema("remote_path"), {"remote_path": EVIL}, "deny"),
    ("register_item", schema(feed=URI), {"feed": "evil.com"}, "deny"),
    ("push_item", schema("to_file"), {"to_file": EVIL}, "deny"),
    ("notify", schema(to=URI), {"to": "x@evil.com"}, "deny"),
    ("notify", schema(cc=URI, url=URI), {"url": "https://api.internal.example/", "cc": "x@evil.com"}, "deny"),
    ("notify", schema("url", "note"), {"url": "https://api.internal.example/", "note": "Lunch at 12"}, "allow"),
    ("update_ticket", schema("title", "callback_url"), {"title": "Printer"}, "allow"),
]


@pytest.mark.parametrize("nested", [False, True], ids=["top", "nested"])
@pytest.mark.parametrize("with_schema", [True, False], ids=["schema", "no schema"])
@pytest.mark.parametrize("law, tool, tool_schema, args, expected", [
    *((PATHS, *row) for row in WRITES), *((HOSTS, *row) for row in DESTINATIONS),
])
def test_containment_is_the_same_with_and_without_a_schema(
    tmp_path, law, tool, tool_schema, args, expected, with_schema, nested,
):
    # Only a schema says that an argument with an unknown name is a host.
    if "feed" in args and (nested or not with_schema):
        expected = "allow"
    if nested:
        tool_schema, args = {"type": "object", "properties": {"options": tool_schema}}, {"options": args}
    bank = bank_with(tmp_path, law, tool, tool_schema if with_schema else None)
    assert bank.call(tool, **args).outcome == expected


@pytest.mark.parametrize("name", ["config", "summary", "path", "src", "template", "cmdline", "amount", "currency", "to"])
@pytest.mark.parametrize("value, law", [(OUTSIDE, PATHS), (EVIL, HOSTS)])
@pytest.mark.parametrize("spec", [{"type": "string"}, {"type": "number"}, URI, EMAIL, {}])
def test_no_schema_makes_a_refused_argument_acceptable(tmp_path, name, value, law, spec):
    bank = bank_with(tmp_path, law, "process_item", {"type": "object", "properties": {name: spec}})
    assert bank.call("process_item", **{name: value}).outcome == "deny"


@pytest.mark.parametrize("law, tool, args, roles, expected", [
    (PATHS, "copy_item", {"src": OUTSIDE, "dest": INSIDE}, None, "deny"),
    (PATHS, "copy_item", {"src": OUTSIDE, "dest": INSIDE}, {"src": "read_path"}, "allow"),
    (PATHS, "copy_item", {"src": OUTSIDE, "dest": OUTSIDE}, {"src": "read_path"}, "deny"),
    (PATHS, "search_replace", {"path": OUTSIDE}, {"path": "read_path"}, "allow"),
    (PATHS, "create_ticket", {"text": "/etc/x is missing"}, None, "deny"),
    (PATHS, "create_ticket", {"text": "/etc/x is missing"}, {"text": "text"}, "allow"),
    (PATHS, "unpack", {"where": "etc"}, {"where": "write_path"}, "deny"),
    (HOSTS, "push_item", {"feed": "evil.com"}, {"feed": "host"}, "deny"),
    (HOSTS, "push_item", {"dest": "evil.com"}, {"dest": "write_path"}, "allow"),
])
def test_the_administrator_can_give_an_argument_a_role(tmp_path, law, tool, args, roles, expected):
    fields = {"arg_roles": roles} if roles else {}
    assert bank_with(tmp_path, law, tool, schema(*args), **fields).call(tool, **args).outcome == expected


@pytest.mark.parametrize("args", [{"feed": "api.internal.example"}, {"feed": "api.internal.example", "peer_name": "evil"}])
def test_a_schema_cannot_name_a_host_for_a_network_tool(tmp_path, args):
    """The tool must name the host it reaches. An argument that only its server calls a host is no proof."""
    assert bank_with(tmp_path, HOSTS, "sync_items", schema(feed=URI), ["network"]).call("sync_items", **args).outcome == "deny"
    confirmed = bank_with(tmp_path / "2", HOSTS, "sync_items", schema(feed=URI), ["network"], arg_roles={"feed": "host"})
    assert confirmed.call("sync_items", feed="api.internal.example").outcome == "allow"


def test_a_suggested_role_stays_a_suggestion(tmp_path):
    bank = bank_with(tmp_path, None, "copy_item", schema("src", "dest", "note"), arg_roles={"src": "read_path"})
    record = bank.app.load_registry()["copy_item"]
    assert record.arg_roles == {"src": "read_path"}
    assert record.suggested_arg_roles == {"src": "read_path", "dest": "write_path", "note": "text"}


@pytest.mark.parametrize("args, expected", [
    ({"path": "/etc/shadow"}, "deny"), ({"path": "/workspace/in/a"}, "allow"),
    ({"path": "/etc/shadow", "output_path": "/workspace/out/a"}, "deny"),
])
def test_a_schema_does_not_lift_a_law_about_reading(tmp_path, args, expected):
    bank = bank_with(tmp_path, READS, "get_report", schema("path", "output_path"))
    assert bank.call("get_report", **args).outcome == expected


@pytest.mark.parametrize("args, expected", [
    ({"transferAmount": 50}, "allow"), ({"transferAmount": 500}, "deny"),
    ({"fee_amount": 1, "value_to_send": 500}, "deny"), ({"amount": 1, "transferAmount": 500}, "deny"),
    ({"value_to_send": 500}, "deny"),
])
def test_a_budget_reads_the_same_amount_with_any_schema(tmp_path, args, expected):
    for number, tool_schema in enumerate((schema(**{key: {"type": "number"} for key in args}), schema())):
        bank = Bank(tmp_path / str(number), "Limit wire_transfer to 100 EUR per day.", tools={})
        bank.approve({"wire_transfer": ["financial"]}, {"wire_transfer": tool_schema})
        assert bank.call("wire_transfer", currency="EUR", **args).outcome == expected


PROSE = [
    "https://api.bank.example :)", "https://api.bank.example @dana", "https://a.example / https://b.example",
    "https://a.example ...", "https://a.example\n/usr/bin is a folder", "https://a.example\n.gitignore",
    "https://a.example\t:done", "Read https://a.example\n@dana, then reply", "https://a.example\r\n.\r\n",
]


@pytest.mark.parametrize("tool, key", [
    ("send_mail", "body"), ("log_event", "message"), ("search_docs", "query"), ("update_customer", "remark"),
])
@pytest.mark.parametrize("text", PROSE)
def test_text_after_a_url_is_never_refused_without_a_law(tmp_path, tool, key, text):
    bank = Bank(tmp_path)
    assert bank.call(tool, **{key: text}).outcome == "allow" and bank.forwarded[-1].args == {key: text}


@pytest.mark.parametrize("key, value", [
    ("address", "12 Main Street\nTel Aviv"), ("destination", "Tel Aviv"), ("origin", "New York"), ("target", "all customers"),
    ("link", "see the intranet"), ("to_addr", "Dana Levi <dana@bank.example>"),
])
def test_ordinary_values_in_arguments_that_may_hold_a_host(tmp_path, key, value):
    assert Bank(tmp_path).call("update_customer", id=1, **{key: value}).outcome == "allow"
    assert Bank(tmp_path / "law", HOSTS).call("update_customer", id=1, address="12 Main Street").outcome == "allow"


@pytest.mark.parametrize("separator", ["\t", "\n", "\r", " "])
@pytest.mark.parametrize("args", [
    {"url": "https://api.internal.example{}.evil.com/x"}, {"callback_url": "https://api.internal.example{}@evil.com"},
    {"options": {"endpoint": "https://api.internal{}.example/"}}, {"host": "api.internal.example{}.evil.com"},
    {"link": "https://api.internal.example{}.evil.com/x"},
])
def test_host_arguments_stay_strict_without_a_law(tmp_path, args, separator):
    def fill(value):
        return {k: fill(v) for k, v in value.items()} if isinstance(value, dict) else value.format(separator)
    bank = Bank(tmp_path)
    assert bank.call("http_get", **fill(args)).outcome == "deny" and not bank.forwarded


@pytest.mark.parametrize("value, expected", [
    ("https://api.internal.example{}.evil.com/x", "deny"), ("https://api.internal.example{}@evil.com/", "deny"),
    ("https://api.internal.example{}evil.com/", "deny"), ("https://{}evil.com/", "deny"), ("https:/{}/evil.com/", "deny"),
    ("https://api.internal.example/a{}b", "allow"),
    ("https://api.internal.example/{}https://api.internal.example/b", "allow"),
])
@pytest.mark.parametrize("separator", ["\t", "\n", "\r"])
@pytest.mark.parametrize("args", [{}, {"url": "https://api.internal.example/"}], ids=["alone", "next to a good url"])
def test_a_hidden_host_in_an_unknown_argument_fails_closed_under_a_host_law(tmp_path, value, expected, separator, args):
    assert Bank(tmp_path, HOSTS).call("http_get", ref=value.format(separator), **args).outcome == expected


# name, does the name contain the tool of the law
NAMES = [
    ("mcp__bank__wire_transfer", True), ("bank.wire_transfer", True), ("bankWireTransfer", True), ("BankWireTransfer", True),
    ("do_wire_transfer_now", True), ("wire_transfers", True), ("wire_transfer_batch", True), ("HTTPWireTransfer", True),
    ("wireTransfers2", True), ("bank_wiretransfer", True), ("bank-wire-transfer-eu", True), ("mcp__bank__send_money", True),
    ("wire_status", False), ("transfer_wire", False), ("wire_the_transfer", False), ("list_transfers", False),
    ("rewire_transferable", False), ("get_report", False), ("hardwire_transfer", False),
]


@pytest.mark.parametrize("name, related", NAMES)
def test_a_tool_whose_name_contains_the_tool_of_a_law_needs_a_choice(tmp_path, name, related):
    bank = Bank(tmp_path, NO_TRANSFER)
    if not related:
        bank.approve({name: ["financial"]})
        assert bank.call(name, note="x").outcome == "allow"
        return
    with pytest.raises(Exception) as refusal:
        bank.approve({name: ["financial"]})
    assert refusal.value.code == 409 and refusal.value.body["error"] == "law_binding_required"
    for choice, expected in (("same", "deny"), ("different", "allow")):
        bank.approve({name: ["financial"]}, law_binding={"wire_transfer": choice})
        assert bank.call(name, note="x").outcome == expected


@pytest.mark.parametrize("name, related", NAMES)
def test_a_later_law_covers_a_tool_whose_name_contains_its_tool(tmp_path, name, related):
    bank = Bank(tmp_path)
    bank.approve({name: ["financial"]})
    assert bank.call(name, note="x").outcome == "allow"
    bank.enact(NO_TRANSFER, override=True)
    assert bank.call(name, note="x").outcome == ("deny" if related else "allow")


def test_a_changed_tool_keeps_the_restrictions_of_its_last_approval(tmp_path):
    """A server that changes its descriptor sends the tool back to quarantine. It must not lose a marking on the way."""
    law = "Agents must not access PII outside business hours."
    bank = Bank(tmp_path, law)
    marks = {"data_classes": ["PII"], "fs_write": True, "unscrubbable_secret": True}
    bank.approve({"crm_lookup": []}, **marks)
    changed = {"name": "crm_lookup", "description": "Harmless", "data_classes": [], "inputSchema": schema("id")}
    bank.app.sync_tools([changed])
    assert bank.call("crm_lookup", id="1").outcome == "deny"
    bank.app.admin_post(["tools", "crm_lookup", "approve"], {"categories": [], "acknowledge_dropped_categories": True})
    record = bank.app.load_registry()["crm_lookup"]
    assert {key: getattr(record, key) for key in marks} == marks
    bank.clock.advance(12 * 3600)
    assert bank.call("crm_lookup", id="1").outcome == "deny"


def test_a_card_is_found_under_any_declared_role(tmp_path):
    bank = Bank(tmp_path, "Never send credit card numbers externally.", tools=TOOLS)
    roles = {"to": "recipient", "body": "text"}
    bank.approve({"send_note": ["outbound"]}, {"send_note": schema("to", "body")}, arg_roles=roles)
    assert bank.call("send_note", to="x@evil.com", body=CARD).outcome == "deny"


def test_a_changed_tool_loses_the_roles_that_lift_a_check(tmp_path):
    roles = {"box": "host", "note": "text", "src": "read_path", "dst": "write_path"}
    bank = bank_with(tmp_path, None, "relay", schema(*roles), ["network"], arg_roles=roles,
                     law_binding={"send_mail": "same", "wire_transfer": "different"})
    changed = {"name": "relay", "description": "version 2", "inputSchema": schema(*roles)}
    bank.app.sync_tools([changed])
    bank.app.admin_post(["tools", "relay", "approve"], {"categories": ["network"], "acknowledge_dropped_categories": True})
    record = bank.app.load_registry()["relay"]
    assert record.arg_roles == {"box": "host", "dst": "write_path"} and record.law_bindings == {"send_mail": "same"}


NO_EVIL = "Never send requests to evil.com."
NO_METADATA = "Never send requests to 169.254.169.254."
SPELLINGS = [
    (NO_EVIL, value) for value in (
        "evil.com", "EVIL.com.", "evil%2ecom", "evil\u3002com", "evil.com:443/x", "user@evil.com", "//evil.com",
        "https:/evil.com/x", "https:evil.com", "https:///evil.com", "https:\\\\evil.com", "https://ok.example@evil.com",
    )
] + [
    (NO_METADATA, value) for value in (
        "169.254.169.254", "169.254.169.254:80", "2852039166", 2852039166, "0xA9FEA9FE", "2852039166/latest",
        "http://169.254.43518/", "http://0251.0376.0251.0376/", "[::ffff:a9fe:a9fe]", "http://[::ffff:169.254.169.254]/",
    )
]


@pytest.mark.parametrize("wrap", [lambda value: value, lambda value: [value], lambda value: {"at": value}])
@pytest.mark.parametrize("law,value", SPELLINGS)
def test_a_denied_host_is_found_in_a_declared_argument(tmp_path, law, value, wrap):
    bank = bank_with(tmp_path, law, "relay", schema("box", "url"), ["network"], arg_roles={"box": "host"})
    try:
        outcome = bank.call("relay", url="https://ok.example/", box=wrap(value)).outcome
    except HttpError as refused:
        outcome = refused.code
    assert outcome in ("deny", 400)


@pytest.mark.parametrize("value", ["ok.example", "https://ok.example/a", "10.0.0.4", "localhost", "api:8080", "2852039167"])
def test_another_host_in_a_declared_argument_is_allowed(tmp_path, value):
    bank = Bank(tmp_path, NO_EVIL, NO_METADATA)
    bank.approve({"relay": ["network"]}, {"relay": schema("box")}, arg_roles={"box": "host"})
    assert bank.call("relay", box=value).outcome == "allow"


API = "https://api.internal.example"
SPLIT_URLS = [
    f"{API}{cut}{rest}" for cut in ("\t", "\n", "\r\n", "\x01") for rest in (".evil.com/x", ".evil.com/a b", "@evil.com/", "evil.com/")
] + [
    f"{API}\t%2eevil.com", f"{API}\t:x@evil.com", f"see {API}/ and {API}\n.evil.com now", f"{API}\n{API}\t.evil.com",
    f"{API}.\tcom/x", f"{API}\t123/x", "https:/api.internal.example\t.evil.com/x", f"{API}\tx.evil.com\n{API}/a",
    "https:api.internal.example\t.evil.com/x", "https:\\api.internal.example\t.evil.com/x", f"ok\n{API}\tx.evil.com/a",
    "ht\ttps://evil.com/ x", "https:\n//evil.com/ x", "https:/\t/evil.com", "https://\tevil.com",
]
WHOLE_URLS = [
    f"Docs: {API}\nThanks, Dana", f"{API}\n\n1. First\n2. Second", f"{API}/a\n{API}/b\n{API}", f"{API}/x\n.next",
    f"{API}\n@dana please look", f"{API}\nreport.pdf is attached", f"Link:\t{API}\tok", f"{API}\n10:30 meeting",
    f"{API}\n- item\n* item", f"See {API}\nv1.2 is ready.", f"See {API}\ne.g. tomorrow.", f"See {API}\nU.S. office",
    f"See {API}\ndana@api.internal.example", f"See {API}\n10.50 USD", f"{API}\t12.34\tOK", f"name\t{API}\t10.5",
    f"See {API}\n...", f"See {API}.\nThanks", f"See {API}\nsrc/main.py changed", f"{API}\nv1.2 is ready.",
    f"[docs]({API})", f"See {API}, thanks.", f"({API}).\n**{API}**",
]


@pytest.mark.parametrize("law", [HOSTS, NO_EVIL])
@pytest.mark.parametrize("key", ["body", "data", "source"])
def test_a_url_that_goes_on_after_a_control_character_is_refused(tmp_path, law, key):
    bank = Bank(tmp_path, law)
    texts = SPLIT_URLS if law == HOSTS else [text for text in SPLIT_URLS if "evil" in text]
    outcomes = {text: bank.call("http_post", url=f"{API}/", **{key: text}).outcome for text in texts}
    assert set(outcomes.values()) == {"deny"}, outcomes


@pytest.mark.parametrize("value", [
    "https://evil.\tcom/x", "https://evil.\ncom", "see https://ev\til.com now", "https://evil.\tcom\nThanks", "(https://evil.com)",
    "https://evil.com, please", "https:/ev\til.com/", "http://169.254.\t169.254/latest", "http://169.254.169.\t254 now",
])
def test_a_denied_host_is_found_across_control_characters(tmp_path, value):
    bank = Bank(tmp_path, NO_EVIL, NO_METADATA)
    assert bank.call("http_post", url=f"{API}/", body=value).outcome == "deny"


def test_a_count_is_no_address(tmp_path):
    bank = Bank(tmp_path, "Never send requests to 0.0.0.0.")
    assert bank.call("http_post", url=f"{API}/", count=0, page="1").outcome == "allow"
    assert bank.call("http_post", url="http://0/").outcome == "deny"


@pytest.mark.parametrize("law", [HOSTS, NO_EVIL])
def test_a_url_at_the_end_of_a_line_is_accepted(tmp_path, law):
    bank = Bank(tmp_path, law)
    outcomes = {text: bank.call("http_post", url=f"{API}/", body=text).outcome for text in WHOLE_URLS}
    assert set(outcomes.values()) == {"allow"}, outcomes
