"""Deterministic police: evaluate one agent tool call against active laws (no I/O except path realpath)."""
from __future__ import annotations

import ipaddress
import json
import math
import ntpath
import os
import posixpath
import re
import socket
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo

from enforcer.budgets import BudgetLedger
from enforcer.codescan import (
    _ALWAYS_CODE_KEYS,
    _SHELL_CMD_KEYS,
    PYTHON_EXEC_TOOLS,
    SHELL_EXEC_TOOLS,
    extract_source,
    looks_like_code_payload,
    scan_code_call,
)
from enforcer.detectors import PII_ENTITIES, SECRET_HINT_RE, compile_patterns, load_tables
from enforcer.names import (
    CONFUSABLE,
    EXTERNAL_APIS,
    FAMILIES,
    is_destination_key,
    is_file_read_tool,
    is_fs_write_tool,
    is_pure_read_tool,
    is_reader,
    is_url_key,
    is_write_file_tool,
    match_key,
    may_read_files,
    names_a_place,
    norm_key,
    tool_tokens,
)
from enforcer.types import Decision, Finding, RuleMatch, SessionState, ToolCall
from enforcer.window import extract_outbound_texts
from parser.normalize import canon, tool_name
from parser.schema import TZ, ActionRule, DataRule, Rule, _norm_host_entry

_T = load_tables("engine")
_FS = {k: frozenset(v) for k, v in _T["frozensets"].items()}
_SET = {k: set(v) for k, v in _T["sets"].items()}
_TP = {k: tuple(v) for k, v in _T["tuples"].items()}
_RX = compile_patterns(_T["patterns"])
INTERNAL_HOSTS, SHELL_TOOLS, INTERNAL_SUFFIXES = _SET["INTERNAL_HOSTS"], _FS["SHELL_TOOLS"], _TP["INTERNAL_SUFFIXES"]
URL, _CAMEL_RE, _EXEC_VERB_TOKENS = _RX["URL"], _RX["_CAMEL_RE"], frozenset(_T["exec_verb_tokens"])
_CODE_TOOL_NAMES = SHELL_TOOLS | PYTHON_EXEC_TOOLS | SHELL_EXEC_TOOLS | {"math_eval"}
_JSON_BODY_KEYS = frozenset({
    "json", "body", "data", "payload", "content", "text", "message", "msg", "form", "params", "metadata", "record",
    "customer", "user", "fields",
})
OUTBOUND_TOKENS = {*_SET["MESSAGING_TOKENS"], "post", "upload", "http", "https", "curl", "wget"}
Endpoint = tuple[str, int | None, str]


def _external(host: str) -> bool:
    return not (host in INTERNAL_HOSTS or host.endswith(INTERNAL_SUFFIXES) or host == "internal.example")


_WIN_ABS_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
_MAX_NEST_DEPTH = 64
_SCHEME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+.-")
_URL_STOP_CHARS = frozenset(" \t\r\n\v\f'\"<>")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_AUTHORITY_RE = re.compile(r"(?:[a-z][a-z0-9+.-]*:)?[/\\]{2}[^/\\?#]*", re.IGNORECASE)
_WEB_SCHEME_RE = re.compile(r"(?:https?|wss?|ftp):[/\\]{2}", re.IGNORECASE)
_ODD_SLASHES_RE = re.compile(  # clients read https:/host and https:\\\\host as https://host
    r"(?:https?|wss?|ftp):(?!//[^/\\])(?:[/\\]+|(?=[\w-]+\.\w))([^\s/\\?#'\"<>]+)", re.IGNORECASE)
_NUMERIC_HOST_RE = re.compile(r"(?:0x[0-9a-f]+|\d+)(?:\.(?:0x[0-9a-f]+|\d+)){0,3}", re.IGNORECASE)
_CUT_AUTHORITY_RE = re.compile(  # a URL whose host is followed by control characters, and what stands after them
    r"(?:https?|wss?|ftp):(?:[/\\]+|(?=\w))(?P<host>[^\s\x00-\x1f\x7f/\\?#'\"<>]*)(?P<cut>[\x00-\x1f\x7f]+)"
    r"(?=(?P<rest>(?:[^\s\x00-\x1f\x7f/\\?#'\"<>]|[\x00-\x1f\x7f]){0,400})(?P<end>[/\\?#]{0,2}))", re.IGNORECASE)
_HOST_GOES_ON_RE = re.compile(r"[.%\u3002\uff0e\uff61][^\W_]|:\d|@[^\s@]*[.:]")
_PUBLIC_NAME_RE = re.compile(r"(?:[\w-]+\.)+(?:[^\W\d_]{2,}|xn--[\w-]+)\.?|[\d.]+")
_CLOSING_MARKS_RE = re.compile(r"(?<=\w)[)\]},;!*]+\.?$")  # "(https://a.example)" and "see https://a.example, please"
_UNREADABLE = ("", None, "")  # an endpoint that no host law accepts


@dataclass(frozen=True)
class ToolFacts:
    """What the registry knows about the tool of one call.

    The administrator gives `roles`, and a role may lift a check. `hints` come from the schema, which the tool server
    writes, so a hint only adds a check: every place that reads one treats the argument as if it had no role too.
    """

    categories: set[str] = field(default_factory=set)
    data_classes: set[str] = field(default_factory=set)
    fs_write: bool = False
    roles: dict[str, str] = field(default_factory=dict)
    hints: dict[str, str] = field(default_factory=dict)
    bindings: dict[str, str] = field(default_factory=dict)
    has_code_arg: bool = False


class InvalidArgumentError(ValueError):
    """Raised when call arguments contain unsafe values such as control characters in a host or URL."""


def _hides_host(text: str, *, bare: bool = False) -> bool:
    """True when a client that drops control characters would reach another host than the one we read.

    Text with a space in it is prose, and so is a list of URLs. `bare` also covers a host without a scheme.
    """
    value = text.strip()
    if " " in value or not _CONTROL_RE.search(value):
        return False
    if all(_find_url_spans(piece) == [(0, len(piece))] for piece in value.split()):
        return False
    joined = _CONTROL_RE.sub("", value)
    authority = _AUTHORITY_RE.match(joined)
    if authority:
        return not value.startswith(authority.group())
    return bare and bool(_RX["BARE_HOST_RE"].fullmatch(joined))


def _is_one_url(match: re.Match[str], rest: str, end: str, *, prose: bool) -> bool:
    """True when the URL and the text after the control characters can be one URL, and not two parts of a text."""
    text, start = match.string, match.start()
    line = re.split(r"[\r\n]", text[max(0, start - 200):start])[-1]
    if line.strip() and line[-1].isspace():
        return False  # "see https://a.example": nobody reads this whole text as a URL
    if end or ("@" in rest and ("." in rest.rsplit("@", 1)[1] or match.end("rest") == len(text))):
        return True  # "@dana please look" on the next line is no host
    if "." in rest:
        is_file = rest.rsplit(".", 1)[-1].lower() in _FS["_FILE_EXTS"]
        return bool(_PUBLIC_NAME_RE.fullmatch(match["host"] + rest)) and not (prose and is_file)
    return len(text.split()) == 2 and "\t" in match["cut"] and bool(re.fullmatch(r"[\w-]+", rest))


def _split_hosts(text: str, *, prose: bool) -> tuple[list[Endpoint], list[Endpoint]]:
    """What a client reads in `text` when it drops control characters: (likely endpoints, all possible endpoints)."""
    if not _CONTROL_RE.search(text):
        return [], []
    if len(_WEB_SCHEME_RE.findall(_CONTROL_RE.sub("", text))) > len(_WEB_SCHEME_RE.findall(text)):
        return [_UNREADABLE], []
    likely: list[Endpoint] = []
    possible: list[Endpoint] = []
    for match in _CUT_AUTHORITY_RE.finditer(text):
        end = match["end"]
        pieces = _CONTROL_RE.sub(" ", match["rest"]).split()
        if pieces and pieces[-1].endswith(":") and end in ("//", "\\\\"):  # the next URL of a list
            pieces, end = pieces[:-1], ""
        if not pieces:
            continue
        if len(possible) > 3000:  # no ordinary text has a thousand of these
            return [_UNREADABLE], possible
        rest = "".join(pieces)
        same_line = _CONTROL_RE.sub("", re.split(r"[\r\n]", match["rest"], maxsplit=1)[0])
        possible += [_parse_endpoint("https://" + match["host"] + part, bare=True)
                     for part in dict.fromkeys((rest, pieces[0], same_line))]
        if not match["host"] or _HOST_GOES_ON_RE.match(rest) or match["cut"].strip() or len(match["rest"]) == 400:
            likely.append(_UNREADABLE)
        elif _is_one_url(match, rest, end, prose=prose):
            likely.append(_parse_endpoint("https://" + match["host"] + rest))
    return likely, possible


def _is_bad_host_value(text: str, *, strict: bool) -> bool:
    """True for a host argument with a control character or a space in the host.

    `strict` is False for an argument such as `address`, which may hold a street. There only a URL is checked fully.
    """
    value = text.strip()
    if _hides_host(value, bare=True):
        return True
    if not value or not (strict or _AUTHORITY_RE.match(value)):
        return False
    after_scheme = value.split("://", 1)[1] if "://" in value else value.lstrip("/")
    authority = re.split(r"[/?#]", after_scheme, maxsplit=1)[0]
    return bool(_CONTROL_RE.search(text)) or any(ch.isspace() for ch in authority)


def canonicalize_args(args: dict[str, Any], roles: dict[str, str] | None = None) -> dict[str, Any]:
    """Normalize JSON arguments once: whole floats become ints. A host that cannot be read safely is refused.

    `host` is None outside host arguments. Inside one, it says whether the argument can hold only a host.
    """
    def _host_kind(key: Any, inherited: bool | None, depth: int) -> bool | None:
        role = (roles or {}).get(key) if depth == 0 else None
        if role is not None:
            return True if role == "host" else None
        if inherited or not isinstance(key, str) or not _is_host_arg_key(key):
            return inherited
        return is_url_key(key)

    def _walk_norm(obj: Any, host: bool | None, depth: int) -> Any:
        if depth >= _MAX_NEST_DEPTH:
            return obj
        if type(obj) is float:
            if not math.isfinite(obj):
                raise InvalidArgumentError("non-finite float in tool arguments")
            return int(obj) if obj.is_integer() else obj
        if isinstance(obj, str) and host is not None and _is_bad_host_value(obj, strict=host):
            raise InvalidArgumentError("control character or whitespace in host or URL")
        if isinstance(obj, dict):
            return {k: _walk_norm(v, _host_kind(k, host, depth), depth + 1) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_walk_norm(item, host, depth + 1) for item in obj]
        return obj

    return _walk_norm(args, None, 0)


def _enter_container(
    obj: Any, depth: int, active: set[int], stack: list[Any], exit_frame: Any, max_depth: int = _MAX_NEST_DEPTH,
) -> bool:
    oid = id(obj)
    if depth >= max_depth or oid in active:
        return False
    active.add(oid)
    stack.append(exit_frame)
    return True


def _safe_strings(obj: Any, *, max_items: int = 4096, max_depth: int = _MAX_NEST_DEPTH) -> list[str]:
    out: list[str] = []
    active: set[int] = set()
    stack: list[tuple[str, Any, int]] = [("visit", obj, 0)]
    while stack and len(out) < max_items:
        kind, val, depth = stack.pop()
        if kind == "exit":
            active.discard(val)
            continue
        if isinstance(val, str):
            out.append(val)
        elif isinstance(val, (dict, list, tuple)):
            if not _enter_container(val, depth, active, stack, ("exit", id(val), depth), max_depth):
                continue
            seq = list(val.values()) if isinstance(val, dict) else val
            stack.extend(("visit", item, depth + 1) for item in reversed(seq))
    return out


def _find_url_spans(text: str) -> list[tuple[int, int]]:
    if "://" not in text:
        return []
    spans: list[tuple[int, int]] = []
    pos = 0
    length = len(text)
    while True:
        sep = text.find("://", pos)
        if sep == -1:
            break
        start = sep
        while start > pos and text[start - 1] in _SCHEME_CHARS:
            start -= 1
        while start < sep and (not text[start].isascii() or not text[start].isalpha()):
            start += 1
        if start < sep and (start == 0 or not (text[start - 1].isalnum() or text[start - 1] == "_")):
            end = sep + 3
            while end < length and text[end] not in _URL_STOP_CHARS and not text[end].isspace():
                end += 1
            if end > sep + 3:
                spans.append((start, end))
            pos = end
        else:
            pos = sep + 3
    return spans


def _find_urls(text: str) -> list[str]:
    return [text[start:end] for start, end in _find_url_spans(text)]


def _strip_url_fragments(text: str) -> str:
    spans = _find_url_spans(text)
    if not spans:
        return text
    parts: list[str] = []
    cur = 0
    for start, end in spans:
        if start > cur:
            parts.append(text[cur:start])
        parts.append(text[start:end].split("#", 1)[0])
        cur = end
    if cur < len(text):
        parts.append(text[cur:])
    return "".join(parts)


def _under_posix(path: str, base: str) -> bool:
    if path.startswith("//") or base.startswith("//"):
        return False
    norm_path = posixpath.normpath(path)
    norm_base = posixpath.normpath(base)
    if norm_path == norm_base:
        return True
    prefix = "/" if norm_base == "/" else norm_base.rstrip("/") + "/"
    return norm_path.startswith(prefix)


def _norm_win_path(raw: str) -> str | None:
    if raw.startswith("\\\\.\\"):
        return None
    if raw.startswith(("\\\\?\\UNC\\", "\\\\?\\unc\\")):
        stripped = "\\\\" + raw[8:]
    else:
        stripped = raw[4:] if raw.startswith("\\\\?\\") else raw
    if not _WIN_ABS_RE.match(stripped) or ":" in ntpath.splitdrive(stripped)[1]:
        return None
    return ntpath.normcase(ntpath.normpath(stripped))


def _under_os_path(path: str, base: str) -> bool:
    is_win = (
        os.name == "nt" or "\\" in path or "\\" in base
        or bool(_WIN_ABS_RE.match(path)) or bool(_WIN_ABS_RE.match(base))
    )
    mod: Any = ntpath if is_win else os.path
    p: str | None = _norm_win_path(path) if is_win else os.path.normcase(os.path.normpath(path))
    b: str | None = _norm_win_path(base) if is_win else os.path.normcase(os.path.normpath(base))
    if p is None or b is None:
        return False
    try:
        return mod.commonpath([p, b]) == b
    except ValueError:
        return False


def _is_read_path_rule(rule: ActionRule) -> bool:
    return bool(rule.path_prefixes and rule.tool is not None and is_pure_read_tool(rule.tool))


def _is_net_tool(tool: str) -> bool:
    key = match_key(tool)
    if key in _SET["URL_TARGETED_TOOLS"] or key in EXTERNAL_APIS:
        return True
    return bool(tool_tokens(key) & _FS["_NET_TOOL_TOKENS"])


def _clean_hostname(host: str) -> str:
    cleaned = (host or "").strip().strip("[]").lower().rstrip(".")
    if not cleaned or _RX["_OBFUSCATED_IP_RE"].match(cleaned):
        return ""
    if ":" in cleaned:
        try:
            return str(ipaddress.IPv6Address(cleaned))
        except ValueError:
            return ""
    labels = cleaned.split(".")
    is_octal = (
        len(labels) <= 4
        and all(part.isdigit() for part in labels)
        and any(_RX["_OCTAL_LABEL_RE"].match(part) for part in labels)
    )
    return "" if is_octal else cleaned


def _parse_endpoint(url: str, *, bare: bool = False) -> Endpoint:
    try:
        sp = urlsplit(url)
        return _clean_hostname(sp.hostname or ""), sp.port, "" if bare else (sp.scheme or "").lower()
    except ValueError:
        return "", None, ""


def _is_host_arg_key(key: str) -> bool:
    norm = norm_key(key)
    return norm in _FS["HOST_ARG_KEYS"] or norm.endswith(_TP["_HOST_ARG_SUFFIXES"])


def _is_port_key(key: str) -> bool:
    norm = norm_key(key)
    return norm == "port" or norm.endswith("_port")


def _is_recipient_key(key: str) -> bool:
    norm = norm_key(key)
    if norm in _TP["RECIPIENT_KEYS"] or norm.endswith(_TP["_RECIPIENT_SUFFIXES"]):
        return True
    return bool(tool_tokens(norm) & _FS["_RECIPIENT_TOKENS"])


def _parse_port(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return -1
    if isinstance(raw, str):
        stripped = raw.strip()
        if not _RX["_PORT_STR_RE"].match(stripped):
            return -1
        int_part = stripped.split(".", 1)[0].lstrip("0") or "0"
        if len(int_part) > 5:
            return -1
        val: int | float = int(int_part)
    else:
        val = raw
    if isinstance(val, float) and (not math.isfinite(val) or not val.is_integer()):
        return -1
    if 1 <= val <= 65535:
        return int(val)
    return -1


def _parse_port_str(port_str: str) -> int:
    norm_p = port_str.lstrip("0") or "0"
    if len(norm_p) <= 5:
        val = int(norm_p)
        if 1 <= val <= 65535:
            return val
    return -1


def _has_dest_str(text: str, *, allow_bare: bool = False) -> bool:
    if _find_urls(text) or _RX["PROTO_REL_URL"].search(text) or _RX["BARE_HOST_PATH_RE"].search(text):
        return True
    pat_hit = _RX["BARE_HOST_RE"].fullmatch(text.strip()) if allow_bare else _RX["MAILTO_RE"].search(text)
    return bool(pat_hit)


def _dict_has_dest(obj: dict[Any, Any], depth: int, stack: list[tuple[str, Any, int]]) -> bool:
    for k, v in obj.items():
        ks = str(k)
        if _is_recipient_key(ks) and any(_RX["EMAIL_DOMAIN"].search(t) for t in _safe_strings(v)):
            return True
        is_host = _is_host_arg_key(ks)
        if ks.strip().lower() in _FS["_PROSE_KEYS"] and not is_host:
            continue
        if is_host and any(_has_dest_str(t, allow_bare=True) for t in _safe_strings(v)):
            return True
        if not is_host:
            stack.append(("visit", v, depth + 1))
    return False


def _has_structured_dest(args: Any) -> bool:
    """True when args already declare at least one explicit destination outside prose keys."""
    if not isinstance(args, dict):
        return False
    active: set[int] = set()
    stack: list[tuple[str, Any, int]] = [("visit", args, 0)]
    while stack:
        kind, obj, depth = stack.pop()
        if kind == "exit":
            active.discard(obj)
        elif isinstance(obj, dict):
            if _enter_container(obj, depth, active, stack, ("exit", id(obj), depth)) and _dict_has_dest(
                obj, depth, stack
            ):
                return True
        elif isinstance(obj, (list, tuple)):
            if _enter_container(obj, depth, active, stack, ("exit", id(obj), depth)):
                stack.extend(("visit", item, depth + 1) for item in obj)
        elif isinstance(obj, str) and _has_dest_str(obj):
            return True
    return False


def _is_odd_host(value: str) -> bool:
    """A host with no scheme that the plain patterns miss: a final dot, a percent escape or non-ASCII letters."""
    host = re.split(r"[/?#]", canon(value.strip()), maxsplit=1)[0]
    is_name = re.fullmatch(r"[^\s.]+(?:(?:\.|%2e)[^\s.]+)+\.?", host, re.IGNORECASE)
    return bool(is_name) and (not value.isascii() or "%" in host or re.search(r"\.(?::\d+)?$", host) is not None)


def _scan_str_endpoints(
    obj: str, *, allow_bare: bool, in_prose: bool, include_email: bool,
    scan_bare_domains: bool, prose_soft_tlds: bool, prose_scoped: bool = False,
) -> list[Endpoint]:
    if allow_bare and _is_bad_host_value(obj, strict=False):
        return [_UNREADABLE]
    found: list[Endpoint] = _split_hosts(obj, prose=in_prose)[0]
    found += [
        _UNREADABLE if "\\" in u.split("://", 1)[1].split("/", 1)[0] else _parse_endpoint(u)
        for u in (url if allow_bare else _CLOSING_MARKS_RE.sub("", url) for url in _find_urls(obj))
    ]
    found.extend(_parse_endpoint("https:" + rel, bare=True) for rel in _RX["PROTO_REL_URL"].findall(obj))
    found.extend(_parse_endpoint("https://" + host, bare=True) for host in _ODD_SLASHES_RE.findall(obj))
    if not found and allow_bare and (_is_odd_host(obj) or _RX["BARE_HOST_RE"].fullmatch(obj.strip())):
        found.append(_parse_endpoint("https://" + obj.strip(), bare=True))
    if not found:
        found.extend(_parse_endpoint("https://" + bp, bare=True) for bp in _RX["BARE_HOST_PATH_RE"].findall(obj))
    skip_prose_bare = prose_scoped and in_prose and not allow_bare
    if include_email:
        email_re = _RX["EMAIL_DOMAIN"] if (scan_bare_domains and not skip_prose_bare) else _RX["MAILTO_RE"]
        found.extend((_clean_hostname(d), None, "mailto") for d in email_re.findall(obj) if _external(d.lower()))
    if not scan_bare_domains:
        return found
    skip_soft = prose_soft_tlds and in_prose and not allow_bare
    bare_obj = _strip_url_fragments(obj)
    for match in _RX["_BARE_DOMAIN_RE"].finditer(bare_obj):
        domain, tld, port_str = match.groups()
        if tld.lower() in _FS["_FILE_EXTS"]:
            continue
        if (
            (skip_prose_bare or skip_soft) and domain.count(".") == 1 and not port_str
            and (skip_prose_bare or tld.lower() in _FS["_SOFT_TLDS"])
        ):
            after = bare_obj[match.end():match.end() + 1]
            before = bare_obj[max(0, match.start() - 32):match.start()]
            if after not in ("/", ":") and not _RX["_LINK_CUE_RE"].search(before):
                continue
        found.append((_clean_hostname(domain), _parse_port_str(port_str) if port_str else None, ""))
    return found


def _apply_ports_to_slice(out: list[Endpoint], start_idx: int, ports: list[int]) -> bool:
    uniq_ports = list(dict.fromkeys(ports))
    if not uniq_ports or not any(out[i][2] != "mailto" for i in range(start_idx, len(out))):
        return False
    for i in range(start_idx, len(out)):
        if out[i][2] != "mailto":
            host, cur_p, scheme = out[i]
            for ep in uniq_ports:
                if cur_p is None:
                    out[i] = (host, ep, scheme)
                    cur_p = ep
                elif ep != cur_p:
                    out.append((host, ep, scheme))
    return True


def _dict_endpoints(
    obj: dict[Any, Any], allow_bare: bool, depth: int, include_email: bool, out: list[Endpoint],
    *, facts: ToolFacts, in_body: bool = False,
) -> tuple[list[int], list[tuple[Any, ...]]]:
    own_ports: list[int] = []
    children: list[tuple[Any, ...]] = []
    for k, v in obj.items():
        ks = str(k)
        role, hint = (facts.roles.get(ks), facts.hints.get(ks)) if depth == 0 else (None, None)
        if _is_port_key(ks):
            parsed_port = _parse_port(v)
            if parsed_port is not None:
                own_ports.append(parsed_port)
        is_recipient = hint == "recipient" or (not in_body and _is_recipient_key(ks)) if role is None else (
            role == "recipient"
        )
        if include_email and is_recipient:
            for text in _safe_strings(v):
                out.extend(
                    (_clean_hostname(d), None, "mailto")
                    for d in _RX["EMAIL_DOMAIN"].findall(text)
                    if _external(d.lower())
                )
        if role == "host":
            child_bare, child_body, in_p = True, False, False
        elif role == "recipient":
            child_bare, child_body, in_p = False, False, False
        elif role is not None:
            child_bare, child_body, in_p = False, True, True
        else:
            child_bare = allow_bare or hint == "host" or (not in_body and _is_host_arg_key(ks))
            is_body_key = not child_bare and not _is_recipient_key(ks) and ks.strip().lower() in _JSON_BODY_KEYS
            child_body = in_body or is_body_key
            in_p = child_body or (ks.strip().lower() in _FS["_PROSE_KEYS"] and not child_bare)
            is_text = is_body_key or ks.strip().lower() in _FS["_PROSE_KEYS"]
            values = v if isinstance(v, (list, tuple)) else (v,)
            if not is_text and any(isinstance(item, str) and _hides_host(item) for item in values):
                out.append(_UNREADABLE)
        children.append(("visit", v, child_bare, in_p, child_body, depth + 1))
    return own_ports, children


def _endpoints(
    args: Any, *, include_email: bool = False, scan_bare_domains: bool = False,
    prose_soft_tlds: bool = False, prose_scoped: bool = False, facts: ToolFacts | None = None,
) -> list[Endpoint]:
    facts = facts or ToolFacts()
    out: list[Endpoint] = []
    active: set[int] = set()
    port_stack: list[list[int]] = [[]]
    stack: list[tuple[Any, ...]] = [("visit", args, False, False, False, 0)]
    while stack:
        frame = stack.pop()
        kind = frame[0]
        if kind in ("dict_exit", "list_exit"):
            _, oid, start_idx = frame
            active.discard(oid)
            own_ports = port_stack.pop()
            keep = (
                not _apply_ports_to_slice(out, start_idx, own_ports)
                if kind == "dict_exit"
                else not any(out[i][2] != "mailto" for i in range(start_idx, len(out)))
            )
            if keep:
                port_stack[-1].extend(dict.fromkeys(own_ports))
            continue
        _, obj, allow_bare, in_prose, in_body, depth = frame
        if isinstance(obj, str):
            out.extend(
                _scan_str_endpoints(
                    obj, allow_bare=allow_bare, in_prose=in_prose, include_email=include_email,
                    scan_bare_domains=scan_bare_domains, prose_soft_tlds=prose_soft_tlds,
                    prose_scoped=prose_scoped,
                )
            )
        elif isinstance(obj, dict):
            if not _enter_container(obj, depth, active, stack, ("dict_exit", id(obj), len(out))):
                out.append(_UNREADABLE)
                continue
            own_ports, children = _dict_endpoints(
                obj, allow_bare, depth, include_email, out, facts=facts, in_body=in_body
            )
            port_stack.append(own_ports)
            stack.extend(reversed(children))
        elif isinstance(obj, (list, tuple)):
            if not _enter_container(obj, depth, active, stack, ("list_exit", id(obj), len(out))):
                out.append(_UNREADABLE)
                continue
            port_stack.append([])
            stack.extend(("visit", item, allow_bare, in_prose, in_body, depth + 1) for item in reversed(obj))
    return out


def _in_allowed_hours(allowed_hours: tuple[str, str], tz_name: str | None, now: datetime) -> bool:
    start, end = allowed_hours
    cur = now.astimezone(ZoneInfo(tz_name or TZ)).strftime("%H:%M")
    if start <= end:
        return start <= cur < end
    return cur >= start or cur < end


def _is_outbound(call: ToolCall, tool_categories: set[str] | None = None) -> bool:
    if (tool_categories and "outbound" in tool_categories) or call.channel == "outbound" or call.target_agent:
        return True
    eps = _endpoints(call.args, include_email=True)
    if any(_external(h) for h, _, _ in eps):
        return True
    out_tools = _SET["OUTBOUND_TOOLS"]
    url_tools = _SET["URL_TARGETED_TOOLS"]
    tool = tool_name(call.tool)
    tokens = set(tool.split("_"))
    if (tokens & _SET["MESSAGING_TOKENS"]) or tool in (out_tools - url_tools):
        return True
    if eps and tool in url_tools:
        host_args = {k: v for k, v in call.args.items() if _is_host_arg_key(k)}
        dest_eps = _endpoints(host_args)
        if dest_eps and all(not _external(h) for h, _, _ in dest_eps):
            bare_eps = _endpoints(call.args, scan_bare_domains=True)
            if not any(_external(h) for h, _, _ in bare_eps):
                return False
    return tool in out_tools or tool.startswith(_TP["OUTBOUND_PREFIXES"]) or bool(tokens & OUTBOUND_TOKENS)


def _tool_matches(
    rule_tool: str | None, call: ToolCall, facts: ToolFacts,
) -> bool:
    if rule_tool is None:
        return True
    r_key = match_key(rule_tool)
    c_key = match_key(call.tool)
    if r_key in EXTERNAL_APIS:
        hosts = [h for h, _, _ in _endpoints(call.args, include_email=True, scan_bare_domains=True)]
        is_net = "network" in facts.categories or r_key == c_key
        return any(_external(h) for h in hosts) or (is_net and not hosts)
    if r_key == c_key:
        return True
    choice = next((val for lt, val in facts.bindings.items() if match_key(lt) == r_key), None)
    if choice is not None:
        return choice == "same"
    return any(r_key in fam and c_key in fam for fam in FAMILIES)


def _is_code_exec_tool(
    tool: str, tool_categories: set[str], has_code_arg: bool = False,
) -> bool:
    key = match_key(tool)
    if "code_execution" in tool_categories or key in _CODE_TOOL_NAMES or has_code_arg:
        return True
    if tool_categories:
        return False
    toks = tool_tokens(tool)
    pure_read = _FS["_PURE_READ_TOKENS"]
    is_code_read = bool(toks & pure_read) and toks <= (pure_read | {"code"})
    if bool(toks & _FS["_CODE_EXEC_TOKENS"]):
        return True
    return "code" in toks and not (toks & _FS["_CODE_NOUN_GUARDS"]) and not is_code_read


def _looks_like_code_exec(call: ToolCall) -> bool:
    return bool(tool_tokens(call.tool) & _EXEC_VERB_TOKENS) and looks_like_code_payload(call.args)


def _executes_code(call: ToolCall, facts: ToolFacts) -> bool:
    if _is_code_exec_tool(call.tool, facts.categories, facts.has_code_arg):
        return True
    return not facts.categories and _looks_like_code_exec(call)


def _extract_file_uri_path(uri: str) -> str:
    # Preserve raw percent-encoded traversal so _canon_paths catches %2e/%2f/%5c.
    try:
        sp = urlsplit(uri)
        if sp.netloc and sp.netloc.lower() != "localhost":
            return uri
        return sp.path or uri
    except ValueError:
        return uri


def _extract_path_items(kl: str, v: Any, dir_v: str | None, found: list[Any]) -> None:
    file_uri_re = _RX["_FILE_URI_RE"]
    url_re = _RX["_URL_SCHEME_OR_HOST_RE"]
    path_keys = _FS["PATH_ARG_KEYS"]
    for item in (v if isinstance(v, (list, tuple)) else (v,)):
        if isinstance(item, str):
            found.extend(_extract_file_uri_path(u) for u in file_uri_re.findall(item))
            item_stripped = item.strip()
            if file_uri_re.fullmatch(item_stripped) or (url_re.match(item_stripped) and kl not in path_keys):
                continue
        if kl == "filename" and dir_v and isinstance(item, str) and "/" not in item and "\\" not in item:
            found.append(f"{dir_v.rstrip('/')}/{item}")
        else:
            found.append(item)


def _looks_like_path(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    is_url = _RX["_URL_SCHEME_OR_HOST_RE"].match(value.strip()) and not _RX["_FILE_URI_RE"].search(value)
    return not is_url and re.search(r"[/\\~]|\.[A-Za-z]", value) is not None


def _dict_paths(
    obj: dict[Any, Any], depth: int, include_target: bool, found: list[Any],
    *, facts: ToolFacts, want_role: str, only_destinations: bool,
) -> list[tuple[str, Any, int]]:
    dir_v = next(
        (
            v for k, v in obj.items()
            if str(k).strip().lower() in ("dir", "directory") and isinstance(v, str) and v.strip()
        ),
        None,
    )
    children: list[tuple[str, Any, int]] = []
    for k, v in obj.items():
        ks = str(k)
        kl = ks.strip().lower()
        role, hint = (facts.roles.get(ks), facts.hints.get(ks)) if depth == 0 else (None, None)
        if role is not None:
            if role == want_role:
                _extract_path_items(kl, v, dir_v, found)
            continue
        hinted = hint == "write_path" == want_role
        if only_destinations:
            if hinted or is_destination_key(ks):
                texts = [text for text in _safe_strings(v) if text.strip()]
                named = names_a_place(ks)  # `output_path` holds a path also when it is only "crontab"
                _extract_path_items(kl, [text for text in texts if named or _looks_like_path(text)], dir_v, found)
            elif not isinstance(v, str):
                children.append(("visit", v, depth + 1))
            continue
        is_pk = (
            hinted
            or kl in _FS["PATH_ARG_KEYS"]
            or (include_target and kl == "target")
            or bool(tool_tokens(kl) & _FS["_PATH_KEY_TOKENS"])
        )
        if not is_pk or (isinstance(v, dict) and v):
            children.append(("visit", v, depth + 1))
        else:
            _extract_path_items(kl, v, dir_v, found)
    return children


def _extract_paths(
    args: Any, facts: ToolFacts, want_role: str, *, include_target: bool = False, only_destinations: bool = False,
) -> list[Any]:
    """Collect the values that may be paths of `want_role`.

    `only_destinations` is for a tool that reads: it may read any path, but not write to every path.
    """
    found: list[Any] = []
    file_uri_re, url_re = _RX["_FILE_URI_RE"], _RX["_URL_SCHEME_OR_HOST_RE"]
    active: set[int] = set()
    stack: list[tuple[str, Any, int]] = [("visit", args, 0)]
    while stack:
        kind, obj, depth = stack.pop()
        if kind == "exit":
            active.discard(obj)
        elif isinstance(obj, str) and not only_destinations:
            found.extend(_extract_file_uri_path(u) for u in file_uri_re.findall(obj))
            stripped = obj.strip()
            if not url_re.match(stripped):
                if _RX["_PATH_VALUE_RE"].match(stripped) or _RX["_MID_TRAVERSAL_RE"].search(stripped):
                    found.append(obj)
                found.extend(_RX["_CLI_AT_PATH_RE"].findall(obj))
        elif isinstance(obj, (dict, list, tuple)):
            if not _enter_container(obj, depth, active, stack, ("exit", id(obj), depth)):
                found.append(None)
            elif isinstance(obj, dict):
                stack.extend(
                    reversed(
                        _dict_paths(
                            obj, depth, include_target, found,
                            facts=facts, want_role=want_role, only_destinations=only_destinations,
                        )
                    )
                )
            else:
                stack.extend(("visit", item, depth + 1) for item in reversed(obj))
    return found


def _has_unsafe_path_chars(path: str) -> bool:
    return (
        "\x00" in path or "\n" in path or "\r" in path or "\\" in path
        or bool(_RX["_PCT_TRAVERSAL_RE"].search(path))
    )


def _canon_paths(raw: str) -> tuple[str, str] | None:
    cur = raw
    for _ in range(4):
        if _has_unsafe_path_chars(cur):
            return None
        nxt = unquote(cur)
        if _has_unsafe_path_chars(nxt) or ".." in nxt.strip().split("/"):
            return None
        if nxt == cur:
            break
        cur = nxt
    else:
        if unquote(cur) != cur:
            return None
    cleaned = cur.strip()
    if not cleaned.startswith("/") or cleaned.startswith("//"):
        return None
    lex = posixpath.normpath(cleaned)
    return lex, os.path.realpath(lex)


def _is_path_outside_bases(path: Any, bases: list[tuple[str, str]]) -> bool:
    if not isinstance(path, str):
        return True
    canon_pair = _canon_paths(path)
    if canon_pair is None:
        return True
    lex, real = canon_pair
    return not any(_under_posix(lex, base_lex) and _under_os_path(real, base_real) for base_lex, base_real in bases)


def _check_path_prefixes(prefixes: list[str], paths: list[Any], *, require_path: bool) -> str | None:
    canon = [_canon_paths(p) for p in prefixes]
    bases = [pair for pair in canon if pair is not None]
    if not prefixes or len(bases) != len(prefixes):
        return f"invalid path_prefixes {prefixes!r}"
    if not paths:
        return f"missing path argument for path_prefixes {prefixes!r}" if require_path else None
    if any(_is_path_outside_bases(path, bases) for path in paths):
        return f"path outside allowed prefixes {prefixes!r}"
    return None


def _parse_allow_entry(raw: str) -> tuple[str, str | int] | None:
    try:
        norm = _norm_host_entry(raw)
    except ValueError:
        return None
    if norm.startswith("[") and "]:" in norm:
        host, port_s = norm.split("]:", 1)
    elif norm.count(":") == 1:
        host, port_s = norm.split(":", 1)
    else:
        host, port_s = norm, ""
    host = host.strip("[]").rstrip(".")
    if not host:
        return None
    port_rule: str | int = "default" if not port_s else ("*" if port_s == "*" else int(port_s))
    return host, port_rule


def _port_rule_matches(rule_port: str | int, raw_port: int | None, eff_port: int | None, scheme: str) -> bool:
    if rule_port == "*" or (rule_port == eff_port and eff_port is not None):
        return True
    if rule_port == "default":
        return (raw_port is None and scheme in ("", "http", "https", "mailto")) or (scheme, raw_port) in (
            ("http", 80), ("https", 443),
        )
    return False


def _check_host_allowlist(allowlist: list[str], eps: list[Endpoint], *, cli_override: bool) -> str | None:
    if cli_override:
        return "CLI network override flag disallowed under host_allowlist"
    if not eps:
        return "missing host for host_allowlist"
    allowed: dict[str, set[str | int]] = {}
    for entry in allowlist:
        parsed = _parse_allow_entry(entry)
        if parsed is not None:
            allowed.setdefault(parsed[0], set()).add(parsed[1])
    for host, port, scheme in eps:
        rules = allowed.get(host) if host else None
        if not rules:
            return "host not in allowlist"
        if (scheme, port) in (("http", 443), ("https", 80)):
            return "port not allowed for host"
        eff_port = port if port is not None else (443 if scheme == "https" else (80 if scheme == "http" else None))
        if not any(_port_rule_matches(pr, port, eff_port, scheme) for pr in rules):
            return "port not allowed for host"
    return None


def _names_destination(args: dict[str, Any], facts: ToolFacts) -> bool:
    return _has_structured_dest(args) or any(facts.roles.get(k) == "host" and bool(v) for k, v in args.items())


def _find_destinations(call: ToolCall, facts: ToolFacts, net: bool, scan_domains: bool) -> list[Endpoint]:
    return _endpoints(
        call.args, include_email=True, scan_bare_domains=scan_domains,
        prose_soft_tlds=not net, prose_scoped=_names_destination(call.args, facts), facts=facts,
    )


def _containment_ctx(call: ToolCall, facts: ToolFacts) -> dict[str, Any]:
    writes = facts.fs_write or is_fs_write_tool(call.tool)
    reader = is_reader(call.tool) and not writes
    is_fs = writes or (not reader and "write_path" in facts.roles.values())
    net = _is_net_tool(call.tool) or "host" in facts.roles.values()
    scan_domains = net or (not is_pure_read_tool(call.tool) and _is_outbound(call, facts.categories))
    eps = _find_destinations(call, facts, net, scan_domains)
    # A host that only the schema points at must not stand in for the host that a network tool has to name.
    if eps and "host" in facts.hints.values() and (net or "network" in facts.categories):
        eps = eps if _find_destinations(call, replace(facts, hints={}), net, scan_domains) else []
    return {
        "is_code": _is_code_exec_tool(call.tool, facts.categories, facts.has_code_arg),
        "is_fs": is_fs,
        "is_reader": reader,
        "net": net,
        "paths": _extract_paths(call.args, facts, "write_path", include_target=is_fs, only_destinations=reader),
        "read_paths": _extract_paths(call.args, facts, "read_path"),
        "eps": eps,
        "cli_override": any(_RX["_CLI_NET_OVERRIDE_RE"].search(s) for s in _safe_strings(call.args)),
    }


def _path_rule_applies(rule: ActionRule, call: ToolCall, facts: ToolFacts, cont: dict[str, Any]) -> bool:
    in_category = bool(facts.categories & set(rule.categories))
    if _is_read_path_rule(rule):
        if _tool_matches(rule.tool, call, facts) or may_read_files(call.tool):
            return True
        return in_category and bool(cont["read_paths"]) and not is_fs_write_tool(call.tool)
    if rule.tool is not None and not is_write_file_tool(rule.tool) and _tool_matches(rule.tool, call, facts):
        return True
    return cont["is_fs"] or bool(cont["paths"])


def _cat_rule_applies(
    rule: ActionRule, call: ToolCall, facts: ToolFacts,
) -> bool:
    cats, tool_cats = set(rule.categories), facts.categories
    if tool_cats & cats:
        return True
    if not tool_cats and "outbound" in cats and _is_outbound(call):
        return True
    if not tool_cats and "network" in cats and (_is_net_tool(call.tool) or bool(_endpoints(call.args))):
        return True
    if "code_execution" in cats and _is_code_exec_tool(call.tool, tool_cats, facts.has_code_arg):
        return True
    is_code_scan = (
        rule.require == "code_scan"
        and not tool_cats
        and (any(k in call.args for k in _ALWAYS_CODE_KEYS + _SHELL_CMD_KEYS) or _looks_like_code_exec(call))
    )
    return is_code_scan or (rule.tool is not None and _tool_matches(rule.tool, call, facts))


_IDNA_DOTS = str.maketrans("\u3002\uff0e\uff61", "...")


def _is_plain_host(host: str) -> bool:
    """True for an ASCII name or address whose xn-- labels decode. Clients may map any other host to a denied one."""
    if not re.fullmatch(r"[a-z0-9._-]+|[0-9a-f:.]+", host):
        return False
    try:
        return all(label.encode("ascii").decode("idna") for label in host.split(".") if label.startswith("xn--"))
    except UnicodeError:
        return False


def _as_address(host: str) -> str:
    """One spelling for an IP address. Clients accept 2852039166 and ::ffff:a9fe:a9fe for 169.254.169.254."""
    try:
        address = ipaddress.ip_address(
            socket.inet_aton(host) if _NUMERIC_HOST_RE.fullmatch(host) else host.split("%", 1)[0])
    except (ValueError, OSError):
        return host
    return str(getattr(address, "ipv4_mapped", None) or address)


def _reaches_denied_host(denied: list[str], call: ToolCall, facts: ToolFacts) -> bool:
    """True when any destination in the call is a denied host or a subdomain of one, or cannot be read as a host."""
    try:  # clients read U+3002, U+FF0E and U+FF61 as the dot between labels
        text = json.dumps(call.args, ensure_ascii=False, default=str).translate(_IDNA_DOTS)
        args = json.loads(text, parse_int=str)
    except (ValueError, RecursionError):
        return True
    eps = _endpoints(args, include_email=True, scan_bare_domains=True, prose_soft_tlds=True,
                     prose_scoped=_names_destination(args, facts), facts=facts)
    hosts = [_as_address(canon(host).casefold().strip("[]").rstrip(".")) for host, _, _ in eps]
    if not all(map(_is_plain_host, hosts)):
        return True
    named = [str(value) for key, value in args.items() if _is_host_arg_key(key) or facts.roles.get(key) == "host"]
    for value in _safe_strings(args, max_items=10**6):
        hosts += [_as_address(host.casefold().rstrip(".")) for host, _, _ in _split_hosts(value, prose=True)[1]]
        number = re.split(r"[:/?#]", value.strip(), maxsplit=1)[0]
        is_small = re.fullmatch(r"\d{1,5}", number) and value not in named  # "count": 0 is no address
        if _NUMERIC_HOST_RE.fullmatch(number) and not is_small:
            hosts.append(_as_address(number))
    entries = [_as_address(entry.strip("[]")) for entry in denied]
    return any(host in entries or host.endswith(tuple("." + entry for entry in entries)) for host in hosts)


def _action_applies(
    rule: ActionRule, call: ToolCall, facts: ToolFacts, cont: dict[str, Any] | None = None,
) -> bool:
    if rule.except_tools:
        return canon(call.tool).casefold() not in rule.except_tools
    if rule.denied_hosts:
        return _tool_matches(rule.tool, call, facts) and _reaches_denied_host(rule.denied_hosts, call, facts)
    ext_api = rule.tool is not None and match_key(rule.tool) in EXTERNAL_APIS
    if rule.path_prefixes or rule.host_allowlist or ext_api:
        cont = cont or _containment_ctx(call, facts)
        if cont["is_code"] or (ext_api and not rule.path_prefixes and cont["cli_override"]):
            return True
        if rule.path_prefixes:
            return _path_rule_applies(rule, call, facts, cont)
        if rule.host_allowlist:
            return (
                cont["cli_override"] or bool(cont["eps"]) or cont["net"] or "network" in facts.categories
                or (rule.tool is not None and not ext_api and _tool_matches(rule.tool, call, facts))
            )
    if rule.categories:
        return _cat_rule_applies(rule, call, facts)
    return _tool_matches(rule.tool, call, facts)


def _words(text: str) -> str:
    folded = _CAMEL_RE.sub(r"\1 \2", canon(text).translate(CONFUSABLE))
    parts = [word for word in re.split(r"[\W_]+", folded.casefold()) if word]
    return f" {' '.join(parts)} "


def _in_scope(rule: Rule, call: ToolCall, tool_categories: set[str] | None = None) -> bool:
    if rule.scope == "all_outbound":
        return _is_outbound(call, tool_categories)
    if rule.scope == "target_agent":
        raw_target = (rule.target or "").strip().strip("`'\"").lower()
        target_words = _words(re.sub(r"[\s_-]*agent$", "", raw_target))
        if target_words == "  ":
            return False
        values = [call.target_agent or "", call.tool, *_safe_strings(call.args)]
        return any(target_words in _words(v) for v in values)
    if rule.scope == "logs":
        nt = tool_name(call.tool)
        toks = tool_tokens(call.tool)
        if call.channel == "logs" or "log" in nt or bool(toks & _FS["_LOG_ALWAYS_TOKENS"]):
            return True
        return bool((toks & _FS["_LOG_EVENT_TOKENS"]) and (toks & _FS["_LOG_WRITE_VERBS"]))
    return True


def _build_decision(outcome: str, call: ToolCall, matched: list[RuleMatch], now: datetime) -> Decision:
    reason = "; ".join(f"[{m.law_id}] {m.reason}" for m in matched) or "No active laws violated."
    return Decision(
        outcome=outcome, tool=call.tool, session_id=call.session_id,
        matched=matched, reason=reason, evaluated_at=now.astimezone(timezone.utc).isoformat(),
    )


class LawIndex:
    """Pre-indexed law lookup by normalized tool name, risk category, and global scope."""

    def __init__(self, rules: list[Rule]):
        self.rules: list[Rule] = list(rules)
        self.tool_to_laws: dict[str, list[int]] = {}
        self.category_to_laws: dict[str, list[int]] = {}
        self.global_laws: list[int] = []
        for idx, rule in enumerate(self.rules):
            for cat in rule.categories:
                self.category_to_laws.setdefault(cat, []).append(idx)
            if isinstance(rule, ActionRule):
                norm = match_key(rule.tool) if rule.tool is not None else None
                if rule.host_allowlist or rule.path_prefixes or norm in EXTERNAL_APIS:
                    self.global_laws.append(idx)
                elif norm is not None:
                    aliases = {norm}
                    for fam in FAMILIES:
                        if norm in fam:
                            aliases.update(fam)
                    for alias in aliases:
                        self.tool_to_laws.setdefault(alias, []).append(idx)
                elif not rule.categories or ({"outbound", "code_execution", "network"} & set(rule.categories)):
                    self.global_laws.append(idx)
            elif not rule.categories:
                if rule.scope == "all_outbound":
                    self.category_to_laws.setdefault("outbound", []).append(idx)
                self.global_laws.append(idx)

    def candidates(self, call: ToolCall, facts: ToolFacts) -> list[Rule]:
        idxs = set(self.global_laws)
        idxs.update(self.tool_to_laws.get(match_key(call.tool), ()))
        for lt, choice in facts.bindings.items():
            if choice == "same":
                idxs.update(self.tool_to_laws.get(match_key(lt), ()))
        for cat in facts.categories:
            idxs.update(self.category_to_laws.get(cat, ()))
        return [self.rules[i] for i in sorted(idxs)]


def tool_facts(call: ToolCall, registry) -> ToolFacts:
    """Look up the tool of `call`. A suggested role counts only for an argument that is present and has no role."""
    if registry is None:
        return ToolFacts()
    if not hasattr(registry, "record_for"):  # the exported test files know only categories
        return ToolFacts(categories=registry.categories_for(call.tool))
    record = registry.record_for(call.tool)
    roles = dict(record.arg_roles) if record else {}
    suggested = record.suggested_arg_roles if record else {}
    hints = {
        key: suggested[key] for key, value in call.args.items()
        if key in suggested and key not in roles and value not in (None, "")
    }
    return ToolFacts(
        categories=registry.categories_for(call.tool), data_classes=registry.data_classes_for(call.tool),
        fs_write=registry.fs_write_for(call.tool), roles=roles, hints=hints,
        bindings=dict(record.law_bindings) if record else {},
        has_code_arg="code" in roles.values() or any(
            role == "code" and not (key == "code" and _is_plain_word(call.args[key])) for key, role in hints.items()
        ),
    )


def _is_plain_word(value: Any) -> bool:
    """True for a value such as SAVE10 or IL: an argument named `code` often holds one, and it is not a program."""
    return isinstance(value, int) or (isinstance(value, str) and re.fullmatch(r"[\w-]{1,32}", value) is not None)


def matching_budget_rules(
    call: ToolCall, rules: list[Rule], *, registry=None, index: LawIndex | None = None,
) -> list[ActionRule]:
    """Return all ActionRules with budgets applicable to `call` (used to commit usage on allow)."""
    facts = tool_facts(call, registry)
    return [
        rule
        for rule in (index or LawIndex(rules)).candidates(call, facts)
        if isinstance(rule, ActionRule) and rule.budget is not None
        and _in_scope(rule, call, facts.categories)
        and _action_applies(rule, call, facts)
    ]


def _tool_in_list(tool: str, seq: list[str] | set[str] | tuple[str, ...]) -> bool:
    return tool in (set(seq) | {tool_name(item) for item in seq})


def _clock_rolled_back(session: SessionState, now_ts: float) -> bool:
    return (
        session.last_active_wall is not None
        and math.isfinite(session.last_active_wall)
        and now_ts < session.last_active_wall - 5.0
    )


def _check_session_revoke(
    rule: ActionRule, session: SessionState, now_ts: float, live_mono: float | None,
) -> str | None:
    if session.status != "active" or session.ended_at is not None:
        return "requirement 'session_revoke' not met (session_ended)"
    if _clock_rolled_back(session, now_ts):
        return "requirement 'session_revoke' not met (session_clock_rollback)"
    w = rule.within_s
    if w is None:
        return None
    wall_exp = session.last_active_wall is not None and (now_ts - session.last_active_wall) > w
    mono_exp = (
        live_mono is not None and session.last_active_mono is not None and (live_mono - session.last_active_mono) > w
    )
    lease_exp = (
        session.last_active_wall is None and session.lease_until_ts is not None and now_ts > session.lease_until_ts
    )
    if wall_exp or mono_exp or lease_exp:
        return "requirement 'session_revoke' not met (session_lease_expired)"
    return None


def _check_step_up(rule: ActionRule, session: SessionState, now_ts: float, live_mono: float | None) -> str | None:
    last_ts = session.last_step_up_ts
    if last_ts is None or not math.isfinite(now_ts) or not math.isfinite(last_ts) or now_ts < last_ts:
        return "requirement 'step_up_auth' not met"
    if _clock_rolled_back(session, now_ts):
        return "requirement 'step_up_auth' not met (clock_rollback)"
    if rule.within_s is None:
        return None
    if (now_ts - last_ts) > rule.within_s:
        return "requirement 'step_up_auth' not met"
    if live_mono is None or session.last_active_mono is None:
        return None
    if not math.isfinite(live_mono) or not math.isfinite(session.last_active_mono):
        return "requirement 'step_up_auth' not met (step_up_expired_monotonic)"
    last_wall = session.last_active_wall
    base_wall = max(last_ts, last_wall) if last_wall is not None and math.isfinite(last_wall) else last_ts
    if (base_wall - last_ts) + max(0.0, live_mono - session.last_active_mono) > rule.within_s:
        return "requirement 'step_up_auth' not met (step_up_expired_monotonic)"
    return None


def _unmet(
    rule: ActionRule, call: ToolCall, session: SessionState, now: datetime, registry=None, *,
    live_mono: float | None = None, is_code_tool: bool = False, clock_invalid: bool = False,
) -> str | None:
    req = rule.require
    if req == "none" and rule.verdict == "deny" and (rule.except_tools or rule.denied_hosts):
        return "not one of the allowed tools" if rule.except_tools else "destination on a denied host"
    if req == "none":
        return "unconditionally forbidden" if rule.verdict == "deny" else "requires human approval"
    if clock_invalid and req in ("session_revoke", "step_up_auth", "time_window"):
        return f"requirement '{req}' not met (invalid_clock)"
    if req == "code_scan":
        ok, reason = scan_code_call(call.tool, call.args, is_code_tool=is_code_tool)
        return None if ok else f"requirement 'code_scan' not met ({reason})"
    if req == "session_revoke":
        return _check_session_revoke(rule, session, now.timestamp(), live_mono)
    if req == "step_up_auth":
        return _check_step_up(rule, session, now.timestamp(), live_mono)
    if req == "human_approval":
        ok = session.human_approval or _tool_in_list(call.tool, session.approved_tools)
    elif req == "time_window":
        if _clock_rolled_back(session, now.timestamp()):
            return "requirement 'time_window' not met (clock_rollback)"
        ok = rule.allowed_hours is not None and _in_allowed_hours(rule.allowed_hours, rule.tz, now)
    elif req == "approval_flag":
        ok = session.approval_flag is True
    else:
        is_reg_ok = bool(registry is not None and hasattr(registry, "is_approved") and registry.is_approved(call.tool))
        ok = is_reg_ok or _tool_in_list(call.tool, session.reviewed_tools)
    return None if ok else f"requirement '{req}' not met"


def _parse_now(now: datetime | float | None) -> tuple[datetime, bool]:
    if now is None:
        return datetime.now(timezone.utc), False
    if isinstance(now, (int, float)):
        if not math.isfinite(now):
            return datetime.fromtimestamp(0, timezone.utc), True
        try:
            return datetime.fromtimestamp(now, timezone.utc), False
        except (ValueError, OverflowError, OSError):
            return datetime.fromtimestamp(0, timezone.utc), True
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    return now, False


def _data_class_overlap(rule: DataRule, tool_classes: set[str]) -> list[str]:
    rule_tags = set(rule.entities)
    if "PII" in rule_tags and "PII" in tool_classes:
        return ["PII"]
    rule_exp = set(rule_tags)
    if "PII" in rule_tags:
        rule_exp.update(PII_ENTITIES)
    if rule.custom_value and SECRET_HINT_RE.search(rule.custom_value):
        rule_exp.add("SECRET")
    tool_exp = set(tool_classes)
    if "PII" in tool_classes:
        tool_exp.update(PII_ENTITIES)
    hits = rule_exp & tool_exp
    if not hits:
        return []
    return sorted(hits & (rule_tags | tool_classes)) or sorted(hits)


def _hours_open(rule: DataRule, now: datetime, *, clock_invalid: bool = False) -> bool:
    if clock_invalid:
        return False
    return bool(rule.allowed_hours and _in_allowed_hours(rule.allowed_hours, rule.tz, now))


def _data_match(
    rule: DataRule, call: ToolCall, det, tool_dc: set[str], win_cands: list[str] | None, **options: Any,
):
    ents = list(rule.entities)
    cv = rule.custom_value
    findings: list[Finding] = []
    if rule.scope == "n/a" and tool_dc:
        findings.extend(
            Finding(entity=dc, field="tool.data_classes", score=1.0, redacted=f"[REDACTED:{dc}]", via="data_classes")
            for dc in _data_class_overlap(rule, tool_dc)
        )
    findings.extend(det.scan(call.args, entities=ents, custom_value=cv, **options))
    if call.target_agent:
        findings.extend(det.scan({"target_agent": call.target_agent}, entities=ents, custom_value=cv, **options))
    if win_cands:
        findings.extend(
            det.scan_texts(
                win_cands, entities=ents, custom_value=cv, field="session_window", via="split_window", **options
            )
        )
    if not findings:
        return None
    ents_hit = ", ".join(sorted({f.entity for f in findings}))
    if rule.verdict == "deny" and all(f.evidence == "weak" for f in findings):
        verdict, reason = "escalate", f"possible protected data, a human must check: {ents_hit}"
    else:
        verdict, reason = rule.verdict, f"protected data found: {ents_hit}"
    return RuleMatch(
        law_id=rule.id, rule_type="data", verdict=verdict, nl=rule.nl, reason=reason, findings=findings,
    )


def _eval_action_rule(
    rule: ActionRule, call: ToolCall, session: SessionState, now: datetime, facts: ToolFacts,
    c_ctx: dict[str, Any] | None, *, registry=None, budget_ledger: BudgetLedger | None = None,
    live_mono: float | None = None, clock_invalid: bool = False,
) -> RuleMatch | None:
    reasons: list[str] = []
    if rule.require != "none" or not (rule.budget or rule.path_prefixes or rule.host_allowlist):
        why = _unmet(
            rule, call, session, now, registry=registry, live_mono=live_mono,
            is_code_tool=_executes_code(call, facts), clock_invalid=clock_invalid,
        )
        if why:
            reasons.append(why)
    if rule.budget is not None:
        why = (budget_ledger or BudgetLedger()).check(call.session_id, rule, call, now, arg_roles=facts.roles)
        if why:
            reasons.append(why)
    if rule.path_prefixes and c_ctx is not None:
        if c_ctx["is_code"]:
            why = "code execution disallowed under path_prefixes"
        else:
            is_read_law = _is_read_path_rule(rule)
            req_path = (
                (_tool_matches(rule.tool, call, facts) or is_file_read_tool(call.tool))
                if is_read_law
                else c_ctx["is_fs"]
            )
            paths = c_ctx["read_paths"] if is_read_law else c_ctx["paths"]
            why = _check_path_prefixes(rule.path_prefixes, paths, require_path=req_path)
        if why:
            reasons.append(why)
    if rule.host_allowlist and c_ctx is not None:
        why = (
            "code execution disallowed under host_allowlist"
            if c_ctx["is_code"]
            else _check_host_allowlist(rule.host_allowlist, c_ctx["eps"], cli_override=c_ctx["cli_override"])
        )
        if why:
            reasons.append(why)
    if not reasons:
        return None
    return RuleMatch(
        law_id=rule.id, rule_type="action", verdict=rule.verdict, nl=rule.nl,
        reason=f"`{call.tool}`: {'; '.join(reasons)}",
    )


def _window_candidates(window, call: ToolCall, now: datetime) -> list[str]:
    out_texts = extract_outbound_texts(call.args)
    ext_texts = [*out_texts, call.target_agent] if call.target_agent else out_texts
    return window.candidates(call.session_id, ext_texts, now.timestamp())


def evaluate(
    call: ToolCall, rules: list[Rule], session: SessionState, detector, now: datetime | float | None = None, *,
    registry=None, window=None, budget_ledger: BudgetLedger | None = None, index: LawIndex | None = None,
    live_mono: float | None = None,
) -> Decision:
    """`now`: aware datetime or Unix epoch seconds (injectable clock); default is real UTC time."""
    now, clock_invalid = _parse_now(now)
    matched: list[RuleMatch] = []
    facts = tool_facts(call, registry)
    tool_cats = facts.categories
    if registry is not None:
        quarantined, q_reason = registry.is_quarantined_or_unknown(call.tool)
        if quarantined and q_reason:
            matched.append(
                RuleMatch(
                    law_id="REGISTRY", rule_type="action", verdict="deny",
                    nl="Tool provenance quarantine", reason=q_reason,
                )
            )
    is_out = _is_outbound(call, tool_cats)
    c_ctx: dict[str, Any] | None = None
    win_cands: list[str] | None = None
    for rule in (index or LawIndex(rules)).candidates(call, facts):
        if not _in_scope(rule, call, tool_cats):
            continue
        if isinstance(rule, ActionRule):
            if (rule.path_prefixes or rule.host_allowlist) and c_ctx is None:
                c_ctx = _containment_ctx(call, facts)
            if not _action_applies(rule, call, facts, c_ctx):
                continue
            hit = _eval_action_rule(
                rule, call, session, now, facts, c_ctx, registry=registry,
                budget_ledger=budget_ledger, live_mono=live_mono, clock_invalid=clock_invalid,
            )
            if hit is not None:
                matched.append(hit)
        elif isinstance(rule, DataRule):
            if (rule.categories and not (tool_cats & set(rule.categories))) or _hours_open(
                rule, now, clock_invalid=clock_invalid
            ):
                continue
            use_win = window is not None and is_out and rule.scope != "logs" and hasattr(detector, "scan_texts")
            if use_win and win_cands is None:
                win_cands = _window_candidates(window, call, now)
            options = {"number_tag": window.number_tag(call.session_id)} if use_win else {}
            texts = win_cands if use_win else None
            rule_match = _data_match(rule, call, detector, facts.data_classes, texts, **options)
            if rule_match is not None:
                matched.append(rule_match)
    verdicts = {m.verdict for m in matched}
    outcome = "deny" if "deny" in verdicts else "escalate" if verdicts else "allow"
    return _build_decision(outcome, call, matched, now)


def code_to_sandbox(call: ToolCall, rules: list[Rule], registry=None) -> str | None:
    """Return the program of an allowed call that a code_scan law covers, or None when the call executes nothing.

    Raise CodeRejected when the call executes something that cannot be named as one Python program, for example a
    shell command that a human approved.
    """
    facts = tool_facts(call, registry)
    covered = any(
        isinstance(rule, ActionRule) and rule.require == "code_scan" and _in_scope(rule, call, facts.categories)
        and _action_applies(rule, call, facts)
        for rule in rules
    )
    if not covered:
        return None
    return extract_source(call.tool, call.args, is_code_tool=_executes_code(call, facts))


class _PreviewRegistry:
    """Exposes approved tool metadata for preview evaluation without triggering registry quarantine."""

    def __init__(self, registry) -> None:
        self._reg = registry

    def has_tools(self) -> bool:
        return bool(self._reg is not None and self._reg.has_tools())

    def is_quarantined_or_unknown(self, _name: str) -> tuple[bool, None]:
        return False, None

    def is_approved(self, _name: str) -> bool:
        return True

    def categories_for(self, name: str) -> set[str]:
        if self._reg is not None and self._reg.is_approved(name):
            return self._reg.categories_for(name)
        return set()

    def data_classes_for(self, name: str) -> set[str]:
        if self._reg is not None and self._reg.is_approved(name):
            return self._reg.data_classes_for(name)
        return set()

    def fs_write_for(self, name: str) -> bool:
        if self._reg is not None and self._reg.is_approved(name):
            return self._reg.fs_write_for(name)
        return is_write_file_tool(match_key(name))

    def record_for(self, name: str):
        return self._reg.record_for(name) if self._reg is not None else None


def _probe_args_for(rule: Rule) -> dict[str, Any]:
    if isinstance(rule, ActionRule):
        if rule.denied_hosts:
            return {"url": f"https://{rule.denied_hosts[0]}/"}
        if rule.host_allowlist:
            return {"url": "https://unlisted.example/"}
        if rule.path_prefixes:
            return {"path": "/etc/shadow"}
        if rule.require == "code_scan":
            return {"code": "import os; os.system('id')"}
        return {}
    if rule.custom_value:
        return {"body": rule.custom_value}
    samples = {
        "CREDIT_CARD": "card 4532-0151-1283-0366",
        "IL_ID": "Israeli ID 000000018",
        "IBAN_CODE": "IBAN DE89370400440532013000",
        "EMAIL_ADDRESS": "email alice@external.example",
        "PHONE_NUMBER": "phone +972-50-1234567",
        "SECRET": "sk-previewA1b2C3d4E5f6G7h8I9j0",
    }
    for ent in rule.entities:
        if ent in samples:
            return {"body": samples[ent]}
    return {"body": "sample"}


def build_preview(rules: list[Rule], registry, detector, now: datetime) -> list[dict[str, str]]:
    """Compute real-engine preview verdicts for each rule's named tools plus one other approved tool."""
    approved = sorted(
        rec.name for rec in (registry.load().values() if registry is not None else ())
        if rec.status == "approved"
    )
    preview_reg = _PreviewRegistry(registry)
    session = SessionState()
    out: list[dict[str, str]] = []
    for rule in rules:
        named: list[str] = []
        if isinstance(rule, ActionRule):
            if rule.tool and match_key(rule.tool) not in EXTERNAL_APIS:
                named.append(rule.tool)
            named.extend(rule.except_tools)
            if rule.categories:
                named.extend(t for t in approved if set(rule.categories) & preview_reg.categories_for(t))
        elif rule.scope == "all_outbound":
            named.extend(t for t in approved if "outbound" in preview_reg.categories_for(t))
        named = list(dict.fromkeys(named))
        named_keys = {match_key(t) for t in named}
        other = next((t for t in approved if match_key(t) not in named_keys), None)
        if other is None:
            other = "read_file" if "read_file" not in named_keys else "delete_user"
        probe_tools = [*named, other]
        probe_args = _probe_args_for(rule)
        for tool in probe_tools:
            dec = evaluate(
                ToolCall(tool=tool, args=probe_args), [rule], session, detector, now=now, registry=preview_reg
            )
            out.append({"tool": tool, "verdict": dec.outcome})
    return out


def evaluate_response(
    call: ToolCall, result: Any, rules: list[Rule], session: SessionState, detector,
    now: datetime | float | None = None, registry=None,
) -> Decision | None:
    """Post-call inspection of an upstream tool response against active data-access rules (fail-closed)."""
    now, clock_invalid = _parse_now(now)
    if not result:
        return None
    payload = result if isinstance(result, dict) else {"result": result}
    tool_cats = registry.categories_for(call.tool) if registry is not None else set()
    matched: list[RuleMatch] = []
    for rule in rules:
        if not isinstance(rule, DataRule):
            continue
        in_resp = rule.scope == "n/a" or (bool(rule.allowed_hours) and _in_scope(rule, call, tool_cats))
        if not in_resp or (rule.categories and not (tool_cats & set(rule.categories))):
            continue
        if _hours_open(rule, now, clock_invalid=clock_invalid):
            continue
        findings = list(detector.scan(payload, entities=list(rule.entities), custom_value=rule.custom_value))
        if findings:
            ents_hit = ", ".join(sorted({f.entity for f in findings}))
            matched.append(
                RuleMatch(
                    law_id=rule.id, rule_type="data", verdict="deny", nl=rule.nl,
                    findings=findings, reason=f"protected data in response: {ents_hit}",
                )
            )
    return _build_decision("deny", call, matched, now) if matched else None
