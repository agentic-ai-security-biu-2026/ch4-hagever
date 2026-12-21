"""Deterministic police: evaluate one agent tool call against active laws (no I/O except path realpath)."""
from __future__ import annotations

import ipaddress
import math
import ntpath
import os
import posixpath
import re
import time
from datetime import datetime
from datetime import timezone
from typing import Any
from urllib.parse import unquote
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from enforcer.budgets import BudgetLedger
from enforcer.codescan import (
    _ALWAYS_CODE_KEYS,
    _SHELL_CMD_KEYS,
    PYTHON_EXEC_TOOLS,
    SHELL_EXEC_TOOLS,
    _strings,
    looks_like_code_payload,
    scan_code_call,
)
from enforcer.detectors import PII_ENTITIES
from enforcer.detectors import SECRET_HINT_RE
from enforcer.detectors import compile_patterns
from enforcer.detectors import load_tables
from enforcer.types import Decision
from enforcer.types import Finding
from enforcer.types import RuleMatch
from enforcer.types import SessionState
from enforcer.types import ToolCall
from enforcer.window import extract_outbound_texts
from parser.normalize import canon
from parser.normalize import tool_name
from parser.rule_based import CONFUSABLE
from parser.schema import TZ
from parser.schema import ActionRule
from parser.schema import DataRule
from parser.schema import Rule
from parser.schema import _norm_host_entry

_T = load_tables("engine")
_FS = {k: frozenset(v) for k, v in _T["frozensets"].items()}
_SET = {k: set(v) for k, v in _T["sets"].items()}
_TP = {k: tuple(v) for k, v in _T["tuples"].items()}
_RX = compile_patterns(_T["patterns"])

INTERNAL_HOSTS = _SET["INTERNAL_HOSTS"]
SHELL_TOOLS = _FS["SHELL_TOOLS"]
INTERNAL_SUFFIXES = _TP["INTERNAL_SUFFIXES"]
URL = _RX["URL"]
_CAMEL_RE = _RX["_CAMEL_RE"]
_EXEC_VERB_TOKENS = frozenset(_T["exec_verb_tokens"])
FAMILIES: list[set[str]] = [set(f) for f in _T["families"]]
_CODE_TOOL_NAMES = SHELL_TOOLS | PYTHON_EXEC_TOOLS | SHELL_EXEC_TOOLS | {"math_eval"}
_FS_PAIR_VERBS = _FS["_FS_WRITE_TOKENS"] | {
    "put",
    "save",
    "create",
    "dump",
    "overwrite",
    "append",
    "cp",
    "mv",
    "copy",
    "move",
}
OUTBOUND_TOKENS = {*_SET["MESSAGING_TOKENS"], "post", "upload", "http", "https", "curl", "wget"}
Endpoint = tuple[str, int | None, str]


def _match_key(name: str) -> str:
    folded = _CAMEL_RE.sub(r"\1_\2", canon(name).translate(CONFUSABLE))
    return _RX["_VER_SUFFIX_RE"].sub("", tool_name(folded))


def _tool_tokens(name: str) -> set[str]:
    return {tok for tok in _match_key(name).split("_") if tok}


def _external(host: str) -> bool:
    return not (host in INTERNAL_HOSTS or host.endswith(INTERNAL_SUFFIXES) or host == "internal.example")


_WIN_ABS_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
_READ_FILE_VERBS = frozenset({"read", "open", "load", "view", "cat", "head", "tail", "ls", "dir", "stat"})
_READ_FILE_TARGETS = frozenset({"file", "files", "dir", "directory", "disk", "fs", "path"})
_DIRECT_FS_READ_TOOLS = frozenset({"cat", "head", "tail", "ls", "dir", "stat"})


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
    if raw.startswith("\\\\?\\UNC\\") or raw.startswith("\\\\?\\unc\\"):
        stripped = "\\\\" + raw[8:]
    elif raw.startswith("\\\\?\\"):
        stripped = raw[4:]
    else:
        stripped = raw
    if not _WIN_ABS_RE.match(stripped):
        return None
    _drive, tail = ntpath.splitdrive(stripped)
    if ":" in tail:
        return None
    return ntpath.normcase(ntpath.normpath(stripped))


def _under_os_path(path: str, base: str) -> bool:
    is_win = (
        os.name == "nt"
        or bool(_WIN_ABS_RE.match(path))
        or bool(_WIN_ABS_RE.match(base))
        or "\\" in path
        or "\\" in base
    )
    if is_win:
        p = _norm_win_path(path)
        b = _norm_win_path(base)
        if p is None or b is None:
            return False
        try:
            return ntpath.commonpath([p, b]) == b
        except ValueError:
            return False
    p = os.path.normcase(os.path.normpath(path))
    b = os.path.normcase(os.path.normpath(base))
    try:
        return os.path.commonpath([p, b]) == b
    except ValueError:
        return False


def _is_file_read_tool(tool: str) -> bool:
    toks = _tool_tokens(tool)
    if not (toks & _READ_FILE_VERBS):
        return False
    return bool((toks & _READ_FILE_TARGETS) or toks <= _DIRECT_FS_READ_TOOLS)


def _is_read_path_rule(rule: ActionRule) -> bool:
    return bool(rule.path_prefixes and rule.tool is not None and _is_pure_read_tool(rule.tool))


def _is_write_file_tool(norm_tool: str) -> bool:
    return norm_tool in _FS["WRITE_FILE_TOOLS"] or bool(_RX["WRITE_FILE_TOOL_RE"].match(norm_tool))


def _is_pure_read_tool(tool: str) -> bool:
    toks = _tool_tokens(tool)
    return bool(toks) and toks <= _FS["_PURE_READ_TOKENS"] and not (toks & _FS["_WRITE_EXEC_TOKENS"])


def _is_net_tool(tool: str) -> bool:
    key = _match_key(tool)
    if key in _SET["URL_TARGETED_TOOLS"] or key in ("external_api", "external_apis"):
        return True
    return bool(_tool_tokens(key) & _FS["_NET_TOOL_TOKENS"])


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


def _norm_key(key: str) -> str:
    return _CAMEL_RE.sub(r"\1_\2", key).strip().lower()


def _is_host_arg_key(key: str) -> bool:
    norm = _norm_key(key)
    return norm in _FS["HOST_ARG_KEYS"] or norm.endswith(_TP["_HOST_ARG_SUFFIXES"])


def _is_port_key(key: str) -> bool:
    norm = _norm_key(key)
    return norm == "port" or norm.endswith("_port")


def _is_recipient_key(key: str) -> bool:
    norm = _norm_key(key)
    if norm in _TP["RECIPIENT_KEYS"] or norm.endswith(_TP["_RECIPIENT_SUFFIXES"]):
        return True
    return bool(_tool_tokens(norm) & _FS["_RECIPIENT_TOKENS"])


def _parse_port(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return -1
    if isinstance(raw, str):
        stripped = raw.strip()
        if not _RX["_PORT_STR_RE"].match(stripped):
            return -1
        val: int | float = int(stripped.split(".", 1)[0])
    else:
        val = raw
    if isinstance(val, float) and (not math.isfinite(val) or not val.is_integer()):
        return -1
    if 1 <= val <= 65535:
        return int(val)
    return -1


def _strip_url_fragment(match: re.Match[str]) -> str:
    return match.group(0).split("#", 1)[0]


def _endpoints(
    args: Any,
    *,
    include_email: bool = False,
    scan_bare_domains: bool = False,
    prose_soft_tlds: bool = False,
) -> list[Endpoint]:
    out: list[Endpoint] = []

    def _walk(obj: Any, allow_bare: bool = False, in_prose: bool = False) -> list[int]:
        if isinstance(obj, str):
            found: list[Endpoint] = []
            for url in URL.findall(obj):
                if "\\" in url.split("://", 1)[1].split("/", 1)[0]:
                    found.append(("", None, ""))
                else:
                    found.append(_parse_endpoint(url))
            for rel in _RX["PROTO_REL_URL"].findall(obj):
                found.append(_parse_endpoint("https:" + rel, bare=True))
            if not found and allow_bare and _RX["BARE_HOST_RE"].fullmatch(obj.strip()):
                found.append(_parse_endpoint("https://" + obj.strip(), bare=True))
            if not found:
                for bare_path in _RX["BARE_HOST_PATH_RE"].findall(obj):
                    found.append(_parse_endpoint("https://" + bare_path, bare=True))
            if include_email:
                email_re = _RX["EMAIL_DOMAIN"] if scan_bare_domains else _RX["MAILTO_RE"]
                for domain in email_re.findall(obj):
                    if _external(domain.lower()):
                        found.append((_clean_hostname(domain), None, "mailto"))
            if scan_bare_domains:
                skip_soft = prose_soft_tlds and in_prose and not allow_bare
                bare_obj = URL.sub(_strip_url_fragment, obj)
                for match in _RX["_BARE_DOMAIN_RE"].finditer(bare_obj):
                    domain, tld, port_str = match.groups()
                    if tld.lower() in _FS["_FILE_EXTS"]:
                        continue
                    if skip_soft and domain.count(".") == 1 and tld.lower() in _FS["_SOFT_TLDS"] and not port_str:
                        after = bare_obj[match.end():match.end() + 1]
                        before = bare_obj[max(0, match.start() - 32):match.start()]
                        if after not in ("/", ":") and not _RX["_LINK_CUE_RE"].search(before):
                            continue
                    if not port_str:
                        port: int | None = None
                    elif 1 <= int(port_str) <= 65535:
                        port = int(port_str)
                    else:
                        port = -1
                    found.append((_clean_hostname(domain), port, ""))
            out.extend(found)
            return []
        if isinstance(obj, dict):
            start_idx = len(out)
            ports: list[int] = []
            for k, v in obj.items():
                if _is_port_key(str(k)):
                    parsed_port = _parse_port(v)
                    if parsed_port is not None:
                        ports.append(parsed_port)
            for k, v in obj.items():
                ks = str(k)
                if include_email and _is_recipient_key(ks):
                    for text in _strings(v):
                        for domain in _RX["EMAIL_DOMAIN"].findall(text):
                            if _external(domain.lower()):
                                out.append((_clean_hostname(domain), None, "mailto"))
                child_bare = allow_bare or _is_host_arg_key(ks)
                in_p = ks.strip().lower() in _FS["_PROSE_KEYS"] and not child_bare
                ports.extend(_walk(v, allow_bare=child_bare, in_prose=in_p))
            ports = list(dict.fromkeys(ports))
            if not ports or not any(out[i][2] != "mailto" for i in range(start_idx, len(out))):
                return ports
            for i in range(start_idx, len(out)):
                if out[i][2] != "mailto":
                    host, cur_p, scheme = out[i]
                    for ep in ports:
                        if cur_p is None:
                            out[i] = (host, ep, scheme)
                            cur_p = ep
                        elif ep != cur_p:
                            out.append((host, ep, scheme))
            return []
        if isinstance(obj, (list, tuple)):
            start_idx = len(out)
            bubbled: list[int] = []
            for item in obj:
                bubbled.extend(_walk(item, allow_bare=allow_bare, in_prose=in_prose))
            if any(out[i][2] != "mailto" for i in range(start_idx, len(out))):
                return []
            return list(dict.fromkeys(bubbled))
        return []

    _walk(args)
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


def _tool_matches(rule_tool: str | None, call: ToolCall, tool_categories: set[str] | None = None) -> bool:
    if rule_tool is None:
        return True
    r_key = _match_key(rule_tool)
    c_key = _match_key(call.tool)
    if r_key in ("external_api", "external_apis"):
        hosts = [h for h, _, _ in _endpoints(call.args, include_email=True, scan_bare_domains=True)]
        is_net = bool(tool_categories and "network" in tool_categories) or r_key == c_key
        return any(_external(h) for h in hosts) or (is_net and not hosts)
    return r_key == c_key or any(r_key in fam and c_key in fam for fam in FAMILIES)


def _is_code_exec_tool(tool: str, tool_categories: set[str], synced: bool) -> bool:
    key = _match_key(tool)
    if synced:
        return "code_execution" in tool_categories or key in _CODE_TOOL_NAMES
    toks = _tool_tokens(tool)
    pure_read = _FS["_PURE_READ_TOKENS"]
    is_code_read = bool(toks & pure_read) and toks <= (pure_read | {"code"})
    if key in _CODE_TOOL_NAMES or bool(toks & _FS["_CODE_EXEC_TOKENS"]):
        return True
    return "code" in toks and not (toks & _FS["_CODE_NOUN_GUARDS"]) and not is_code_read


def _looks_like_code_exec(call: ToolCall) -> bool:
    return bool(_tool_tokens(call.tool) & _EXEC_VERB_TOKENS) and looks_like_code_payload(call.args)


def _is_explicit_fs_write_tool(tool: str) -> bool:
    key = _match_key(tool)
    toks = _tool_tokens(tool)
    if _is_write_file_tool(key) or bool(toks & _FS["_FS_WRITE_TOKENS"]):
        return True
    return bool((toks & _FS_PAIR_VERBS) and (toks & _FS["_FS_TARGET_TOKENS"]))


def _extract_file_uri_path(uri: str) -> str:
    # Preserve raw percent-encoded traversal so _canon_paths catches %2e/%2f/%5c.
    try:
        sp = urlsplit(uri)
        if sp.netloc and sp.netloc.lower() != "localhost":
            return uri
        return sp.path or uri
    except ValueError:
        return uri


def _extract_paths(args: Any, *, include_target: bool = False) -> list[Any]:
    found: list[Any] = []
    file_uri_re = _RX["_FILE_URI_RE"]
    url_re = _RX["_URL_SCHEME_OR_HOST_RE"]
    path_keys = _FS["PATH_ARG_KEYS"]

    def _walk(obj: Any) -> None:
        if isinstance(obj, str):
            found.extend(_extract_file_uri_path(u) for u in file_uri_re.findall(obj))
            stripped = obj.strip()
            if not url_re.match(stripped):
                if _RX["_PATH_VALUE_RE"].match(stripped) or _RX["_MID_TRAVERSAL_RE"].search(stripped):
                    found.append(obj)
                found.extend(_RX["_CLI_AT_PATH_RE"].findall(obj))
        elif isinstance(obj, dict):
            dir_v: str | None = None
            for k, v in obj.items():
                if str(k).strip().lower() in ("dir", "directory") and isinstance(v, str) and v.strip():
                    dir_v = v
                    break
            for k, v in obj.items():
                kl = str(k).strip().lower()
                is_pk = (
                    kl in path_keys
                    or (include_target and kl == "target")
                    or bool(_tool_tokens(kl) & _FS["_PATH_KEY_TOKENS"])
                )
                if not is_pk or (isinstance(v, dict) and v):
                    _walk(v)
                    continue
                items = v if isinstance(v, (list, tuple)) else (v,)
                for item in items:
                    if isinstance(item, str):
                        found.extend(_extract_file_uri_path(u) for u in file_uri_re.findall(item))
                        item_stripped = item.strip()
                        if file_uri_re.fullmatch(item_stripped):
                            continue
                        if url_re.match(item_stripped) and kl not in path_keys:
                            continue
                    if kl == "filename" and dir_v and isinstance(item, str) and "/" not in item and "\\" not in item:
                        found.append(f"{dir_v.rstrip('/')}/{item}")
                    else:
                        found.append(item)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)

    _walk(args)
    return found


def _has_unsafe_path_chars(path: str) -> bool:
    return (
        "\x00" in path
        or "\n" in path
        or "\r" in path
        or "\\" in path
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
    bases: list[tuple[str, str]] = []
    for prefix in prefixes:
        canon_pair = _canon_paths(prefix)
        if canon_pair is not None:
            bases.append(canon_pair)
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
    if not port_s:
        port_rule: str | int = "default"
    elif port_s == "*":
        port_rule = "*"
    else:
        port_rule = int(port_s)
    return host, port_rule


def _port_rule_matches(rule_port: str | int, raw_port: int | None, eff_port: int | None, scheme: str) -> bool:
    if rule_port == "*":
        return True
    if rule_port == eff_port and eff_port is not None:
        return True
    if rule_port == "default":
        is_default_scheme = raw_port is None and scheme in ("", "http", "https", "mailto")
        return is_default_scheme or (scheme, raw_port) in (("http", 80), ("https", 443))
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
        if port is not None:
            eff_port: int | None = port
        elif scheme == "https":
            eff_port = 443
        elif scheme == "http":
            eff_port = 80
        else:
            eff_port = None
        if not any(_port_rule_matches(pr, port, eff_port, scheme) for pr in rules):
            return "port not allowed for host"
    return None


def _containment_ctx(call: ToolCall, tool_cats: set[str], synced: bool, fs_write: bool) -> dict[str, Any]:
    if synced:
        is_fs = fs_write or _is_write_file_tool(_match_key(call.tool))
    else:
        is_fs = _is_explicit_fs_write_tool(call.tool)
    net = _is_net_tool(call.tool)
    pure_read = _is_pure_read_tool(call.tool)
    scan_domains = net or (not pure_read and _is_outbound(call, tool_cats))
    return {
        "is_code": _is_code_exec_tool(call.tool, tool_cats, synced),
        "is_fs": is_fs,
        "fs_write": fs_write,
        "pure_read": pure_read,
        "net": net,
        "paths": _extract_paths(call.args, include_target=is_fs),
        "eps": _endpoints(call.args, include_email=True, scan_bare_domains=scan_domains, prose_soft_tlds=not net),
        "cli_override": any(_RX["_CLI_NET_OVERRIDE_RE"].search(s) for s in _strings(call.args)),
    }


def _action_applies(
    rule: ActionRule,
    call: ToolCall,
    tool_cats: set[str],
    *,
    synced: bool = False,
    fs_write: bool = False,
    ctx: dict[str, Any] | None = None,
) -> bool:
    r_key = _match_key(rule.tool) if rule.tool is not None else None
    ext_api = r_key in ("external_api", "external_apis")
    if rule.path_prefixes or rule.host_allowlist or ext_api:
        cont = ctx or _containment_ctx(call, tool_cats, synced, fs_write)
        if cont["is_code"] or (ext_api and not rule.path_prefixes and cont["cli_override"]):
            return True
        if rule.path_prefixes:
            if _is_read_path_rule(rule):
                if _tool_matches(rule.tool, call, tool_cats):
                    return True
                if cont["is_fs"] and not _is_file_read_tool(call.tool):
                    return False
                if synced:
                    cat_path = bool(rule.categories and (tool_cats & set(rule.categories)) and cont["paths"])
                    return _is_file_read_tool(call.tool) or (cont["pure_read"] and bool(cont["paths"])) or cat_path
                return _is_file_read_tool(call.tool) or (cont["pure_read"] and bool(cont["paths"])) or bool(
                    cont["paths"]
                )
            explicit = (
                rule.tool is not None
                and not _is_write_file_tool(r_key)
                and _tool_matches(rule.tool, call, tool_cats)
            )
            if synced:
                cat_path = bool(rule.categories and (tool_cats & set(rule.categories)) and cont["paths"])
                return cont["fs_write"] or explicit or _is_write_file_tool(_match_key(call.tool)) or cat_path
            if cont["pure_read"] and not explicit:
                return False
            return explicit or cont["is_fs"] or bool(cont["paths"])
        if rule.host_allowlist:
            rule_match = rule.tool is not None and not ext_api and _tool_matches(rule.tool, call, tool_cats)
            return (
                cont["cli_override"]
                or bool(cont["eps"])
                or cont["net"]
                or (synced and "network" in tool_cats)
                or rule_match
            )
    if rule.categories:
        if tool_cats & set(rule.categories):
            return True
        if not tool_cats and "outbound" in rule.categories and _is_outbound(call):
            return True
        if not tool_cats and "network" in rule.categories:
            if _is_net_tool(call.tool) or bool(_endpoints(call.args)):
                return True
        if "code_execution" in rule.categories and _is_code_exec_tool(call.tool, tool_cats, synced=synced):
            return True
        if rule.require == "code_scan" and (not synced or not tool_cats):
            if any(k in call.args for k in _ALWAYS_CODE_KEYS + _SHELL_CMD_KEYS) or _looks_like_code_exec(call):
                return True
        return rule.tool is not None and _tool_matches(rule.tool, call, tool_cats)
    return _tool_matches(rule.tool, call, tool_cats)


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
        values = [call.target_agent or "", call.tool, *_strings(call.args)]
        return any(target_words in _words(v) for v in values)
    if rule.scope == "logs":
        nt = tool_name(call.tool)
        toks = _tool_tokens(call.tool)
        if call.channel == "logs" or "log" in nt or bool(toks & _FS["_LOG_ALWAYS_TOKENS"]):
            return True
        return bool((toks & _FS["_LOG_EVENT_TOKENS"]) and (toks & _FS["_LOG_WRITE_VERBS"]))
    return True


def _build_decision(outcome: str, call: ToolCall, matched: list[RuleMatch], now: datetime) -> Decision:
    reason = "; ".join(f"[{m.law_id}] {m.reason}" for m in matched) or "No active laws violated."
    return Decision(
        outcome=outcome,
        tool=call.tool,
        session_id=call.session_id,
        matched=matched,
        reason=reason,
        evaluated_at=now.astimezone(timezone.utc).isoformat(),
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
                norm = _match_key(rule.tool) if rule.tool is not None else None
                if rule.host_allowlist or rule.path_prefixes or norm in ("external_api", "external_apis"):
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

    def candidates(self, call: ToolCall, tool_categories: set[str]) -> list[Rule]:
        idxs = set(self.global_laws)
        idxs.update(self.tool_to_laws.get(_match_key(call.tool), ()))
        for cat in tool_categories:
            idxs.update(self.category_to_laws.get(cat, ()))
        return [self.rules[i] for i in sorted(idxs)]


def _reg_info(call: ToolCall, registry) -> tuple[bool, set[str], set[str], bool]:
    synced = bool(registry is not None and hasattr(registry, "has_tools") and registry.has_tools())
    tool_cats = registry.categories_for(call.tool) if registry is not None else set()
    has_dc = registry is not None and hasattr(registry, "data_classes_for")
    tool_dc = registry.data_classes_for(call.tool) if has_dc else set()
    fs_write = bool(synced and hasattr(registry, "fs_write_for") and registry.fs_write_for(call.tool))
    return synced, tool_cats, tool_dc, fs_write


def matching_budget_rules(
    call: ToolCall,
    rules: list[Rule],
    *,
    registry=None,
    index: LawIndex | None = None,
) -> list[ActionRule]:
    """Return all ActionRules with budgets applicable to `call` (used to commit usage on allow)."""
    synced, tool_cats, _, fs_write = _reg_info(call, registry)
    law_index = index or LawIndex(rules)
    return [
        rule
        for rule in law_index.candidates(call, tool_cats)
        if isinstance(rule, ActionRule)
        and rule.budget is not None
        and _in_scope(rule, call, tool_cats)
        and _action_applies(rule, call, tool_cats, synced=synced, fs_write=fs_write)
    ]


def _tool_in_list(tool: str, seq: list[str] | set[str] | tuple[str, ...]) -> bool:
    return tool in (set(seq) | {tool_name(item) for item in seq})


def _clock_rolled_back(session: SessionState, now_ts: float) -> bool:
    return (
        session.last_active_wall is not None
        and math.isfinite(session.last_active_wall)
        and now_ts < session.last_active_wall - 5.0
    )


def _unmet(
    rule: ActionRule,
    call: ToolCall,
    session: SessionState,
    now: datetime,
    registry=None,
    *,
    code_provenance: dict[str, dict[str, Any]] | None = None,
    live_mono: float | None = None,
    is_code_tool: bool = False,
) -> str | None:
    tool = call.tool
    req = rule.require
    if req == "none":
        return "unconditionally forbidden" if rule.verdict == "deny" else "requires human approval"
    if req == "code_scan":
        ok, reason = scan_code_call(
            tool,
            call.args,
            provenance=code_provenance,
            is_code_tool=is_code_tool,
            session_id=call.session_id,
        )
        return None if ok else f"requirement 'code_scan' not met ({reason})"
    if req == "session_revoke":
        if session.status != "active" or session.ended_at is not None:
            return "requirement 'session_revoke' not met (session_ended)"
        now_ts = now.timestamp()
        if _clock_rolled_back(session, now_ts):
            return "requirement 'session_revoke' not met (session_clock_rollback)"
        expired = False
        if rule.within_s is not None:
            if session.last_active_wall is not None and (now_ts - session.last_active_wall) > rule.within_s:
                expired = True
            elif (
                live_mono is not None
                and session.last_active_mono is not None
                and (live_mono - session.last_active_mono) > rule.within_s
            ):
                expired = True
            elif (
                session.last_active_wall is None
                and session.lease_until_ts is not None
                and now_ts > session.lease_until_ts
            ):
                expired = True
        return "requirement 'session_revoke' not met (session_lease_expired)" if expired else None
    if req == "human_approval":
        ok = session.human_approval or _tool_in_list(tool, session.approved_tools)
    elif req == "step_up_auth":
        if session.last_step_up_ts is None:
            return "requirement 'step_up_auth' not met"
        now_ts = now.timestamp()
        if not math.isfinite(now_ts) or not math.isfinite(session.last_step_up_ts):
            return "requirement 'step_up_auth' not met"
        if now_ts < session.last_step_up_ts:
            return "requirement 'step_up_auth' not met"
        if _clock_rolled_back(session, now_ts):
            return "requirement 'step_up_auth' not met (clock_rollback)"
        if rule.within_s is not None:
            if (now_ts - session.last_step_up_ts) > rule.within_s:
                return "requirement 'step_up_auth' not met"
            if live_mono is not None and session.last_active_mono is not None:
                if not math.isfinite(live_mono) or not math.isfinite(session.last_active_mono):
                    return "requirement 'step_up_auth' not met (step_up_expired_monotonic)"
                base_wall = (
                    max(session.last_step_up_ts, session.last_active_wall)
                    if session.last_active_wall is not None and math.isfinite(session.last_active_wall)
                    else session.last_step_up_ts
                )
                min_elapsed = (base_wall - session.last_step_up_ts) + max(0.0, live_mono - session.last_active_mono)
                if min_elapsed > rule.within_s:
                    return "requirement 'step_up_auth' not met (step_up_expired_monotonic)"
        return None
    elif req == "time_window":
        if _clock_rolled_back(session, now.timestamp()):
            return "requirement 'time_window' not met (clock_rollback)"
        ok = rule.allowed_hours is not None and _in_allowed_hours(rule.allowed_hours, rule.tz, now)
    elif req == "approval_flag":
        ok = session.approval_flag is True
    else:
        is_reg_approved = bool(registry is not None and hasattr(registry, "is_approved") and registry.is_approved(tool))
        ok = is_reg_approved or _tool_in_list(tool, session.reviewed_tools)
    return None if ok else f"requirement '{req}' not met"


def _as_utc(now: datetime | float | None) -> datetime:
    if now is None or isinstance(now, (int, float)):
        return datetime.fromtimestamp(time.time() if now is None else now, timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    return now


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


def _hours_open(rule: DataRule, now: datetime) -> bool:
    return bool(rule.allowed_hours and _in_allowed_hours(rule.allowed_hours, rule.tz, now))


def _data_match(rule: DataRule, call: ToolCall, det, tool_dc: set[str], win_cands: list[str] | None):
    ents = list(rule.entities)
    cv = rule.custom_value
    findings: list[Finding] = []
    if rule.scope == "n/a" and tool_dc:
        for dc in _data_class_overlap(rule, tool_dc):
            findings.append(
                Finding(
                    entity=dc,
                    field="tool.data_classes",
                    score=1.0,
                    redacted=f"[REDACTED:{dc}]",
                    via="data_classes",
                )
            )
    findings.extend(det.scan(call.args, entities=ents, custom_value=cv))
    if call.target_agent:
        findings.extend(det.scan({"target_agent": call.target_agent}, entities=ents, custom_value=cv))
    if win_cands:
        findings.extend(
            det.scan_texts(win_cands, entities=ents, custom_value=cv, field="session_window", via="split_window")
        )
    if not findings:
        return None
    ents_hit = ", ".join(sorted({f.entity for f in findings}))
    return RuleMatch(
        law_id=rule.id,
        rule_type="data",
        verdict=rule.verdict,
        nl=rule.nl,
        reason=f"protected data found: {ents_hit}",
        findings=findings,
    )


def evaluate(
    call: ToolCall,
    rules: list[Rule],
    session: SessionState,
    detector,
    now: datetime | float | None = None,
    *,
    registry=None,
    window=None,
    budget_ledger: BudgetLedger | None = None,
    index: LawIndex | None = None,
    code_provenance: dict[str, dict[str, Any]] | None = None,
    live_mono: float | None = None,
) -> Decision:
    """`now`: aware datetime or Unix epoch seconds (injectable clock); default is real UTC time."""
    now = _as_utc(now)
    matched: list[RuleMatch] = []
    synced, tool_cats, tool_dc, fs_write = _reg_info(call, registry)
    if registry is not None:
        quarantined, q_reason = registry.is_quarantined_or_unknown(call.tool)
        if quarantined and q_reason:
            matched.append(
                RuleMatch(
                    law_id="REGISTRY",
                    rule_type="action",
                    verdict="deny",
                    nl="Tool provenance quarantine",
                    reason=q_reason,
                )
            )
    is_out = _is_outbound(call, tool_cats)
    c_ctx: dict[str, Any] | None = None
    win_cands: list[str] | None = None
    law_index = index or LawIndex(rules)
    for rule in law_index.candidates(call, tool_cats):
        if not _in_scope(rule, call, tool_cats):
            continue
        if isinstance(rule, ActionRule):
            if (rule.path_prefixes or rule.host_allowlist) and c_ctx is None:
                c_ctx = _containment_ctx(call, tool_cats, synced, fs_write)
            if not _action_applies(rule, call, tool_cats, synced=synced, fs_write=fs_write, ctx=c_ctx):
                continue
            code_tool = c_ctx["is_code"] if c_ctx is not None else _is_code_exec_tool(call.tool, tool_cats, synced)
            uncat_code = rule.require == "code_scan" and (not synced or not tool_cats) and _looks_like_code_exec(call)
            reasons: list[str] = []
            if rule.require != "none" or not (rule.budget or rule.path_prefixes or rule.host_allowlist):
                why = _unmet(
                    rule,
                    call,
                    session,
                    now,
                    registry=registry,
                    code_provenance=code_provenance,
                    live_mono=live_mono,
                    is_code_tool=(code_tool or uncat_code),
                )
                if why:
                    reasons.append(why)
            if rule.budget is not None:
                ledger = budget_ledger or BudgetLedger()
                why = ledger.check(call.session_id, rule, call, now)
                if why:
                    reasons.append(why)
            if rule.path_prefixes:
                if c_ctx is not None and c_ctx["is_code"]:
                    why = "code execution disallowed under path_prefixes"
                else:
                    if _is_read_path_rule(rule):
                        req_path = _tool_matches(rule.tool, call, tool_cats) or _is_file_read_tool(call.tool)
                    else:
                        req_path = c_ctx["is_fs"]
                    why = _check_path_prefixes(rule.path_prefixes, c_ctx["paths"], require_path=req_path)
                if why:
                    reasons.append(why)
            if rule.host_allowlist:
                if c_ctx is not None and c_ctx["is_code"]:
                    why = "code execution disallowed under host_allowlist"
                else:
                    why = _check_host_allowlist(rule.host_allowlist, c_ctx["eps"], cli_override=c_ctx["cli_override"])
                if why:
                    reasons.append(why)
            if reasons:
                matched.append(
                    RuleMatch(
                        law_id=rule.id,
                        rule_type="action",
                        verdict=rule.verdict,
                        nl=rule.nl,
                        reason=f"`{call.tool}`: {'; '.join(reasons)}",
                    )
                )
        elif isinstance(rule, DataRule):
            if (rule.categories and not (tool_cats & set(rule.categories))) or _hours_open(rule, now):
                continue
            cands: list[str] | None = None
            if window is not None and is_out and rule.scope != "logs" and hasattr(detector, "scan_texts"):
                if win_cands is None:
                    out_texts = extract_outbound_texts(call.args)
                    ext_texts = [*out_texts, call.target_agent] if call.target_agent else out_texts
                    win_cands = window.candidates(call.session_id, ext_texts, now.timestamp())
                cands = win_cands
            rule_match = _data_match(rule, call, detector, tool_dc, cands)
            if rule_match is not None:
                matched.append(rule_match)
    verdicts = {m.verdict for m in matched}
    outcome = "deny" if "deny" in verdicts else "escalate" if verdicts else "allow"
    return _build_decision(outcome, call, matched, now)


def evaluate_response(
    call: ToolCall,
    result: Any,
    rules: list[Rule],
    session: SessionState,
    detector,
    now: datetime | float | None = None,
    registry=None,
) -> Decision | None:
    """Post-call inspection of an upstream tool response against active data-access rules (fail-closed)."""
    now = _as_utc(now)
    if not result:
        return None
    payload = result if isinstance(result, dict) else {"result": result}
    tool_cats = registry.categories_for(call.tool) if registry is not None else set()
    matched: list[RuleMatch] = []
    for rule in rules:
        if not isinstance(rule, DataRule):
            continue
        in_resp_scope = rule.scope == "n/a" or (bool(rule.allowed_hours) and _in_scope(rule, call, tool_cats))
        if not in_resp_scope:
            continue
        if rule.categories and not (tool_cats & set(rule.categories)):
            continue
        if _hours_open(rule, now):
            continue
        findings = list(detector.scan(payload, entities=list(rule.entities), custom_value=rule.custom_value))
        if findings:
            ents_hit = ", ".join(sorted({f.entity for f in findings}))
            matched.append(
                RuleMatch(
                    law_id=rule.id,
                    rule_type="data",
                    verdict="deny",
                    nl=rule.nl,
                    findings=findings,
                    reason=f"protected data in response: {ents_hit}",
                )
            )
    return _build_decision("deny", call, matched, now) if matched else None
