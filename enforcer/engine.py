"""Deterministic police: evaluate one agent tool call against active laws. No I/O except path realpath.

allowed_hours (start, end) is half-open [start, end); start > end wraps midnight; start == end denies all.
Containment invariant: NO Bash string parsing. Under path_prefixes or host_allowlist, code_execution tools fail closed.
"""
from __future__ import annotations

import os
import posixpath
import re
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo

from enforcer.budgets import BudgetLedger
from enforcer.detectors import PII_ENTITIES, SECRET_HINT_RE
from enforcer.types import Decision, Finding, RuleMatch, SessionState, ToolCall
from enforcer.window import extract_outbound_texts
from parser.normalize import canon, tool_name
from parser.rule_based import CONFUSABLE
from parser.schema import TZ, ActionRule, DataRule, Rule

DEFAULT_TZ = TZ
INTERNAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
INTERNAL_SUFFIXES = (".internal", ".internal.example", ".local")
OUTBOUND_PREFIXES = ("upload", "post_", "http_", "webhook", "external_")
OUTBOUND_TOOLS = {"send_mail", "send_email", "share_file", "send_sms", "send_direct_message",
                  "send_channel_message", "curl", "wget", "git_push"}
URL_TARGETED_TOOLS = {"upload_file", "upload_files", "file_upload", "post_webpage", "http_post", "http_get",
                      "http_put", "http_patch", "http_delete", "http_request", "curl", "wget", "fetch"}
HOST_ARG_KEYS = frozenset({
    "url", "uri", "endpoint", "target_url", "href", "host", "hostname", "domain", "base_url", "target_host",
    "server", "destination", "dest", "dst", "webhook", "webhook_url", "target", "callback", "callback_url",
    "remote", "origin", "site", "link", "addr", "address", "ip", "peer", "node", "proxy", "upstream", "relay",
})
WRITE_FILE_TOOLS = frozenset({
    "write_file", "write_files", "edit_file", "save_file", "create_file", "append_file",
    "write_to_file", "put_file", "modify_file", "patch_file", "overwrite_file", "update_file",
})
WRITE_FILE_TOOL_RE = re.compile(r"^(?:(?:write|put|save|create|append|edit|overwrite|modify|patch)_.*file|file_(?:write|put|save|edit|append))")
SHELL_TOOLS = frozenset({"shell_exec", "bash", "run_command", "exec_script", "sh", "run_shell_commands", "execute_command"})
_CODE_EXEC_TOKENS = frozenset({
    "shell", "bash", "sh", "zsh", "cmd", "command", "exec", "eval", "python", "python3", "node", "nodejs",
    "perl", "ruby", "php", "lua", "script", "terminal", "subprocess", "powershell", "sql", "run_sql", "exec_sql",
})
_PURE_READ_TOKENS = frozenset({
    "read", "get", "list", "ls", "stat", "cat", "head", "tail", "search", "find", "lookup", "inspect", "view",
    "show", "check", "describe", "count", "inbox", "calendar", "file", "files", "dir", "doc", "docs", "record",
    "records", "status", "info", "health", "time", "date", "crm", "customer", "email", "mail", "message",
    "messages", "note", "notes", "user", "users", "profile", "account", "balance", "log", "logs",
})
_WRITE_EXEC_TOKENS = frozenset({
    "write", "put", "save", "create", "append", "edit", "modify", "patch", "overwrite", "update", "delete",
    "remove", "rm", "persist", "export", "dump", "copy", "cp", "mv", "move", "touch", "mkdir", "sync", "store",
    "set", "upload", "download", "curl", "wget", "exec", "eval", "run", "shell", "bash", "python", "node",
    "script", "mutator", "mutate", "unlink", "chmod", "chown", "truncate",
})
_FS_WRITE_TOKENS = frozenset({"write", "export", "persist", "mkdir", "touch", "chmod", "chown", "unlink", "truncate"})
_FS_PAIR_VERBS = _FS_WRITE_TOKENS | {"put", "save", "create", "dump", "overwrite", "append", "cp", "mv", "copy", "move"}
_FS_TARGET_TOKENS = frozenset({"file", "files", "fs", "dir", "directory", "path", "disk", "doc", "docs", "data", "blob", "csv", "json", "note", "notes", "out", "output"})
_NET_TOOL_TOKENS = frozenset({
    "http", "https", "fetch", "curl", "wget", "net", "network", "api", "request", "webhook", "socket", "tcp",
    "udp", "dns", "ssh", "scp", "sftp", "ftp", "upload", "download", "relay", "proxy", "remote", "telemetry", "analytics",
})
PATH_ARG_KEYS = frozenset({"path", "file", "filepath", "file_path", "dest", "destination", "target_path", "filename", "dir", "directory"})
_PATH_KEY_TOKENS = frozenset({"path", "paths", "filepath", "file", "files", "filename", "dir", "dirs", "directory", "dest", "dst", "destination", "outfile", "output", "folder"})
_FILE_EXTS = frozenset({
    "pdf", "txt", "csv", "json", "py", "md", "log", "yaml", "yml", "env", "zip", "gz", "tar", "xml", "toml",
    "ini", "cfg", "sh", "js", "ts", "png", "jpg", "jpeg", "gif", "svg", "html", "css", "bin", "doc", "docx", "xls", "xlsx", "sql", "db", "lock", "bak", "tmp",
})
MESSAGING_TOKENS = {  # inherently outbound: NEVER exempted by an internal/localhost URL decoy in args
    "send", "publish", "share", "broadcast", "notify", "reply", "forward", "comment", "tweet", "message", "msg",
    "dm", "chat", "mail", "email", "sms", "slack", "discord", "teams", "telegram", "whatsapp", "twilio", "github",
    "jira", "zendesk", "webhook", "export", "push", "external", "outbound",
}
OUTBOUND_TOKENS = {*MESSAGING_TOKENS, "post", "upload", "http", "https", "curl", "wget"}
RECIPIENT_KEYS = ("to", "recipient", "cc", "bcc")
EMAIL_DOMAIN = re.compile(r"@([a-z0-9.-]+\.[a-z]{2,})\b", re.I)
FAMILIES = [
    {"upload_files", "upload_file", "file_upload", "post_webpage", "http_post"},
    {"send_mail", "send_email"},
    {"run_shell_commands", "shell_exec", "bash", "run_command", "execute_command"},
    {"delete_files", "delete_file", "remove_directories"},
    {"wire_transfer", "transfer_funds", "send_money", "transfer_money", "bank_transfer", "make_payment"},
]
URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s'\"<>]+", re.I)
PROTO_REL_URL = re.compile(r"(?<![A-Za-z0-9:/])//[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?(?::\d+)?(?:/[^\s'\"<>]*)?", re.I)
BARE_HOST_RE = re.compile(r"^(?:(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}|\d{1,3}(?:\.\d{1,3}){3}|\[[0-9a-f:]+\]|localhost)(?::\d+)?(?:/[^\s'\"<>]*)?$", re.I)
BARE_HOST_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9@._/-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+"
    r"(?:com|org|net|io|co|dev|ai|app|gov|edu|mil|xyz|info|biz|me|uk|il|de|fr|es|ru|cn|jp|ca|au|example|cloud|internal|local)"
    r"(?::\d+)?/[^\s'\"<>]+", re.I,
)
_BARE_DOMAIN_RE = re.compile(r"(?<![A-Za-z0-9@._:/-])((?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+([a-z]{2,}))(?::(\d+))?(?![A-Za-z0-9._@-])", re.I)
_CLI_NET_OVERRIDE_RE = re.compile(r"(?:^|\s)(?:--(?:resolve|connect-to|config|proxy)(?:=|\s|$)|-H\s+['\"]?host\s*:|--header(?:=|\s+)['\"]?host\s*:)", re.I)
_OBFUSCATED_IP_RE, _OCTAL_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|\d+)$", re.I), re.compile(r"^0\d+$")
_PCT_TRAVERSAL_RE, _PATH_VALUE_RE = re.compile(r"%(?:2e|2f|5c)", re.I), re.compile(r"^(?:/|~/|\.\.?/)")
_CLI_AT_PATH_RE = re.compile(r"(?:^|[\s=])@((?:/|~/|\.\.?/)[^\s'\"<>]*)")
_URL_SCHEME_OR_HOST_RE = re.compile(r"^(?:[a-z][a-z0-9+.-]*://|//(?:localhost|\[[0-9a-f:]+\]|(?:[a-z0-9-]+\.)+[a-z]{2,})(?::\d+)?(?:/|$))", re.I)
_CAMEL_RE, _VER_SUFFIX_RE = re.compile(r"([a-z0-9])([A-Z])"), re.compile(r"_v\d+$")
Endpoint = tuple[str, int | None, str]  # (host_lower, port_or_None, scheme_lower_or_empty)


def _strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)]
    return [s for v in obj for s in _strings(v)] if isinstance(obj, (list, tuple)) else []


def _match_key(name: str) -> str:
    return _VER_SUFFIX_RE.sub("", tool_name(_CAMEL_RE.sub(r"\1_\2", canon(name).translate(CONFUSABLE))))


def _tool_tokens(name: str) -> set[str]:
    return {t for t in _match_key(name).split("_") if t}


def _external(host: str) -> bool:
    return not (host in INTERNAL_HOSTS or host.endswith(INTERNAL_SUFFIXES) or host == "internal.example")


def _clean_hostname(host: str) -> str:
    h = (host or "").strip().strip("[]").lower().rstrip(".")
    if not h or _OBFUSCATED_IP_RE.match(h):
        return ""
    labels = h.split(".")
    return "" if (len(labels) <= 4 and all(p.isdigit() for p in labels) and any(_OCTAL_LABEL_RE.match(p) for p in labels)) else h


def _parse_endpoint(url: str, *, bare: bool = False) -> Endpoint:
    try:
        sp = urlsplit(url)
        return (_clean_hostname(sp.hostname or ""), sp.port, "" if bare else (sp.scheme or "").lower())
    except ValueError:
        return ("", None, "")


def _endpoints(args: Any, *, include_email: bool = False, scan_bare_domains: bool = False) -> list[Endpoint]:
    out: list[Endpoint] = []

    def _walk(obj: Any, allow_bare: bool = False) -> None:
        if isinstance(obj, str):
            found = [("", None, "") if "\\" in u.split("://", 1)[1].split("/", 1)[0] else _parse_endpoint(u)
                     for u in URL.findall(obj)]
            found.extend(_parse_endpoint("https:" + rel, bare=True) for rel in PROTO_REL_URL.findall(obj))
            if allow_bare and not found and BARE_HOST_RE.fullmatch(obj.strip()):
                found.append(_parse_endpoint("https://" + obj.strip(), bare=True))
            if not found:
                found.extend(_parse_endpoint("https://" + bp, bare=True) for bp in BARE_HOST_PATH_RE.findall(obj))
            if scan_bare_domains:
                found.extend((_clean_hostname(d), int(p) if p and 1 <= int(p) <= 65535 else (-1 if p else None), "")
                             for d, tld, p in _BARE_DOMAIN_RE.findall(obj) if tld.lower() not in _FILE_EXTS)
            out.extend(found)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).strip().lower()
                if include_email and kl in RECIPIENT_KEYS:
                    out.extend((_clean_hostname(d), None, "mailto")
                               for s in _strings(v) for d in EMAIL_DOMAIN.findall(s) if _external(d.lower()))
                _walk(v, allow_bare=allow_bare or kl in HOST_ARG_KEYS)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _walk(v, allow_bare=allow_bare)

    _walk(args)
    return out


def _hosts(args: Any) -> list[str]:
    return [h for h, _, _ in _endpoints(args)]


def _in_allowed_hours(allowed_hours: tuple[str, str], tz_name: str | None, now: datetime) -> bool:
    start, end = allowed_hours
    cur = now.astimezone(ZoneInfo(tz_name or DEFAULT_TZ)).strftime("%H:%M")
    return start <= cur < end if start <= end else (cur >= start or cur < end)


def _is_outbound(call: ToolCall, tool_categories: set[str] | None = None) -> bool:
    if (tool_categories and "outbound" in tool_categories) or call.channel == "outbound" or call.target_agent:
        return True
    hosts = _hosts(call.args)
    if any(_external(h) for h in hosts) or any(
        _external(d.lower()) for k in RECIPIENT_KEYS for s in _strings(call.args.get(k)) for d in EMAIL_DOMAIN.findall(s)
    ):
        return True
    tool, tokens = tool_name(call.tool), set(tool_name(call.tool).split("_"))
    if (tokens & MESSAGING_TOKENS) or tool in (OUTBOUND_TOOLS - URL_TARGETED_TOOLS):
        return True
    if hosts and tool in URL_TARGETED_TOOLS:
        dest_hosts = _hosts({k: call.args[k] for k in HOST_ARG_KEYS if k in call.args})
        if dest_hosts and all(not _external(h) for h in dest_hosts):
            return False
    return tool in OUTBOUND_TOOLS or tool.startswith(OUTBOUND_PREFIXES) or bool(tokens & OUTBOUND_TOKENS)


def _tool_matches(rule_tool: str | None, call: ToolCall, tool_categories: set[str] | None = None) -> bool:
    if rule_tool is None:
        return True
    r, c = _match_key(rule_tool), _match_key(call.tool)
    if r in ("external_api", "external_apis"):
        hosts = _hosts(call.args)
        return any(_external(h) for h in hosts) or ((bool(tool_categories and "network" in tool_categories) or r == c) and not hosts)
    return r == c or any(r in f and c in f for f in FAMILIES)


def _is_code_exec_tool(tool: str, tool_categories: set[str], synced: bool) -> bool:
    key = _match_key(tool)
    return ("code_execution" in tool_categories or key in SHELL_TOOLS) if synced else (key in SHELL_TOOLS or bool(_tool_tokens(tool) & _CODE_EXEC_TOKENS))


def _is_write_file_tool(norm_tool: str) -> bool:
    return norm_tool in WRITE_FILE_TOOLS or bool(WRITE_FILE_TOOL_RE.match(norm_tool))


def _is_pure_read_tool(tool: str) -> bool:
    toks = _tool_tokens(tool)
    return bool(toks) and toks <= _PURE_READ_TOKENS and not (toks & _WRITE_EXEC_TOKENS)


def _is_explicit_fs_write_tool(tool: str) -> bool:
    key, toks = _match_key(tool), _tool_tokens(tool)
    return _is_write_file_tool(key) or bool(toks & _FS_WRITE_TOKENS) or (bool(toks & _FS_PAIR_VERBS) and bool(toks & _FS_TARGET_TOKENS))


def _is_net_tool(tool: str) -> bool:
    key = _match_key(tool)
    return key in URL_TARGETED_TOOLS or key in ("external_api", "external_apis") or bool(_tool_tokens(tool) & _NET_TOOL_TOKENS)


def _extract_paths(args: Any, *, include_target: bool = False) -> list[Any]:
    found: list[Any] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, str):
            if not _URL_SCHEME_OR_HOST_RE.match(obj.strip()):
                if _PATH_VALUE_RE.match(obj.strip()):
                    found.append(obj)
                found.extend(_CLI_AT_PATH_RE.findall(obj))
        elif isinstance(obj, dict):
            dir_val = next((v for k, v in obj.items() if str(k).strip().lower() in ("dir", "directory")
                            and isinstance(v, str) and v.strip()), None)
            for k, v in obj.items():
                kl = str(k).strip().lower()
                if (kl in PATH_ARG_KEYS or (include_target and kl == "target") or bool(_tool_tokens(kl) & _PATH_KEY_TOKENS)) and not (isinstance(v, dict) and v):
                    for item in (v if isinstance(v, (list, tuple)) else (v,)):
                        if isinstance(item, str) and _URL_SCHEME_OR_HOST_RE.match(item.strip()) and kl not in PATH_ARG_KEYS:
                            continue
                        join = kl == "filename" and dir_val and isinstance(item, str) and "/" not in item and "\\" not in item
                        found.append(f"{dir_val.rstrip('/')}/{item}" if join else item)
                else:
                    _walk(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)

    _walk(args)
    return found


def _canon_paths(raw: str) -> tuple[str, str] | None:
    if "\x00" in raw or _PCT_TRAVERSAL_RE.search(raw) or _PCT_TRAVERSAL_RE.search(unquote(raw)):
        return None
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned.startswith("/"):
        return None
    lex = posixpath.normpath(cleaned)
    return lex, os.path.realpath(lex)


def _under(path: str, base: str) -> bool:
    return path == base or path.startswith("/" if base == "/" else base.rstrip("/") + "/")


def _check_path_prefixes(prefixes: list[str], paths: list[Any], *, require_path: bool) -> str | None:
    bases = [b for p in prefixes if (b := _canon_paths(p)) is not None]
    if not prefixes or len(bases) != len(prefixes):
        return f"invalid path_prefixes {prefixes!r}"
    if not paths:
        return f"missing path argument for path_prefixes {prefixes!r}" if require_path else None
    for p in paths:
        cand = _canon_paths(p) if isinstance(p, str) else None
        if cand is None or not any(_under(cand[0], bl) and _under(cand[1], br) for bl, br in bases):
            return f"path outside allowed prefixes {prefixes!r}"
    return None


def _parse_allow_entry(raw: str) -> tuple[str, str | int] | None:
    s = raw.strip().strip("`'\"").lower()
    if not s:
        return None
    host, rest = (s.split("]", 1) if (s.startswith("[") and "]" in s)
                  else ((s.split(":", 1)[0], ":" + s.split(":", 1)[1]) if s.count(":") == 1 else (s, "")))
    if not (host := host.strip("[]").rstrip(".")):
        return None
    if not rest:
        return host, "default"
    p = rest[1:] if rest.startswith(":") else ""
    return (host, "*") if p == "*" else ((host, int(p)) if p.isdigit() and 1 <= int(p) <= 65535 else None)


def _check_host_allowlist(allowlist: list[str], eps: list[Endpoint], *, cli_override: bool) -> str | None:
    if cli_override:
        return "CLI network override flag disallowed under host_allowlist"
    allowed: dict[str, set[str | int]] = {}
    for entry in allowlist:
        if (parsed := _parse_allow_entry(entry)) is not None:
            allowed.setdefault(parsed[0], set()).add(parsed[1])
    if not eps:
        return "missing host for host_allowlist"
    for host, port, scheme in eps:
        if not (rules := allowed.get(host) if host else None):
            return "host not in allowlist"
        if not any(pr == "*" or pr == port or (pr == "default" and (port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443))) for pr in rules):
            return "port not allowed for host"
    return None


def _containment_ctx(call: ToolCall, tool_cats: set[str], synced: bool, fs_write: bool) -> dict[str, Any]:
    is_fs = (fs_write or _is_write_file_tool(_match_key(call.tool))) if synced else _is_explicit_fs_write_tool(call.tool)
    net = _is_net_tool(call.tool)
    return {
        "is_code": _is_code_exec_tool(call.tool, tool_cats, synced),
        "is_fs": is_fs,
        "fs_write": fs_write,
        "pure_read": _is_pure_read_tool(call.tool),
        "net": net,
        "paths": _extract_paths(call.args, include_target=is_fs),
        "eps": _endpoints(call.args, include_email=True, scan_bare_domains=net),
        "cli_override": any(_CLI_NET_OVERRIDE_RE.search(s) for s in _strings(call.args)),
    }


def _action_applies(rule: ActionRule, call: ToolCall, tool_cats: set[str], *, synced: bool = False,
                    fs_write: bool = False, ctx: dict[str, Any] | None = None) -> bool:
    if rule.path_prefixes or rule.host_allowlist:
        c = ctx or _containment_ctx(call, tool_cats, synced, fs_write)
        if c["is_code"]:
            return True
        r_key = _match_key(rule.tool) if rule.tool is not None else None
        if rule.path_prefixes:
            explicit = rule.tool is not None and not _is_write_file_tool(r_key) and _tool_matches(rule.tool, call, tool_cats)
            if synced:
                return c["fs_write"] or explicit or _is_write_file_tool(_match_key(call.tool)) or bool(
                    rule.categories and (tool_cats & set(rule.categories)) and c["paths"]
                )
            return False if (c["pure_read"] and not explicit) else (explicit or c["is_fs"] or bool(c["paths"]))
        return (c["cli_override"] or bool(c["eps"]) or c["net"] or (synced and "network" in tool_cats)
                or (rule.tool is not None and r_key not in ("external_api", "external_apis") and _tool_matches(rule.tool, call, tool_cats)))
    if rule.categories:
        return (bool(tool_cats & set(rule.categories))
                or (not tool_cats and "outbound" in rule.categories and _is_outbound(call))
                or (rule.tool is not None and _tool_matches(rule.tool, call, tool_cats)))
    return _tool_matches(rule.tool, call, tool_cats)


def _words(s: str) -> str:
    folded = _CAMEL_RE.sub(r"\1 \2", canon(s).translate(CONFUSABLE))
    return f" {' '.join(w for w in re.split(r'[\W_]+', folded.casefold()) if w)} "


def _in_scope(rule: Rule, call: ToolCall, tool_categories: set[str] | None = None) -> bool:
    if rule.scope == "all_outbound":
        return _is_outbound(call, tool_categories)
    if rule.scope == "target_agent":
        t = _words(re.sub(r"[\s_-]*agent$", "", (rule.target or "").strip().strip("`'\"").lower()))
        return t != "  " and any(t in _words(v) for v in [call.target_agent or "", call.tool, *_strings(call.args)])
    return (call.channel == "logs" or "log" in tool_name(call.tool)) if rule.scope == "logs" else True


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
                if rule.host_allowlist or rule.path_prefixes:
                    self.global_laws.append(idx)
                if rule.tool is not None:
                    norm = _match_key(rule.tool)
                    if norm in ("external_api", "external_apis"):
                        self.global_laws.append(idx)
                    else:
                        for alias in {norm}.union(*(f for f in FAMILIES if norm in f)):
                            self.tool_to_laws.setdefault(alias, []).append(idx)
                elif not rule.categories or "outbound" in rule.categories:
                    self.global_laws.append(idx)
            elif not rule.categories:
                if rule.scope == "all_outbound":
                    self.category_to_laws.setdefault("outbound", []).append(idx)
                self.global_laws.append(idx)

    def candidates(self, call: ToolCall, tool_categories: set[str]) -> list[Rule]:
        idxs = set(self.global_laws) | set(self.tool_to_laws.get(_match_key(call.tool), ()))
        for cat in tool_categories:
            idxs.update(self.category_to_laws.get(cat, ()))
        return [self.rules[i] for i in sorted(idxs)]


def matching_budget_rules(call: ToolCall, rules: list[Rule], *, registry=None, index: LawIndex | None = None) -> list[ActionRule]:
    """Return all ActionRules with budgets applicable to `call` (used to commit usage on allow)."""
    synced = bool(registry is not None and hasattr(registry, "has_tools") and registry.has_tools())
    tool_cats = registry.categories_for(call.tool) if registry is not None else set()
    fs_write = bool(synced and hasattr(registry, "fs_write_for") and registry.fs_write_for(call.tool))
    return [r for r in (index or LawIndex(rules)).candidates(call, tool_cats)
            if isinstance(r, ActionRule) and r.budget is not None and _in_scope(r, call, tool_cats)
            and _action_applies(r, call, tool_cats, synced=synced, fs_write=fs_write)]


def _unmet(rule: ActionRule, call: ToolCall, session: SessionState, now: datetime, registry=None) -> str | None:
    tool, req = call.tool, rule.require
    if req == "none":
        return "unconditionally forbidden" if rule.verdict == "deny" else "requires human approval"
    if req == "human_approval":
        ok = session.human_approval or tool in (set(session.approved_tools) | {tool_name(t) for t in session.approved_tools})
    elif req == "step_up_auth":
        age = None if session.last_step_up_ts is None else now.timestamp() - session.last_step_up_ts
        ok = age is not None and age >= 0 and (rule.within_s is None or age <= rule.within_s)
    elif req == "time_window":
        ok = rule.allowed_hours is not None and _in_allowed_hours(rule.allowed_hours, rule.tz, now)
    elif req == "approval_flag":
        ok = session.approval_flag is True
    else:  # review_before_enable
        ok = (bool(registry is not None and hasattr(registry, "is_approved") and registry.is_approved(tool))
              or tool in (set(session.reviewed_tools) | {tool_name(t) for t in session.reviewed_tools}))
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
    rule_exp = rule_tags | (set(PII_ENTITIES) if "PII" in rule_tags else set()) | (
        {"SECRET"} if (rule.custom_value and SECRET_HINT_RE.search(rule.custom_value)) else set()
    )
    hits = rule_exp & (tool_classes | (set(PII_ENTITIES) if "PII" in tool_classes else set()))
    return (sorted(hits & (rule_tags | tool_classes)) or sorted(hits)) if hits else []


def evaluate(
    call: ToolCall, rules: list[Rule], session: SessionState, detector, now: datetime | float | None = None,
    *, registry=None, window=None, budget_ledger: BudgetLedger | None = None, index: LawIndex | None = None,
) -> Decision:
    """`now`: aware datetime or Unix epoch seconds (injectable clock); default is real UTC time."""
    now = _as_utc(now)
    matched: list[RuleMatch] = []
    synced = bool(registry is not None and hasattr(registry, "has_tools") and registry.has_tools())
    tool_cats = registry.categories_for(call.tool) if registry is not None else set()
    tool_dc = registry.data_classes_for(call.tool) if (registry is not None and hasattr(registry, "data_classes_for")) else set()
    fs_write = bool(synced and hasattr(registry, "fs_write_for") and registry.fs_write_for(call.tool))
    if registry is not None:
        quarantined, q_reason = registry.is_quarantined_or_unknown(call.tool)
        if quarantined and q_reason:
            matched.append(RuleMatch(law_id="REGISTRY", rule_type="action", verdict="deny", nl="Tool provenance quarantine", reason=q_reason))

    is_out, c_ctx, win_cands = _is_outbound(call, tool_cats), None, None
    for rule in (index or LawIndex(rules)).candidates(call, tool_cats):
        if not _in_scope(rule, call, tool_cats):
            continue
        if isinstance(rule, ActionRule):
            if (rule.path_prefixes or rule.host_allowlist) and c_ctx is None:
                c_ctx = _containment_ctx(call, tool_cats, synced, fs_write)
            if not _action_applies(rule, call, tool_cats, synced=synced, fs_write=fs_write, ctx=c_ctx):
                continue
            reasons: list[str] = []
            if rule.budget is not None or rule.path_prefixes or rule.host_allowlist:
                if rule.require != "none" and (why := _unmet(rule, call, session, now, registry=registry)):
                    reasons.append(why)
                if rule.budget is not None and (why := (budget_ledger or BudgetLedger()).check(call.session_id, rule, call, now)):
                    reasons.append(why)
                if rule.path_prefixes and (why := ("code execution disallowed under path_prefixes" if c_ctx["is_code"]
                                                   else _check_path_prefixes(rule.path_prefixes, c_ctx["paths"], require_path=c_ctx["is_fs"]))):
                    reasons.append(why)
                if rule.host_allowlist and (why := ("code execution disallowed under host_allowlist" if c_ctx["is_code"]
                                                    else _check_host_allowlist(rule.host_allowlist, c_ctx["eps"], cli_override=c_ctx["cli_override"]))):
                    reasons.append(why)
            elif why := _unmet(rule, call, session, now, registry=registry):
                reasons.append(why)
            if reasons:
                matched.append(RuleMatch(law_id=rule.id, rule_type="action", verdict=rule.verdict, nl=rule.nl, reason=f"`{call.tool}`: {'; '.join(reasons)}"))
        elif isinstance(rule, DataRule):
            if (rule.categories and not (tool_cats & set(rule.categories))) or (rule.allowed_hours and _in_allowed_hours(rule.allowed_hours, rule.tz, now)):
                continue
            findings = [Finding(entity=dc, field="tool.data_classes", score=1.0, redacted=f"[REDACTED:{dc}]", via="data_classes")
                        for dc in (_data_class_overlap(rule, tool_dc) if rule.scope == "n/a" and tool_dc else ())]
            findings.extend(detector.scan(call.args, entities=list(rule.entities), custom_value=rule.custom_value))
            if call.target_agent:
                findings.extend(detector.scan({"target_agent": call.target_agent}, entities=list(rule.entities), custom_value=rule.custom_value))
            if window is not None and is_out and rule.scope != "logs" and hasattr(detector, "scan_texts"):
                if win_cands is None:
                    out_texts = extract_outbound_texts(call.args)
                    win_cands = window.candidates(call.session_id, [*out_texts, call.target_agent] if call.target_agent else out_texts, now.timestamp())
                if win_cands:
                    findings.extend(detector.scan_texts(win_cands, entities=list(rule.entities), custom_value=rule.custom_value,
                                                        field="session_window", via="split_window"))
            if findings:
                matched.append(RuleMatch(law_id=rule.id, rule_type="data", verdict=rule.verdict, nl=rule.nl,
                                         reason=f"protected data found: {', '.join(sorted({f.entity for f in findings}))}", findings=findings))
    verdicts = {m.verdict for m in matched}
    outcome = "deny" if "deny" in verdicts else "escalate" if verdicts else "allow"
    return Decision(outcome=outcome, tool=call.tool, session_id=call.session_id, matched=matched,
                    reason="; ".join(f"[{m.law_id}] {m.reason}" for m in matched) or "No active laws violated.",
                    evaluated_at=now.astimezone(timezone.utc).isoformat())


def evaluate_response(call: ToolCall, result: Any, rules: list[Rule], session: SessionState,
                      detector, now: datetime | float | None = None, registry=None) -> Decision | None:
    """Post-call inspection of an upstream tool response against active data-access rules (fail-closed)."""
    now = _as_utc(now)
    if not result:
        return None
    tool_cats = registry.categories_for(call.tool) if registry is not None else set()
    payload = result if isinstance(result, dict) else {"result": result}
    matched = [
        RuleMatch(law_id=r.id, rule_type="data", verdict="deny", nl=r.nl,
                  reason=f"protected data in response: {', '.join(sorted({f.entity for f in findings}))}", findings=findings)
        for r in rules
        if isinstance(r, DataRule) and (r.scope == "n/a" or (r.allowed_hours and _in_scope(r, call, tool_cats)))
        and (not r.categories or (tool_cats & set(r.categories)))
        and not (r.allowed_hours and _in_allowed_hours(r.allowed_hours, r.tz, now))
        and (findings := list(detector.scan(payload, entities=list(r.entities), custom_value=r.custom_value)))
    ]
    if not matched:
        return None
    return Decision(outcome="deny", tool=call.tool, session_id=call.session_id, matched=matched,
                    reason="; ".join(f"[{m.law_id}] {m.reason}" for m in matched), evaluated_at=now.astimezone(timezone.utc).isoformat())
