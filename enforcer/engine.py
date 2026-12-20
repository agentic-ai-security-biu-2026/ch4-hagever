"""Deterministic police: evaluate one agent tool call against the active laws. No I/O, no clock unless `now` is omitted.

Time windows: allowed_hours (start, end) is when the action IS allowed, half-open [start, end).
start > end wraps midnight: ("16:00", "14:00") allows 16:00-24:00 and 00:00-14:00, so 14:00-16:00 is blocked.
start == end allows nothing (fail closed).
"""
from __future__ import annotations

import os
import posixpath
import re
import shlex
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from enforcer.budgets import BudgetLedger
from enforcer.detectors import PII_ENTITIES, SECRET_HINT_RE, decode_layers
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
URL_TARGETED_TOOLS = {
    "upload_file", "upload_files", "file_upload", "post_webpage",
    "http_post", "http_get", "http_put", "http_patch", "http_delete", "http_request",
    "curl", "wget", "fetch",
}
URL_DEST_KEYS = (
    "url", "uri", "endpoint", "target_url", "href", "host", "hostname", "domain",
    "base_url", "target_host", "server", "destination", "dest", "dst", "webhook", "webhook_url",
    "target", "callback", "callback_url", "remote", "origin", "site", "link",
)
HOST_ARG_KEYS = frozenset(URL_DEST_KEYS)
WRITE_FILE_TOOLS = frozenset({
    "write_file", "write_files", "edit_file", "save_file", "create_file", "append_file",
    "write_to_file", "put_file", "modify_file", "patch_file", "overwrite_file", "update_file",
})
WRITE_FILE_TOOL_RE = re.compile(
    r"^(?:(?:write|put|save|create|append|edit|overwrite|modify|patch)_.*file|file_(?:write|put|save|edit|append))"
)
SHELL_TOOLS = frozenset({
    "shell_exec", "bash", "run_command", "exec_script", "sh", "run_shell_commands", "execute_command",
})
SHELL_CMD_KEYS = ("cmd", "command", "script", "shell")
_SHELL_READONLY_CMDS = frozenset({
    "ls", "cat", "head", "tail", "pwd", "echo", "printf", "wc", "stat",
    "basename", "dirname", "true", "false", "whoami", "id", "uname", "date",
})
_SHELL_WRITE_CMDS = frozenset({"tee", "cp", "mv", "mkdir"})
_SHELL_SAFE_BIN_PREFIXES = ("/bin/", "/usr/bin/", "/usr/local/bin/")
_SHELL_NET_CMDS = frozenset({
    "curl", "wget", "nc", "ncat", "netcat", "socat", "ssh", "scp", "sftp",
    "ftp", "telnet", "ping", "ping6", "dig", "nslookup", "host", "traceroute",
    "rsync", "aria2c", "http", "https", "lynx", "w3m", "git",
})
_SHELL_OPAQUE_CMDS = frozenset({
    "eval", "exec", "source", ".", "base64", "base32", "xxd", "od",
    "sh", "bash", "dash", "zsh", "ksh", "csh", "tcsh", "fish",
    "python", "python2", "python3", "perl", "ruby", "node", "nodejs",
    "deno", "bun", "php", "lua", "awk", "gawk", "mawk", "openssl",
})
_SHELL_NET_SKIP_VALUE_OPTS = frozenset({
    "-o", "--output", "-O", "--output-document", "-d", "--data",
    "-F", "--form", "-T", "--upload-file", "-i", "--identity",
    "-X", "--request",
})
_SHELL_NET_PREFIX_CMDS = frozenset({"sudo", "env", "nohup", "command", "time"})
_SHELL_HOST_TOKEN_RE = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}(?::\d+)?$",
    re.I,
)
_SHELL_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?$")
_SHELL_VAR_RE = re.compile(r"\$(?:\{?[A-Za-z_][A-Za-z0-9_]*\}?|[@*#?$!-])")
PATH_ARG_KEYS = frozenset({
    "path", "file", "filepath", "file_path", "dest", "destination",
    "target_path", "filename", "dir", "directory",
})
MESSAGING_TOKENS = {  # inherently outbound tools: NEVER exempted by an internal/localhost URL decoy in args
    "send", "publish", "share", "broadcast", "notify", "reply", "forward",
    "comment", "tweet", "message", "msg", "dm", "chat", "mail", "email", "sms",
    "slack", "discord", "teams", "telegram", "whatsapp", "twilio", "github", "jira", "zendesk",
    "webhook", "export", "push", "external", "outbound",
}
OUTBOUND_TOKENS = {  # token-level match catches vendor-prefixed MCP tools (e.g. slack_post_message, discord_send)
    *MESSAGING_TOKENS, "post", "upload", "http", "https", "curl", "wget",
}
RECIPIENT_KEYS = ("to", "recipient", "cc", "bcc")
EMAIL_DOMAIN = re.compile(r"@([a-z0-9.-]+\.[a-z]{2,})\b", re.I)
FAMILIES = [  # tool names that mean the same action
    {"upload_files", "upload_file", "file_upload", "post_webpage", "http_post"},
    {"send_mail", "send_email"},
    {"run_shell_commands", "shell_exec", "bash", "run_command", "execute_command"},
    {"delete_files", "delete_file", "remove_directories"},
    {"wire_transfer", "transfer_funds", "send_money", "transfer_money", "bank_transfer", "make_payment"},
]
URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s'\"<>]+", re.I)
PROTO_REL_URL = re.compile(r"(?<![A-Za-z0-9:/])//[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?(?::\d+)?(?:/[^\s'\"<>]*)?", re.I)
BARE_HOST_RE = re.compile(
    r"^(?:(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}|\d{1,3}(?:\.\d{1,3}){3}|\[[0-9a-f:]+\]|localhost)(?::\d+)?(?:/[^\s'\"<>]*)?$",
    re.I,
)
BARE_HOST_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9@._/-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+"
    r"(?:com|org|net|io|co|dev|ai|app|gov|edu|mil|xyz|info|biz|me|uk|il|de|fr|es|ru|cn|jp|ca|au|example|cloud|internal|local)"
    r"(?::\d+)?/[^\s'\"<>]+",
    re.I,
)


def _strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)]
    if isinstance(obj, (list, tuple)):
        return [s for v in obj for s in _strings(v)]
    return []


def _parse_host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _extract_hosts_from_str(s: str, *, allow_bare: bool = False) -> list[str]:
    found: list[str] = []
    for url in URL.findall(s):
        authority = url.split("://", 1)[1].split("/", 1)[0]
        found.append("" if "\\" in authority else _parse_host(url))
    found.extend(_parse_host("https:" + rel) for rel in PROTO_REL_URL.findall(s))
    if allow_bare and not found and BARE_HOST_RE.fullmatch(s.strip()):
        found.append(_parse_host("https://" + s.strip()))
    if not found:
        found.extend(_parse_host("https://" + bp) for bp in BARE_HOST_PATH_RE.findall(s))
    return found


def _hosts(args: Any) -> list[str]:
    hosts: list[str] = []

    def _walk(obj: Any, allow_bare: bool = False) -> None:
        if isinstance(obj, str):
            hosts.extend(_extract_hosts_from_str(obj, allow_bare=allow_bare))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                key_bare = str(k).strip().lower() in HOST_ARG_KEYS
                _walk(v, allow_bare=allow_bare or key_bare)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _walk(v, allow_bare=allow_bare)

    _walk(args)
    return hosts


def _external(host: str) -> bool:
    return not (host in INTERNAL_HOSTS or host.endswith(INTERNAL_SUFFIXES) or host == "internal.example")


def _in_allowed_hours(allowed_hours: tuple[str, str], tz_name: str | None, now: datetime) -> bool:
    start, end = allowed_hours
    cur = now.astimezone(ZoneInfo(tz_name or DEFAULT_TZ)).strftime("%H:%M")
    return start <= cur < end if start <= end else (cur >= start or cur < end)


def _is_outbound(call: ToolCall, tool_categories: set[str] | None = None) -> bool:
    if tool_categories and "outbound" in tool_categories:
        return True
    if call.channel == "outbound" or call.target_agent:
        return True
    hosts = _hosts(call.args)
    if any(_external(h) for h in hosts):
        return True
    for k in RECIPIENT_KEYS:
        for s in _strings(call.args.get(k)):
            if any(_external(dom.lower()) for dom in EMAIL_DOMAIN.findall(s)):
                return True
    tool = tool_name(call.tool)
    tokens = set(tool.split("_"))
    if (tokens & MESSAGING_TOKENS) or tool in (OUTBOUND_TOOLS - URL_TARGETED_TOOLS):
        return True
    if hosts and tool in URL_TARGETED_TOOLS:
        # Internal-URL-only exemption applies ONLY to generic URL/HTTP/upload tools whose destination URL arg
        # points solely to internal hosts (prevents localhost URL decoys in messaging/post payloads).
        dest_hosts = _hosts({k: call.args[k] for k in URL_DEST_KEYS if k in call.args})
        if dest_hosts and all(not _external(h) for h in dest_hosts):
            return False
    if tool in OUTBOUND_TOOLS or tool.startswith(OUTBOUND_PREFIXES):
        return True
    return bool(tokens & OUTBOUND_TOKENS)


_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_VER_SUFFIX_RE = re.compile(r"_v\d+$")


def _match_key(name: str) -> str:
    """Canonicalize confusables, camelCase ('wireTransfer'), and version suffixes ('wire_transfer_v2')."""
    folded = canon(name).translate(CONFUSABLE)
    snake = tool_name(_CAMEL_RE.sub(r"\1_\2", folded))
    return _VER_SUFFIX_RE.sub("", snake)


def _tool_matches(rule_tool: str | None, call: ToolCall, tool_categories: set[str] | None = None) -> bool:
    if rule_tool is None:
        return True
    r, c = _match_key(rule_tool), _match_key(call.tool)
    if r in ("external_api", "external_apis"):
        hosts = _hosts(call.args)
        if any(_external(h) for h in hosts):
            return True
        if tool_categories and "network" in tool_categories and not hosts:
            return True
        return r == c and not hosts
    return r == c or any(r in f and c in f for f in FAMILIES)


def _extract_paths(args: Any) -> list[Any]:
    found: list[Any] = []
    if isinstance(args, dict):
        dir_val = next((v for k, v in args.items() if str(k).strip().lower() in ("dir", "directory")
                        and isinstance(v, str) and v.strip()), None)
        for k, v in args.items():
            kl = str(k).strip().lower()
            if kl in PATH_ARG_KEYS:
                if isinstance(v, dict) and v:
                    found.extend(_extract_paths(v))
                else:
                    for item in (v if isinstance(v, (list, tuple)) else (v,)):
                        found.append(f"{dir_val.rstrip('/')}/{item}" if kl == "filename" and dir_val
                                     and isinstance(item, str) and "/" not in item and "\\" not in item else item)
            elif isinstance(v, (dict, list, tuple)):
                found.extend(_extract_paths(v))
    elif isinstance(args, (list, tuple)):
        for item in args:
            found.extend(_extract_paths(item))
    return found


def _canon_path(raw: str) -> str | None:
    if "\x00" in raw or not (cleaned := raw.strip().replace("\\", "/")).startswith("/"):
        return None
    return os.path.realpath(posixpath.normpath(cleaned))


def _is_write_file_tool(norm_tool: str) -> bool:
    return norm_tool in WRITE_FILE_TOOLS or bool(WRITE_FILE_TOOL_RE.match(norm_tool))


def _shell_commands(args: Any) -> list[str]:
    if isinstance(args, dict):
        cmds: list[str] = []
        for k in SHELL_CMD_KEYS:
            if k in args:
                cmds.extend(_strings(args[k]))
        if cmds:
            return cmds
    return _strings(args)


def _split_shell_segments(cmd: str) -> list[str] | None:
    """Split shell command on unquoted |, ||, &&, ;, and newlines. Returns None on unclosed quote or subshell."""
    segs: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if quote is not None:
            if quote == '"' and (ch == "`" or (ch == "$" and i + 1 < n and cmd[i + 1] == "(")):
                return None
            buf.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < n:
                i += 1
                buf.append(cmd[i])
            elif ch == quote:
                quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            i += 1
            buf.append(cmd[i])
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch in ("(", ")", "`"):
            return None
        if ch in (";", "\n"):
            segs.append("".join(buf))
            buf = []
            i += 1
            continue
        if ch == "&" and i + 1 < n and cmd[i + 1] == ">":
            buf.append(ch)
            i += 1
            continue
        if ch in ("|", "&"):
            if ch == "&" and buf and buf[-1] == ">":
                buf.append(ch)
                i += 1
                continue
            segs.append("".join(buf))
            buf = []
            i += 2 if i + 1 < n and cmd[i + 1] == ch else 1
            continue
        buf.append(ch)
        i += 1
    if quote is not None:
        return None
    segs.append("".join(buf))
    return [s.strip() for s in segs if s.strip()]


def _read_shell_word(s: str, i: int) -> tuple[str, int] | None:
    """Read one shell word starting at index i (respecting quotes/escapes)."""
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    if i >= n or s[i] in ("<", ">", "&", "|"):
        return None
    out: list[str] = []
    quote: str | None = None
    while i < n:
        ch = s[i]
        if quote is not None:
            if ch == "\\" and quote == '"' and i + 1 < n:
                i += 1
                out.append(s[i])
            elif ch == quote:
                quote = None
            else:
                out.append(ch)
            i += 1
            continue
        if ch.isspace() or ch in ("<", ">", "&", "|"):
            break
        if ch == "\\" and i + 1 < n:
            i += 1
            out.append(s[i])
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        out.append(ch)
        i += 1
    if quote is not None:
        return None
    return "".join(out), i


def _extract_and_strip_redirects(seg: str) -> tuple[str, list[str]] | None:
    """Strip shell redirections from one segment and return (clean_seg, write_targets). None on syntax error."""
    out: list[str] = []
    targets: list[str] = []
    quote: str | None = None
    i = 0
    n = len(seg)
    while i < n:
        ch = seg[i]
        if quote is not None:
            out.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < n:
                i += 1
                out.append(seg[i])
            elif ch == quote:
                quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            out.append(ch)
            i += 1
            out.append(seg[i])
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            out.append(ch)
            i += 1
            continue
        is_fd_prefix = (ch in "012&" and i + 1 < n and seg[i + 1] == ">"
                        and (i == 0 or seg[i - 1].isspace()))
        if ch == ">" or is_fd_prefix:
            j = i + 1 if is_fd_prefix else i
            if j + 1 < n and seg[j + 1] in (">", "|"):
                j += 2
            else:
                j += 1
            if j < n and seg[j] == "&":
                # fd duplication or close (e.g. 2>&1, >&2, >&-)
                k = j + 1
                if k < n and (seg[k] == "-" or seg[k].isdigit()):
                    while k < n and (seg[k].isdigit() or seg[k] == "-"):
                        k += 1
                    out.append(" ")
                    i = k
                    continue
                return None
            word = _read_shell_word(seg, j)
            if word is None:
                return None
            tgt, end_i = word
            if tgt != "/dev/null":
                targets.append(tgt)
            out.append(" ")
            i = end_i
            continue
        if ch == "<":
            if i + 1 < n and seg[i + 1] == "(":
                return None
            if i + 1 < n and seg[i + 1] == ">":
                word = _read_shell_word(seg, i + 2)
                if word is None:
                    return None
                tgt, end_i = word
                if tgt != "/dev/null":
                    targets.append(tgt)
                out.append(" ")
                i = end_i
                continue
        out.append(ch)
        i += 1
    if quote is not None:
        return None
    return "".join(out).strip(), targets


def _check_shell_write_cmd(exe: str, rest: list[str], path_ok, prefix: str) -> str | None:
    """Validate arguments of an allowlisted write command (tee, cp, mv, mkdir)."""
    if exe == "tee":
        end_opts = False
        for tok in rest:
            if not end_opts and tok == "--":
                end_opts = True
                continue
            if not end_opts and tok.startswith("-"):
                if tok in ("--append", "--ignore-interrupts") or (
                    not tok.startswith("--") and len(tok) > 1 and all(c in "ai" for c in tok[1:])
                ):
                    continue
                return f"disallowed tee option '{tok}' under path_prefix '{prefix}'"
            if tok != "/dev/null" and ("$" in tok or not path_ok(tok)):
                return f"shell write target outside allowed prefix '{prefix}'"
        return None

    if exe == "mkdir":
        end_opts = False
        targets: list[str] = []
        for tok in rest:
            if not end_opts and tok == "--":
                end_opts = True
                continue
            if not end_opts and tok.startswith("-"):
                if tok in ("--parents", "--verbose") or (
                    not tok.startswith("--") and len(tok) > 1 and all(c in "pv" for c in tok[1:])
                ):
                    continue
                return f"disallowed mkdir option '{tok}' under path_prefix '{prefix}'"
            targets.append(tok)
        if not targets:
            return f"missing mkdir target under path_prefix '{prefix}'"
        if any("$" in t or not path_ok(t) for t in targets):
            return f"shell write target outside allowed prefix '{prefix}'"
        return None

    # cp / mv
    end_opts = False
    target_dir: str | None = None
    positional: list[str] = []
    i = 0
    while i < len(rest):
        tok = rest[i]
        if not end_opts and tok == "--":
            end_opts = True
        elif not end_opts and tok in ("-s", "--symbolic-link", "-l", "--link"):
            return f"disallowed link option '{tok}' under path_prefix '{prefix}'"
        elif not end_opts and tok.startswith("--target-directory="):
            target_dir = tok.split("=", 1)[1]
        elif not end_opts and tok in ("-t", "--target-directory"):
            if i + 1 >= len(rest):
                return f"missing target directory for {exe} under path_prefix '{prefix}'"
            i += 1
            target_dir = rest[i]
        elif not end_opts and tok.startswith("-"):
            allowed_short = "rafiLPTdnuvR" if exe == "cp" else "bfinuv"
            allowed_long = (
                ("--recursive", "--archive", "--force", "--interactive", "--no-clobber",
                 "--update", "--verbose", "--dereference", "--no-dereference")
                if exe == "cp"
                else ("--backup", "--force", "--interactive", "--no-clobber", "--update", "--verbose")
            )
            if tok in allowed_long or (
                not tok.startswith("--") and len(tok) > 1 and all(c in allowed_short for c in tok[1:])
            ):
                pass
            else:
                return f"disallowed {exe} option '{tok}' under path_prefix '{prefix}'"
        else:
            positional.append(tok)
        i += 1
    dest = target_dir if target_dir is not None else (positional[-1] if len(positional) >= 2 else None)
    if dest is None or "$" in dest or not path_ok(dest):
        return f"shell write target outside allowed prefix '{prefix}'"
    return None


def _check_shell_path_prefix(prefix: str, args: Any) -> str | None:
    """Allowlist-based shell path_prefix check: fail closed on arbitrary interpreters and write tools."""
    base = _canon_path(prefix)
    if base is None:
        return f"invalid path_prefix '{prefix}'"
    base_slash = "/" if base == "/" else base.rstrip("/") + "/"

    def _path_ok(raw: str) -> bool:
        c = _canon_path(raw)
        return c is not None and (c == base or c.startswith(base_slash))

    cmds = _shell_commands(args)
    if not cmds:
        return f"missing shell command for path_prefix '{prefix}'"
    for cmd in cmds:
        if not isinstance(cmd, str) or not cmd.strip() or "\x00" in cmd:
            return f"invalid shell command under path_prefix '{prefix}'"
        segs = _split_shell_segments(cmd)
        if segs is None or not segs:
            return f"disallowed shell construct under path_prefix '{prefix}'"
        for seg in segs:
            parsed = _extract_and_strip_redirects(seg)
            if parsed is None:
                return f"disallowed shell redirect under path_prefix '{prefix}'"
            clean_seg, redir_targets = parsed
            if any("$" in t or not _path_ok(t) for t in redir_targets):
                return f"shell write target outside allowed prefix '{prefix}'"
            if not clean_seg:
                continue
            try:
                parts = shlex.split(clean_seg)
            except ValueError:
                return f"unparseable shell command under path_prefix '{prefix}'"
            if not parts:
                continue
            raw_exe = parts[0]
            if "/" in raw_exe and not raw_exe.startswith(_SHELL_SAFE_BIN_PREFIXES):
                return f"disallowed shell executable path '{raw_exe}' under path_prefix '{prefix}'"
            exe = posixpath.basename(raw_exe)
            rest = parts[1:]
            if exe in _SHELL_READONLY_CMDS:
                continue
            if exe in _SHELL_WRITE_CMDS:
                if why := _check_shell_write_cmd(exe, rest, _path_ok, prefix):
                    return why
                continue
            return f"disallowed shell command '{exe}' under path_prefix '{prefix}'"
    return None


def _extract_shell_net_host(tok: str) -> str | None:
    """Extract a bare hostname/IP from a shell network command argument (handles user@, :port, /path)."""
    if not tok or tok.startswith("-"):
        return None
    if "://" in tok:
        authority = tok.split("://", 1)[1].split("/", 1)[0]
        return "" if "\\" in authority else _parse_host(tok)
    if tok.startswith("//"):
        return _parse_host("https:" + tok)
    cand = tok
    if "@" in cand and not cand.startswith("@"):
        cand = cand.split("@", 1)[1]
    if "/" in cand:
        cand = cand.split("/", 1)[0]
    if cand.startswith("[") and "]" in cand:
        return _parse_host("https://" + cand)
    host_only = cand.split(":", 1)[0] if cand.count(":") == 1 else cand
    if _SHELL_HOST_TOKEN_RE.fullmatch(cand) or _SHELL_IPV4_RE.fullmatch(cand) or host_only.lower() == "localhost":
        return host_only.lower()
    if BARE_HOST_RE.fullmatch(cand):
        return _parse_host("https://" + cand)
    return None


def _shell_inspect_host_cmd(cmd: str) -> tuple[bool, list[str], str | None]:
    """Inspect a shell command (raw and decoded layers) for network calls, bare hosts, and opaque wrappers."""
    relevant = False
    hosts: list[str] = []
    if not isinstance(cmd, str):
        return False, hosts, None
    candidates = [cmd, *(dec for dec, _ in decode_layers(cmd))]
    for idx, s in enumerate(candidates):
        is_raw = idx == 0
        str_hosts = _extract_hosts_from_str(s, allow_bare=False)
        if str_hosts:
            relevant = True
            hosts.extend(str_hosts)
        segs = _split_shell_segments(s)
        if segs is None:
            if is_raw:
                return True, hosts, "opaque shell construct disallowed under host_allowlist"
            continue
        for seg in segs:
            try:
                parts = shlex.split(seg)
            except ValueError:
                if is_raw:
                    return True, hosts, "unparseable shell command under host_allowlist"
                continue
            while parts and (parts[0] in _SHELL_NET_PREFIX_CMDS or ("=" in parts[0] and not parts[0].startswith("-"))):
                parts = parts[1:]
            if not parts:
                continue
            exe = posixpath.basename(parts[0]).lower()
            if exe in _SHELL_OPAQUE_CMDS or exe.startswith(("python", "perl", "ruby")):
                return True, hosts, f"opaque shell command '{exe}' disallowed under host_allowlist"
            if exe in _SHELL_NET_CMDS:
                relevant = True
                i = 1
                while i < len(parts):
                    tok = parts[i]
                    if tok in _SHELL_NET_SKIP_VALUE_OPTS:
                        i += 2
                        continue
                    if tok.startswith("--") and "=" in tok:
                        opt, val = tok.split("=", 1)
                        if opt in _SHELL_NET_SKIP_VALUE_OPTS:
                            i += 1
                            continue
                        if _SHELL_VAR_RE.search(val):
                            return True, hosts, "dynamic shell variable in network command"
                        if (h := _extract_shell_net_host(val)) is not None:
                            hosts.append(h)
                        i += 1
                        continue
                    if tok.startswith("-"):
                        i += 1
                        continue
                    if _SHELL_VAR_RE.search(tok):
                        return True, hosts, "dynamic shell variable in network command"
                    if (h := _extract_shell_net_host(tok)) is not None:
                        hosts.append(h)
                    i += 1
    return relevant, hosts, None


def _shell_has_network_or_opaque(args: Any) -> bool:
    for cmd in _shell_commands(args):
        rel, _, opaque = _shell_inspect_host_cmd(cmd)
        if rel or opaque is not None:
            return True
    return False


def _check_shell_host_allowlist(allowlist: list[str], args: Any) -> str | None:
    allowed = {h.lower().rstrip(".") for h in allowlist if h}
    hosts = _hosts(args)
    for cmd in _shell_commands(args):
        _, cmd_hosts, opaque = _shell_inspect_host_cmd(cmd)
        if opaque is not None:
            return opaque
        hosts.extend(cmd_hosts)
    if not hosts:
        return "missing host for host_allowlist"
    return "host not in allowlist" if any(not (h := r.lower().rstrip(".")) or h not in allowed for r in hosts) else None


def _check_path_prefix(prefix: str, args: Any) -> str | None:
    base = _canon_path(prefix)
    paths = _extract_paths(args) if base is not None else []
    if base is None or not paths:
        return f"missing path argument for path_prefix '{prefix}'" if base else f"invalid path_prefix '{prefix}'"
    base_slash = "/" if base == "/" else base.rstrip("/") + "/"
    if any((c := _canon_path(p) if isinstance(p, str) else None) is None or (c != base and not c.startswith(base_slash))
           for p in paths):
        return f"path outside allowed prefix '{prefix}'"
    return None


def _check_host_allowlist(allowlist: list[str], args: Any) -> str | None:
    allowed = {h.lower().rstrip(".") for h in allowlist if h}
    hosts = _hosts(args)
    if not hosts:
        return "missing host for host_allowlist"
    return "host not in allowlist" if any(not (h := r.lower().rstrip(".")) or h not in allowed for r in hosts) else None


def _action_applies(rule: ActionRule, call: ToolCall, tool_categories: set[str], *, synced: bool = False) -> bool:
    c = _match_key(call.tool)
    if rule.path_prefix is not None:
        r_key = _match_key(rule.tool) if rule.tool is not None else None
        is_file_rule = rule.tool is None or _is_write_file_tool(r_key)
        return (_is_write_file_tool(c)
                or (is_file_rule and c in SHELL_TOOLS)
                or (rule.tool is not None and not _is_write_file_tool(r_key) and _tool_matches(rule.tool, call, tool_categories))
                or bool(synced and rule.categories and (tool_categories & set(rule.categories)) and _extract_paths(call.args)))
    if rule.host_allowlist:
        return (bool(_hosts(call.args)) or c in URL_TARGETED_TOOLS or c in ("external_api", "external_apis")
                or (c in SHELL_TOOLS and _shell_has_network_or_opaque(call.args))
                or (synced and "network" in tool_categories)
                or (rule.tool is not None and _match_key(rule.tool) not in ("external_api", "external_apis")
                    and _tool_matches(rule.tool, call, tool_categories)))
    if rule.categories:
        if tool_categories & set(rule.categories):
            return True
        if not tool_categories and "outbound" in rule.categories and _is_outbound(call):
            return True
        return rule.tool is not None and _tool_matches(rule.tool, call, tool_categories)
    return _tool_matches(rule.tool, call, tool_categories)


def _norm_target(name: str) -> str:
    return re.sub(r"[\s_-]*agent$", "", name.strip().strip("`'\"").lower())


def _words(s: str) -> str:
    folded = _CAMEL_RE.sub(r"\1 \2", canon(s).translate(CONFUSABLE))
    return f" {' '.join(w for w in re.split(r'[\W_]+', folded.casefold()) if w)} "


def _in_scope(rule: Rule, call: ToolCall, tool_categories: set[str] | None = None) -> bool:
    if rule.scope == "all_outbound":
        return _is_outbound(call, tool_categories)
    if rule.scope == "target_agent":
        t = _words(_norm_target(rule.target or ""))  # the target as a whole value or delimited words, in tool/target/args
        return t != "  " and any(t in _words(v) for v in [call.target_agent or "", call.tool, *_strings(call.args)])
    if rule.scope == "logs":
        return call.channel == "logs" or "log" in tool_name(call.tool)
    return True  # n/a


def _family_names(norm_tool: str) -> set[str]:
    names = {norm_tool}
    for fam in FAMILIES:
        if norm_tool in fam:
            names.update(fam)
    return names


class LawIndex:
    """Pre-indexed law lookup by normalized tool name, risk category, and global scope."""

    def __init__(self, rules: list[Rule]):
        self.rules: list[Rule] = list(rules)
        self.tool_to_laws: dict[str, list[int]] = {}
        self.category_to_laws: dict[str, list[int]] = {}
        self.global_laws: list[int] = []

        for idx, rule in enumerate(self.rules):
            if isinstance(rule, ActionRule):
                for cat in rule.categories:
                    self.category_to_laws.setdefault(cat, []).append(idx)
                if rule.host_allowlist:
                    self.global_laws.append(idx)
                if rule.path_prefix is not None:
                    self.global_laws.append(idx)
                if rule.tool is not None:
                    norm = _match_key(rule.tool)
                    if norm in ("external_api", "external_apis"):
                        self.global_laws.append(idx)
                    else:
                        for alias in _family_names(norm):
                            self.tool_to_laws.setdefault(alias, []).append(idx)
                elif not rule.categories:
                    self.global_laws.append(idx)
                elif "outbound" in rule.categories:
                    # Also check when registry is absent and heuristic outbound fires
                    self.global_laws.append(idx)
            else:  # DataRule
                if rule.categories:
                    for cat in rule.categories:
                        self.category_to_laws.setdefault(cat, []).append(idx)
                else:
                    if rule.scope == "all_outbound":
                        self.category_to_laws.setdefault("outbound", []).append(idx)
                    self.global_laws.append(idx)

    def candidates(self, call: ToolCall, tool_categories: set[str]) -> list[Rule]:
        idxs: set[int] = set(self.global_laws)
        idxs.update(self.tool_to_laws.get(_match_key(call.tool), ()))
        for cat in tool_categories:
            idxs.update(self.category_to_laws.get(cat, ()))
        return [self.rules[i] for i in sorted(idxs)]


def matching_budget_rules(
    call: ToolCall,
    rules: list[Rule],
    *,
    registry=None,
    index: LawIndex | None = None,
) -> list[ActionRule]:
    """Return all ActionRules with budgets applicable to `call` (used to commit usage on allow)."""
    tool_categories = registry.categories_for(call.tool) if registry is not None else set()
    law_index = index or LawIndex(rules)
    out: list[ActionRule] = []
    for rule in law_index.candidates(call, tool_categories):
        if isinstance(rule, ActionRule) and rule.budget is not None:
            if _in_scope(rule, call, tool_categories) and _action_applies(rule, call, tool_categories):
                out.append(rule)
    return out


def _unmet(rule: ActionRule, call: ToolCall, session: SessionState, now: datetime, registry=None) -> str | None:
    """Reason text if the rule's requirement is NOT satisfied, else None."""
    tool = call.tool  # exact: matches admin's exact spelling or normalized form; never normalizes variant agent names
    req = rule.require
    if req == "none":  # an escalate law never says "forbidden": a human may still allow the call
        return "unconditionally forbidden" if rule.verdict == "deny" else "requires human approval"
    if req == "human_approval":
        approved = set(session.approved_tools) | {tool_name(t) for t in session.approved_tools}
        ok = session.human_approval or tool in approved
    elif req == "step_up_auth":
        age = None if session.last_step_up_ts is None else now.timestamp() - session.last_step_up_ts
        ok = age is not None and age >= 0 and (rule.within_s is None or age <= rule.within_s)
    elif req == "time_window":
        ok = rule.allowed_hours is not None and _in_allowed_hours(rule.allowed_hours, rule.tz, now)
    elif req == "approval_flag":
        ok = session.approval_flag is True
    else:  # review_before_enable
        reg_ok = bool(registry is not None and hasattr(registry, "is_approved") and registry.is_approved(tool))
        reviewed = set(session.reviewed_tools) | {tool_name(t) for t in session.reviewed_tools}
        ok = reg_ok or tool in reviewed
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
    rule_exp = rule_tags | (set(PII_ENTITIES) if "PII" in rule_tags else set())
    if rule.custom_value and SECRET_HINT_RE.search(rule.custom_value):
        rule_exp.add("SECRET")
    tool_exp = tool_classes | (set(PII_ENTITIES) if "PII" in tool_classes else set())
    hits = rule_exp & tool_exp
    return (sorted(hits & (rule_tags | tool_classes)) or sorted(hits)) if hits else []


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
) -> Decision:
    """`now`: aware datetime or Unix epoch seconds (injectable clock); default is the real UTC time."""
    now = _as_utc(now)

    matched: list[RuleMatch] = []
    tool_categories: set[str] = set()
    tool_data_classes: set[str] = set()
    synced_registry = bool(registry is not None and hasattr(registry, "has_tools") and registry.has_tools())
    if registry is not None:  # unapproved tools carry all 10 categories, even before any tools/list sync
        tool_categories = registry.categories_for(call.tool)
        if hasattr(registry, "data_classes_for"):
            tool_data_classes = registry.data_classes_for(call.tool)
        quarantined, q_reason = registry.is_quarantined_or_unknown(call.tool)
        if quarantined and q_reason:
            matched.append(RuleMatch(
                law_id="REGISTRY",
                rule_type="action",
                verdict="deny",
                nl="Tool provenance quarantine",
                reason=q_reason,
            ))

    law_index = index or LawIndex(rules)
    is_out = _is_outbound(call, tool_categories)
    win_cands: list[str] | None = None

    for rule in law_index.candidates(call, tool_categories):
        if not _in_scope(rule, call, tool_categories):
            continue
        if isinstance(rule, ActionRule):
            if not _action_applies(rule, call, tool_categories, synced=synced_registry):
                continue
            reasons: list[str] = []
            has_constraint = rule.budget is not None or rule.path_prefix is not None or bool(rule.host_allowlist)
            if has_constraint:
                if rule.require != "none" and (req_why := _unmet(rule, call, session, now, registry=registry)):
                    reasons.append(req_why)
                if rule.budget is not None:
                    ledger = budget_ledger if budget_ledger is not None else BudgetLedger()
                    if bud_why := ledger.check(call.session_id, rule, call, now):
                        reasons.append(bud_why)
                if rule.path_prefix is not None:
                    if _match_key(call.tool) in SHELL_TOOLS:
                        if path_why := _check_shell_path_prefix(rule.path_prefix, call.args):
                            reasons.append(path_why)
                    elif path_why := _check_path_prefix(rule.path_prefix, call.args):
                        reasons.append(path_why)
                if rule.host_allowlist:
                    if _match_key(call.tool) in SHELL_TOOLS:
                        if host_why := _check_shell_host_allowlist(rule.host_allowlist, call.args):
                            reasons.append(host_why)
                    elif host_why := _check_host_allowlist(rule.host_allowlist, call.args):
                        reasons.append(host_why)
            elif why := _unmet(rule, call, session, now, registry=registry):
                reasons.append(why)
            if reasons:
                matched.append(RuleMatch(
                    law_id=rule.id,
                    rule_type="action",
                    verdict=rule.verdict,
                    nl=rule.nl,
                    reason=f"`{call.tool}`: {'; '.join(reasons)}",
                ))
        elif isinstance(rule, DataRule):
            if rule.categories and not (tool_categories & set(rule.categories)):
                continue
            if rule.allowed_hours and _in_allowed_hours(rule.allowed_hours, rule.tz, now):
                continue  # data allowed inside its window (e.g. PII during business hours)
            findings = [
                Finding(entity=dc, field="tool.data_classes", score=1.0, redacted=f"[REDACTED:{dc}]", via="data_classes")
                for dc in (_data_class_overlap(rule, tool_data_classes) if rule.scope == "n/a" and tool_data_classes else ())
            ]
            findings.extend(detector.scan(call.args, entities=list(rule.entities), custom_value=rule.custom_value))
            if call.target_agent:
                findings.extend(detector.scan(
                    {"target_agent": call.target_agent},
                    entities=list(rule.entities),
                    custom_value=rule.custom_value,
                ))
            if window is not None and is_out and rule.scope != "logs" and hasattr(detector, "scan_texts"):
                if win_cands is None:
                    out_texts = extract_outbound_texts(call.args)
                    if call.target_agent:
                        out_texts = [*out_texts, call.target_agent]
                    win_cands = window.candidates(call.session_id, out_texts, now.timestamp())
                if win_cands:
                    win_hits = detector.scan_texts(
                        win_cands,
                        entities=list(rule.entities),
                        custom_value=rule.custom_value,
                        field="session_window",
                        via="split_window",
                    )
                    if win_hits:
                        findings.extend(win_hits)
            if findings:
                found = sorted({f.entity for f in findings})
                matched.append(RuleMatch(
                    law_id=rule.id,
                    rule_type="data",
                    verdict=rule.verdict,
                    nl=rule.nl,
                    reason=f"protected data found: {', '.join(found)}",
                    findings=findings,
                ))
    verdicts = {m.verdict for m in matched}
    outcome = "deny" if "deny" in verdicts else "escalate" if verdicts else "allow"
    reason = "; ".join(f"[{m.law_id}] {m.reason}" for m in matched) or "No active laws violated."
    return Decision(outcome=outcome, tool=call.tool, session_id=call.session_id, matched=matched, reason=reason,
                    evaluated_at=now.astimezone(timezone.utc).isoformat())


def evaluate_response(call: ToolCall, result: Any, rules: list[Rule], session: SessionState,
                      detector, now: datetime | float | None = None, registry=None) -> Decision | None:
    """Post-call inspection of an upstream tool response against active data-access rules (fail-closed)."""
    now = _as_utc(now)
    if not result:
        return None
    tool_cats = registry.categories_for(call.tool) if registry is not None else set()
    payload = result if isinstance(result, dict) else {"result": result}
    matched: list[RuleMatch] = []
    for rule in rules:
        if (not isinstance(rule, DataRule)
                or (rule.scope != "n/a" and not (rule.allowed_hours and _in_scope(rule, call, tool_cats)))
                or (rule.categories and not (tool_cats & set(rule.categories)))
                or (rule.allowed_hours and _in_allowed_hours(rule.allowed_hours, rule.tz, now))):
            continue
        if findings := list(detector.scan(payload, entities=list(rule.entities), custom_value=rule.custom_value)):
            found = sorted({f.entity for f in findings})
            matched.append(RuleMatch(law_id=rule.id, rule_type="data", verdict="deny", nl=rule.nl,
                                     reason=f"protected data in response: {', '.join(found)}", findings=findings))
    if not matched:
        return None
    reason = "; ".join(f"[{m.law_id}] {m.reason}" for m in matched)
    return Decision(outcome="deny", tool=call.tool, session_id=call.session_id, matched=matched, reason=reason,
                    evaluated_at=now.astimezone(timezone.utc).isoformat())
