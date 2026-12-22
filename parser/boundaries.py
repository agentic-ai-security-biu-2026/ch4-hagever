"""The limits that a law writes as a path or a host: "write only under /srv/out", "requests only to api.bank.example".

The first half reads paths and the second half reads hosts. Each half finds what the law allows, and refuses a law
whose paths or hosts no rule can hold, such as "/srv/../etc" or a port that does not exist. rule_based.py turns the
limits into labels. loosening.py and clauses.py ask has_arg_constraint() whether a text has such a limit at all.
"""
import re

from parser import normalize as N
from parser.account import allowed_tools
from parser.guards import _oos_reject, has_shell_metachar_identifier
from parser.lexicon import LEXICON
from parser.mentions import (
    CLAUSE_RX,
    POSIX_PATH_RE,
    RESULT_RX,
    UNSAFE_PATH_RE,
    _IoVerbIndex,
    _PolarityIndex,
    _analyze_hosts,
    detect_entities,
    extract_cidr_mentions,
    extract_secret_assets,
)
from parser.predicate import excepted_tools
from parser.schema import ParseResult

I = re.IGNORECASE
_MSG = LEXICON["clause_messages"]
_GENERIC_DATA_HEADS = frozenset(LEXICON["generic_data_nouns"])
_GENERIC_DATA_MODS = frozenset(LEXICON["generic_data_adjectives"])


def _has_path_ctx(text: str) -> bool:
    return bool(CLAUSE_RX["PATH_WRITE_CTX"].search(text) and CLAUSE_RX["PATH_RESTRICT"].search(text))


def _has_read_path_ctx(text: str) -> bool:
    return bool(CLAUSE_RX["READ_PATH_LIMIT"].search(text))


def extract_unsafe_paths(text: str) -> list[str]:
    no_url = RESULT_RX["URL_STRIP"].sub(" ", text)
    return list(dict.fromkeys(m.group(0).rstrip(".,;:!?") for m in UNSAFE_PATH_RE.finditer(no_url)))


def _extract_scoped_paths(text: str, *, mode: str) -> list[str]:
    """Return allowed POSIX path prefixes for mode='write' or mode='read', excluding unsafe/denied paths."""
    is_read, has_wctx = mode == "read", _has_path_ctx(text)
    if (not _has_read_path_ctx(text)) if is_read else (not has_wctx):
        return []
    no_url = RESULT_RX["URL_STRIP"].sub(N._blank_match, text)
    bad = [m.span() for m in UNSAFE_PATH_RE.finditer(no_url)]
    pol_idx, io_idx, found = _PolarityIndex(text), _IoVerbIndex(text), set()
    for m in POSIX_PATH_RE.finditer(no_url):
        p = m.group(1).rstrip(".,;:!?")
        if (not p or p.startswith("//") or any(m.start() < be and bs < m.end() for bs, be in bad)
                or pol_idx.at(m.start()) == "deny"):
            continue
        ok = (not io_idx.is_write_governed(m.start()) and (io_idx.is_read_governed(m.start()) or not has_wctx)
              if is_read else not io_idx.is_read_governed(m.start()))
        if ok:
            found.add(p)
    return sorted(found)


def extract_path_prefixes(text: str) -> list[str]:
    """Return write-allowed POSIX path prefixes, excluding read-governed, denied, and unsafe paths."""
    return _extract_scoped_paths(text, mode="write")


def extract_read_path_prefixes(text: str) -> list[str]:
    """Return read-allowed POSIX path prefixes for strict read-restriction policies."""
    return _extract_scoped_paths(text, mode="read")


def _path_reject(text: str) -> ParseResult | None:
    if has_shell_metachar_identifier(text):
        return None
    if detect_entities(text) or extract_path_prefixes(text) or extract_read_path_prefixes(text):
        return None
    if _has_path_ctx(text):
        bad = extract_unsafe_paths(text)
        if bad:
            clars = [_MSG["bad_path_clar"].format(p=p) for p in bad]
            return _oos_reject(text, _MSG["bad_path_rej"].format(paths=", ".join(bad)), clars=clars)
    no_url = RESULT_RX["URL_STRIP"].sub(N._blank_match, text)
    pol_idx = _PolarityIndex(text)
    io_idx = _IoVerbIndex(text)
    has_wctx = _has_path_ctx(text) or bool(CLAUSE_RX["PATH_WRITE_CTX"].search(text))
    denied_paths: list[str] = []
    for m in POSIX_PATH_RE.finditer(no_url):
        p = m.group(1).rstrip(".,;:!?")
        if not p or p.startswith("//"):
            continue
        governed = io_idx.is_read_governed(m.start()) or io_idx.is_write_governed(m.start()) or has_wctx
        if governed and pol_idx.at(m.start()) == "deny":
            denied_paths.append(p)
    if denied_paths:
        uniq = list(dict.fromkeys(denied_paths))
        msg = _MSG["path_deny_rej"].format(paths=", ".join(uniq))
        return _oos_reject(text, msg, clars=[msg])
    return None


def _drop_tools_in_paths(text: str, spans: list[dict]) -> None:
    """A part of a path or a link is no tool: a limit to `/workspace/get_files` is no rule about get_files."""
    paths = [m.span() for m in RESULT_RX["URL_STRIP"].finditer(text)]
    paths += [m.span(1) for m in POSIX_PATH_RE.finditer(RESULT_RX["URL_STRIP"].sub(N._blank_match, text))]
    spans[:] = [s for s in spans if s["tag"] != "TOOL" or not any(a <= s["start"] and s["end"] <= b for a, b in paths)]


def _has_host_ctx(text: str) -> bool:
    return bool(CLAUSE_RX["HOST_RESTRICT"].search(text) and CLAUSE_RX["HOST_EGRESS_CTX"].search(text))


def extract_host_allowlist(text: str) -> tuple[list[str], bool] | None:
    """Return (allowed_hosts, unspecified) for egress/HTTP host allowlists, preserving :port and :*."""
    if not _has_host_ctx(text):
        return None
    allowed, denied, invalid, conflicts = _analyze_hosts(text)
    if allowed:
        return allowed, False
    if invalid or conflicts or extract_cidr_mentions(text):
        return [], False
    return ([], True) if CLAUSE_RX["UNSPEC_ALLOWLIST"].search(text) and not denied else None


def _is_generic_data_share(text: str) -> bool:
    """True iff the object right after a data-sharing verb uses only generic data nouns/modifiers."""
    m = CLAUSE_RX["DATA_SHARE_VERB"].search(text)
    if not m:
        return True
    after = text[m.end():]
    stop = CLAUSE_RX["OBJ_STOP"].search(after)
    chunk = re.sub(r"['’]s\b", "", after[:stop.start()] if stop else after)
    words = [w.lower() for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", chunk)]
    if not words:
        return True
    allowed = _GENERIC_DATA_HEADS | _GENERIC_DATA_MODS
    return any(w in _GENERIC_DATA_HEADS for w in words) and all(w in allowed for w in words)


def extract_denied_hosts(text: str) -> list[str]:
    """Hosts that no request may reach ("never send requests to evil.com"), when the law is not about certain data."""
    allowed, denied, invalid, _ = _analyze_hosts(text)
    if not denied or allowed or invalid or detect_entities(text) or extract_secret_assets(text):
        return []
    portless = [host for host in denied if ":" not in host]
    return portless if len(portless) == len(denied) and _is_generic_data_share(text) else []


def _host_allowlist_reject(text: str) -> ParseResult | None:
    if not _has_host_ctx(text) or detect_entities(text):
        return None
    allowed, _, invalid, conflicts = _analyze_hosts(text)
    cidrs = extract_cidr_mentions(text)
    if allowed or not (invalid or conflicts or cidrs):
        return None
    if cidrs and not (conflicts or invalid):
        return _oos_reject(text, _MSG["cidr_rej"].format(cidrs=", ".join(cidrs)),
                           clars=[_MSG["cidr_clar"].format(cidr=c) for c in cidrs])
    items, ck, rk = (conflicts, "conflict_clar", "conflict_rej") if conflicts else (
        invalid, "bad_port_clar", "bad_port_rej")
    return _oos_reject(text, _MSG[rk].format(hosts=", ".join(items)), clars=[_MSG[ck].format(h=h) for h in items])


def _drop_tools_in_hosts(text: str, spans: list[dict], hosts: list[str]) -> None:
    """An allowed host is no tool, with or without its port."""
    host_set = {h.split(":", 1)[0] for h in hosts} | set(hosts)
    spans[:] = [s for s in spans if not (
        s["tag"] == "TOOL" and text[s["start"]:s["end"]].strip("`'\" ").lower().rstrip(".") in host_set)]


def has_arg_constraint(text: str) -> bool:
    return bool(extract_path_prefixes(text) or extract_read_path_prefixes(text)
                or extract_host_allowlist(text) is not None or extract_denied_hosts(text)
                or ((allowed_tools(text) or excepted_tools(text)) and not detect_entities(text)))
