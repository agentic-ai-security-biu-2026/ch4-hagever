"""What a law text names: data types, secrets, paths, hosts, address ranges and controls, and the words around them.

rule_based.py proposes rules from these mentions, and conservation.py checks that the rules hold them.
"""
import bisect
import ipaddress
import re

from parser import normalize as N
from parser.lexicon import LEXICON, alternatives, compile_rx
from parser.schema import _norm_host_entry

I = re.IGNORECASE
_RESULT_PATTERNS, _CLAUSE_PATTERNS = LEXICON["result_patterns"], LEXICON["clause_patterns"]
CLAUSE_RX, RESULT_RX = compile_rx("clause_patterns"), compile_rx("result_patterns")

POSIX_PATH_RE = re.compile(_RESULT_PATTERNS["POSIX_PATH"])
UNSAFE_PATH_RE = re.compile(_RESULT_PATTERNS["UNSAFE_PATH"])
URL_HOST_RE = re.compile(_RESULT_PATTERNS["URL_HOST"], I)
DOMAIN_RE = re.compile(_RESULT_PATTERNS["DOMAIN"], I)
IPV4_RE = re.compile(_RESULT_PATTERNS["IPV4"])
IPV6_BRACKET_RE = re.compile(_CLAUSE_PATTERNS["IPV6_BRACKET"])
_LOCALHOST_RE = re.compile(
    r"(?<![A-Za-z0-9@._/*-])(localhost)"
    r"(?::((?:\*|[A-Za-z0-9_-]+)(?:[:.]+(?:\*|[A-Za-z0-9_-]+))*))?"
    r"(?![A-Za-z0-9_-]|\.[A-Za-z0-9])",
    I,
)
_CIDR_CAND_RE = re.compile(
    r"(?<![A-Za-z0-9_./:])"
    r"((?:\d{1,3}\.){3}\d{1,3}/\d{1,2}"
    r"|(?=[0-9a-fA-F:]{2,39}/)[0-9a-fA-F]{0,4}(?::[0-9a-fA-F]{0,4}){1,7}/\d{1,3})"
    r"(?![A-Za-z0-9_/]|[.-][A-Za-z0-9])"
)

ENTITY = [(label, re.compile("|".join(parts), I)) for label, parts in LEXICON["entity_patterns"].items()]
TOOL_NOUN = re.compile(_CLAUSE_PATTERNS["TOOL_NOUN"], I)
ADDRESS = re.compile(_CLAUSE_PATTERNS["ADDRESS"], I)
_SECRET_ASSET_RE = re.compile(_CLAUSE_PATTERNS["SECRET_ASSET"], I)

LOGS = re.compile(alternatives("log_words"), I)
REQ_PATTERNS: dict[str, str] = {k: "|".join(v) for k, v in LEXICON["requirement_patterns"].items()}
_REQ_CUES = tuple((k, re.compile(p, I)) for k, p in REQ_PATTERNS.items())
_REVIEW_CTX = re.compile(_RESULT_PATTERNS["REVIEW_CTX"], I)
_CODE_EXEC_BEFORE_RUN = re.compile(_RESULT_PATTERNS["CODE_EXEC_BEFORE_RUN"], I)

_ALLOW_CUE, _DENY_CUE = _CLAUSE_PATTERNS["ALLOW_CUE"], _CLAUSE_PATTERNS["DENY_CUE"]
_POLARITY_CUE_RE = re.compile(
    rf"(?<![\w])(?:(?P<allow>{_ALLOW_CUE})|(?P<deny>{_DENY_CUE}))(?![\w])",
    I,
)
_POL_CLAUSE_SEP_RE = re.compile(r"[;\n]|[.!?]\s+")
_POL_TAIL_SEP_RE = re.compile(r"[,;\n]|[.!?]\s+")
_IO_CLAUSE_SEP_RE = re.compile(r"[;؛.\n]")


def detect_entities(text: str) -> list[str]:
    """Return built-in PII entity labels deterministically matched in text."""
    ents = [label for label, pat in ENTITY if pat.search(text or "")]
    if ents == ["EMAIL_ADDRESS"] and TOOL_NOUN.search(text or "") and not ADDRESS.search(text or ""):
        return []
    return ents


def extract_secret_assets(text: str) -> list[str]:
    """Return non-PII secret asset nouns (e.g. 'API keys') mentioned in text."""
    return list(dict.fromkeys(m.group(1).strip() for m in _SECRET_ASSET_RE.finditer(text or "")))


class _PolarityIndex:
    """Linear-time index of clause boundaries and polarity cues for O(log n) offset lookups."""

    def __init__(self, text: str) -> None:
        self._bounds = [m.end() for m in _POL_CLAUSE_SEP_RE.finditer(text)]
        self._tail_bounds = [m.start() for m in _POL_TAIL_SEP_RE.finditer(text)]
        self._cues = [
            (m.start(), "allow" if m.group("allow") else "deny")
            for m in _POLARITY_CUE_RE.finditer(text)
        ]
        self._cue_pos = [pos for pos, _ in self._cues]
        self._trail_allow_pos = [m.start() for m in CLAUSE_RX["TRAIL_ALLOW"].finditer(text)]

    def at(self, pos: int) -> str:
        bi = bisect.bisect_right(self._bounds, pos)
        clause_start = self._bounds[bi - 1] if bi > 0 else 0
        ci = bisect.bisect_left(self._cue_pos, pos)
        if ci > 0 and self._cue_pos[ci - 1] >= clause_start:
            return self._cues[ci - 1][1]
        ti = bisect.bisect_left(self._tail_bounds, pos)
        tail_end = self._tail_bounds[ti] if ti < len(self._tail_bounds) else float("inf")
        ai = bisect.bisect_left(self._trail_allow_pos, pos)
        if ai < len(self._trail_allow_pos) and self._trail_allow_pos[ai] < tail_end:
            return "allow"
        return "neutral"


class _IoVerbIndex:
    """Linear-time index of clause boundaries and read/write IO verbs for O(log n) lookups."""

    def __init__(self, text: str) -> None:
        self._bounds = [m.end() for m in _IO_CLAUSE_SEP_RE.finditer(text)]
        self._verbs: list[tuple[int, bool, bool]] = []
        for m in CLAUSE_RX["PATH_IO_VERB"].finditer(text):
            gd = m.groupdict()
            is_r = bool(gd.get("r") or gd.get("rh") or gd.get("ra"))
            is_w = bool(gd.get("w") or gd.get("wh") or gd.get("wa"))
            self._verbs.append((m.start(), is_r, is_w))
        self._verb_pos = [pos for pos, _, _ in self._verbs]

    def _entry_at(self, pos: int) -> tuple[bool, bool]:
        bi = bisect.bisect_right(self._bounds, pos)
        clause_start = self._bounds[bi - 1] if bi > 0 else 0
        vi = bisect.bisect_left(self._verb_pos, pos)
        if vi > 0 and self._verb_pos[vi - 1] >= clause_start:
            return self._verbs[vi - 1][1], self._verbs[vi - 1][2]
        return False, False

    def is_read_governed(self, pos: int) -> bool:
        return self._entry_at(pos)[0]

    def is_write_governed(self, pos: int) -> bool:
        return self._entry_at(pos)[1]


def _parse_host_entry(raw: str) -> tuple[str, str | None]:
    s = raw.strip().rstrip(".,;:!?").strip("`'\"").lower()
    m = CLAUSE_RX["URL_HOST_PORT"].match(s) or CLAUSE_RX["BARE_HOST_PORT"].match(s)
    host = m.group(1).rstrip(".") if m else ""
    if not host:
        return "", (s if "[" in s else None)
    port = m.group(2)
    if not port and not host.startswith("["):
        return host, None
    if port and port != "*" and not (port.isdigit() and 1 <= int(port) <= 65535):
        return "", f"{host}:{port}"
    cand = f"{host}:{port if port == '*' else int(port)}" if port else host
    try:
        return _norm_host_entry(cand), None
    except ValueError:
        return "", cand


def _host_name(host: str) -> str:
    """A host without its port. The brackets of an IPv6 address have colons that belong to the address."""
    return host[:host.find("]") + 1] if host.startswith("[") else host.split(":", 1)[0]


def _with_port(m: re.Match[str]) -> str:
    """The host of a match (group 1), with its port (group 2) when the text gives one."""
    return f"{m.group(1)}:{m.group(2)}" if m.group(2) else m.group(1)


def _host_conflicts(a: str, d: str) -> bool:
    def _hp(e: str) -> tuple[str, str]:
        if e.startswith("["):
            idx = e.find("]")
            if idx >= 0:
                return e[:idx + 1], e[idx + 2:]
        return tuple(e.split(":", 1)) if ":" in e else (e, "")

    (ah, ap), (dh, dp) = _hp(a), _hp(d)
    return ah == dh and (ap == dp or not ap or not dp or "*" in (ap, dp))


def _valid_cidr_matches(masked: str) -> list[re.Match[str]]:
    out: list[re.Match[str]] = []
    for m in _CIDR_CAND_RE.finditer(masked):
        try:
            ipaddress.ip_network(m.group(1), strict=False)
            out.append(m)
        except ValueError:
            continue
    return out


def extract_cidr_mentions(text: str) -> list[str]:
    """Return valid IPv4/IPv6 CIDR ranges outside URLs in text."""
    return list(dict.fromkeys(m.group(1) for m in _valid_cidr_matches(URL_HOST_RE.sub(N._blank_match, text or ""))))


def _mask_valid_cidrs(masked: str) -> str:
    chars = list(masked)
    for m in _valid_cidr_matches(masked):
        chars[m.start(1):m.end(1)] = [" "] * (m.end(1) - m.start(1))
    return "".join(chars)


def _analyze_hosts(text: str) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return (allowed_valid, denied, invalid_ports, conflicts) using per-mention polarity."""
    allowed, denied, invalid = [], [], []
    mentions = [(m.start(), m.group(0)) for m in URL_HOST_RE.finditer(text)]
    masked = _mask_valid_cidrs(URL_HOST_RE.sub(N._blank_match, text))
    mentions += [(m.start(), _with_port(m)) for pat in (DOMAIN_RE, IPV4_RE, _LOCALHOST_RE)
                 for m in pat.finditer(masked)]
    mentions += [(m.start(), _with_port(m) + m.group(3).rstrip(".,;:!?")) for m in IPV6_BRACKET_RE.finditer(masked)]
    pol_idx = _PolarityIndex(text)
    for pos, raw in mentions:
        valid, bad = _parse_host_entry(raw)
        if bad:
            invalid.append(bad)
        elif valid:
            (denied if pol_idx.at(pos) == "deny" else allowed).append(valid)
    allowed_u, denied_u = sorted(set(allowed)), sorted(set(denied))
    conflicts = [h for h in allowed_u if any(_host_conflicts(h, d) for d in denied_u)]
    return [h for h in allowed_u if h not in conflicts], denied_u, list(dict.fromkeys(invalid)), conflicts
