"""What the name of a tool or of an argument says.

A tool server chooses these names, so a name may add a check. It lifts one only when every word in it is harmless.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

from enforcer.detectors import compile_patterns, load_tables
from parser.lang_router import _CONFUSABLE as CONFUSABLE
from parser.normalize import canon, tool_name

_T = load_tables("engine")
_FS = {k: frozenset(v) for k, v in _T["frozensets"].items()}
_RX = compile_patterns(_T["patterns"])
FAMILIES: list[set[str]] = [set(f) for f in _T["families"]]
EXTERNAL_APIS = ("external_api", "external_apis")

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_ALLCAPS_NET_RE = re.compile(r"([A-Z]{2,})(URL|URI|HOST)$")
_PLURAL_RE = re.compile(r"(?<=ss|sh|ch)es$|(?<=x)es$|(?<=[a-z]{2}[^s])s$")

# `open` and `load` are not here: a tool with such a name may also write.
_READ_VERBS = frozenset({
    "read", "list", "get", "search", "find", "show", "view", "describe", "lookup", "inspect", "count",
    "cat", "head", "tail", "ls", "dir", "stat", "tree",
})
# The things that readers read, and small words between them. A word that can also be an action is left out.
_READ_NOUNS = _FS["_PURE_READ_TOKENS"] | {
    "accounts", "all", "allowed", "api", "article", "articles", "attachment", "attachments", "balances", "bank", "by",
    "code", "config", "contacts", "content", "contents", "customers", "data", "details", "directories", "directory",
    "document", "documents", "entries", "events", "faq", "filesystem", "folder", "folders", "for", "from", "fs",
    "history", "id", "image", "images", "in", "invoice", "invoices", "item", "items", "kb", "knowledge", "mcp",
    "media", "metadata", "metrics", "multiple", "name", "names", "of", "order", "orders", "page", "pages", "path",
    "paths", "policies", "policy", "product", "products", "report", "reports", "resource", "resources", "row",
    "rows", "schema", "sizes", "source", "statement", "statements", "summary", "table", "tables", "template",
    "templates", "text", "ticket", "tickets", "transaction", "transactions", "web", "wiki", "with",
}
_ACTION_FIRST = frozenset({"log", "record", "note", "mail", "message", "email", "order", "image", "report"})
_READ_FILE_VERBS = frozenset({"read", "open", "load", "view", "cat", "head", "tail", "ls", "dir", "stat"})
_FILE_READERS = frozenset({"cat", "head", "tail", "ls", "dir", "stat"})
_READ_FILE_TARGETS = frozenset({"file", "files", "dir", "directory", "disk", "fs", "path"})
_FS_PAIR_VERBS = _FS["_FS_WRITE_TOKENS"] | {
    "put", "save", "create", "dump", "overwrite", "append", "cp", "mv", "copy", "move",
}
_URL_KEYS = frozenset({
    "url", "uri", "href", "endpoint", "host", "hostname", "domain", "webhook", "server", "base_url", "target_url",
    "remote_url", "api_url",
})
_URL_KEY_SUFFIXES = ("_url", "_uri", "_host", "_hostname", "_endpoint", "_domain", "_webhook")
_DESTINATION_WORDS = frozenset({
    "dest", "destination", "dst", "export", "into", "out", "outdir", "outfile", "output", "save", "write",
})


_PLACE_WORDS = frozenset({
    "dest", "destination", "dir", "directory", "dst", "file", "filename", "filepath", "folder", "into", "outdir",
    "outfile", "path",
})


def norm_key(key: str) -> str:
    """Write an argument name in snake case: transferAmount and TransferAmount are transfer_amount."""
    snake = _ALLCAPS_NET_RE.sub(r"\1_\2", _ACRONYM_RE.sub(r"\1_\2", key.strip()))
    return _CAMEL_RE.sub(r"\1_\2", snake).lower()


def match_key(name: str) -> str:
    """Fold spelling variants of one tool name together, without its version."""
    folded = _CAMEL_RE.sub(r"\1_\2", canon(name).translate(CONFUSABLE))
    return _RX["_VER_SUFFIX_RE"].sub("", tool_name(folded))


def name_words(name: str) -> list[str]:
    return [word for word in re.split(r"[\W_]+", match_key(name)) if word]


def tool_tokens(name: str) -> set[str]:
    return set(name_words(name))


def is_reader(name: str) -> bool:
    """True when the name says that the tool reads, and no word in it says or hides anything else."""
    words = name_words(name)
    return (
        bool(_READ_VERBS.intersection(words)) and words[0] not in _ACTION_FIRST
        and _READ_VERBS | _READ_NOUNS >= set(words)
    )


def may_read_files(name: str) -> bool:
    """True when a law about reading must look at the tool. The other words in the name do not matter."""
    starts_as_reader = name_words(name)[:1] in (["read"], ["list"], ["get"], ["search"])
    return starts_as_reader or is_file_read_tool(name) or is_reader(name)


def is_file_read_tool(name: str) -> bool:
    words = tool_tokens(name)
    return bool(words & _READ_FILE_VERBS) and (bool(words & _READ_FILE_TARGETS) or words <= _FILE_READERS)


def is_pure_read_tool(name: str) -> bool:
    """The reading test for the tool that a law names. parser/export_openshell.py must give the same answer."""
    words = {word for word in match_key(name).split("_") if word}
    return bool(words) and words <= _FS["_PURE_READ_TOKENS"] and not words & _FS["_WRITE_EXEC_TOKENS"]


def is_write_file_tool(name: str) -> bool:
    key = match_key(name)
    return key in _FS["WRITE_FILE_TOOLS"] or bool(_RX["WRITE_FILE_TOOL_RE"].match(key))


def is_fs_write_tool(name: str) -> bool:
    """True when the name alone says that the tool changes files."""
    words = tool_tokens(name)
    if is_write_file_tool(name) or words & _FS["_FS_WRITE_TOKENS"]:
        return True
    return bool(words & _FS_PAIR_VERBS and words & _FS["_FS_TARGET_TOKENS"])


def is_url_key(key: str) -> bool:
    """True for an argument that can hold only a host or a URL. `address` or `target` may hold ordinary text."""
    norm = norm_key(key)
    return norm in _URL_KEYS or norm.endswith(_URL_KEY_SUFFIXES)


def is_destination_key(key: str) -> bool:
    """True for an argument that names a place to write to, also in a tool that otherwise only reads."""
    words = norm_key(key).split("_")
    return bool(_DESTINATION_WORDS.intersection(words)) and words[-1] not in {"format", "type", "mode"}


def names_a_place(key: str) -> bool:
    """True when the last word of a destination argument says that it holds a path: `output_file`, `save_to`."""
    words = [re.sub(r"\d+$", "", word) for word in norm_key(key).split("_")]
    head = words[-1].removesuffix("s")
    in_place = head in _PLACE_WORDS or (head == "name" and bool(_PLACE_WORDS.intersection(words)))
    return in_place or words[-2:] in (["save", "to"], ["write", "to"])


def _stems(name: str) -> list[str]:
    snake = _CAMEL_RE.sub(r"\1_\2", _ACRONYM_RE.sub(r"\1_\2", canon(name).translate(CONFUSABLE)))
    words = [re.sub(r"(?<=[a-z]{3})\d+$", "", word) for word in re.split(r"[\W_]+", snake.lower()) if word]
    return [_PLURAL_RE.sub("", word) for word in words]


def law_tools_in_name(name: str, law_tools: Iterable[str]) -> list[str]:
    """Return the law tools whose words stand next to each other in `name`: bankWireTransfer has wire_transfer.

    Such a tool may be the one that the law means, so a person must say so. Names that the engine already treats as
    the tool of the law are left out.
    """
    words, key = _stems(name), match_key(name)
    runs = {"".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, len(words) + 1)}
    hits: list[str] = []
    for law_tool in sorted({tool.strip() for tool in law_tools if tool and tool.strip()}):
        law_key = match_key(law_tool)
        same = {law_key}.union(*(family for family in FAMILIES if law_key in family))
        if key not in same and law_key not in EXTERNAL_APIS and any("".join(_stems(tool)) in runs for tool in same):
            hits.append(law_tool)
    return hits
