"""Capability gate for agent code (GUIDE-3): which names Python source may use, and which calls carry code.

The gate accepts an allowlist of `module.symbol` pairs and closes the routes from there to anything else. It does not
predict memory or time: `enforcer/runner.py` runs the accepted source in a sandbox whose limits the kernel enforces.
"""
from __future__ import annotations

import ast
import builtins
import json
import re
import shlex
import unicodedata
from pathlib import Path
from typing import Any, NoReturn

MAX_SOURCE_BYTES = 65536

_DATA_DIR = Path(__file__).resolve().parent / "data"
_DATA: dict[str, Any] = json.loads((_DATA_DIR / "codescan_allowlist.json").read_text(encoding="utf-8"))
_TABLES: dict[str, Any] = json.loads((_DATA_DIR / "enforcer_tables.json").read_text(encoding="utf-8"))
_CODE_LIKE_RE = re.compile(_TABLES["engine"]["code_like_pattern"])

SAFE_PY_SYMBOLS = {module: frozenset(symbols) for module, symbols in _DATA["SAFE_PY_SYMBOLS"].items()}
FORBIDDEN_BUILTINS = frozenset(dir(builtins)) - frozenset(_DATA["SAFE_BUILTINS"])
FORBIDDEN_ATTRS = frozenset(_DATA["FORBIDDEN_ATTRS"])
_SAFE_METHODS = frozenset(_DATA["SAFE_METHODS"])
_FORMAT_PATH_RE = re.compile(r"\{[^{}:!]*[.\[]")  # a replacement field that reaches an attribute or an item

_SETS = {name: frozenset(values) for name, values in _DATA["frozensets"].items()}
PYTHON_EXEC_TOOLS, SHELL_EXEC_TOOLS = _SETS["PYTHON_EXEC_TOOLS"], _SETS["SHELL_EXEC_TOOLS"]
_PYTHON_TOOLS = PYTHON_EXEC_TOOLS | _SETS["_PYTHON_GENERIC_TOOLS"]
_ALWAYS_CODE_KEYS: tuple[str, ...] = tuple(_DATA["tuples"]["_ALWAYS_CODE_KEYS"])
_SHELL_CMD_KEYS: tuple[str, ...] = tuple(_DATA["tuples"]["_SHELL_CMD_KEYS"])
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^a-zA-Z]|$)|[A-Z]?[a-z]+|[0-9]+")


class CodeRejected(Exception):
    """The code or the call around it is refused. The message is a short reason without any agent text."""


def _reject(why: str, node: ast.AST) -> NoReturn:
    raise CodeRejected(f"code_scan_{why} (line {getattr(node, 'lineno', 0)})")


def _identifiers(node: ast.AST) -> list[str]:
    """Every name a syntax node reads, binds or passes. Python has already NFKC-normalized them."""
    if isinstance(node, ast.Constant):
        return []
    found: list[str] = []
    for field, value in ast.iter_fields(node):
        if field != "type_comment":
            found += [item for item in (value if isinstance(value, list) else [value]) if isinstance(item, str)]
    return found


def _imported_modules(nodes: list[ast.AST]) -> dict[str, str]:
    """Map each name bound to a module, after checking every import. One name can never mean two modules."""
    modules: dict[str, str] = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                known = alias.name in SAFE_PY_SYMBOLS
                if not known or modules.setdefault(alias.asname or alias.name, alias.name) != alias.name:
                    _reject("forbidden_import", node)
        elif isinstance(node, ast.ImportFrom):
            allowed = frozenset() if node.level else SAFE_PY_SYMBOLS.get(node.module or "", frozenset())
            if any(alias.name not in allowed for alias in node.names):
                _reject("forbidden_import", node)
    return modules


def _is_literal_format(node: ast.AST) -> bool:
    """True for a call such as `"{:.2f}".format(x)`, whose template is visible and reads no attribute or item."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format"):
        return False
    template = node.func.value
    is_text = isinstance(template, ast.Constant) and isinstance(template.value, str)
    return is_text and not _FORMAT_PATH_RE.search(template.value)


def _check_attribute(node: ast.Attribute, modules: dict[str, str], vetted: set[int]) -> None:
    if isinstance(node.value, ast.Name) and node.value.id in modules:
        if node.attr not in SAFE_PY_SYMBOLS[modules[node.value.id]] or not isinstance(node.ctx, ast.Load):
            _reject("forbidden_symbol", node)
        vetted.add(id(node.value))
    elif node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS:
        _reject("forbidden_attribute", node)
    elif node.attr == "format" and id(node) not in vetted:
        _reject("dynamic_format", node)


def _check_node(node: ast.AST, modules: dict[str, str], vetted: set[int]) -> None:
    """Check one node. `vetted` holds children that their parent, which is always visited first, has cleared."""
    if isinstance(node, ast.ClassDef):
        if node.keywords:
            _reject("metaclass", node)
        vetted.update(
            id(item) for item in node.body if isinstance(item, ast.FunctionDef) and item.name in _SAFE_METHODS
        )
    if _is_literal_format(node):
        vetted.add(id(node.func))
    if isinstance(node, ast.Attribute):
        _check_attribute(node, modules, vetted)
    if isinstance(node, ast.MatchClass):
        if any(name.startswith("_") or name in FORBIDDEN_ATTRS | {"format"} for name in node.kwd_attrs):
            _reject("forbidden_attribute", node)
    if id(node) not in vetted and any(name.startswith("__") and name != "__name__" for name in _identifiers(node)):
        _reject("dunder", node)
    if isinstance(node, ast.Name):
        if node.id in FORBIDDEN_BUILTINS:
            _reject("forbidden_builtin", node)
        if node.id in modules and id(node) not in vetted:
            _reject("module_as_value", node)


def _check_source(source: Any) -> None:
    if not isinstance(source, str):
        raise CodeRejected("code_scan_missing_code")
    try:
        size = len(source.encode())
        tree = ast.parse(source) if size <= MAX_SOURCE_BYTES else None
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise CodeRejected("code_scan_syntax_error") from None
    if tree is None:
        raise CodeRejected("code_scan_source_too_large")
    nodes = list(ast.walk(tree))
    modules = _imported_modules(nodes)
    vetted: set[int] = set()
    for node in nodes:
        _check_node(node, modules, vetted)


def scan_python_source(source: Any) -> tuple[bool, str]:
    """Return whether the source stays inside the allowlist, and a short reason."""
    try:
        _check_source(source)
    except CodeRejected as exc:
        return False, str(exc)
    return True, "code_scan_ok"


def _strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [text for value in obj.values() for text in _strings(value)]
    return [text for value in obj for text in _strings(value)] if isinstance(obj, (list, tuple)) else []


def looks_like_code_payload(args: Any) -> bool:
    return any(text.strip() and _CODE_LIKE_RE.search(text) for text in _strings(args))


def _is_unlisted_code_tool(tool: str, args: dict[str, Any]) -> bool:
    """True when a tool this gate cannot read still looks like it executes something."""
    tokens = {token.lower() for token in _CAMEL_SPLIT_RE.findall(unicodedata.normalize("NFKC", tool))}
    has_query = any(isinstance(key, str) and key.lower() in _SETS["_QUERY_KEYS"] for key in args)
    return (
        any(key in args for key in _ALWAYS_CODE_KEYS + _SHELL_CMD_KEYS)
        or bool(tokens & _SETS["_PURE_CODE_VERBS"])
        or (bool(tokens & _SETS["_OVERLOADED_RUN_VERBS"]) and (has_query or looks_like_code_payload(args)))
    )


def _inline_python(command: Any) -> str:
    """Take the source out of `python -c "<source>"`. No shell ever sees the command, so shell syntax has no effect."""
    try:
        argv = shlex.split(command) if isinstance(command, str) else []
    except ValueError:
        argv = []
    if len(argv) != 3 or argv[0] not in _SETS["_ALLOWED_PYTHON_BINS"] or argv[1] != "-c":
        raise CodeRejected("code_scan_unscannable_runtime")
    return argv[2]


def extract_source(tool: str, args: dict[str, Any], *, is_code_tool: bool = False) -> str | None:
    """Return the one Python program a call carries, or None when the call executes nothing.

    Raise CodeRejected for every call whose code cannot be named exactly: other languages, script files, unknown or
    look-alike argument names, two programs in one call.
    """
    name = tool.strip().lower()
    is_shell = name in SHELL_EXEC_TOOLS
    if not isinstance(args, dict):
        raise CodeRejected("code_scan_unscannable_runtime")
    if name not in _PYTHON_TOOLS and not is_shell:
        if is_code_tool or _is_unlisted_code_tool(tool, args):
            raise CodeRejected("code_scan_unscannable_runtime")
        return None
    languages = frozenset() if is_shell else _SETS["_LANGUAGE_KEYS"]
    payloads = frozenset(_SHELL_CMD_KEYS) | (frozenset() if is_shell else _SETS["_INLINE_CODE_KEYS"])
    if set(args) - payloads - languages - _SETS["_SAFE_META_KEYS"]:
        raise CodeRejected("code_scan_forbidden_arg")
    if any(str(args.get(key) or "python").strip().lower() not in _SETS["_ALLOWED_LANGUAGES"] for key in languages):
        raise CodeRejected("code_scan_unscannable_runtime")
    present = [key for key in payloads if args.get(key) is not None]
    if len(present) != 1:
        raise CodeRejected("code_scan_ambiguous_code" if present else "code_scan_missing_code")
    code = args[present[0]]
    if present[0] in _SHELL_CMD_KEYS:
        return _inline_python(code)
    if isinstance(code, list) and code and all(isinstance(cell, str) for cell in code):
        return "\n".join(code)
    if not isinstance(code, str):
        raise CodeRejected("code_scan_missing_code")
    return code


def scan_code_call(tool: str, args: dict[str, Any], *, is_code_tool: bool = False) -> tuple[bool, str]:
    """Gate one tool call: it carries no code, or it carries one Python program that the gate accepts."""
    try:
        source = extract_source(tool, args, is_code_tool=is_code_tool)
        if source is None:
            return True, "code_scan_not_code_tool"
        return scan_python_source(source)
    except CodeRejected as exc:
        return False, str(exc)
