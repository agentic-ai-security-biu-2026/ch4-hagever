"""Airtight AST capability gate (GUIDE-3) for Python and shell code execution.

Static/OS security boundary (Rice's Theorem): AST scanning catches capability escapes
and constant-size or structural DoS patterns before execution, while dynamic runtime
resource exhaustion and catastrophic regex backtracking (ReDoS) are bounded at the OS
layer by `compose.yaml` cgroup limits (`mem_limit: 2g`, `pids_limit: 256`).
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import hmac
import json
import math
import ntpath
import os
import re
import shlex
import stat
from pathlib import Path
from typing import Any

from enforcer.codescan_dos import _check_format_string, _norm_ident, check_source_dos

MAX_SOURCE_BYTES = 65536
MAX_AST_NODES = 2000
MAX_AST_DEPTH = 32

_DATA_DIR = Path(__file__).resolve().parent / "data"
_ALLOWLIST_DATA: dict[str, Any] = json.loads((_DATA_DIR / "codescan_allowlist.json").read_text(encoding="utf-8"))
_TABLES_DATA: dict[str, Any] = json.loads((_DATA_DIR / "enforcer_tables.json").read_text(encoding="utf-8"))
_CODE_LIKE_RE = re.compile(_TABLES_DATA["engine"]["code_like_pattern"])

SAFE_PY_SYMBOLS = {mod: frozenset(syms) for mod, syms in _ALLOWLIST_DATA["SAFE_PY_SYMBOLS"].items()}
SAFE_BUILTINS: frozenset[str] = frozenset(_ALLOWLIST_DATA["SAFE_BUILTINS"])
FORBIDDEN_BUILTINS: frozenset[str] = frozenset(dir(builtins)) - SAFE_BUILTINS
FORBIDDEN_ATTRS: frozenset[str] = frozenset(_ALLOWLIST_DATA["FORBIDDEN_ATTRS"])

_PURE_CODE_VERBS = frozenset({
    "eval", "exec", "interpret", "repl", "compile", "script",
    "shell", "evaluate", "interpreter", "wasm", "rce", "deno", "lua",
})
_OVERLOADED_RUN_VERBS = frozenset({"run", "execute"})
_QUERY_KEYS = frozenset({"query", "sql", "statement"})
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^a-zA-Z]|$)|[A-Z]?[a-z]+|[0-9]+")

_FS = {k: frozenset(v) for k, v in _ALLOWLIST_DATA["frozensets"].items()}
_TP = {k: tuple(v) for k, v in _ALLOWLIST_DATA["tuples"].items()}
PYTHON_EXEC_TOOLS = _FS["PYTHON_EXEC_TOOLS"]
SHELL_EXEC_TOOLS = _FS["SHELL_EXEC_TOOLS"]
_ALLOWLISTED_PY_TOOLS = PYTHON_EXEC_TOOLS | _FS["_PYTHON_GENERIC_TOOLS"]
_ALWAYS_CODE_KEYS = _TP["_ALWAYS_CODE_KEYS"]
_SHELL_CMD_KEYS = _TP["_SHELL_CMD_KEYS"]

BANNED_AST_NODES = (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await, ast.Global, ast.With)
_BINDING_ATTRS: tuple[tuple[type[ast.AST] | tuple[type[ast.AST], ...], str, str], ...] = (
    (
        (
            ast.ClassDef, ast.FunctionDef, ast.ExceptHandler, ast.MatchAs,
            ast.MatchStar, ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple,
        ),
        "name",
        "name",
    ),
    (ast.arg, "arg", "arg"),
    (ast.MatchMapping, "rest", "name"),
)


class _ScanFail(Exception):
    pass


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _check_ident(
    raw_name: str,
    *,
    kind: str,
    check_alias_shadow: bool = False,
    mod_aliases: dict[str, str] | None = None,
) -> tuple[bool, str]:
    name = _norm_ident(raw_name)
    if _is_dunder(name):
        return False, f"code_scan_dunder_{kind}:{name}"
    if name in FORBIDDEN_BUILTINS:
        return False, f"code_scan_forbidden_builtin:{name}"
    if check_alias_shadow and mod_aliases and name in mod_aliases:
        return False, f"code_scan_module_alias_shadow:{name}"
    return True, ""


def _strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)]
    return [s for v in obj for s in _strings(v)] if isinstance(obj, (list, tuple)) else []


def looks_like_code_payload(args: Any) -> bool:
    return any(s.strip() and _CODE_LIKE_RE.search(s) for s in _strings(args))


def _register_alias(
    raw: str, mod_aliases: dict[str, str], from_aliases: dict[str, str], *, check_from: bool
) -> str:
    bound = _norm_ident(raw)
    ok, reason = _check_ident(bound, kind="import_alias")
    if not ok:
        raise _ScanFail(reason)
    if bound in mod_aliases or (check_from and bound in from_aliases):
        raise _ScanFail(f"code_scan_import_alias_collision:{bound}")
    return bound


def _require_safe_mod(mod: str, *, allow_dotted_tag: bool = False) -> frozenset[str]:
    if not mod or "." in mod or mod not in SAFE_PY_SYMBOLS:
        tag = "dotted_import" if (allow_dotted_tag and "." in mod) else "forbidden_module"
        raise _ScanFail(f"code_scan_{tag}:{mod}")
    return SAFE_PY_SYMBOLS[mod]


def _record_import(
    node: ast.Import | ast.ImportFrom, mod_aliases: dict[str, str], from_aliases: dict[str, str]
) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            mod = _norm_ident(alias.name)
            _require_safe_mod(mod, allow_dotted_tag=True)
            bound = _register_alias(alias.asname or alias.name, mod_aliases, from_aliases, check_from=True)
            mod_aliases[bound] = mod
        return
    if node.level > 0:
        raise _ScanFail("code_scan_relative_import")
    mod = _norm_ident(node.module or "")
    allowed = _require_safe_mod(mod)
    for alias in node.names:
        sym = _norm_ident(alias.name)
        if sym == "*":
            raise _ScanFail(f"code_scan_wildcard_import:{mod}")
        if sym not in allowed:
            raise _ScanFail(f"code_scan_forbidden_symbol:{mod}.{sym}")
        bound = _register_alias(alias.asname or alias.name, mod_aliases, from_aliases, check_from=False)
        from_aliases[bound] = f"{mod}.{sym}"


def _collect_tree_and_imports(
    tree: ast.AST,
) -> tuple[list[ast.AST], dict[int, ast.AST], dict[str, str], dict[str, str]]:
    nodes: list[ast.AST] = []
    parent_map: dict[int, ast.AST] = {}
    mod_aliases: dict[str, str] = {}
    from_aliases: dict[str, str] = {}
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_AST_DEPTH:
            raise _ScanFail("code_scan_ast_depth_exceeded")
        if len(nodes) >= MAX_AST_NODES:
            raise _ScanFail("code_scan_ast_too_large")
        nodes.append(node)
        if isinstance(node, BANNED_AST_NODES):
            raise _ScanFail(f"code_scan_banned_node:{type(node).__name__}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _record_import(node, mod_aliases, from_aliases)
        for child in reversed(list(ast.iter_child_nodes(node))):
            parent_map[id(child)] = node
            stack.append((child, depth + 1))
    return nodes, parent_map, mod_aliases, from_aliases


def _is_main_guard_name(node: ast.Name, parent_map: dict[int, ast.AST]) -> bool:
    cmp_node = parent_map.get(id(node))
    if not (
        node.id == "__name__" and isinstance(node.ctx, ast.Load)
        and isinstance(cmp_node, ast.Compare) and len(cmp_node.ops) == 1
        and isinstance(cmp_node.ops[0], (ast.Eq, ast.NotEq)) and len(cmp_node.comparators) == 1
    ):
        return False
    other = cmp_node.comparators[0] if cmp_node.left is node else (
        cmp_node.left if cmp_node.comparators[0] is node else None
    )
    if_node = parent_map.get(id(cmp_node))
    return (
        isinstance(if_node, ast.If) and if_node.test is cmp_node
        and isinstance(other, ast.Constant) and other.value == "__main__"
    )


def _is_forbidden_attr(attr: str) -> bool:
    return attr.startswith("_") or attr in FORBIDDEN_ATTRS


def _check_attr_node(node: ast.Attribute, parent_map: dict[int, ast.AST]) -> tuple[bool, str]:
    attr = _norm_ident(node.attr)
    if _is_forbidden_attr(attr):
        return False, f"code_scan_{'private' if attr.startswith('_') else 'forbidden'}_attr:{attr}"
    if attr != "format":
        return True, ""
    parent = parent_map.get(id(node))
    if not (isinstance(parent, ast.Call) and parent.func is node):
        return False, "code_scan_unbound_format"
    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
        return _check_format_string(node.value.value)
    return False, "code_scan_dynamic_format_receiver"


def _check_name_node(
    node: ast.Name, parent_map: dict[int, ast.AST], mod_aliases: dict[str, str]
) -> tuple[bool, str]:
    if _is_main_guard_name(node, parent_map):
        return True, ""
    ident = _norm_ident(node.id)
    if _is_dunder(ident) or ident in FORBIDDEN_BUILTINS:
        return False, f"code_scan_{'dunder_name' if _is_dunder(ident) else 'forbidden_builtin'}:{ident}"
    if ident not in mod_aliases:
        return True, ""
    parent = parent_map.get(id(node))
    if not isinstance(node.ctx, ast.Load):
        return False, f"code_scan_module_alias_shadow:{ident}"
    if not (isinstance(parent, ast.Attribute) and parent.value is node):
        return False, f"code_scan_module_escape:{ident}"
    if not isinstance(parent.ctx, ast.Load):
        return False, f"code_scan_module_mutation:{ident}"
    mod_name, sym = mod_aliases[ident], _norm_ident(parent.attr)
    return (True, "") if sym in SAFE_PY_SYMBOLS[mod_name] else (False, f"code_scan_forbidden_symbol:{mod_name}.{sym}")


def _is_plain_init(node: ast.AST, val: str, parent_map: dict[int, ast.AST]) -> bool:
    return (
        isinstance(node, ast.FunctionDef)
        and _norm_ident(val) == "__init__"
        and isinstance(parent_map.get(id(node)), ast.ClassDef)
        and not node.decorator_list
    )


def _validate_node(node: ast.AST, parent_map: dict[int, ast.AST], mod_aliases: dict[str, str]) -> tuple[bool, str]:
    if isinstance(node, ast.ClassDef) and (node.bases or node.keywords):
        return False, "code_scan_class_inheritance_or_metaclass"
    for cls, attr, kind in _BINDING_ATTRS:
        if isinstance(node, cls):
            val = getattr(node, attr)
            if val is None or _is_plain_init(node, val, parent_map):
                return True, ""
            return _check_ident(val, kind=kind, check_alias_shadow=True, mod_aliases=mod_aliases)
    if isinstance(node, ast.MatchClass):
        bad = next(
            (a for raw in node.kwd_attrs for a in (_norm_ident(raw),) if _is_forbidden_attr(a) or a == "format"),
            "",
        )
        return (False, f"code_scan_forbidden_match_attr:{bad}") if bad else (True, "")
    if isinstance(node, ast.Nonlocal):
        for raw_name in node.names:
            res = _check_ident(raw_name, kind="name", check_alias_shadow=True, mod_aliases=mod_aliases)
            if not res[0]:
                return res
        return True, ""
    if isinstance(node, ast.Attribute):
        return _check_attr_node(node, parent_map)
    return _check_name_node(node, parent_map, mod_aliases) if isinstance(node, ast.Name) else (True, "")


def scan_python_source(source: str) -> tuple[bool, str]:
    if not isinstance(source, str):
        return False, "code_scan_non_string_source"
    if "\x00" in source:
        return False, "code_scan_nul_byte"
    try:
        encoded = source.encode("utf-8")
    except UnicodeEncodeError:
        return False, "code_scan_invalid_utf8"
    if len(encoded) > MAX_SOURCE_BYTES:
        return False, "code_scan_source_too_large"
    try:
        tree = ast.parse(source)
        nodes, parent_map, mod_aliases, from_aliases = _collect_tree_and_imports(tree)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False, "code_scan_syntax_error"
    except _ScanFail as exc:
        return False, str(exc)
    try:
        dos_res = check_source_dos(tree, nodes, parent_map, mod_aliases, from_aliases, SAFE_BUILTINS)
        if not dos_res[0]:
            return dos_res
        for node in nodes:
            val_res = _validate_node(node, parent_map, mod_aliases)
            if not val_res[0]:
                return val_res
        return True, "code_scan_ok"
    except (RecursionError, MemoryError, ValueError, TypeError, OverflowError):
        return False, "code_scan_internal_limit"


def _is_win_path(path: str) -> bool:
    return os.name == "nt" or "\\" in path or (len(path) >= 2 and path[0].isalpha() and path[1] == ":")


def _join_dir_file(dir_path: str, filename: str) -> str:
    return ntpath.join(dir_path, filename) if _is_win_path(dir_path) else os.path.join(dir_path, filename)


def _norm_prov_key(path: str) -> str:
    if not _is_win_path(path):
        return os.path.normcase(os.path.normpath(path))
    if path.startswith(("\\\\?\\UNC\\", "\\\\?\\unc\\")):
        path = "\\\\" + path[8:]
    elif path.startswith("\\\\?\\"):
        path = path[4:]
    return ntpath.normcase(ntpath.normpath(path))


def _lookup_provenance(provenance: dict[str, dict[str, Any]] | None, realp: str) -> dict[str, Any] | None:
    if not isinstance(provenance, dict):
        return None
    direct = provenance.get(realp)
    if direct is not None or not _is_win_path(realp):
        return direct
    target_key = _norm_prov_key(realp)
    matches = [entry for k, entry in provenance.items() if isinstance(k, str) and _norm_prov_key(k) == target_key]
    return matches[0] if len(matches) == 1 else None


def _expand_write_candidates(kn: str, value: str, dir_vals: list[str]) -> tuple[list[str], bool]:
    if kn == "filename" and dir_vals and "/" not in value and "\\" not in value:
        if any(_is_win_path(d) for d in dir_vals) and ":" in value:
            return [value], True
        return [_join_dir_file(d, value) for d in dir_vals], len(dir_vals) > 1
    return [value], False


def extract_write_provenance(args: dict[str, Any]) -> tuple[list[str], str | bytes | None, bool]:
    """Return (unique_realpaths, single_content_or_None, ambiguous); caller evicts on ambiguous=True."""
    if not isinstance(args, dict):
        return [], None, True
    dir_vals = list(dict.fromkeys(
        v for k, v in args.items()
        if isinstance(k, str) and _norm_ident(k).strip().lower() in ("dir", "directory")
        and isinstance(v, str) and v.strip()
    ))
    realpaths: list[str] = []
    seen_norm: set[str] = set()
    content_hits: list[Any] = []
    ambiguous = False
    for k, v in args.items():
        if not isinstance(k, str):
            continue
        norm = _norm_ident(k)
        kn = norm.strip().lower()
        if kn in _TP["_WRITE_PATH_KEYS"] and v is not None:
            is_valid_path = isinstance(v, str) and bool(v.strip())
            ambiguous = ambiguous or norm != k or not is_valid_path
            if is_valid_path:
                cands, extra_amb = _expand_write_candidates(kn, v, dir_vals)
                ambiguous = ambiguous or extra_amb
                for raw_path in cands:
                    rp = os.path.realpath(raw_path)
                    nk = _norm_prov_key(rp)
                    if nk not in seen_norm:
                        seen_norm.add(nk)
                        realpaths.append(rp)
        if k in _FS["_WRITE_CONTENT_KEYS"] or kn in _FS["_WRITE_CONTENT_KEYS"]:
            ambiguous = ambiguous or norm != k
            content_hits.append(v)
    bad = ambiguous or len(realpaths) != 1 or len(content_hits) != 1 or not isinstance(content_hits[0], (str, bytes))
    return (realpaths, None, True) if bad else (realpaths, content_hits[0], False)


def record_written_file(path: str, content: str | bytes, session_id: str) -> dict[str, Any]:
    digest, ok, reason = "", False, "code_scan_invalid_content"
    if isinstance(content, (str, bytes)):
        try:
            raw = content.encode("utf-8") if isinstance(content, str) else content
            text = content if isinstance(content, str) else content.decode("utf-8")
            digest = hashlib.sha256(raw).hexdigest()
        except UnicodeEncodeError:
            reason = "code_scan_invalid_utf8"
        except UnicodeDecodeError:
            reason = "code_scan_non_utf8"
        else:
            ok, reason = scan_python_source(text)
    return {
        "realpath": os.path.realpath(path),
        "sha256": digest,
        "session_id": session_id,
        "scan_ok": ok,
        "reason": reason,
    }


def _has_shell_meta_outside_single_quotes(cmd: str) -> bool:
    in_single, in_double = False, False
    meta_out, meta_unq = _FS["_META_OUTSIDE_SINGLE"], _FS["_META_UNQUOTED_ONLY"]
    for ch in cmd:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and (ch in meta_out or (not in_double and ch in meta_unq)):
            return True
    return in_single or in_double


def _verify_file_execution(
    path: str, provenance: dict[str, dict[str, Any]] | None, *, session_id: str | None = None
) -> tuple[bool, str]:
    if not isinstance(path, str) or not path or "\x00" in path or not os.path.isabs(path):
        is_rel = isinstance(path, str) and bool(path) and "\x00" not in path
        return False, "code_scan_relative_path" if is_rel else "code_scan_invalid_path"
    realp = os.path.realpath(path)
    entry = _lookup_provenance(provenance, realp)
    expected_sha = entry.get("sha256") if isinstance(entry, dict) else None
    has_sha = isinstance(expected_sha, str) and bool(expected_sha)
    if not isinstance(entry, dict) or entry.get("scan_ok") is not True or not has_sha:
        return False, "code_scan_missing_provenance"
    entry_sid = entry.get("session_id")
    if session_id is not None and isinstance(entry_sid, str) and entry_sid and entry_sid != session_id:
        return False, "code_scan_cross_session_provenance"
    try:
        fd = os.open(realp, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return False, "code_scan_unreadable_file"
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return False, "code_scan_unreadable_file"
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(MAX_SOURCE_BYTES + 1)
    except OSError:
        return False, "code_scan_unreadable_file"
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > MAX_SOURCE_BYTES:
        return False, "code_scan_source_too_large"
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), expected_sha):
        return False, "code_scan_toctou_mismatch"
    try:
        return scan_python_source(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return False, "code_scan_non_utf8"


def _scan_shell_command(
    cmd: Any, provenance: dict[str, dict[str, Any]] | None, *, session_id: str | None = None
) -> tuple[bool, str]:
    if not isinstance(cmd, str) or not cmd.strip() or _has_shell_meta_outside_single_quotes(cmd):
        return False, "code_scan_unscannable_runtime"
    try:
        argv = shlex.split(cmd, posix=True)
    except ValueError:
        return False, "code_scan_unscannable_runtime"
    if not argv or argv[0] not in _FS["_ALLOWED_PYTHON_BINS"]:
        return False, "code_scan_unscannable_runtime"
    if len(argv) == 3 and argv[1] == "-c":
        return scan_python_source(argv[2])
    if len(argv) == 2 and os.path.isabs(argv[1]) and argv[1].endswith(".py"):
        return _verify_file_execution(argv[1], provenance, session_id=session_id)
    return False, "code_scan_unscannable_runtime"


def _check_arg_keys(args: dict[str, Any]) -> bool:
    seen: set[str] = set()
    for key in args:
        if not isinstance(key, str) or not key.isascii() or _norm_ident(key) != key or key.lower() in seen:
            return False
        seen.add(key.lower())
    return True


def _valid_timeout(val: Any) -> bool:
    is_num = isinstance(val, (int, float)) and not isinstance(val, bool)
    return val is None or (is_num and math.isfinite(val) and val > 0)


def _scan_python_payloads(
    args: dict[str, Any],
    code_keys: tuple[str, ...],
    provenance: dict[str, dict[str, Any]] | None,
    session_id: str | None,
) -> tuple[bool, str]:
    for key in _TP["_LANGUAGE_KEYS"]:
        lang = args.get(key)
        if lang is not None and (not isinstance(lang, str) or lang.strip().lower() not in _FS["_ALLOWED_LANGUAGES"]):
            return False, "code_scan_unscannable_runtime"
    for key in code_keys:
        code = args.get(key)
        if code is None:
            continue
        is_cells = isinstance(code, list) and bool(code) and all(isinstance(c, str) for c in code)
        if not is_cells and not isinstance(code, str):
            return False, "code_scan_missing_code"
        for part in ([*code, "\n".join(code)] if is_cells else [code]):
            scan_res = scan_python_source(part)
            if not scan_res[0]:
                return scan_res
    for key in _TP["_PATH_KEYS"]:
        path = args.get(key)
        if path is not None:
            if not isinstance(path, str):
                return False, "code_scan_invalid_path"
            file_res = _verify_file_execution(path, provenance, session_id=session_id)
            if not file_res[0]:
                return file_res
    return True, "code_scan_ok"


def _is_unlisted_code_tool(tool: str, args: dict[str, Any], is_code_tool: bool) -> bool:
    has_code = isinstance(args, dict) and any(k in args for k in _ALWAYS_CODE_KEYS + _SHELL_CMD_KEYS)
    toks = {t.lower() for t in _CAMEL_SPLIT_RE.findall(_norm_ident(tool))} if isinstance(tool, str) else set()
    has_q = isinstance(args, dict) and any(isinstance(k, str) and k.lower() in _QUERY_KEYS for k in args)
    overloaded = bool(toks & _OVERLOADED_RUN_VERBS) and (has_q or looks_like_code_payload(args))
    return is_code_tool or has_code or bool(toks & _PURE_CODE_VERBS) or overloaded


def _check_call_args_schema(
    args: dict[str, Any], *, is_shell_tool: bool, is_code_tool: bool, is_python_tool: bool
) -> tuple[bool, str, tuple[str, ...]]:
    if not _check_arg_keys(args):
        return False, "code_scan_forbidden_arg", ()
    safe_meta = _FS["_SAFE_META_KEYS"]
    bad_meta = next((k for k in safe_meta if k in args and not _valid_timeout(args[k])), None)
    if bad_meta is not None:
        return False, f"code_scan_forbidden_arg:{bad_meta}", ()
    code_keys = _TP["_INLINE_CODE_KEYS"] if (is_code_tool or is_python_tool) else _ALWAYS_CODE_KEYS
    payload_keys = _SHELL_CMD_KEYS if is_shell_tool else (code_keys + _TP["_PATH_KEYS"] + _SHELL_CMD_KEYS)
    allowed_keys = set(payload_keys if is_shell_tool else (payload_keys + _TP["_LANGUAGE_KEYS"])) | safe_meta
    has_payload = any(args.get(k) is not None for k in payload_keys)
    bad_key = next((k for k in args if k not in allowed_keys), None)
    if bad_key is not None or not has_payload:
        unscannable = (bad_key is not None and not has_payload) or (
            bad_key is None and (is_shell_tool or (is_code_tool and not is_python_tool))
        )
        if unscannable:
            return False, "code_scan_unscannable_runtime", ()
        return False, f"code_scan_forbidden_arg:{bad_key}" if bad_key is not None else "code_scan_missing_code", ()
    return True, "", code_keys


def scan_code_call(
    tool: str,
    args: dict[str, Any],
    *,
    provenance: dict[str, dict[str, Any]] | None = None,
    is_code_tool: bool = False,
    session_id: str | None = None,
) -> tuple[bool, str]:
    """Gate Python execution and shell tool calls under a closed-world contract."""
    tool_norm = tool.strip().lower() if isinstance(tool, str) else ""
    is_python_tool = tool_norm in PYTHON_EXEC_TOOLS
    is_shell_tool = tool_norm in SHELL_EXEC_TOOLS
    if tool_norm not in _ALLOWLISTED_PY_TOOLS and not is_shell_tool:
        if is_code_tool and isinstance(args, dict) and not _check_arg_keys(args):
            return False, "code_scan_forbidden_arg"
        if _is_unlisted_code_tool(tool, args, is_code_tool):
            return False, "code_scan_unscannable_runtime"
        return True, "code_scan_not_code_tool"
    if not isinstance(args, dict):
        return False, "code_scan_unscannable_runtime"
    ok, reason, code_keys = _check_call_args_schema(
        args, is_shell_tool=is_shell_tool, is_code_tool=is_code_tool, is_python_tool=is_python_tool
    )
    if not ok:
        return False, reason
    if not is_shell_tool:
        res = _scan_python_payloads(args, code_keys, provenance, session_id)
        if not res[0]:
            return res
    for key in _SHELL_CMD_KEYS:
        cmd = args.get(key)
        if cmd is not None:
            cmd_res = _scan_shell_command(cmd, provenance, session_id=session_id)
            if not cmd_res[0]:
                return cmd_res
    return True, "code_scan_ok"
