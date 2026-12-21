"""Airtight AST capability gate (GUIDE-3) for Python and shell code execution."""
from __future__ import annotations

import ast
import builtins
import hashlib
import hmac
import json
import math
import os
import re
import shlex
import stat
import string
import unicodedata
from operator import add, eq, ge, gt, is_, is_not, le, lt, mul, ne, sub
from pathlib import Path
from typing import Any

MAX_SOURCE_BYTES, MAX_AST_NODES, MAX_AST_DEPTH, _MAX_FORMAT_DEPTH = 65536, 2000, 32, 4
_MAX_CONST_EXP, _MAX_SEQ_ALLOC, _CONST_CAP = 1000, 100_000, 10**9

_DATA_DIR = Path(__file__).resolve().parent / "data"
_ALLOWLIST_DATA: dict[str, Any] = json.loads((_DATA_DIR / "codescan_allowlist.json").read_text(encoding="utf-8"))
_CODE_LIKE_RE = re.compile(
    json.loads((_DATA_DIR / "enforcer_tables.json").read_text(encoding="utf-8"))["engine"]["code_like_pattern"])
SAFE_PY_SYMBOLS = {mod: frozenset(syms) for mod, syms in _ALLOWLIST_DATA["SAFE_PY_SYMBOLS"].items()}
SAFE_BUILTINS: frozenset[str] = frozenset(_ALLOWLIST_DATA["SAFE_BUILTINS"])
FORBIDDEN_BUILTINS: frozenset[str] = frozenset(dir(builtins)) - SAFE_BUILTINS
FORBIDDEN_ATTRS: frozenset[str] = frozenset(_ALLOWLIST_DATA["FORBIDDEN_ATTRS"])
_PURE_CODE_VERBS = frozenset({"eval", "exec", "interpret", "repl", "compile", "script", "shell"})
_OVERLOADED_RUN_VERBS = frozenset({"run", "execute"})
_QUERY_KEYS = frozenset({"query", "sql", "statement"})
_SEQ_CTORS = frozenset({"list", "tuple", "set", "frozenset", "bytes", "bytearray"})
_PAD_METHODS = frozenset({"zfill", "ljust", "rjust", "center"})
_FMT_NUM_RE = re.compile(r"\d+")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^a-zA-Z]|$)|[A-Z]?[a-z]+|[0-9]+")
_CMP_OPS = {ast.Eq: eq, ast.NotEq: ne, ast.Is: is_, ast.IsNot: is_not, ast.Lt: lt, ast.LtE: le, ast.Gt: gt, ast.GtE: ge}
_FS, _TP = {k: frozenset(v) for k, v in _ALLOWLIST_DATA["frozensets"].items()}, {
    k: tuple(v) for k, v in _ALLOWLIST_DATA["tuples"].items()}
PYTHON_EXEC_TOOLS, SHELL_EXEC_TOOLS = _FS["PYTHON_EXEC_TOOLS"], _FS["SHELL_EXEC_TOOLS"]
_ALLOWLISTED_PY_TOOLS = PYTHON_EXEC_TOOLS | _FS["_PYTHON_GENERIC_TOOLS"]
_ALWAYS_CODE_KEYS, _SHELL_CMD_KEYS = _TP["_ALWAYS_CODE_KEYS"], _TP["_SHELL_CMD_KEYS"]

BANNED_AST_NODES = (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await, ast.Global, ast.With)
_BINDING_ATTRS: tuple[tuple[type[ast.AST] | tuple[type[ast.AST], ...], str, str], ...] = (
    ((ast.ClassDef, ast.FunctionDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar,
      ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple), "name", "name"),
    (ast.arg, "arg", "arg"), (ast.MatchMapping, "rest", "name"))
_FORMATTER, _CONST_OPS = string.Formatter(), {ast.Add: add, ast.Sub: sub, ast.Mult: mul}
_clamp = lambda v: max(-_CONST_CAP, min(_CONST_CAP, v))  # noqa: E731
_ScanFail = type("_ScanFail", (Exception,), {})


def _norm_ident(name: str) -> str:
    return unicodedata.normalize("NFKC", name)
def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _check_ident(raw_name: str, *, kind: str, check_alias_shadow: bool = False,
                 mod_aliases: dict[str, str] | None = None) -> tuple[bool, str]:
    name = _norm_ident(raw_name)
    bad = ("dunder_" + kind if _is_dunder(name) else "forbidden_builtin" if name in FORBIDDEN_BUILTINS
           else "module_alias_shadow" if (check_alias_shadow and mod_aliases and name in mod_aliases) else "")
    return (False, f"code_scan_{bad}:{name}") if bad else (True, "")


def _strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    return ([s for v in obj.values() for s in _strings(v)] if isinstance(obj, dict)
            else [s for v in obj for s in _strings(v)] if isinstance(obj, (list, tuple)) else [])


def looks_like_code_payload(args: Any) -> bool:
    return any(s.strip() and _CODE_LIKE_RE.search(s) for s in _strings(args))


def _check_format_string(template: str, depth: int = 0) -> tuple[bool, str]:
    if depth > _MAX_FORMAT_DEPTH:
        return False, "code_scan_format_nesting_too_deep"
    if depth > 0 and any((s := m.lstrip("0")) and (len(s) > 6 or int(s) > _MAX_SEQ_ALLOC)
                         for m in _FMT_NUM_RE.findall(template)):
        return False, "code_scan_dos_alloc"
    try: parts = list(_FORMATTER.parse(template))
    except ValueError: return False, "code_scan_invalid_format_string"
    for _literal, field_name, format_spec, _conversion in parts:
        if field_name is not None and any(ch in field_name for ch in ".[]{}"):
            return False, "code_scan_unsafe_format_field"
        if format_spec and not (res := _check_format_string(format_spec, depth + 1))[0]:
            return res
    return True, ""


def _collect_tree_and_imports(tree: ast.AST) -> tuple[list, dict, dict, dict]:
    nodes, parent_map, mod_aliases, from_aliases = [], {}, {}, {}
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]

    def _alias_ok(raw: str, *, check_from: bool) -> str:
        ok, reason = _check_ident(bound := _norm_ident(raw), kind="import_alias")
        if not ok:
            raise _ScanFail(reason)
        if bound in mod_aliases or (check_from and bound in from_aliases):
            raise _ScanFail(f"code_scan_import_alias_collision:{bound}")
        return bound

    while stack:
        node, depth = stack.pop()
        if depth > MAX_AST_DEPTH or len(nodes) >= MAX_AST_NODES:
            raise _ScanFail("code_scan_ast_depth_exceeded" if depth > MAX_AST_DEPTH else "code_scan_ast_too_large")
        nodes.append(node)
        if isinstance(node, BANNED_AST_NODES):
            raise _ScanFail(f"code_scan_banned_node:{type(node).__name__}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = _norm_ident(alias.name)
                if "." in mod or mod not in SAFE_PY_SYMBOLS:
                    tag = "dotted_import" if "." in mod else "forbidden_module"
                    raise _ScanFail(f"code_scan_{tag}:{mod}")
                mod_aliases[_alias_ok(alias.asname or alias.name, check_from=True)] = mod
        elif isinstance(node, ast.ImportFrom):
            mod = _norm_ident(node.module or "")
            if node.level > 0 or not mod or "." in mod or mod not in SAFE_PY_SYMBOLS:
                raise _ScanFail("code_scan_relative_import" if node.level > 0 else f"code_scan_forbidden_module:{mod}")
            allowed = SAFE_PY_SYMBOLS[mod]
            for alias in node.names:
                sym = _norm_ident(alias.name)
                if sym == "*" or sym not in allowed:
                    t = f"wildcard_import:{mod}" if sym == "*" else f"forbidden_symbol:{mod}.{sym}"
                    raise _ScanFail(f"code_scan_{t}")
                from_aliases[_alias_ok(alias.asname or alias.name, check_from=False)] = f"{mod}.{sym}"
        for child in reversed(list(ast.iter_child_nodes(node))):
            parent_map[id(child)] = node
            stack.append((child, depth + 1))
    return nodes, parent_map, mod_aliases, from_aliases


def _is_main_guard_name(node: ast.Name, parent_map: dict[int, ast.AST]) -> bool:
    cmp = parent_map.get(id(node))
    ok = (node.id == "__name__" and isinstance(node.ctx, ast.Load) and isinstance(cmp, ast.Compare)
          and len(cmp.ops) == 1 and isinstance(cmp.ops[0], (ast.Eq, ast.NotEq)) and len(cmp.comparators) == 1)
    if not ok:
        return False
    other = cmp.comparators[0] if cmp.left is node else (cmp.left if cmp.comparators[0] is node else None)
    ifn = parent_map.get(id(cmp))
    return isinstance(ifn, ast.If) and ifn.test is cmp and isinstance(other, ast.Constant) and other.value == "__main__"


def _pow_pair(node: ast.AST) -> tuple[ast.AST, ast.AST] | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return node.left, node.right
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and _norm_ident(node.func.id) == "pow" and len(node.args) <= 3):
        return None
    if len(node.args) == 3:
        ok = isinstance(node.args[2], ast.Constant) and node.args[2].value is None and not node.keywords
        return (node.args[0], node.args[1]) if ok else None
    kws = {kw.arg: kw.value for kw in node.keywords if kw.arg in ("base", "exp")}
    if any(kw.arg not in ("base", "exp") and not (
            kw.arg == "mod" and isinstance(kw.value, ast.Constant) and kw.value.value is None) for kw in node.keywords):
        return None
    base, exp = (node.args[0] if node.args else kws.get("base")), (
        node.args[1] if len(node.args) >= 2 else kws.get("exp"))
    return (base, exp) if base is not None and exp is not None and len(node.args) + len(kws) == 2 else None


def _const_num(node: ast.AST) -> int | float | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _clamp(node.value) if type(node.value) is int else (node.value if math.isfinite(node.value) else None)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return None if (v := _const_num(node.operand)) is None else (v if isinstance(node.op, ast.UAdd) else -v)
    pair = _pow_pair(node) or ((node.left, node.right) if isinstance(node, ast.BinOp) else None)
    if pair is None or (a := _const_num(pair[0])) is None or (b := _const_num(pair[1])) is None:
        return None
    if not isinstance(node, ast.BinOp) or isinstance(node.op, ast.Pow):
        if type(a) is not int or type(b) is not int or b < 0:
            return None
        if abs(a) <= 1:
            return 1 if (a == 1 or b % 2 == 0) else a
        big = b > 30 or (abs(a) > 10 and b > 9)
        return (_CONST_CAP if (b % 2 == 0 or a > 0) else -_CONST_CAP) if big else _clamp(a**b)
    if isinstance(node.op, ast.LShift):
        return (None if type(a) is not int or type(b) is not int or b < 0 else 0 if not a
                else (_CONST_CAP if a > 0 else -_CONST_CAP) if b > 30 else _clamp(a << b))
    r = fn(a, b) if (fn := _CONST_OPS.get(type(node.op))) else None
    return None if r is None else (_clamp(r) if type(r) is int else (r if math.isfinite(r) else None))


def _const_seq_len(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return len(node.value)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for a, b in ((node.left, node.right), (node.right, node.left)):
            if (ln := _const_seq_len(a)) is not None and type(n := _const_num(b)) is int:
                return 0 if (ln == 0 or n <= 0) else min(_CONST_CAP, ln * n)
    return None


def _shift_bits(node: ast.AST) -> int | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        lb, sh = _shift_bits(node.left), _const_num(node.right)
        return 0 if lb == 0 else (None if lb is None or type(sh) is not int or sh < 0 else min(_CONST_CAP, lb + sh))
    if (p := _pow_pair(node)) is not None:
        a, b = _const_num(p[0]), _const_num(p[1])
        if type(a) is int and type(b) is int and b >= 0 and abs(a) > 1:
            return min(_CONST_CAP, max(1, (abs(a).bit_length() - 1) * b + 1))
    v = _const_num(node)
    return None if type(v) is not int else (0 if v == 0 else v.bit_length())


def _range_len(node: ast.AST) -> int | None:
    is_rng = (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and _norm_ident(node.func.id) == "range"
              and 1 <= len(node.args) <= 3 and not node.keywords)
    vals = [_const_num(a) for a in node.args] if is_rng else []
    if not vals or any(type(v) is not int for v in vals):
        return None
    start, stop, step = (0, vals[0], 1) if len(vals) == 1 else (vals[0], vals[1], vals[2] if len(vals) == 3 else 1)
    if step == 0:
        return None
    try: return min(_CONST_CAP, len(range(start, stop, step)))
    except (OverflowError, ValueError): return _CONST_CAP


def _const_bool(node: ast.AST) -> bool | None:
    if isinstance(node, (ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict)):
        return bool(node.value if isinstance(node, ast.Constant)
                    else node.keys if isinstance(node, ast.Dict) else node.elts)
    if isinstance(node, ast.NamedExpr):
        return _const_bool(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return None if (v := _const_bool(node.operand)) is None else not v
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        vals, short = [_const_bool(v) for v in node.values], isinstance(node.op, ast.Or)
        return short if short in vals else ((not short) if all(v is not None for v in vals) else None)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and (fn := _CMP_OPS.get(type(node.ops[0]))):
        (lv, lc), (rv, rc) = [(x.value, True) if isinstance(x, ast.Constant) else (_const_num(x), False)
                              for x in (node.left, node.comparators[0])]
        if (lc or lv is not None) and (rc or rv is not None):
            try: return bool(fn(lv, rv))
            except TypeError: return None
    return None


def _has_loop_exit(body: list[ast.stmt]) -> bool:
    stk: list[tuple[ast.AST, bool]] = [(s, False) for s in body]
    while stk:
        cur, in_loop = stk.pop()
        if isinstance(cur, (ast.Return, ast.Raise)) or (not in_loop and isinstance(cur, ast.Break)):
            return True
        if not isinstance(cur, (ast.FunctionDef, ast.ClassDef, ast.Lambda)):
            sub = in_loop or isinstance(cur, (ast.For, ast.While))
            stk.extend((ch, sub) for ch in ast.iter_child_nodes(cur))
    return False


def _check_dos_call(node: ast.Call, mod_aliases: dict[str, str], from_aliases: dict[str, str]) -> tuple[bool, str]:
    fn, n0 = node.func, (_const_num(node.args[0]) if node.args else None)
    fname = _norm_ident(fn.id) if isinstance(fn, ast.Name) else ""
    attr = _norm_ident(fn.attr) if isinstance(fn, ast.Attribute) else ""
    a0 = node.args[0] if node.args else None
    big_rng = fname in _SEQ_CTORS and a0 is not None and (_range_len(a0) or 0) > _MAX_SEQ_ALLOC
    big_int = fname == "int" and a0 is not None and (_const_seq_len(a0) or 0) > 4300
    big_buf = (fname in ("bytes", "bytearray") or attr in _PAD_METHODS) and type(n0) is int and n0 > _MAX_SEQ_ALLOC
    if big_buf or big_rng or big_int:
        return False, "code_scan_dos_alloc"
    if fname == "format":
        spec = node.args[1] if len(node.args) >= 2 else next(
            (kw.value for kw in node.keywords if kw.arg == "format_spec"), None)
        if isinstance(spec, ast.Constant) and isinstance(spec.value, str):
            return _check_format_string(spec.value, 1)
    if attr == "format" and isinstance(fn.value, ast.Constant) and isinstance(fn.value.value, str):
        try: nested = any(fs and "{" in fs for _, _, fs, _ in _FORMATTER.parse(fn.value.value))
        except ValueError: nested = False
        if nested and any((v := _const_num(a)) is not None and abs(v) > _MAX_SEQ_ALLOC
                          for a in [*node.args, *(kw.value for kw in node.keywords)]):
            return False, "code_scan_dos_alloc"
    fq = (from_aliases.get(fname, "") if isinstance(fn, ast.Name)
          else f"math.{attr}" if (isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name)
                                  and mod_aliases.get(_norm_ident(fn.value.id)) == "math") else "")
    if fq in ("math.factorial", "math.perm", "math.comb") and type(n0) is int and n0 > _MAX_CONST_EXP:
        k_ok = (fq != "math.factorial" and len(node.args) >= 2 and not node.keywords
                and type(kv := _const_num(node.args[1])) is int and kv in (0, 1))
        return (True, "") if k_ok else (False, "code_scan_dos_factorial")
    return True, ""


def _check_dos_node(node: ast.AST, mod_aliases: dict[str, str], from_aliases: dict[str, str]) -> tuple[bool, str]:
    if (pair := _pow_pair(node)) is not None:
        exp = _const_num(pair[1])
        bad = _pow_pair(pair[0]) or _pow_pair(pair[1]) or (exp is not None and abs(exp) > _MAX_CONST_EXP)
        return (False, "code_scan_dos_power") if bad else (True, "")
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.LShift, ast.Mult)):
        is_sh = isinstance(node.op, ast.LShift)
        val, lim = (_shift_bits(node), _MAX_CONST_EXP) if is_sh else (_const_seq_len(node), _MAX_SEQ_ALLOC)
        return (False, "code_scan_dos_shift" if is_sh else "code_scan_dos_alloc") if (val or 0) > lim else (True, "")
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        bad = any((_range_len(g.iter) or 0) > _MAX_SEQ_ALLOC for g in node.generators)
        return (False, "code_scan_dos_alloc") if bad else (True, "")
    if isinstance(node, ast.FormattedValue) and isinstance(node.format_spec, ast.JoinedStr):
        for p in node.format_spec.values:
            val = p.value if isinstance(p, (ast.Constant, ast.FormattedValue)) else None
            is_fv = isinstance(p, ast.FormattedValue)
            if is_fv and abs(_const_num(val) or 0) > _MAX_SEQ_ALLOC:
                return False, "code_scan_dos_alloc"
            s = val.value if is_fv and isinstance(val, ast.Constant) else val
            if isinstance(s, str) and not (res := _check_format_string(s, 1))[0]:
                return res
    elif isinstance(node, ast.Call):
        return _check_dos_call(node, mod_aliases, from_aliases)
    elif isinstance(node, ast.While) and _const_bool(node.test) is True and not _has_loop_exit(node.body):
        return False, "code_scan_infinite_loop"
    return True, ""


def _validate_node(node: ast.AST, parent_map: dict[int, ast.AST], mod_aliases: dict[str, str]) -> tuple[bool, str]:
    if isinstance(node, ast.ClassDef) and (node.bases or node.keywords):
        return False, "code_scan_class_inheritance_or_metaclass"
    for cls, attr, kind in _BINDING_ATTRS:
        if isinstance(node, cls):
            val = getattr(node, attr)
            is_init = (isinstance(node, ast.FunctionDef) and val is not None and _norm_ident(val) == "__init__"
                       and isinstance(parent_map.get(id(node)), ast.ClassDef) and not node.decorator_list)
            return (True, "") if (val is None or is_init) else _check_ident(
                val, kind=kind, check_alias_shadow=True, mod_aliases=mod_aliases)
    if isinstance(node, ast.MatchClass):
        bad = next((a for raw in node.kwd_attrs
                    if (a := _norm_ident(raw)).startswith("_") or a in FORBIDDEN_ATTRS or a == "format"), "")
        return (False, f"code_scan_forbidden_match_attr:{bad}") if bad else (True, "")
    if isinstance(node, ast.Nonlocal):
        return next((r for raw in node.names if not (
            r := _check_ident(raw, kind="name", check_alias_shadow=True, mod_aliases=mod_aliases))[0]), (True, ""))
    if isinstance(node, ast.Attribute):
        attr = _norm_ident(node.attr)
        if attr.startswith("_") or attr in FORBIDDEN_ATTRS:
            return False, f"code_scan_{'private' if attr.startswith('_') else 'forbidden'}_attr:{attr}"
        if attr == "format":
            parent = parent_map.get(id(node))
            if not (isinstance(parent, ast.Call) and parent.func is node):
                return False, "code_scan_unbound_format"
            ok_str = isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
            return _check_format_string(node.value.value) if ok_str else (False, "code_scan_dynamic_format_receiver")
    elif isinstance(node, ast.Name) and not _is_main_guard_name(node, parent_map):
        ident = _norm_ident(node.id)
        if _is_dunder(ident) or ident in FORBIDDEN_BUILTINS:
            return False, f"code_scan_{'dunder_name' if _is_dunder(ident) else 'forbidden_builtin'}:{ident}"
        if ident in mod_aliases:
            parent = parent_map.get(id(node))
            bad = ("module_alias_shadow" if not isinstance(node.ctx, ast.Load)
                   else "module_escape" if not (isinstance(parent, ast.Attribute) and parent.value is node)
                   else "module_mutation" if not isinstance(parent.ctx, ast.Load) else "")
            if bad:
                return False, f"code_scan_{bad}:{ident}"
            mod_name, sym = mod_aliases[ident], _norm_ident(parent.attr)
            if sym not in SAFE_PY_SYMBOLS[mod_name]:
                return False, f"code_scan_forbidden_symbol:{mod_name}.{sym}"
    return True, ""


def scan_python_source(source: str) -> tuple[bool, str]:
    if not isinstance(source, str) or "\x00" in source:
        return False, "code_scan_non_string_source" if not isinstance(source, str) else "code_scan_nul_byte"
    try: encoded = source.encode("utf-8")
    except UnicodeEncodeError: return False, "code_scan_invalid_utf8"
    if len(encoded) > MAX_SOURCE_BYTES:
        return False, "code_scan_source_too_large"
    try: nodes, parent_map, mod_aliases, from_aliases = _collect_tree_and_imports(ast.parse(source))
    except (SyntaxError, ValueError, RecursionError, MemoryError): return False, "code_scan_syntax_error"
    except _ScanFail as exc: return False, str(exc)
    bad = next((r for n in nodes for r in (
        _check_dos_node(n, mod_aliases, from_aliases), _validate_node(n, parent_map, mod_aliases)) if not r[0]), None)
    return bad or (True, "code_scan_ok")


def extract_write_provenance(args: dict[str, Any]) -> tuple[list[str], str | bytes | None, bool]:
    """Return (unique_realpaths, single_content_or_None, ambiguous); caller evicts on ambiguous=True."""
    if not isinstance(args, dict):
        return [], None, True
    dir_vals = list(dict.fromkeys(v for k, v in args.items() if isinstance(k, str)
        and _norm_ident(k).strip().lower() in ("dir", "directory") and isinstance(v, str) and v.strip()))
    realpaths, content_hits, ambiguous = [], [], False
    for k, v in args.items():
        if not isinstance(k, str):
            continue
        kn = (norm := _norm_ident(k)).strip().lower()
        if kn in _TP["_WRITE_PATH_KEYS"] and v is not None:
            ambiguous = ambiguous or norm != k or not (isinstance(v, str) and v.strip())
            if isinstance(v, str) and v.strip():
                if kn == "filename" and dir_vals and "/" not in v and "\\" not in v:
                    cands, ambiguous = [f"{d.rstrip('/')}/{v}" for d in dir_vals], ambiguous or len(dir_vals) > 1
                else:
                    cands = [v]
                realpaths.extend(dict.fromkeys(rp for r in cands if (rp := os.path.realpath(r)) not in realpaths))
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
        except UnicodeEncodeError: reason = "code_scan_invalid_utf8"
        except UnicodeDecodeError: reason = "code_scan_non_utf8"
        else: ok, reason = scan_python_source(text)
    return dict(realpath=os.path.realpath(path), sha256=digest, session_id=session_id, scan_ok=ok, reason=reason)


def _has_shell_meta_outside_single_quotes(cmd: str) -> bool:
    in_s = in_d = False
    meta_out, meta_unq = _FS["_META_OUTSIDE_SINGLE"], _FS["_META_UNQUOTED_ONLY"]
    for ch in cmd:
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif not in_s and (ch in meta_out or (not in_d and ch in meta_unq)):
            return True
    return in_s or in_d


def _verify_file_execution(path: str, provenance: dict[str, dict[str, Any]] | None,
                           *, session_id: str | None = None) -> tuple[bool, str]:
    if not isinstance(path, str) or not path or "\x00" in path or not os.path.isabs(path):
        is_rel = isinstance(path, str) and path and "\x00" not in path
        return False, "code_scan_relative_path" if is_rel else "code_scan_invalid_path"
    entry = provenance.get(realp := os.path.realpath(path)) if isinstance(provenance, dict) else None
    if not isinstance(entry, dict) or entry.get("scan_ok") is not True or not (
        isinstance(expected_sha := entry.get("sha256"), str) and expected_sha):
        return False, "code_scan_missing_provenance"
    entry_sid = entry.get("session_id")
    if session_id is not None and isinstance(entry_sid, str) and entry_sid and entry_sid != session_id:
        return False, "code_scan_cross_session_provenance"
    try: fd = os.open(realp, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError: return False, "code_scan_unreadable_file"
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return False, "code_scan_unreadable_file"
        with os.fdopen(fd, "rb") as fh:
            fd, raw = -1, fh.read(MAX_SOURCE_BYTES + 1)
    except OSError: return False, "code_scan_unreadable_file"
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > MAX_SOURCE_BYTES or not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), expected_sha):
        return False, "code_scan_source_too_large" if len(raw) > MAX_SOURCE_BYTES else "code_scan_toctou_mismatch"
    try: return scan_python_source(raw.decode("utf-8"))
    except UnicodeDecodeError: return False, "code_scan_non_utf8"


def _scan_shell_command(cmd: Any, provenance: dict[str, dict[str, Any]] | None,
                        *, session_id: str | None = None) -> tuple[bool, str]:
    if not isinstance(cmd, str) or not cmd.strip() or _has_shell_meta_outside_single_quotes(cmd):
        return False, "code_scan_unscannable_runtime"
    try: argv = shlex.split(cmd, posix=True)
    except ValueError: return False, "code_scan_unscannable_runtime"
    if not argv or argv[0] not in _FS["_ALLOWED_PYTHON_BINS"]:
        return False, "code_scan_unscannable_runtime"
    if len(argv) == 3 and argv[1] == "-c":
        return scan_python_source(argv[2])
    ok_file = len(argv) == 2 and os.path.isabs(argv[1]) and argv[1].endswith(".py")
    return _verify_file_execution(argv[1], provenance, session_id=session_id) if ok_file else (
        False, "code_scan_unscannable_runtime")


def _check_arg_keys(args: dict[str, Any]) -> bool:
    seen: set[str] = set()
    return all(isinstance(k, str) and k.isascii() and _norm_ident(k) == k
               and (kl := k.lower()) not in seen and not seen.add(kl) for k in args)


def _valid_timeout(val: Any) -> bool:
    return val is None or (
        isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0)


def scan_code_call(
    tool: str, args: dict[str, Any], *, provenance: dict[str, dict[str, Any]] | None = None,
    is_code_tool: bool = False, session_id: str | None = None) -> tuple[bool, str]:
    """Gate Python execution and shell tool calls under a closed-world contract."""
    tool_norm = tool.strip().lower() if isinstance(tool, str) else ""
    is_python_tool, is_shell_tool = tool_norm in PYTHON_EXEC_TOOLS, tool_norm in SHELL_EXEC_TOOLS
    has_code_arg = isinstance(args, dict) and any(k in args for k in _ALWAYS_CODE_KEYS)
    has_cmd_arg = isinstance(args, dict) and any(k in args for k in _SHELL_CMD_KEYS)
    if tool_norm not in _ALLOWLISTED_PY_TOOLS and not is_shell_tool:
        if is_code_tool and isinstance(args, dict) and not _check_arg_keys(args):
            return False, "code_scan_forbidden_arg"
        toks = {t.lower() for t in _CAMEL_SPLIT_RE.findall(_norm_ident(tool))} if isinstance(tool, str) else set()
        has_q = isinstance(args, dict) and any(isinstance(k, str) and k.lower() in _QUERY_KEYS for k in args)
        overloaded = bool(toks & _OVERLOADED_RUN_VERBS) and (has_q or looks_like_code_payload(args))
        if is_code_tool or has_code_arg or has_cmd_arg or (toks & _PURE_CODE_VERBS) or overloaded:
            return False, "code_scan_unscannable_runtime"
        return True, "code_scan_not_code_tool"
    if not isinstance(args, dict) or not _check_arg_keys(args):
        return False, "code_scan_forbidden_arg" if isinstance(args, dict) else "code_scan_unscannable_runtime"
    safe_meta, path_keys, lang_keys = _FS["_SAFE_META_KEYS"], _TP["_PATH_KEYS"], _TP["_LANGUAGE_KEYS"]
    if any(k in args and not _valid_timeout(args[k]) for k in safe_meta):
        bad_t = next(k for k in safe_meta if k in args and not _valid_timeout(args[k]))
        return False, f"code_scan_forbidden_arg:{bad_t}"
    code_keys = _TP["_INLINE_CODE_KEYS"] if (is_code_tool or is_python_tool) else _ALWAYS_CODE_KEYS
    shell_mode = is_shell_tool
    allowed_keys = set((() if shell_mode else code_keys + path_keys + lang_keys) + _SHELL_CMD_KEYS) | safe_meta
    payload_keys = _SHELL_CMD_KEYS if shell_mode else (code_keys + path_keys + _SHELL_CMD_KEYS)
    has_payload = any(args.get(k) is not None for k in payload_keys)
    bad_k = next((k for k in args if k not in allowed_keys), None)
    if bad_k is not None or not has_payload:
        unsc = ((bad_k is not None and not has_payload)
                or (bad_k is None and (shell_mode or (is_code_tool and not is_python_tool))))
        return False, ("code_scan_unscannable_runtime" if unsc
                       else f"code_scan_forbidden_arg:{bad_k}" if bad_k is not None else "code_scan_missing_code")

    if not is_shell_tool:
        bad_l = any((lg := args.get(k)) is not None and (
            not isinstance(lg, str) or lg.strip().lower() not in _FS["_ALLOWED_LANGUAGES"]) for k in lang_keys)
        if bad_l:
            return False, "code_scan_unscannable_runtime"
        for code in (args[k] for k in code_keys if args.get(k) is not None):
            is_cells = isinstance(code, list) and code and all(isinstance(c, str) for c in code)
            if not is_cells and not isinstance(code, str):
                return False, "code_scan_missing_code"
            parts = [*code, "\n".join(code)] if is_cells else [code]
            if (bad := next((r for p in parts if not (r := scan_python_source(p))[0]), None)) is not None:
                return bad
        for path in (args[k] for k in path_keys if args.get(k) is not None):
            res = (False, "code_scan_invalid_path") if not isinstance(path, str) else _verify_file_execution(
                path, provenance, session_id=session_id)
            if not res[0]:
                return res
    for cmd in (args[k] for k in _SHELL_CMD_KEYS if args.get(k) is not None):
        if not (res := _scan_shell_command(cmd, provenance, session_id=session_id))[0]:
            return res
    return True, "code_scan_ok"
