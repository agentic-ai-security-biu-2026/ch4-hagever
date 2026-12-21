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
import os
import re
import shlex
import stat
import string
import unicodedata
from operator import add
from operator import eq
from operator import ge
from operator import gt
from operator import is_
from operator import is_not
from operator import le
from operator import lt
from operator import mul
from operator import ne
from operator import sub
from pathlib import Path
from typing import Any

MAX_SOURCE_BYTES = 65536
MAX_AST_NODES = 2000
MAX_AST_DEPTH = 32
_MAX_FORMAT_DEPTH = 4
_MAX_CONST_EXP = 1000
_MAX_SEQ_ALLOC = 100_000
_CONST_CAP = 10**9
_MAX_PARTIAL_DEPTH = 4

_DATA_DIR = Path(__file__).resolve().parent / "data"
_ALLOWLIST_DATA: dict[str, Any] = json.loads((_DATA_DIR / "codescan_allowlist.json").read_text(encoding="utf-8"))
_TABLES_DATA: dict[str, Any] = json.loads((_DATA_DIR / "enforcer_tables.json").read_text(encoding="utf-8"))
_CODE_LIKE_RE = re.compile(_TABLES_DATA["engine"]["code_like_pattern"])

SAFE_PY_SYMBOLS = {mod: frozenset(syms) for mod, syms in _ALLOWLIST_DATA["SAFE_PY_SYMBOLS"].items()}
SAFE_BUILTINS: frozenset[str] = frozenset(_ALLOWLIST_DATA["SAFE_BUILTINS"])
FORBIDDEN_BUILTINS: frozenset[str] = frozenset(dir(builtins)) - SAFE_BUILTINS
FORBIDDEN_ATTRS: frozenset[str] = frozenset(_ALLOWLIST_DATA["FORBIDDEN_ATTRS"])

_PURE_CODE_VERBS = frozenset(
    {
        "eval",
        "exec",
        "interpret",
        "repl",
        "compile",
        "script",
        "shell",
        "evaluate",
        "interpreter",
        "wasm",
        "rce",
        "deno",
        "lua",
    }
)
_OVERLOADED_RUN_VERBS = frozenset({"run", "execute"})
_QUERY_KEYS = frozenset({"query", "sql", "statement"})
_SEQ_CTORS = frozenset({"list", "tuple", "set", "frozenset", "bytes", "bytearray"})
_RANGE_CONSUMERS = _SEQ_CTORS | frozenset(
    {"sum", "min", "max", "any", "all", "sorted", "enumerate", "reversed", "zip", "map", "filter"}
)
_UNBOUNDED_CONSUMERS = _SEQ_CTORS | frozenset({"sum", "min", "max", "any", "all", "sorted"})
_PAD_METHODS = frozenset({"zfill", "ljust", "rjust", "center"})
_ITERTOOLS_COMBINATORIC = frozenset(
    {
        "itertools.product",
        "itertools.permutations",
        "itertools.combinations",
        "itertools.combinations_with_replacement",
    }
)
_FMT_NUM_RE = re.compile(r"\d+")
_PRINTF_SPEC_RE = re.compile(
    r"%%|%(?:\([^)]*\))?[#0\- +]*(\*|\d+)?(?:\.(\*|\d+))?[hlL]?[diouxXeEfFgGcrsab%]"
)
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^a-zA-Z]|$)|[A-Z]?[a-z]+|[0-9]+")
_CMP_OPS = {
    ast.Eq: eq,
    ast.NotEq: ne,
    ast.Is: is_,
    ast.IsNot: is_not,
    ast.Lt: lt,
    ast.LtE: le,
    ast.Gt: gt,
    ast.GtE: ge,
}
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
            ast.ClassDef,
            ast.FunctionDef,
            ast.ExceptHandler,
            ast.MatchAs,
            ast.MatchStar,
            ast.TypeVar,
            ast.ParamSpec,
            ast.TypeVarTuple,
        ),
        "name",
        "name",
    ),
    (ast.arg, "arg", "arg"),
    (ast.MatchMapping, "rest", "name"),
)
_FORMATTER = string.Formatter()
_CONST_OPS = {ast.Add: add, ast.Sub: sub, ast.Mult: mul}


class _ScanFail(Exception):
    pass


def _clamp(value: int) -> int:
    return max(-_CONST_CAP, min(_CONST_CAP, value))


def _norm_ident(name: str) -> str:
    return unicodedata.normalize("NFKC", name)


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
        bad = f"dunder_{kind}"
    elif name in FORBIDDEN_BUILTINS:
        bad = "forbidden_builtin"
    elif check_alias_shadow and mod_aliases and name in mod_aliases:
        bad = "module_alias_shadow"
    else:
        return True, ""
    return False, f"code_scan_{bad}:{name}"


def _strings(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)]
    if isinstance(obj, (list, tuple)):
        return [s for v in obj for s in _strings(v)]
    return []


def looks_like_code_payload(args: Any) -> bool:
    return any(s.strip() and _CODE_LIKE_RE.search(s) for s in _strings(args))


def _check_format_string(template: str, depth: int = 0) -> tuple[bool, str]:
    if depth > _MAX_FORMAT_DEPTH:
        return False, "code_scan_format_nesting_too_deep"
    if depth > 0:
        for num in _FMT_NUM_RE.findall(template):
            stripped = num.lstrip("0")
            if stripped and (len(stripped) > 6 or int(stripped) > _MAX_SEQ_ALLOC):
                return False, "code_scan_dos_alloc"
    try:
        parts = list(_FORMATTER.parse(template))
    except ValueError:
        return False, "code_scan_invalid_format_string"
    for _literal, field_name, format_spec, _conversion in parts:
        if field_name is not None and any(ch in field_name for ch in ".[]{}"):
            return False, "code_scan_unsafe_format_field"
        if format_spec:
            res = _check_format_string(format_spec, depth + 1)
            if not res[0]:
                return res
    return True, ""


def _check_printf_mod(node: ast.BinOp) -> tuple[bool, str]:
    if not isinstance(node.left, ast.Constant):
        return True, ""
    if isinstance(node.left.value, str):
        template = node.left.value
    elif isinstance(node.left.value, bytes):
        template = node.left.value.decode("latin-1")
    else:
        return True, ""
    has_star = False
    for match in _PRINTF_SPEC_RE.finditer(template):
        if match.group(0) == "%%":
            continue
        for spec_num in (match.group(1), match.group(2)):
            if not spec_num:
                continue
            if spec_num == "*":
                has_star = True
                continue
            stripped = spec_num.lstrip("0")
            if stripped and (len(stripped) > 6 or int(stripped) > _MAX_SEQ_ALLOC):
                return False, "code_scan_dos_alloc"
    if has_star:
        if isinstance(node.right, (ast.Tuple, ast.List)):
            operands = list(node.right.elts)
        elif isinstance(node.right, ast.Dict):
            operands = list(node.right.values)
        else:
            operands = [node.right]
        for operand in operands:
            val = _const_num(operand)
            if val is not None and abs(val) > _MAX_SEQ_ALLOC:
                return False, "code_scan_dos_alloc"
    return True, ""


def _collect_tree_and_imports(
    tree: ast.AST,
) -> tuple[list[ast.AST], dict[int, ast.AST], dict[str, str], dict[str, str]]:
    nodes: list[ast.AST] = []
    parent_map: dict[int, ast.AST] = {}
    mod_aliases: dict[str, str] = {}
    from_aliases: dict[str, str] = {}
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]

    def _alias_ok(raw: str, *, check_from: bool) -> str:
        bound = _norm_ident(raw)
        ok, reason = _check_ident(bound, kind="import_alias")
        if not ok:
            raise _ScanFail(reason)
        if bound in mod_aliases or (check_from and bound in from_aliases):
            raise _ScanFail(f"code_scan_import_alias_collision:{bound}")
        return bound

    while stack:
        node, depth = stack.pop()
        if depth > MAX_AST_DEPTH:
            raise _ScanFail("code_scan_ast_depth_exceeded")
        if len(nodes) >= MAX_AST_NODES:
            raise _ScanFail("code_scan_ast_too_large")
        nodes.append(node)
        if isinstance(node, BANNED_AST_NODES):
            raise _ScanFail(f"code_scan_banned_node:{type(node).__name__}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = _norm_ident(alias.name)
                if "." in mod or mod not in SAFE_PY_SYMBOLS:
                    tag = "dotted_import" if "." in mod else "forbidden_module"
                    raise _ScanFail(f"code_scan_{tag}:{mod}")
                bound = _alias_ok(alias.asname or alias.name, check_from=True)
                mod_aliases[bound] = mod
        elif isinstance(node, ast.ImportFrom):
            mod = _norm_ident(node.module or "")
            if node.level > 0:
                raise _ScanFail("code_scan_relative_import")
            if not mod or "." in mod or mod not in SAFE_PY_SYMBOLS:
                raise _ScanFail(f"code_scan_forbidden_module:{mod}")
            allowed = SAFE_PY_SYMBOLS[mod]
            for alias in node.names:
                sym = _norm_ident(alias.name)
                if sym == "*":
                    raise _ScanFail(f"code_scan_wildcard_import:{mod}")
                if sym not in allowed:
                    raise _ScanFail(f"code_scan_forbidden_symbol:{mod}.{sym}")
                bound = _alias_ok(alias.asname or alias.name, check_from=False)
                from_aliases[bound] = f"{mod}.{sym}"
        for child in reversed(list(ast.iter_child_nodes(node))):
            parent_map[id(child)] = node
            stack.append((child, depth + 1))
    return nodes, parent_map, mod_aliases, from_aliases


def _is_main_guard_name(node: ast.Name, parent_map: dict[int, ast.AST]) -> bool:
    cmp_node = parent_map.get(id(node))
    is_valid_cmp = (
        node.id == "__name__"
        and isinstance(node.ctx, ast.Load)
        and isinstance(cmp_node, ast.Compare)
        and len(cmp_node.ops) == 1
        and isinstance(cmp_node.ops[0], (ast.Eq, ast.NotEq))
        and len(cmp_node.comparators) == 1
    )
    if not is_valid_cmp:
        return False
    if cmp_node.left is node:
        other = cmp_node.comparators[0]
    elif cmp_node.comparators[0] is node:
        other = cmp_node.left
    else:
        return False
    if_node = parent_map.get(id(cmp_node))
    return (
        isinstance(if_node, ast.If)
        and if_node.test is cmp_node
        and isinstance(other, ast.Constant)
        and other.value == "__main__"
    )


def _resolve_fq(fn: ast.AST, mod_aliases: dict[str, str], from_aliases: dict[str, str]) -> str:
    if isinstance(fn, ast.Name):
        return from_aliases.get(_norm_ident(fn.id), "")
    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
        mod = mod_aliases.get(_norm_ident(fn.value.id))
        if mod is not None:
            return f"{mod}.{_norm_ident(fn.attr)}"
    return ""


def _call_arg(node: ast.Call, pos: int, names: tuple[str, ...]) -> ast.AST | None:
    if len(node.args) > pos:
        return node.args[pos]
    for kw in node.keywords:
        if kw.arg in names:
            return kw.value
    return None


def _pow_pair(node: ast.AST) -> tuple[ast.AST, ast.AST] | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return node.left, node.right
    is_pow_call = (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and _norm_ident(node.func.id) == "pow"
        and len(node.args) <= 3
    )
    if not is_pow_call:
        return None
    if len(node.args) == 3:
        ok = isinstance(node.args[2], ast.Constant) and node.args[2].value is None and not node.keywords
        return (node.args[0], node.args[1]) if ok else None
    kws: dict[str, ast.AST] = {}
    for kw in node.keywords:
        if kw.arg in ("base", "exp"):
            kws[kw.arg] = kw.value
        elif kw.arg == "mod" and isinstance(kw.value, ast.Constant) and kw.value.value is None:
            continue
        else:
            return None
    base = node.args[0] if node.args else kws.get("base")
    exp = node.args[1] if len(node.args) >= 2 else kws.get("exp")
    if base is not None and exp is not None and len(node.args) + len(kws) == 2:
        return base, exp
    return None


def _const_num(node: ast.AST | None) -> int | float | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if type(node.value) is int:
            return _clamp(node.value)
        return node.value if math.isfinite(node.value) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _const_num(node.operand)
        if val is None:
            return None
        return val if isinstance(node.op, ast.UAdd) else -val
    pair = _pow_pair(node)
    if pair is None and isinstance(node, ast.BinOp):
        pair = (node.left, node.right)
    if pair is None:
        return None
    left_val = _const_num(pair[0])
    right_val = _const_num(pair[1])
    if left_val is None or right_val is None:
        return None
    if not isinstance(node, ast.BinOp) or isinstance(node.op, ast.Pow):
        if type(left_val) is not int or type(right_val) is not int or right_val < 0:
            return None
        if abs(left_val) <= 1:
            return 1 if (left_val == 1 or right_val % 2 == 0) else left_val
        is_big = right_val > 30 or (abs(left_val) > 10 and right_val > 9)
        if is_big:
            return _CONST_CAP if (right_val % 2 == 0 or left_val > 0) else -_CONST_CAP
        return _clamp(left_val**right_val)
    if isinstance(node.op, ast.LShift):
        if type(left_val) is not int or type(right_val) is not int or right_val < 0:
            return None
        if left_val == 0:
            return 0
        if right_val > 30:
            return _CONST_CAP if left_val > 0 else -_CONST_CAP
        return _clamp(left_val << right_val)
    op_fn = _CONST_OPS.get(type(node.op))
    if op_fn is None:
        return None
    res = op_fn(left_val, right_val)
    if type(res) is int:
        return _clamp(res)
    return res if math.isfinite(res) else None


def _const_seq_len(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return len(node.value)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for seq_node, count_node in ((node.left, node.right), (node.right, node.left)):
            seq_len = _const_seq_len(seq_node)
            count = _const_num(count_node)
            if seq_len is not None and type(count) is int:
                return 0 if (seq_len == 0 or count <= 0) else min(_CONST_CAP, seq_len * count)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left_len = _const_seq_len(node.left)
        right_len = _const_seq_len(node.right)
        if left_len is not None and right_len is not None:
            return min(_CONST_CAP, left_len + right_len)
    return None


def _shift_bits(node: ast.AST) -> int | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        left_bits = _shift_bits(node.left)
        shift = _const_num(node.right)
        if left_bits == 0:
            return 0
        if left_bits is None or type(shift) is not int or shift < 0:
            return None
        return min(_CONST_CAP, left_bits + shift)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left_bits = _shift_bits(node.left)
        right_bits = _shift_bits(node.right)
        if left_bits == 0 or right_bits == 0:
            return 0
        if left_bits is not None and right_bits is not None:
            return min(_CONST_CAP, left_bits + right_bits)
        return None
    pair = _pow_pair(node)
    if pair is not None:
        base = _const_num(pair[0])
        exp = _const_num(pair[1])
        if type(base) is int and type(exp) is int and exp >= 0 and abs(base) > 1:
            return min(_CONST_CAP, max(1, (abs(base).bit_length() - 1) * exp + 1))
    val = _const_num(node)
    if type(val) is not int:
        return None
    return 0 if val == 0 else abs(val).bit_length()


def _range_len(node: ast.AST) -> int | None:
    is_range = (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and _norm_ident(node.func.id) == "range"
        and 1 <= len(node.args) <= 3
        and not node.keywords
    )
    if not is_range:
        return None
    vals = [_const_num(arg) for arg in node.args]
    if any(type(v) is not int for v in vals):
        return None
    if len(vals) == 1:
        start, stop, step = 0, vals[0], 1
    elif len(vals) == 2:
        start, stop, step = vals[0], vals[1], 1
    else:
        start, stop, step = vals[0], vals[1], vals[2]
    if step == 0:
        return None
    try:
        return min(_CONST_CAP, len(range(start, stop, step)))
    except (OverflowError, ValueError):
        return _CONST_CAP


def _bounded_comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    k_eff = min(k, n - k)
    prod = 1
    for i in range(1, k_eff + 1):
        prod = prod * (n - k_eff + i) // i
        if prod > _CONST_CAP:
            return _CONST_CAP
    return prod


def _bounded_perm(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    prod = 1
    for val in range(n, n - k, -1):
        prod *= val
        if prod > _CONST_CAP:
            return _CONST_CAP
    return prod


def _itertools_size(
    node: ast.Call,
    mod_aliases: dict[str, str],
    from_aliases: dict[str, str],
) -> int | str | None:
    fq = _resolve_fq(node.func, mod_aliases, from_aliases)
    if fq in ("itertools.count", "itertools.cycle"):
        return "unbounded"
    if fq == "itertools.repeat":
        times_node = _call_arg(node, 1, ("times",))
        if times_node is None or (isinstance(times_node, ast.Constant) and times_node.value is None):
            return "unbounded"
        times = _const_num(times_node)
        if type(times) is int:
            return max(0, min(_CONST_CAP, times))
        return None
    if fq == "itertools.product":
        repeat_node = next((kw.value for kw in node.keywords if kw.arg == "repeat"), None)
        repeat = 1 if repeat_node is None else _const_num(repeat_node)
        if type(repeat) is not int:
            return None
        if repeat <= 0 or not node.args:
            return 1
        base_prod = 1
        has_unbounded = False
        for arg in node.args:
            size = _iter_len(arg, mod_aliases, from_aliases)
            if size == "unbounded":
                has_unbounded = True
            elif type(size) is int:
                if size == 0:
                    return 0
                base_prod = min(_CONST_CAP, base_prod * size)
            else:
                return None
        if has_unbounded:
            return "unbounded"
        if base_prod == 1:
            return 1
        total = 1
        for _ in range(repeat):
            total *= base_prod
            if total > _CONST_CAP:
                return _CONST_CAP
        return total
    if fq in _ITERTOOLS_COMBINATORIC:
        if not node.args:
            return None
        it_len = _iter_len(node.args[0], mod_aliases, from_aliases)
        if it_len == "unbounded":
            return "unbounded"
        if type(it_len) is not int:
            return None
        r_node = _call_arg(node, 1, ("r",))
        if fq == "itertools.permutations":
            if r_node is None or (isinstance(r_node, ast.Constant) and r_node.value is None):
                return _bounded_perm(it_len, it_len)
            r_val = _const_num(r_node)
            return _bounded_perm(it_len, r_val) if type(r_val) is int else None
        r_val = _const_num(r_node)
        if type(r_val) is not int:
            return None
        if fq == "itertools.combinations":
            return _bounded_comb(it_len, r_val)
        if r_val < 0:
            return 0
        if r_val == 0:
            return 1
        if it_len == 0:
            return 0
        return _bounded_comb(it_len + r_val - 1, r_val)
    return None


def _iter_len(
    node: ast.AST,
    mod_aliases: dict[str, str],
    from_aliases: dict[str, str],
) -> int | str | None:
    rng_len = _range_len(node)
    if rng_len is not None:
        return rng_len
    seq_len = _const_seq_len(node)
    if seq_len is not None:
        return seq_len
    if isinstance(node, ast.Call):
        return _itertools_size(node, mod_aliases, from_aliases)
    return None


def _is_huge_iter(
    node: ast.AST,
    mod_aliases: dict[str, str],
    from_aliases: dict[str, str],
    *,
    block_unbounded: bool,
) -> tuple[bool, str]:
    size = _iter_len(node, mod_aliases, from_aliases)
    if size == "unbounded":
        if block_unbounded:
            return True, "code_scan_dos_alloc"
        return False, ""
    if type(size) is int and size > _MAX_SEQ_ALLOC:
        return True, "code_scan_dos_alloc"
    return False, ""


def _operand_const_val(operand: ast.AST) -> tuple[Any, bool]:
    if isinstance(operand, ast.Constant):
        return operand.value, True
    val = _const_num(operand)
    return val, val is not None


def _const_bool(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.Dict):
        return bool(node.keys)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return bool(node.elts)
    if isinstance(node, ast.NamedExpr):
        return _const_bool(node.value)
    if isinstance(node, ast.BinOp):
        num = _const_num(node)
        return None if num is None else bool(num)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        val = _const_bool(node.operand)
        return None if val is None else not val
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        vals = [_const_bool(v) for v in node.values]
        short = isinstance(node.op, ast.Or)
        if short in vals:
            return short
        if all(v is not None for v in vals):
            return not short
        return None
    if isinstance(node, ast.Compare) and node.ops and len(node.ops) == len(node.comparators):
        left_val, left_ok = _operand_const_val(node.left)
        if not left_ok:
            return None
        for op, comp in zip(node.ops, node.comparators):
            cmp_fn = _CMP_OPS.get(type(op))
            right_val, right_ok = _operand_const_val(comp)
            if cmp_fn is None or not right_ok:
                return None
            try:
                if not cmp_fn(left_val, right_val):
                    return False
            except TypeError:
                return None
            left_val = right_val
        return True
    return None


def _has_loop_exit(body: list[ast.stmt]) -> bool:
    stack: list[tuple[ast.AST, bool]] = [(stmt, False) for stmt in body]
    while stack:
        cur, in_loop = stack.pop()
        if isinstance(cur, (ast.Return, ast.Raise)) or (not in_loop and isinstance(cur, ast.Break)):
            return True
        if not isinstance(cur, (ast.FunctionDef, ast.ClassDef, ast.Lambda)):
            sub_loop = in_loop or isinstance(cur, (ast.For, ast.While))
            for child in ast.iter_child_nodes(cur):
                stack.append((child, sub_loop))
    return False


def _check_dos_call(
    node: ast.Call,
    mod_aliases: dict[str, str],
    from_aliases: dict[str, str],
    *,
    partial_depth: int = 0,
) -> tuple[bool, str]:
    fn = node.func
    fname = _norm_ident(fn.id) if isinstance(fn, ast.Name) else ""
    attr = _norm_ident(fn.attr) if isinstance(fn, ast.Attribute) else ""
    a0 = node.args[0] if node.args else None
    n0 = _const_num(a0)
    fq = _resolve_fq(fn, mod_aliases, from_aliases)

    if fq == "functools.partial" and node.args and partial_depth < _MAX_PARTIAL_DEPTH:
        synthetic = ast.Call(func=node.args[0], args=list(node.args[1:]), keywords=list(node.keywords))
        syn_res = _check_dos_node(synthetic, mod_aliases, from_aliases, partial_depth=partial_depth + 1)
        if not syn_res[0]:
            return syn_res
        rng_len = _range_len(synthetic)
        if rng_len is not None and rng_len > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
        it_size = _itertools_size(synthetic, mod_aliases, from_aliases)
        if type(it_size) is int and it_size > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"

    if fq == "itertools.repeat":
        times_node = _call_arg(node, 1, ("times",))
        times_val = _const_num(times_node)
        if type(times_val) is int and times_val > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"

    if fname in _RANGE_CONSUMERS:
        block_unbounded = fname in _UNBOUNDED_CONSUMERS
        for arg in node.args:
            huge, reason = _is_huge_iter(arg, mod_aliases, from_aliases, block_unbounded=block_unbounded)
            if huge:
                return False, reason

    if attr == "fromkeys" and a0 is not None:
        huge, reason = _is_huge_iter(a0, mod_aliases, from_aliases, block_unbounded=True)
        if huge:
            return False, reason

    if fname == "int" and a0 is not None and (_const_seq_len(a0) or 0) > 4300:
        return False, "code_scan_dos_alloc"

    if (fname in ("bytes", "bytearray") or attr in _PAD_METHODS) and type(n0) is int and n0 > _MAX_SEQ_ALLOC:
        return False, "code_scan_dos_alloc"

    if isinstance(fn, ast.Attribute) and attr == "expandtabs":
        tab_node = _call_arg(node, 0, ("tabsize",))
        tabsize = 8 if tab_node is None else _const_num(tab_node)
        if type(tabsize) is int:
            if tabsize > _MAX_SEQ_ALLOC:
                return False, "code_scan_dos_alloc"
            if tabsize > 0:
                recv_len = _const_seq_len(fn.value)
                if recv_len is not None and recv_len * tabsize > _MAX_SEQ_ALLOC:
                    return False, "code_scan_dos_alloc"

    if fname == "format":
        spec = _call_arg(node, 1, ("format_spec",))
        if isinstance(spec, ast.Constant) and isinstance(spec.value, str):
            return _check_format_string(spec.value, 1)

    if isinstance(fn, ast.Attribute) and attr == "format":
        if isinstance(fn.value, ast.Constant) and isinstance(fn.value.value, str):
            try:
                nested = any(fs and "{" in fs for _, _, fs, _ in _FORMATTER.parse(fn.value.value))
            except ValueError:
                nested = False
            if nested:
                all_vals = [*node.args, *(kw.value for kw in node.keywords)]
                for arg in all_vals:
                    val = _const_num(arg)
                    if val is not None and abs(val) > _MAX_SEQ_ALLOC:
                        return False, "code_scan_dos_alloc"

    if fq in ("math.factorial", "math.perm", "math.comb"):
        n_node = _call_arg(node, 0, ("n", "x"))
        n_val = _const_num(n_node)
        if type(n_val) is int and n_val > _MAX_CONST_EXP:
            k_node = _call_arg(node, 1, ("k",))
            k_val = _const_num(k_node)
            k_ok = (
                fq != "math.factorial"
                and k_node is not None
                and type(k_val) is int
                and k_val in (0, 1)
            )
            if not k_ok:
                return False, "code_scan_dos_factorial"

    return True, ""


def _check_dos_node(
    node: ast.AST,
    mod_aliases: dict[str, str],
    from_aliases: dict[str, str],
    *,
    partial_depth: int = 0,
) -> tuple[bool, str]:
    pair = _pow_pair(node)
    if pair is not None:
        exp = _const_num(pair[1])
        is_bad = _pow_pair(pair[0]) is not None or _pow_pair(pair[1]) is not None
        if is_bad or (exp is not None and abs(exp) > _MAX_CONST_EXP):
            return False, "code_scan_dos_power"
        return True, ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        if (_shift_bits(node) or 0) > _MAX_CONST_EXP:
            return False, "code_scan_dos_shift"
        return True, ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if (_const_seq_len(node) or 0) > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
        if (_shift_bits(node) or 0) > _MAX_CONST_EXP:
            return False, "code_scan_dos_shift"
        return True, ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        if (_const_seq_len(node) or 0) > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
        return True, ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _check_printf_mod(node)
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        for gen in node.generators:
            huge, reason = _is_huge_iter(gen.iter, mod_aliases, from_aliases, block_unbounded=True)
            if huge:
                return False, reason
        return True, ""
    if isinstance(node, ast.For):
        size = _iter_len(node.iter, mod_aliases, from_aliases)
        if size == "unbounded" and not _has_loop_exit(node.body):
            return False, "code_scan_infinite_loop"
        if type(size) is int and size > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
        return True, ""
    if isinstance(node, ast.FormattedValue) and isinstance(node.format_spec, ast.JoinedStr):
        for part in node.format_spec.values:
            if isinstance(part, ast.FormattedValue):
                if abs(_const_num(part.value) or 0) > _MAX_SEQ_ALLOC:
                    return False, "code_scan_dos_alloc"
                spec_str = part.value.value if isinstance(part.value, ast.Constant) else None
            elif isinstance(part, ast.Constant):
                spec_str = part.value
            else:
                spec_str = None
            if isinstance(spec_str, str):
                res = _check_format_string(spec_str, 1)
                if not res[0]:
                    return res
        return True, ""
    if isinstance(node, ast.Call):
        return _check_dos_call(node, mod_aliases, from_aliases, partial_depth=partial_depth)
    if isinstance(node, ast.While) and _const_bool(node.test) is True and not _has_loop_exit(node.body):
        return False, "code_scan_infinite_loop"
    return True, ""


def _validate_node(node: ast.AST, parent_map: dict[int, ast.AST], mod_aliases: dict[str, str]) -> tuple[bool, str]:
    if isinstance(node, ast.ClassDef) and (node.bases or node.keywords):
        return False, "code_scan_class_inheritance_or_metaclass"
    for cls, attr, kind in _BINDING_ATTRS:
        if isinstance(node, cls):
            val = getattr(node, attr)
            if val is None:
                return True, ""
            is_init = (
                isinstance(node, ast.FunctionDef)
                and _norm_ident(val) == "__init__"
                and isinstance(parent_map.get(id(node)), ast.ClassDef)
                and not node.decorator_list
            )
            if is_init:
                return True, ""
            return _check_ident(val, kind=kind, check_alias_shadow=True, mod_aliases=mod_aliases)
    if isinstance(node, ast.MatchClass):
        for raw_attr in node.kwd_attrs:
            attr_name = _norm_ident(raw_attr)
            if attr_name.startswith("_") or attr_name in FORBIDDEN_ATTRS or attr_name == "format":
                return False, f"code_scan_forbidden_match_attr:{attr_name}"
        return True, ""
    if isinstance(node, ast.Nonlocal):
        for raw_name in node.names:
            res = _check_ident(raw_name, kind="name", check_alias_shadow=True, mod_aliases=mod_aliases)
            if not res[0]:
                return res
        return True, ""
    if isinstance(node, ast.Attribute):
        attr = _norm_ident(node.attr)
        if attr.startswith("_") or attr in FORBIDDEN_ATTRS:
            tag = "private" if attr.startswith("_") else "forbidden"
            return False, f"code_scan_{tag}_attr:{attr}"
        if attr == "format":
            parent = parent_map.get(id(node))
            if not (isinstance(parent, ast.Call) and parent.func is node):
                return False, "code_scan_unbound_format"
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return _check_format_string(node.value.value)
            return False, "code_scan_dynamic_format_receiver"
    elif isinstance(node, ast.Name) and not _is_main_guard_name(node, parent_map):
        ident = _norm_ident(node.id)
        if _is_dunder(ident) or ident in FORBIDDEN_BUILTINS:
            tag = "dunder_name" if _is_dunder(ident) else "forbidden_builtin"
            return False, f"code_scan_{tag}:{ident}"
        if ident in mod_aliases:
            parent = parent_map.get(id(node))
            if not isinstance(node.ctx, ast.Load):
                return False, f"code_scan_module_alias_shadow:{ident}"
            if not (isinstance(parent, ast.Attribute) and parent.value is node):
                return False, f"code_scan_module_escape:{ident}"
            if not isinstance(parent.ctx, ast.Load):
                return False, f"code_scan_module_mutation:{ident}"
            mod_name = mod_aliases[ident]
            sym = _norm_ident(parent.attr)
            if sym not in SAFE_PY_SYMBOLS[mod_name]:
                return False, f"code_scan_forbidden_symbol:{mod_name}.{sym}"
    return True, ""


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
    for node in nodes:
        dos_res = _check_dos_node(node, mod_aliases, from_aliases)
        if not dos_res[0]:
            return dos_res
        val_res = _validate_node(node, parent_map, mod_aliases)
        if not val_res[0]:
            return val_res
    return True, "code_scan_ok"


def extract_write_provenance(args: dict[str, Any]) -> tuple[list[str], str | bytes | None, bool]:
    """Return (unique_realpaths, single_content_or_None, ambiguous); caller evicts on ambiguous=True."""
    if not isinstance(args, dict):
        return [], None, True
    dir_vals_raw: list[str] = []
    for k, v in args.items():
        if isinstance(k, str) and _norm_ident(k).strip().lower() in ("dir", "directory"):
            if isinstance(v, str) and v.strip():
                dir_vals_raw.append(v)
    dir_vals = list(dict.fromkeys(dir_vals_raw))
    realpaths: list[str] = []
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
                if kn == "filename" and dir_vals and "/" not in v and "\\" not in v:
                    cands = [f"{d.rstrip('/')}/{v}" for d in dir_vals]
                    ambiguous = ambiguous or len(dir_vals) > 1
                else:
                    cands = [v]
                for raw_path in cands:
                    rp = os.path.realpath(raw_path)
                    if rp not in realpaths:
                        realpaths.append(rp)
        if k in _FS["_WRITE_CONTENT_KEYS"] or kn in _FS["_WRITE_CONTENT_KEYS"]:
            ambiguous = ambiguous or norm != k
            content_hits.append(v)
    bad = ambiguous or len(realpaths) != 1 or len(content_hits) != 1 or not isinstance(content_hits[0], (str, bytes))
    if bad:
        return realpaths, None, True
    return realpaths, content_hits[0], False


def record_written_file(path: str, content: str | bytes, session_id: str) -> dict[str, Any]:
    digest = ""
    ok = False
    reason = "code_scan_invalid_content"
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
    in_single = False
    in_double = False
    meta_out = _FS["_META_OUTSIDE_SINGLE"]
    meta_unq = _FS["_META_UNQUOTED_ONLY"]
    for ch in cmd:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and (ch in meta_out or (not in_double and ch in meta_unq)):
            return True
    return in_single or in_double


def _verify_file_execution(
    path: str,
    provenance: dict[str, dict[str, Any]] | None,
    *,
    session_id: str | None = None,
) -> tuple[bool, str]:
    if not isinstance(path, str) or not path or "\x00" in path or not os.path.isabs(path):
        is_rel = isinstance(path, str) and bool(path) and "\x00" not in path
        return False, "code_scan_relative_path" if is_rel else "code_scan_invalid_path"
    realp = os.path.realpath(path)
    entry = provenance.get(realp) if isinstance(provenance, dict) else None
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
    cmd: Any,
    provenance: dict[str, dict[str, Any]] | None,
    *,
    session_id: str | None = None,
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
        if not isinstance(key, str) or not key.isascii() or _norm_ident(key) != key:
            return False
        low = key.lower()
        if low in seen:
            return False
        seen.add(low)
    return True


def _valid_timeout(val: Any) -> bool:
    if val is None:
        return True
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0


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
    if not isinstance(args, dict):
        return False, "code_scan_unscannable_runtime"
    if not _check_arg_keys(args):
        return False, "code_scan_forbidden_arg"
    safe_meta = _FS["_SAFE_META_KEYS"]
    path_keys = _TP["_PATH_KEYS"]
    lang_keys = _TP["_LANGUAGE_KEYS"]
    for key in safe_meta:
        if key in args and not _valid_timeout(args[key]):
            return False, f"code_scan_forbidden_arg:{key}"
    code_keys = _TP["_INLINE_CODE_KEYS"] if (is_code_tool or is_python_tool) else _ALWAYS_CODE_KEYS
    if is_shell_tool:
        allowed_keys = set(_SHELL_CMD_KEYS) | safe_meta
        payload_keys = _SHELL_CMD_KEYS
    else:
        allowed_keys = set(code_keys + path_keys + lang_keys + _SHELL_CMD_KEYS) | safe_meta
        payload_keys = code_keys + path_keys + _SHELL_CMD_KEYS
    has_payload = any(args.get(k) is not None for k in payload_keys)
    bad_key = next((k for k in args if k not in allowed_keys), None)
    if bad_key is not None or not has_payload:
        unscannable = (bad_key is not None and not has_payload) or (
            bad_key is None and (is_shell_tool or (is_code_tool and not is_python_tool))
        )
        if unscannable:
            return False, "code_scan_unscannable_runtime"
        if bad_key is not None:
            return False, f"code_scan_forbidden_arg:{bad_key}"
        return False, "code_scan_missing_code"

    if not is_shell_tool:
        for key in lang_keys:
            lang = args.get(key)
            if lang is None:
                continue
            if not isinstance(lang, str) or lang.strip().lower() not in _FS["_ALLOWED_LANGUAGES"]:
                return False, "code_scan_unscannable_runtime"
        for key in code_keys:
            code = args.get(key)
            if code is None:
                continue
            is_cells = isinstance(code, list) and bool(code) and all(isinstance(c, str) for c in code)
            if not is_cells and not isinstance(code, str):
                return False, "code_scan_missing_code"
            parts = [*code, "\n".join(code)] if is_cells else [code]
            for part in parts:
                scan_res = scan_python_source(part)
                if not scan_res[0]:
                    return scan_res
        for key in path_keys:
            path = args.get(key)
            if path is None:
                continue
            if not isinstance(path, str):
                return False, "code_scan_invalid_path"
            file_res = _verify_file_execution(path, provenance, session_id=session_id)
            if not file_res[0]:
                return file_res
    for key in _SHELL_CMD_KEYS:
        cmd = args.get(key)
        if cmd is None:
            continue
        cmd_res = _scan_shell_command(cmd, provenance, session_id=session_id)
        if not cmd_res[0]:
            return cmd_res
    return True, "code_scan_ok"
