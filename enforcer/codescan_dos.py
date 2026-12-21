"""Static constant-propagation and resource-exhaustion (DoS) analyzer for `enforcer.codescan`."""
from __future__ import annotations

import ast
import math
import re
import string
import unicodedata
from operator import add, eq, ge, gt, is_, is_not, le, lt, mul, ne, sub
from typing import Any, Callable, NamedTuple

_OK: tuple[bool, str] = (True, "")
_MAX_FORMAT_DEPTH = 4
_MAX_CONST_EXP = 1000
_MAX_DECIMAL_EXP = 1000
_MAX_SEQ_ALLOC = 100_000
_MAX_LOOP_ITERS = 1_000_000
_MAX_REGEX_REPEAT = 1000
_MAX_CONST_PROP_PASSES = 16
_CONST_CAP = 10**9
_MAX_PARTIAL_DEPTH = 4
_MAX_CALL_CHECK_DEPTH = 4

_SEQ_NODES = (ast.List, ast.Tuple, ast.Set)
_COMP_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_MUTATED_DECL_NODES = (ast.FunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs, ast.MatchStar)
_SEQ_CTORS = frozenset({"list", "tuple", "set", "frozenset", "bytes", "bytearray", "dict"})
_RANGE_CONSUMERS = _SEQ_CTORS | frozenset(
    {"sum", "min", "max", "any", "all", "sorted", "enumerate", "reversed", "zip", "map", "filter"}
)
_UNBOUNDED_CONSUMERS = _SEQ_CTORS | frozenset({"sum", "min", "max", "any", "all", "sorted"})
_UNBOUNDED_ITER_METHODS = frozenset({"extend", "extendleft", "update", "join", "fromkeys"})
_UNBOUNDED_ITER_FQS = frozenset({"itertools.count", "itertools.cycle", "itertools.repeat"})
_PASSTHROUGH_ITER_FQS = frozenset({
    "itertools.groupby", "itertools.accumulate", "itertools.pairwise", "itertools.batched",
    "itertools.dropwhile", "itertools.takewhile", "itertools.filterfalse", "itertools.starmap", "itertools.tee",
})
_UNBOUNDED_FQ_CONSUMERS = _PASSTHROUGH_ITER_FQS | frozenset({
    "collections.deque", "collections.Counter", "collections.OrderedDict", "collections.defaultdict",
    "itertools.chain", "itertools.compress", "itertools.zip_longest",
    "heapq.merge", "heapq.heapify", "csv.reader", "csv.DictReader",
    "statistics.mean", "statistics.fmean", "statistics.median", "statistics.median_low",
    "statistics.median_high", "statistics.mode", "statistics.multimode",
    "statistics.stdev", "statistics.pstdev", "statistics.variance", "statistics.pvariance",
    "math.fsum", "math.prod", "math.sumprod",
})
_GUARDED_VALUE_NAMES = frozenset({"pow", "range", "bytes"})
_ITERTOOLS_COMBINATORIC = frozenset({
    "itertools.product", "itertools.permutations",
    "itertools.combinations", "itertools.combinations_with_replacement",
})
_GUARDED_VALUE_FQS = _ITERTOOLS_COMBINATORIC | _UNBOUNDED_ITER_FQS | frozenset({
    "itertools.tee", "math.pow", "math.factorial", "math.comb", "math.perm",
    "functools.partial", "decimal.Decimal", "fractions.Fraction",
})
_STAR_GUARDED_NAMES = frozenset({"pow", "range", "bytes", "bytearray", "format"})
_STAR_GUARDED_FQS = frozenset({
    "math.pow", "math.factorial", "math.comb", "math.perm", "itertools.repeat",
    "itertools.islice", "itertools.product", "decimal.Decimal", "fractions.Fraction",
})
_RE_PATTERN_FQS = frozenset({
    "re.compile", "re.match", "re.search", "re.fullmatch",
    "re.findall", "re.finditer", "re.split", "re.sub", "re.subn",
})
_PAD_METHODS = frozenset({"zfill", "ljust", "rjust", "center"})
_ITER_FOLD_FQS = {"itertools.chain": "sum", "itertools.zip_longest": "max"}
_ITER_BUILTIN_SPECS: dict[str, tuple[str, int]] = {
    "enumerate": ("one", 0), "reversed": ("one", 0), "iter": ("one", 0),
    "filter": ("exact2", 1), "zip": ("min", 0), "map": ("min", 1),
}
_ALLOC_ARG_SPECS: dict[str, tuple[int, tuple[str, ...]]] = {
    "itertools.repeat": (1, ("times",)),
    "itertools.tee": (1, ("n",)),
    "collections.deque": (1, ("maxlen",)),
    "statistics.quantiles": (1, ("n",)),
    "random.choices": (1, ("k",)),
    "random.sample": (1, ("k",)),
    "random.randbytes": (0, ()),
}
_ITER_ARG_SPECS: dict[str, tuple[int, tuple[str, ...]]] = {
    "itertools.tee": (0, ()),
    "collections.deque": (0, ()),
    "heapq.nlargest": (1, ("iterable",)),
    "heapq.nsmallest": (1, ("iterable",)),
    "functools.reduce": (1, ("iterable",)),
}
_FMT_NUM_RE = re.compile(r"\d+")
_DEC_EXP_RE = re.compile(r"[eE]([+-]?\d+)")
_RE_QUANT_RE = re.compile(r"\{(\d+)(?:,(\d*))?\}")
_PRINTF_SPEC_RE = re.compile(
    r"%%|%(?:\([^)]*\))?[#0\- +]*(\*|\d+)?(?:\.(\*|\d+))?[hlL]?[diouxXeEfFgGcrsab%]"
)
_CMP_OPS = {ast.Eq: eq, ast.NotEq: ne, ast.Is: is_, ast.IsNot: is_not, ast.Lt: lt, ast.LtE: le, ast.Gt: gt, ast.GtE: ge}
_CONST_OPS = {ast.Add: add, ast.Sub: sub, ast.Mult: mul}
_FORMATTER = string.Formatter()


class _ScanEnv(NamedTuple):
    mod_aliases: dict[str, str]
    from_aliases: dict[str, str]
    const_vals: dict[str, Any]
    const_seq_lens: dict[str, int]
    const_iters: dict[str, int | str]
    fn_aliases: dict[str, tuple[ast.AST, list[ast.AST], list[ast.keyword]]]
    const_containers: dict[str, tuple[Any, ...] | dict[Any, Any]]
    fn_defs: dict[str, tuple[list[str], list[ast.stmt] | ast.expr]]
    safe_builtins: frozenset[str]
    const_bits: dict[str, int]
    const_dec_exp: dict[str, int]


_EMPTY_ENV = _ScanEnv({}, {}, {}, {}, {}, {}, {}, {}, frozenset(), {}, {})


def _clamp(value: int) -> int:
    return max(-_CONST_CAP, min(_CONST_CAP, value))


def _norm_ident(name: str) -> str:
    return unicodedata.normalize("NFKC", name)


def _name_id(node: ast.AST) -> str:
    return _norm_ident(node.id) if isinstance(node, ast.Name) else ""


def _attr_id(node: ast.AST) -> str:
    return _norm_ident(node.attr) if isinstance(node, ast.Attribute) else ""


def _is_const_none(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _num_too_large(raw: str, max_digits: int, limit: int) -> bool:
    stripped = raw.lstrip("+-").lstrip("0")
    return bool(stripped and (len(stripped) > max_digits or int(stripped) > limit))


def _lookup_const(node: ast.AST, env: _ScanEnv) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        return True, node.value
    ident = _name_id(node)
    return (True, env.const_vals[ident]) if ident in env.const_vals else (False, None)


def _call_arg(node: ast.Call, pos: int, names: tuple[str, ...]) -> ast.AST | None:
    if len(node.args) > pos:
        return node.args[pos]
    return next((kw.value for kw in node.keywords if kw.arg in names), None)


def _int_arg(node: ast.Call, pos: int, names: tuple[str, ...], env: _ScanEnv) -> int | None:
    val = _const_num(_call_arg(node, pos, names), env)
    return val if type(val) is int else None


def _check_iter_ok(node: ast.AST, env: _ScanEnv, *, block_unbounded: bool = True) -> tuple[bool, str]:
    size = _iter_len(node, env)
    if (size == "unbounded" and block_unbounded) or (type(size) is int and size > _MAX_SEQ_ALLOC):
        return False, "code_scan_dos_alloc"
    return _OK


def _check_iters_ok(nodes: list[ast.AST], env: _ScanEnv, *, block_unbounded: bool = True) -> tuple[bool, str]:
    for arg in nodes:
        res = _check_iter_ok(arg, env, block_unbounded=block_unbounded)
        if not res[0]:
            return res
    return _OK


def _parse_fmt_parts(template: str) -> list[Any] | None:
    try:
        return list(_FORMATTER.parse(template))
    except ValueError:
        return None


def _check_format_string(template: str, depth: int = 0) -> tuple[bool, str]:
    if depth > _MAX_FORMAT_DEPTH:
        return False, "code_scan_format_nesting_too_deep"
    if depth > 0 and any(_num_too_large(n, 6, _MAX_SEQ_ALLOC) for n in _FMT_NUM_RE.findall(template)):
        return False, "code_scan_dos_alloc"
    parts = _parse_fmt_parts(template)
    if parts is None:
        return False, "code_scan_invalid_format_string"
    for _lit, field_name, format_spec, _conv in parts:
        if field_name is not None and any(ch in field_name for ch in ".[]{}"):
            return False, "code_scan_unsafe_format_field"
        if format_spec:
            res = _check_format_string(format_spec, depth + 1)
            if not res[0]:
                return res
    return _OK


def _const_scalar(node: ast.AST | None, env: _ScanEnv = _EMPTY_ENV) -> Any:
    if node is None:
        return None
    found, val = _lookup_const(node, env)
    if found:
        if isinstance(node, ast.Name) or isinstance(val, (bool, str, bytes)):
            return val
        if type(val) is int:
            return _clamp(val)
        return val if (type(val) is float and math.isfinite(val)) else None
    if isinstance(node, ast.Subscript):
        cont, idx = _resolve_container(node.value, env), _const_scalar(node.slice, env)
        if cont is not None and idx is not None:
            try:
                return cont[idx]
            except (IndexError, KeyError, TypeError):
                return None
    num = _const_num(node, env)
    return num if num is not None else _const_str(node, env)


def _resolve_dict_node(node: ast.Dict, env: _ScanEnv) -> dict[Any, Any] | None:
    out: dict[Any, Any] = {}
    for k_node, v_node in zip(node.keys, node.values, strict=True):
        k_val = None if k_node is None else _const_scalar(k_node, env)
        v_val = None if k_val is None else _const_scalar(v_node, env)
        if k_val is None or v_val is None:
            return None
        try:
            out[k_val] = v_val
        except TypeError:
            return None
    return out


def _resolve_container(node: ast.AST | None, env: _ScanEnv = _EMPTY_ENV) -> tuple[Any, ...] | dict[Any, Any] | None:
    if isinstance(node, ast.Name):
        return env.const_containers.get(_norm_ident(node.id))
    if isinstance(node, ast.Dict):
        return _resolve_dict_node(node, env)
    if not isinstance(node, (ast.Tuple, ast.List)):
        return None
    elts: list[Any] = []
    for elt in node.elts:
        if isinstance(elt, ast.Starred):
            return None
        val = _const_scalar(elt, env)
        if val is None and not _is_const_none(elt):
            return None
        elts.append(val)
    return tuple(elts)


def _safe_fmt_val(node: ast.AST, env: _ScanEnv, *, has_spec: bool) -> tuple[bool, Any]:
    val = _const_scalar(node, env)
    if val is None or (isinstance(val, (str, bytes)) and len(val) > 1024):
        return False, None
    if has_spec and type(val) in (int, float) and abs(val) > _MAX_SEQ_ALLOC:
        return False, None
    return True, val


def _eval_str_format(node: ast.Call, env: _ScanEnv, depth: int) -> str | None:
    if _attr_id(node.func) != "format" or not isinstance(node.func, ast.Attribute):
        return None
    tmpl = _const_str(node.func.value, env, depth + 1)
    if not isinstance(tmpl, str) or len(tmpl) > 256 or not _check_format_string(tmpl)[0]:
        return None
    parts = _parse_fmt_parts(tmpl)
    if parts is None or any(fs and "{" in fs for _, _, fs, _ in parts):
        return None
    has_spec = any(bool(fs) for _, _, fs, _ in parts)
    vals = [_safe_fmt_val(a, env, has_spec=has_spec) for a in node.args]
    kws = [(kw.arg, _safe_fmt_val(kw.value, env, has_spec=has_spec)) for kw in node.keywords]
    if any(not ok for ok, _ in vals) or any(k is None or not ok for k, (ok, _) in kws):
        return None
    try:
        out = tmpl.format(*(v for _, v in vals), **{k: v for k, (_, v) in kws if k is not None})
    except (ValueError, KeyError, IndexError, TypeError, OverflowError):
        return None
    return out if len(out) <= _MAX_SEQ_ALLOC else None


def _eval_str_binop(node: ast.BinOp, env: _ScanEnv, depth: int) -> str | bytes | None:
    if isinstance(node.op, ast.Add):
        left, right = _const_str(node.left, env, depth + 1), _const_str(node.right, env, depth + 1)
        ok = left is not None and right is not None and type(left) is type(right)
        return (left + right) if (ok and len(left) + len(right) <= _MAX_SEQ_ALLOC) else None
    if not isinstance(node.op, ast.Mult):
        return None
    for s_node, n_node in ((node.left, node.right), (node.right, node.left)):
        s_val, n_val = _const_str(s_node, env, depth + 1), _const_num(n_node, env)
        if s_val is not None and type(n_val) is int:
            if n_val <= 0:
                return "" if isinstance(s_val, str) else b""
            return (s_val * n_val) if len(s_val) * n_val <= _MAX_SEQ_ALLOC else None
    return None


def _const_str(node: ast.AST | None, env: _ScanEnv = _EMPTY_ENV, _depth: int = 0) -> str | bytes | None:
    if node is None or _depth > 8:
        return None
    found, val = _lookup_const(node, env)
    if found:
        return val if isinstance(val, (str, bytes)) else None
    if isinstance(node, ast.Subscript):
        item = _const_scalar(node, env)
        return item if isinstance(item, (str, bytes)) else None
    if isinstance(node, ast.BinOp):
        return _eval_str_binop(node, env, _depth)
    if isinstance(node, ast.Call):
        if _name_id(node.func) == "str" and len(node.args) == 1 and not node.keywords:
            num = _const_num(node.args[0], env)
            if num is not None:
                return str(num)
            inner_s = _const_str(node.args[0], env, _depth + 1)
            return inner_s if isinstance(inner_s, str) else None
        return _eval_str_format(node, env, _depth)
    return None


def _printf_rhs_vals(rhs: ast.AST, env: _ScanEnv) -> list[Any]:
    cont = _resolve_container(rhs, env)
    if cont is not None:
        return list(cont.values()) if isinstance(cont, dict) else list(cont)
    if isinstance(rhs, (ast.Tuple, ast.List)):
        return [_const_num(el, env) for el in rhs.elts]
    return [_const_num(el, env) for el in rhs.values] if isinstance(rhs, ast.Dict) else [_const_num(rhs, env)]


def _check_printf_mod(node: ast.BinOp, env: _ScanEnv = _EMPTY_ENV) -> tuple[bool, str]:
    raw = _const_str(node.left, env)
    if raw is None:
        return _OK
    template = raw if isinstance(raw, str) else raw.decode("latin-1")
    has_star = False
    for match in _PRINTF_SPEC_RE.finditer(template):
        if match.group(0) == "%%":
            continue
        for spec_num in (match.group(1), match.group(2)):
            if spec_num == "*":
                has_star = True
            elif spec_num and _num_too_large(spec_num, 6, _MAX_SEQ_ALLOC):
                return False, "code_scan_dos_alloc"
    if has_star and any(type(v) in (int, float) and abs(v) > _MAX_SEQ_ALLOC for v in _printf_rhs_vals(node.right, env)):
        return False, "code_scan_dos_alloc"
    return _OK


def _resolve_fq(fn: ast.AST, env: _ScanEnv) -> str:
    if isinstance(fn, ast.Name):
        return env.from_aliases.get(_norm_ident(fn.id), "")
    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
        mod = env.mod_aliases.get(_norm_ident(fn.value.id))
        return f"{mod}.{_norm_ident(fn.attr)}" if mod is not None else ""
    return ""


def _expand_call(node: ast.Call, env: _ScanEnv) -> ast.Call:
    cur, seen = node, set()
    for _ in range(_MAX_PARTIAL_DEPTH):
        fn = cur.func
        ident = _name_id(fn)
        if ident and ident not in seen and ident in env.fn_aliases:
            seen.add(ident)
            base_fn, bound_args, bound_kws = env.fn_aliases[ident]
            cur = ast.Call(func=base_fn, args=[*bound_args, *cur.args], keywords=[*bound_kws, *cur.keywords])
        elif isinstance(fn, ast.Call) and _resolve_fq(fn.func, env) == "functools.partial" and fn.args:
            cur = ast.Call(func=fn.args[0], args=[*fn.args[1:], *cur.args], keywords=[*fn.keywords, *cur.keywords])
        else:
            break
    return cur


def _extract_assign_pairs(target: ast.AST, value: ast.AST) -> list[tuple[str, ast.AST]]:
    if isinstance(target, ast.Name):
        return [(_norm_ident(target.id), value)]
    if (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and len(target.elts) == len(value.elts)
    ):
        return [p for t, v in zip(target.elts, value.elts, strict=True) for p in _extract_assign_pairs(t, v)]
    return []


def _fn_alias_entry(val_node: ast.AST, env: _ScanEnv) -> tuple[ast.AST, list[ast.AST], list[ast.keyword]] | None:
    ident = _name_id(val_node)
    if ident:
        if ident in env.fn_aliases:
            return env.fn_aliases[ident]
        return (val_node, [], []) if (ident in env.from_aliases or ident in env.safe_builtins) else None
    if isinstance(val_node, ast.Attribute) and _resolve_fq(val_node, env):
        return val_node, [], []
    if isinstance(val_node, ast.Call) and _resolve_fq(val_node.func, env) == "functools.partial" and val_node.args:
        inner = _fn_alias_entry(val_node.args[0], env)
        if inner is not None:
            return inner[0], [*inner[1], *val_node.args[1:]], [*inner[2], *val_node.keywords]
        return val_node.args[0], list(val_node.args[1:]), list(val_node.keywords)
    return None


def _extract_simple_params(args: ast.arguments) -> list[str] | None:
    if args.vararg or args.kwarg or args.posonlyargs or args.kwonlyargs:
        return None
    return [_norm_ident(a.arg) for a in args.args]


def _mutated_names(node: ast.AST) -> list[str]:
    if isinstance(node, (ast.AugAssign, ast.NamedExpr)) and isinstance(node.target, ast.Name):
        return [_norm_ident(node.target.id)]
    if isinstance(node, ast.Delete):
        return [_norm_ident(t.id) for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.arg):
        return [_norm_ident(node.arg)]
    if isinstance(node, ast.MatchMapping) and node.rest:
        return [_norm_ident(node.rest)]
    if isinstance(node, (ast.For, ast.comprehension)):
        return [_norm_ident(c.id) for c in ast.walk(node.target) if isinstance(c, ast.Name)]
    return []


def _collect_bindings(
    nodes: list[ast.AST], mod_aliases: dict[str, str]
) -> tuple[list[tuple[str, ast.AST]], dict[str, tuple[list[str], list[ast.stmt] | ast.expr]]]:
    store_counts: dict[str, int] = {}
    mutated: set[str] = set()
    candidates: list[tuple[str, ast.AST]] = []
    fn_def_counts: dict[str, int] = {}
    fn_defs_raw: dict[str, tuple[list[str], list[ast.stmt] | ast.expr]] = {}
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            ident = _norm_ident(node.id)
            store_counts[ident] = store_counts.get(ident, 0) + 1
        elif isinstance(node, _MUTATED_DECL_NODES) and node.name:
            ident = _norm_ident(node.name)
            mutated.add(ident)
            if isinstance(node, ast.FunctionDef) and not node.decorator_list:
                fn_def_counts[ident] = fn_def_counts.get(ident, 0) + 1
                params = _extract_simple_params(node.args)
                if params is not None:
                    fn_defs_raw[ident] = (params, node.body)
        elif isinstance(node, ast.Assign):
            candidates.extend(p for t in node.targets for p in _extract_assign_pairs(t, node.value))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            candidates.extend(_extract_assign_pairs(node.target, node.value))
        else:
            mutated.update(_mutated_names(node))
    single = [
        (name, v) for name, v in candidates
        if store_counts.get(name) == 1 and name not in mutated and name not in mod_aliases
    ]
    fn_defs: dict[str, tuple[list[str], list[ast.stmt] | ast.expr]] = {
        name: entry for name, entry in fn_defs_raw.items() if fn_def_counts.get(name) == 1
    }
    for name, val_node in single:
        params = _extract_simple_params(val_node.args) if isinstance(val_node, ast.Lambda) else None
        if params is not None:
            fn_defs[name] = (params, val_node.body)
    return single, fn_defs


def _collect_scan_env(
    nodes: list[ast.AST],
    mod_aliases: dict[str, str],
    from_aliases: dict[str, str],
    safe_builtins: frozenset[str],
) -> _ScanEnv:
    single, fn_defs = _collect_bindings(nodes, mod_aliases)
    env = _ScanEnv(mod_aliases, from_aliases, {}, {}, {}, {}, {}, fn_defs, safe_builtins, {}, {})
    buckets: tuple[tuple[dict[str, Any], Callable[[ast.AST, _ScanEnv], Any]], ...] = (
        (env.const_vals, _const_scalar), (env.const_containers, _resolve_container),
        (env.const_seq_lens, _const_seq_len), (env.const_iters, _iter_len),
        (env.fn_aliases, _fn_alias_entry), (env.const_bits, _shift_bits), (env.const_dec_exp, _decimal_exp_mag),
    )
    for _ in range(_MAX_CONST_PROP_PASSES):
        changed = False
        for name, val_node in single:
            for bucket, fn in buckets:
                if name not in bucket:
                    res = fn(val_node, env)
                    if res is not None:
                        bucket[name] = res
                        changed = True
        if not changed:
            break
    return env


def _pow_pair(node: ast.AST, env: _ScanEnv = _EMPTY_ENV) -> tuple[ast.AST, ast.AST] | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return node.left, node.right
    if not isinstance(node, ast.Call):
        return None
    call = _expand_call(node, env)
    if _name_id(call.func) != "pow" or len(call.args) > 3:
        return None
    if len(call.args) == 3:
        return (call.args[0], call.args[1]) if (_is_const_none(call.args[2]) and not call.keywords) else None
    kw_bad = any(
        kw.arg not in ("base", "exp") and not (kw.arg == "mod" and _is_const_none(kw.value))
        for kw in call.keywords
    )
    if kw_bad:
        return None
    base, exp = _call_arg(call, 0, ("base",)), _call_arg(call, 1, ("exp",))
    kw_count = sum(1 for kw in call.keywords if kw.arg in ("base", "exp"))
    return (base, exp) if (base is not None and exp is not None and len(call.args) + kw_count == 2) else None


def _eval_pow_or_shift(left: Any, right: Any, *, is_pow: bool) -> int | None:
    if type(left) is not int or type(right) is not int or right < 0:
        return None
    if is_pow:
        if abs(left) <= 1:
            return 1 if (left == 1 or right % 2 == 0) else left
        if right > 30 or (abs(left) > 10 and right > 9):
            return _CONST_CAP if (right % 2 == 0 or left > 0) else -_CONST_CAP
        return _clamp(left**right)
    if left == 0:
        return 0
    return (_CONST_CAP if left > 0 else -_CONST_CAP) if right > 30 else _clamp(left << right)


def _as_finite_num(val: Any) -> int | float | None:
    if type(val) is int:
        return _clamp(val)
    return val if (type(val) is float and math.isfinite(val)) else None


def _const_num(node: ast.AST | None, env: _ScanEnv = _EMPTY_ENV) -> int | float | None:
    if node is None:
        return None
    found, val = _lookup_const(node, env)
    if found:
        return _as_finite_num(val)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _const_num(node.operand, env)
        return None if inner is None else (inner if isinstance(node.op, ast.UAdd) else -inner)
    pair = _pow_pair(node, env) or ((node.left, node.right) if isinstance(node, ast.BinOp) else None)
    if pair is None:
        return None
    left_val, right_val = _const_num(pair[0], env), _const_num(pair[1], env)
    if left_val is None or right_val is None:
        return None
    is_pow = not isinstance(node, ast.BinOp) or isinstance(node.op, ast.Pow)
    if is_pow or (isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift)):
        return _eval_pow_or_shift(left_val, right_val, is_pow=is_pow)
    op_fn = _CONST_OPS.get(type(node.op))
    return None if op_fn is None else _as_finite_num(op_fn(left_val, right_val))


def _call_seq_len(node: ast.Call, env: _ScanEnv) -> int | None:
    call = _expand_call(node, env)
    if len(call.args) != 1 or call.keywords:
        return None
    cname = _name_id(call.func)
    if cname in ("list", "tuple", "set", "frozenset"):
        return _range_len(call.args[0], env)
    if cname in ("bytes", "bytearray"):
        nval = _const_num(call.args[0], env)
        return min(_CONST_CAP, nval) if (type(nval) is int and nval >= 0) else None
    return None


def _binop_seq_len(node: ast.BinOp, env: _ScanEnv) -> int | None:
    if isinstance(node.op, ast.Mult):
        for seq_n, cnt_n in ((node.left, node.right), (node.right, node.left)):
            seq_len, count = _const_seq_len(seq_n, env), _const_num(cnt_n, env)
            if seq_len is not None and type(count) is int:
                return 0 if (seq_len == 0 or count <= 0) else min(_CONST_CAP, seq_len * count)
    elif isinstance(node.op, ast.Add):
        left_len, right_len = _const_seq_len(node.left, env), _const_seq_len(node.right, env)
        if left_len is not None and right_len is not None:
            return min(_CONST_CAP, left_len + right_len)
    return None


def _const_seq_len(node: ast.AST, env: _ScanEnv = _EMPTY_ENV) -> int | None:
    ident = _name_id(node)
    if ident in env.const_seq_lens:
        return env.const_seq_lens[ident]
    found, val = _lookup_const(node, env)
    if found:
        return len(val) if isinstance(val, (str, bytes)) else None
    if isinstance(node, _SEQ_NODES):
        return None if any(isinstance(elt, ast.Starred) for elt in node.elts) else len(node.elts)
    if isinstance(node, ast.Call):
        return _call_seq_len(node, env)
    return _binop_seq_len(node, env) if isinstance(node, ast.BinOp) else None


def _shift_bits(node: ast.AST, env: _ScanEnv = _EMPTY_ENV) -> int | None:
    ident = _name_id(node)
    if ident in env.const_bits:
        return env.const_bits[ident]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.LShift, ast.Mult)):
        left_bits = _shift_bits(node.left, env)
        right_bits = _const_num(node.right, env) if isinstance(node.op, ast.LShift) else _shift_bits(node.right, env)
        is_shift = isinstance(node.op, ast.LShift)
        if left_bits == 0 or (not is_shift and right_bits == 0):
            return 0
        if left_bits is None or type(right_bits) is not int or (is_shift and right_bits < 0):
            return None
        return min(_CONST_CAP, left_bits + right_bits)
    pair = _pow_pair(node, env)
    if pair is not None:
        base, exp = _const_num(pair[0], env), _const_num(pair[1], env)
        if type(base) is int and type(exp) is int and exp >= 0 and abs(base) > 1:
            return min(_CONST_CAP, max(1, (abs(base).bit_length() - 1) * exp + 1))
    val = _const_num(node, env)
    return None if type(val) is not int else (0 if val == 0 else abs(val).bit_length())


def _range_len(node: ast.AST, env: _ScanEnv = _EMPTY_ENV) -> int | None:
    if not isinstance(node, ast.Call):
        return None
    call = _expand_call(node, env)
    if _name_id(call.func) != "range" or not (1 <= len(call.args) <= 3) or call.keywords:
        return None
    vals = [_const_num(arg, env) for arg in call.args]
    if any(type(v) is not int for v in vals):
        return None
    start, stop, step = (0, vals[0], 1) if len(vals) == 1 else ((vals[0], vals[1], 1) if len(vals) == 2 else vals)
    if step == 0:
        return None
    try:
        return min(_CONST_CAP, len(range(start, stop, step)))
    except (OverflowError, ValueError):
        return _CONST_CAP


def _bounded_comb_or_perm(n: int, k: int, *, ordered: bool) -> int:
    if k < 0 or k > n:
        return 0
    steps = k if ordered else min(k, n - k)
    prod = 1
    for i in range(1, steps + 1):
        prod *= n - steps + i
        if not ordered:
            prod //= i
        if prod > _CONST_CAP:
            return _CONST_CAP
    return prod


def _fold_iter_lens(nodes: list[ast.AST], env: _ScanEnv, mode: str) -> int | str | None:
    finite: list[int] = []
    saw_unbounded, saw_unknown = False, False
    for arg in nodes:
        sz = _iter_len(arg, env)
        if sz == "unbounded":
            if mode != "min":
                return "unbounded"
            saw_unbounded = True
        elif type(sz) is int:
            finite.append(sz)
        else:
            saw_unknown = True
    if mode == "min":
        return min(finite) if finite else ("unbounded" if saw_unbounded else None)
    if saw_unknown:
        return None
    return max(finite, default=0) if mode == "max" else min(_CONST_CAP, sum(finite))


def _islice_size(call: ast.Call, env: _ScanEnv) -> int | str | None:
    if not (2 <= len(call.args) <= 4) or call.keywords:
        return None
    if len(call.args) == 2:
        start_val: int | float | None = 0
        stop_node, step_val = call.args[1], 1
    else:
        a1, stop_node = call.args[1], call.args[2]
        start_val = 0 if _is_const_none(a1) else _const_num(a1, env)
        a3 = call.args[3] if len(call.args) == 4 else None
        step_val = 1 if (a3 is None or _is_const_none(a3)) else _const_num(a3, env)
    if _is_const_none(stop_node):
        return _iter_len(call.args[0], env)
    stop_val = _const_num(stop_node, env)
    if type(start_val) is int and type(stop_val) is int and type(step_val) is int and step_val > 0:
        return 0 if stop_val <= start_val else min(_CONST_CAP, (stop_val - start_val + step_val - 1) // step_val)
    return None


def _product_size(call: ast.Call, env: _ScanEnv) -> int | str | None:
    repeat_node = next((kw.value for kw in call.keywords if kw.arg == "repeat"), None)
    repeat = 1 if repeat_node is None else _const_num(repeat_node, env)
    if type(repeat) is not int:
        return None
    if repeat <= 0 or not call.args:
        return 1
    base_prod, has_unbounded = 1, False
    for arg in call.args:
        sz = _iter_len(arg, env)
        if sz == "unbounded":
            has_unbounded = True
        elif type(sz) is int:
            if sz == 0:
                return 0
            base_prod = min(_CONST_CAP, base_prod * sz)
        else:
            return None
    if has_unbounded:
        return "unbounded"
    total = 1
    for _ in range(repeat):
        total *= base_prod
        if total > _CONST_CAP:
            return _CONST_CAP
    return total


def _combinatoric_size(fq: str, call: ast.Call, env: _ScanEnv) -> int | str | None:
    if fq == "itertools.product":
        return _product_size(call, env)
    if not call.args:
        return None
    it_len = _iter_len(call.args[0], env)
    if it_len == "unbounded" or type(it_len) is not int:
        return it_len if it_len == "unbounded" else None
    r_node = _call_arg(call, 1, ("r",))
    if fq == "itertools.permutations":
        r_val = it_len if (r_node is None or _is_const_none(r_node)) else _const_num(r_node, env)
        return _bounded_comb_or_perm(it_len, r_val, ordered=True) if type(r_val) is int else None
    r_val = _const_num(r_node, env)
    if type(r_val) is not int:
        return None
    if fq == "itertools.combinations":
        return _bounded_comb_or_perm(it_len, r_val, ordered=False)
    if r_val <= 0:
        return 1 if r_val == 0 else 0
    return 0 if it_len == 0 else _bounded_comb_or_perm(it_len + r_val - 1, r_val, ordered=False)


def _passthrough_iter_size(fq: str, call: ast.Call, env: _ScanEnv) -> int | str | None:
    it_node = _call_arg(call, 1 if fq == "itertools.starmap" else 0, ("iterable",))
    sz = _iter_len(it_node, env) if it_node is not None else None
    if sz == "unbounded" or type(sz) is not int:
        return sz if sz == "unbounded" else None
    if fq == "itertools.pairwise":
        return max(0, sz - 1)
    if fq == "itertools.batched":
        n_val = _int_arg(call, 1, ("n",), env)
        return ((sz + n_val - 1) // n_val) if (n_val is not None and n_val > 0) else None
    return sz


def _itertools_size(node: ast.Call, env: _ScanEnv) -> int | str | None:
    call = _expand_call(node, env)
    fq = _resolve_fq(call.func, env)
    if fq in ("itertools.count", "itertools.cycle"):
        return "unbounded"
    if fq == "itertools.repeat":
        t_node = _call_arg(call, 1, ("times",))
        times = None if (t_node is None or _is_const_none(t_node)) else _const_num(t_node, env)
        return max(0, min(_CONST_CAP, times)) if type(times) is int else "unbounded"
    if fq in _ITER_FOLD_FQS:
        return _fold_iter_lens(call.args, env, _ITER_FOLD_FQS[fq])
    if fq == "itertools.compress":
        nodes = [n for n in (_call_arg(call, 0, ("data",)), _call_arg(call, 1, ("selectors",))) if n is not None]
        return _fold_iter_lens(nodes, env, "min") if nodes else None
    if fq == "itertools.islice":
        return _islice_size(call, env)
    if fq in _ITERTOOLS_COMBINATORIC:
        return _combinatoric_size(fq, call, env)
    return _passthrough_iter_size(fq, call, env) if fq in _PASSTHROUGH_ITER_FQS else None


def _chain_from_iterable_size(outer: ast.AST, env: _ScanEnv) -> int | str | None:
    if isinstance(outer, _SEQ_NODES):
        return _fold_iter_lens(outer.elts, env, "sum")
    outer_sz = _iter_len(outer, env)
    if outer_sz == "unbounded":
        return "unbounded"
    if isinstance(outer, ast.Call) and _resolve_fq(outer.func, env) == "itertools.repeat" and outer.args:
        inner_sz = _iter_len(outer.args[0], env)
        if inner_sz == "unbounded":
            return "unbounded"
        if type(outer_sz) is int and type(inner_sz) is int:
            return min(_CONST_CAP, outer_sz * inner_sz)
    return None


def _call_iter_len(node: ast.Call, env: _ScanEnv) -> int | str | None:
    it_size = _itertools_size(node, env)
    if it_size is not None:
        return it_size
    call = _expand_call(node, env)
    if _attr_id(call.func) == "from_iterable" and isinstance(call.func, ast.Attribute):
        if _resolve_fq(call.func.value, env) == "itertools.chain" and call.args:
            return _chain_from_iterable_size(call.args[0], env)
    if _resolve_fq(call.func, env) == "heapq.merge" and call.args:
        return _fold_iter_lens(call.args, env, "sum")
    spec = _ITER_BUILTIN_SPECS.get(_name_id(call.func))
    if spec is None:
        return None
    kind, idx = spec
    if kind == "one" and call.args:
        return _iter_len(call.args[idx], env)
    if kind == "exact2" and len(call.args) == 2:
        return _iter_len(call.args[idx], env)
    return _fold_iter_lens(call.args[idx:], env, "min") if (kind == "min" and len(call.args) > idx) else None


def _iter_len(node: ast.AST, env: _ScanEnv) -> int | str | None:
    ident = _name_id(node)
    if ident in env.const_iters:
        return env.const_iters[ident]
    known = _range_len(node, env)
    known = _const_seq_len(node, env) if known is None else known
    if known is not None:
        return known
    if isinstance(node, _COMP_NODES):
        if any(gen.ifs for gen in node.generators):
            return None
        prod = 1
        for gen in node.generators:
            sz = _iter_len(gen.iter, env)
            if sz == "unbounded" or type(sz) is not int:
                return sz if sz == "unbounded" else None
            prod = min(_CONST_CAP, prod * sz)
        return prod
    return _call_iter_len(node, env) if isinstance(node, ast.Call) else None


def _operand_const_val(operand: ast.AST, env: _ScanEnv) -> tuple[Any, bool]:
    found, val = _lookup_const(operand, env)
    if found:
        return val, True
    cont = _resolve_container(operand, env)
    if cont is not None:
        return cont, True
    num = _const_num(operand, env)
    return num, num is not None


def _comp_is_nonempty(node: ast.ListComp | ast.SetComp | ast.DictComp, env: _ScanEnv) -> bool:
    for gen in node.generators:
        sz = None if gen.ifs else _iter_len(gen.iter, env)
        if sz != "unbounded" and (type(sz) is not int or sz <= 0):
            return False
    return bool(node.generators)


def _const_bool_compare(node: ast.Compare, env: _ScanEnv) -> bool | None:
    if not node.ops or len(node.ops) != len(node.comparators):
        return None
    left_val, left_ok = _operand_const_val(node.left, env)
    if not left_ok:
        return None
    for op, comp in zip(node.ops, node.comparators, strict=True):
        right_val, right_ok = _operand_const_val(comp, env)
        if not right_ok:
            return None
        try:
            if isinstance(op, (ast.In, ast.NotIn)):
                matched = (left_val in right_val) if isinstance(op, ast.In) else (left_val not in right_val)
            else:
                cmp_fn = _CMP_OPS.get(type(op))
                if cmp_fn is None:
                    return None
                matched = cmp_fn(left_val, right_val)
        except TypeError:
            return None
        if not matched:
            return False
        left_val = right_val
    return True


def _joined_str_bool(node: ast.JoinedStr, env: _ScanEnv) -> bool | None:
    for part in node.values:
        if isinstance(part, ast.Constant) and isinstance(part.value, str) and part.value:
            return True
        if isinstance(part, ast.FormattedValue):
            pval = _const_scalar(part.value, env)
            nonempty_val = pval is not None and (not isinstance(pval, (str, bytes)) or bool(pval))
            if (pval is None and _is_const_none(part.value)) or nonempty_val:
                return True
    return False if not node.values else None


def _const_bool_expr(node: ast.AST, env: _ScanEnv) -> bool | None:
    if isinstance(node, ast.NamedExpr):
        return _const_bool(node.value, env)
    if isinstance(node, ast.BinOp):
        bval = _const_num(node, env)
        bval = _const_str(node, env) if bval is None else bval
        return None if bval is None else bool(bval)
    if isinstance(node, ast.Call):
        rlen = _range_len(node, env)
        if rlen is not None:
            return rlen > 0
        if _name_id(node.func) == "bool" and not node.keywords:
            return False if not node.args else (_const_bool(node.args[0], env) if len(node.args) == 1 else None)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        uval = _const_bool(node.operand, env)
        return None if uval is None else not uval
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        vals = [_const_bool(v, env) for v in node.values]
        short = isinstance(node.op, ast.Or)
        return short if short in vals else ((not short) if all(v is not None for v in vals) else None)
    return _const_bool_compare(node, env) if isinstance(node, ast.Compare) else None


def _const_bool(node: ast.AST, env: _ScanEnv = _EMPTY_ENV) -> bool | None:
    found, val = _lookup_const(node, env)
    if found:
        return bool(val)
    if isinstance(node, ast.Name):
        ident = _norm_ident(node.id)
        return (env.const_seq_lens[ident] > 0) if ident in env.const_seq_lens else None
    if isinstance(node, (ast.GeneratorExp, ast.Lambda)):
        return True
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
        return True if _comp_is_nonempty(node, env) else None
    if isinstance(node, ast.JoinedStr):
        return _joined_str_bool(node, env)
    if isinstance(node, ast.Dict):
        return bool(node.keys)
    return bool(node.elts) if isinstance(node, _SEQ_NODES) else _const_bool_expr(node, env)


def _has_loop_exit(body: list[ast.stmt], env: _ScanEnv = _EMPTY_ENV) -> bool:
    stack: list[tuple[ast.AST, bool]] = [(stmt, False) for stmt in body]
    while stack:
        cur, in_loop = stack.pop()
        if isinstance(cur, (ast.Return, ast.Raise)) or (not in_loop and isinstance(cur, ast.Break)):
            return True
        if isinstance(cur, ast.If):
            cond = _const_bool(cur.test, env)
            if cond is not None:
                stack.extend((stmt, in_loop) for stmt in (cur.body if cond else cur.orelse))
                continue
        if not isinstance(cur, (ast.FunctionDef, ast.ClassDef, ast.Lambda)):
            sub_loop = in_loop or isinstance(cur, (ast.For, ast.While))
            stack.extend((child, sub_loop) for child in ast.iter_child_nodes(cur))
    return False


def _has_overlapping_alts(alts: list[str]) -> bool:
    cleaned = [a.strip() for a in alts if a]
    if len(cleaned) < 2:
        return False
    if len(set(cleaned)) < len(cleaned):
        return True
    return any(i != j and a.startswith(b) for i, a in enumerate(cleaned) for j, b in enumerate(cleaned))


def _skip_group_header(pattern: str, i: int) -> int:
    n = len(pattern)
    if i + 1 >= n or pattern[i + 1] != "?":
        return i + 1
    if i + 2 < n and pattern[i + 2] in ":=!":
        return i + 3
    if i + 3 < n and pattern[i + 2 : i + 4] in ("<=", "<!"):
        return i + 4
    if i + 2 < n and pattern[i + 2] == "P":
        end_name = pattern.find(">", i + 3)
        return (end_name + 1) if end_name != -1 else i + 3
    return i + 2


def _parse_regex_quant(pattern: str, i: int) -> tuple[int, bool, bool, bool, int, bool]:
    """Return (next_i, matched, is_rep, is_unbounded, outer_max, too_big)."""
    n, ch = len(pattern), pattern[i]
    if ch in "+*?":
        nxt = i + 1 + (1 if (i + 1 < n and pattern[i + 1] in "?+") else 0)
        return nxt, True, ch in "+*", ch in "+*", 0, False
    qm = _RE_QUANT_RE.match(pattern, i) if ch == "{" else None
    if qm is None:
        return i, False, False, False, 0, False
    lo_s, hi_s = qm.group(1), qm.group(2)
    if len(lo_s) > 6 or (hi_s and len(hi_s) > 6) or int(lo_s) > _MAX_REGEX_REPEAT:
        return qm.end(), True, False, False, 0, True
    hi = int(lo_s) if hi_s is None else (None if hi_s == "" else int(hi_s))
    if hi is not None and hi > _MAX_REGEX_REPEAT:
        return qm.end(), True, False, False, 0, True
    nxt = qm.end() + (1 if (qm.end() < n and pattern[qm.end()] in "?+") else 0)
    is_unb = hi is None
    is_rep = is_unb or hi > 1
    return nxt, is_rep, is_rep, is_unb, (_MAX_REGEX_REPEAT + 1 if is_unb else hi), False


def _check_regex_quant_hit(
    frame: dict[str, Any], last_group: dict[str, Any] | None, is_rep: bool, is_unb: bool, outer_max: int
) -> tuple[bool, str]:
    if last_group is not None and is_rep and (is_unb or outer_max >= 10):
        overlap = last_group["has_alt"] and _has_overlapping_alts(last_group["alts"])
        if last_group["has_any_quant"] or last_group["has_rep"] or overlap:
            return False, "code_scan_dos_regex"
    frame["has_any_quant"] = True
    frame["has_rep"] = frame["has_rep"] or is_rep
    return _OK


def _pop_regex_group(stack: list[dict[str, Any]]) -> dict[str, Any] | None:
    if len(stack) <= 1:
        return None
    group = stack.pop()
    parent = stack[-1]
    parent["has_rep"] = parent["has_rep"] or group["has_rep"]
    parent["has_any_quant"] = parent["has_any_quant"] or group["has_any_quant"]
    parent["alts"][-1] += "()"
    return group


def _check_regex_pattern(pattern: str) -> tuple[bool, str]:
    if len(pattern) > 2000:
        return False, "code_scan_dos_regex"
    stack: list[dict[str, Any]] = [{"has_rep": False, "has_any_quant": False, "has_alt": False, "alts": [""]}]
    i, n, in_class = 0, len(pattern), False
    last_group: dict[str, Any] | None = None
    while i < n:
        ch, top = pattern[i], stack[-1]
        if ch == "\\" and i + 1 < n:
            if not in_class:
                top["alts"][-1] += "\\" + pattern[i + 1]
            i, last_group = i + 2, None
            continue
        if in_class:
            in_class, i = ch != "]", i + 1
            continue
        if ch == "(":
            i, last_group = _skip_group_header(pattern, i), None
            stack.append({"has_rep": False, "has_any_quant": False, "has_alt": False, "alts": [""]})
            continue
        if ch == "[":
            in_class, last_group = True, None
            top["alts"][-1] += "[]"
        elif ch == ")":
            last_group = _pop_regex_group(stack)
        elif ch == "|":
            top["has_alt"], last_group = True, None
            top["alts"].append("")
        else:
            nxt, is_quant, is_rep, is_unb, outer_max, too_big = _parse_regex_quant(pattern, i)
            if too_big:
                return False, "code_scan_dos_regex"
            if nxt != i:
                if is_quant:
                    res = _check_regex_quant_hit(top, last_group, is_rep, is_unb, outer_max)
                    if not res[0]:
                        return res
                i, last_group = nxt, None
                continue
            top["alts"][-1] += ch
            last_group = None
        i += 1
    return _OK


def _decimal_exp_mag(node: ast.AST, env: _ScanEnv = _EMPTY_ENV) -> int | None:
    ident = _name_id(node)
    if ident in env.const_dec_exp:
        return env.const_dec_exp[ident]
    if not isinstance(node, ast.Call):
        return None
    call = _expand_call(node, env)
    if _resolve_fq(call.func, env) != "decimal.Decimal" or not call.args:
        return None
    arg = call.args[0]
    sval = _const_str(arg, env)
    if isinstance(sval, str):
        cleaned = sval.strip().replace("_", "")
        exps = [abs(int(m.group(1))) for m in _DEC_EXP_RE.finditer(cleaned) if len(m.group(1).lstrip("+-0")) <= 6]
        return max(exps) if exps else None
    if isinstance(arg, (ast.Tuple, ast.List)) and len(arg.elts) == 3:
        exp_val = _const_num(arg.elts[2], env)
        return abs(exp_val) if type(exp_val) is int else None
    return None


def _check_decimal_or_fraction_call(fq: str, call: ast.Call, env: _ScanEnv) -> tuple[bool, str]:
    if not call.args:
        return _OK
    arg = call.args[0]
    sval = _const_str(arg, env)
    if isinstance(sval, str):
        if fq == "fractions.Fraction" and len(sval) > 4300:
            return False, "code_scan_dos_decimal"
        cleaned = sval.strip().replace("_", "")
        too_big = any(_num_too_large(m.group(1), 4, _MAX_DECIMAL_EXP) for m in _DEC_EXP_RE.finditer(cleaned))
        if too_big or sum(1 for ch in cleaned if ch.isdigit()) > _MAX_DECIMAL_EXP:
            return False, "code_scan_dos_decimal"
        return _OK
    if fq != "decimal.Decimal":
        return _OK
    if isinstance(arg, (ast.Tuple, ast.List)) and len(arg.elts) == 3:
        exp_val = _const_num(arg.elts[2], env)
        bad_exp = type(exp_val) is int and abs(exp_val) > _MAX_DECIMAL_EXP
        if bad_exp or (_const_seq_len(arg.elts[1], env) or 0) > _MAX_DECIMAL_EXP:
            return False, "code_scan_dos_decimal"
    nval = _const_num(arg, env)
    if type(nval) is int and nval != 0 and abs(nval).bit_length() > _MAX_DECIMAL_EXP * 4:
        return False, "code_scan_dos_decimal"
    return _OK


def _count_name_refs(node: ast.AST, name: str) -> int:
    return sum(1 for c in ast.walk(node) if _name_id(c) == name)


def _op_causes_growth(op: ast.operator, refs: int, k: int | float | None, *, is_aug: bool) -> bool:
    if isinstance(op, (ast.Add, ast.Mult)):
        if refs >= (1 if is_aug else 2):
            return True
        return is_aug and isinstance(op, ast.Mult) and type(k) is int and k >= 2
    if isinstance(op, ast.LShift):
        return (refs >= 1) or (is_aug and type(k) is int and k >= 1)
    return isinstance(op, ast.Pow) and (is_aug or refs >= 1)


def _self_growing_target(stmt: ast.stmt, env: _ScanEnv) -> str | None:
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
        tname = _norm_ident(stmt.target.id)
        refs = _count_name_refs(stmt.value, tname)
        return tname if _op_causes_growth(stmt.op, refs, _const_num(stmt.value, env), is_aug=True) else None
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        tname, val = _norm_ident(stmt.targets[0].id), stmt.value
        refs = _count_name_refs(val, tname)
        if isinstance(val, ast.BinOp) and _op_causes_growth(val.op, refs, None, is_aug=False):
            return tname
        if isinstance(val, (ast.List, ast.Tuple, ast.Dict)) and refs >= 2:
            return tname
        if (
            isinstance(val, ast.Call) and _attr_id(val.func) == "replace"
            and isinstance(val.func, ast.Attribute) and _name_id(val.func.value) == tname and len(val.args) >= 2
        ):
            old_s, new_s = _const_str(val.args[0], env), _const_str(val.args[1], env)
            return tname if (isinstance(old_s, str) and isinstance(new_s, str) and len(new_s) > len(old_s)) else None
    elif (
        isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and _norm_ident(stmt.value.func.attr) in ("extend", "extendleft")
        and isinstance(stmt.value.func.value, ast.Name) and stmt.value.args
    ):
        tname = _norm_ident(stmt.value.func.value.id)
        return tname if _count_name_refs(stmt.value.args[0], tname) > 0 else None
    return None


def _loop_growth_targets(body: list[ast.stmt], env: _ScanEnv) -> set[str]:
    targets: set[str] = set()
    for stmt in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(stmt, ast.stmt):
            tname = _self_growing_target(stmt, env)
            if tname is not None:
                targets.add(tname)
    return targets


def _check_loop_growth(loop: ast.For | ast.While, env: _ScanEnv) -> tuple[bool, str]:
    iters = _iter_len(loop.iter, env) if isinstance(loop, ast.For) else "unbounded"
    if type(iters) is int and iters < 10:
        return _OK
    return (False, "code_scan_dos_exp_growth") if _loop_growth_targets(loop.body, env) else _OK


def _stmt_sub_blocks(stmt: ast.stmt) -> list[list[ast.stmt]]:
    if isinstance(stmt, ast.If):
        return [stmt.body, stmt.orelse]
    if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
        return [stmt.body]
    if isinstance(stmt, ast.Try):
        return [stmt.body, stmt.orelse, stmt.finalbody, *(h.body for h in stmt.handlers)]
    return []


def _stmt_growth_targets(stmt: ast.stmt, env: _ScanEnv) -> tuple[set[str], int]:
    if isinstance(stmt, ast.For):
        iters = _iter_len(stmt.iter, env)
        inc = iters if (type(iters) is int and iters > 0) else 0
        return (_loop_growth_targets(stmt.body, env) if inc > 0 else set()), inc
    tname = _self_growing_target(stmt, env)
    return ({tname} if tname else set()), 1


def _check_block_growth(stmts: list[ast.stmt], env: _ScanEnv) -> tuple[bool, str]:
    counts: dict[str, int] = {}
    for stmt in stmts:
        sub_blocks = _stmt_sub_blocks(stmt)
        if sub_blocks:
            for block in sub_blocks:
                res = _check_block_growth(block, env)
                if not res[0]:
                    return res
            continue
        targets, inc = _stmt_growth_targets(stmt, env)
        for target in targets:
            counts[target] = counts.get(target, 0) + inc
            if counts[target] >= 10:
                return False, "code_scan_dos_exp_growth"
    return _OK


def _check_nested_loop_budget(nodes: list[ast.AST], parent_map: dict[int, ast.AST], env: _ScanEnv) -> tuple[bool, str]:
    for node in nodes:
        if not isinstance(node, ast.For):
            continue
        product, depth, cur = 1, 0, node
        while cur is not None:
            if isinstance(cur, ast.For):
                sz = _iter_len(cur.iter, env)
                if type(sz) is int and sz > 0:
                    product *= sz
                    depth += 1
                    if depth >= 2 and product > _MAX_LOOP_ITERS:
                        return False, "code_scan_dos_loop_budget"
            elif isinstance(cur, (ast.FunctionDef, ast.ClassDef)):
                break
            cur = parent_map.get(id(cur))
    return _OK


def _is_confined_by_parent(node: ast.Call, parent: ast.AST | None, env: _ScanEnv) -> bool:
    if isinstance(parent, ast.For):
        return parent.iter is node and _has_loop_exit(parent.body, env)
    if not isinstance(parent, ast.Call):
        return False
    p_call = _expand_call(parent, env)
    if _resolve_fq(p_call.func, env) == "itertools.islice" and parent.args and parent.args[0] is node:
        stop_idx = 1 if len(parent.args) == 2 else 2
        if not parent.keywords and len(parent.args) > stop_idx:
            stop_val = _const_num(parent.args[stop_idx], env)
            return type(stop_val) is int and stop_val <= _MAX_SEQ_ALLOC
    if _name_id(p_call.func) == "zip" and node in parent.args:
        for sib in parent.args:
            sz = None if sib is node else _iter_len(sib, env)
            if type(sz) is int and sz <= _MAX_SEQ_ALLOC:
                return True
    return False


def _check_unbounded_iter_confinement(
    node: ast.Call, parent_map: dict[int, ast.AST], env: _ScanEnv
) -> tuple[bool, str]:
    call = _expand_call(node, env)
    fq = _resolve_fq(call.func, env)
    if fq not in _UNBOUNDED_ITER_FQS:
        return _OK
    if fq == "itertools.repeat":
        t_node = _call_arg(call, 1, ("times",))
        times = None if (t_node is None or _is_const_none(t_node)) else _const_num(t_node, env)
        if type(times) is int:
            return (False, "code_scan_dos_alloc") if times > _MAX_SEQ_ALLOC else _OK
    if _is_confined_by_parent(node, parent_map.get(id(node)), env):
        return _OK
    return False, "code_scan_unbounded_iterator"


def _is_isinstance_type_arg(target: ast.AST, parent: ast.AST | None) -> bool:
    return (
        isinstance(parent, ast.Call)
        and _name_id(parent.func) in ("isinstance", "issubclass")
        and len(parent.args) >= 2
        and parent.args[1] is target
    )


def _is_in_direct_call_or_partial(node: ast.AST, parent_map: dict[int, ast.AST], env: _ScanEnv) -> bool:
    parent = parent_map.get(id(node))
    if isinstance(parent, ast.Call):
        is_partial = _resolve_fq(parent.func, env) == "functools.partial" and parent.args and parent.args[0] is node
        return parent.func is node or bool(is_partial) or _is_isinstance_type_arg(node, parent)
    return isinstance(parent, ast.Tuple) and _is_isinstance_type_arg(parent, parent_map.get(id(parent)))


def _check_guarded_value_ref(node: ast.AST, parent_map: dict[int, ast.AST], env: _ScanEnv) -> tuple[bool, str]:
    if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
        return _OK
    ref = ""
    if isinstance(node, ast.Name):
        ident = _norm_ident(node.id)
        if ident in _GUARDED_VALUE_NAMES:
            ref = ident
        elif env.from_aliases.get(ident, "") in _GUARDED_VALUE_FQS:
            ref = env.from_aliases[ident]
    else:
        fq = _resolve_fq(node, env)
        if fq in _GUARDED_VALUE_FQS:
            ref = fq
    if ref and not _is_in_direct_call_or_partial(node, parent_map, env):
        return False, f"code_scan_indirect_dos_ref:{ref}"
    return _OK


def _check_user_call_dos(
    call: ast.Call, env: _ScanEnv, *, seen_fns: frozenset[str], depth: int
) -> tuple[bool, str]:
    fname = _name_id(call.func)
    if depth >= _MAX_CALL_CHECK_DEPTH or not fname or fname in seen_fns or fname not in env.fn_defs:
        return _OK
    params, body = env.fn_defs[fname]
    if len(call.args) > len(params) or any(isinstance(a, ast.Starred) for a in call.args):
        return _OK
    if any(kw.arg is None for kw in call.keywords):
        return _OK
    new_vals, new_seq = dict(env.const_vals), dict(env.const_seq_lens)
    bound_any = False
    kw_pairs = [(kw.arg, kw.value) for kw in call.keywords if kw.arg in params]
    for param, arg_node in [*zip(params, call.args, strict=False), *kw_pairs]:
        sval = _const_scalar(arg_node, env)
        if sval is not None:
            new_vals[param] = sval
            if isinstance(sval, (str, bytes)):
                new_seq[param] = len(sval)
            bound_any = True
    if not bound_any:
        return _OK
    sub_env = env._replace(const_vals=new_vals, const_seq_lens=new_seq)
    roots: list[ast.AST] = [body] if isinstance(body, ast.expr) else list(body)
    self_calls = sum(1 for r in roots for s in ast.walk(r) if isinstance(s, ast.Call) and _name_id(s.func) == fname)
    if self_calls >= 2 and any(type(new_vals.get(p)) is int and new_vals[p] > 20 for p in params):
        return False, "code_scan_dos_recursion"
    sub_seen = seen_fns | {fname}
    for root in roots:
        for sub_node in ast.walk(root):
            res = _check_dos_node(sub_node, sub_env, seen_fns=sub_seen, call_depth=depth + 1)
            if not res[0]:
                return res
    return _OK


def _iter_elem_len(node: ast.AST, env: _ScanEnv) -> int | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for seq_node in (node.left, node.right):
            if isinstance(seq_node, (ast.List, ast.Tuple)) and seq_node.elts:
                vals = [x for e in seq_node.elts for x in (_const_seq_len(e, env),) if x is not None]
                return max(vals) if vals else None
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return _const_seq_len(node.elt, env)
    if isinstance(node, _SEQ_NODES) and node.elts:
        vals = [x for e in node.elts for x in (_const_seq_len(e, env),) if x is not None]
        return max(vals) if vals else None
    return None


def _check_str_replace(fn: ast.Attribute, call: ast.Call, env: _ScanEnv) -> tuple[bool, str]:
    if len(call.args) < 2:
        return _OK
    recv_len, new_len = _const_seq_len(fn.value, env), _const_seq_len(call.args[1], env)
    if recv_len is None or new_len is None or new_len <= 0:
        return _OK
    max_reps = recv_len // max(1, _const_seq_len(call.args[0], env) or 1)
    cnt = _const_num(call.args[2], env) if len(call.args) >= 3 else None
    max_reps = min(max_reps, cnt) if (type(cnt) is int and cnt >= 0) else max_reps
    return (False, "code_scan_dos_alloc") if max_reps * new_len > _MAX_SEQ_ALLOC else _OK


def _check_str_join(fn: ast.Attribute, call: ast.Call, env: _ScanEnv) -> tuple[bool, str]:
    if not call.args:
        return _OK
    it_len = _iter_len(call.args[0], env)
    if type(it_len) is not int or it_len <= 0:
        return _OK
    span = max(_const_seq_len(fn.value, env) or 0, _iter_elem_len(call.args[0], env) or 0)
    return (False, "code_scan_dos_alloc") if span * it_len > _MAX_SEQ_ALLOC else _OK


def _check_str_expandtabs(fn: ast.Attribute, call: ast.Call, env: _ScanEnv) -> tuple[bool, str]:
    tab_node = _call_arg(call, 0, ("tabsize",))
    tabsize = 8 if tab_node is None else _const_num(tab_node, env)
    if type(tabsize) is not int:
        return _OK
    recv_len = _const_seq_len(fn.value, env)
    too_big = tabsize > _MAX_SEQ_ALLOC or (tabsize > 0 and recv_len is not None and recv_len * tabsize > _MAX_SEQ_ALLOC)
    return (False, "code_scan_dos_alloc") if too_big else _OK


def _check_str_format_args(fn: ast.Attribute, call: ast.Call, env: _ScanEnv) -> tuple[bool, str]:
    tmpl = _const_str(fn.value, env)
    parts = _parse_fmt_parts(tmpl) if isinstance(tmpl, str) else None
    if not parts or not any(fs and "{" in fs for _, _, fs, _ in parts):
        return _OK
    for arg in [*call.args, *(kw.value for kw in call.keywords)]:
        val = _const_num(arg, env)
        if val is not None and abs(val) > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
        sval = _const_str(arg, env)
        if isinstance(sval, str):
            res = _check_format_string(sval, 1)
            if not res[0]:
                return res
    return _OK


_TEXT_ATTR_CHECKERS: dict[str, Callable[[ast.Attribute, ast.Call, _ScanEnv], tuple[bool, str]]] = {
    "replace": _check_str_replace,
    "join": _check_str_join,
    "expandtabs": _check_str_expandtabs,
    "format": _check_str_format_args,
}


def _check_format_and_text_call(call: ast.Call, fname: str, attr: str, env: _ScanEnv) -> tuple[bool, str]:
    a0 = call.args[0] if call.args else None
    n0 = _const_num(a0, env)
    if fname == "int" and a0 is not None and (_const_seq_len(a0, env) or 0) > 4300:
        return False, "code_scan_dos_alloc"
    if (fname in ("bytes", "bytearray") or attr in _PAD_METHODS) and type(n0) is int and n0 > _MAX_SEQ_ALLOC:
        return False, "code_scan_dos_alloc"
    if fname == "format":
        spec_val = _const_str(_call_arg(call, 1, ("format_spec",)), env)
        return _check_format_string(spec_val, 1) if isinstance(spec_val, str) else _OK
    checker = _TEXT_ATTR_CHECKERS.get(attr) if isinstance(call.func, ast.Attribute) else None
    return checker(call.func, call, env) if (checker is not None and isinstance(call.func, ast.Attribute)) else _OK


def _check_decimal_attr_call(fn: ast.Attribute, attr: str, n0: int | float | None, env: _ScanEnv) -> tuple[bool, str]:
    if attr == "exp":
        recv_val = _const_num(fn.value, env)
        if recv_val is None and isinstance(fn.value, ast.Call):
            if _resolve_fq(fn.value.func, env) == "decimal.Decimal" and fn.value.args:
                recv_val = _const_num(fn.value.args[0], env)
        return (False, "code_scan_dos_decimal") if (recv_val is not None and abs(recv_val) > _MAX_DECIMAL_EXP) else _OK
    return (False, "code_scan_dos_decimal") if (type(n0) is int and abs(n0) > _MAX_DECIMAL_EXP) else _OK


def _check_re_call(call: ast.Call, fq: str, env: _ScanEnv) -> tuple[bool, str]:
    pat = _const_str(_call_arg(call, 0, ("pattern",)), env)
    if isinstance(pat, str):
        res = _check_regex_pattern(pat)
        if not res[0]:
            return res
    if fq in ("re.sub", "re.subn") and len(call.args) >= 3:
        repl_len, txt_len = _const_seq_len(call.args[1], env), _const_seq_len(call.args[2], env)
        if repl_len is not None and txt_len is not None and repl_len * txt_len > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
    return _OK


def _check_math_regex_decimal_call(call: ast.Call, fq: str, attr: str, env: _ScanEnv) -> tuple[bool, str]:
    a0 = call.args[0] if call.args else None
    if fq == "math.prod" and a0 is not None:
        sz = _iter_len(a0, env)
        return (False, "code_scan_dos_factorial") if (type(sz) is int and sz > 10_000) else _OK
    if fq == "math.pow":
        exp_val = _const_num(_call_arg(call, 1, ("y",)), env)
        return (False, "code_scan_dos_power") if (exp_val is not None and abs(exp_val) > _MAX_CONST_EXP) else _OK
    if fq in ("math.factorial", "math.perm", "math.comb"):
        n_val = _int_arg(call, 0, ("n", "x"), env)
        if n_val is not None and n_val > _MAX_CONST_EXP:
            k_node = _call_arg(call, 1, ("k",))
            k_val = _const_num(k_node, env)
            safe_k = fq != "math.factorial" and k_node is not None and type(k_val) is int and k_val in (0, 1)
            return _OK if safe_k else (False, "code_scan_dos_factorial")
    if fq in ("decimal.Decimal", "fractions.Fraction"):
        return _check_decimal_or_fraction_call(fq, call, env)
    if fq in _RE_PATTERN_FQS:
        return _check_re_call(call, fq, env)
    if isinstance(call.func, ast.Attribute) and attr in ("exp", "scaleb", "shift"):
        return _check_decimal_attr_call(call.func, attr, _const_num(a0, env), env)
    return _OK


def _check_attr_iter_arg(node: ast.Call, call: ast.Call, attr: str, env: _ScanEnv) -> tuple[bool, str]:
    if not isinstance(call.func, ast.Attribute) or not call.args:
        return _OK
    if attr in _UNBOUNDED_ITER_METHODS:
        res = _check_iter_ok(call.args[0], env)
        if not res[0]:
            return res
    if attr == "from_iterable" and _resolve_fq(call.func.value, env) == "itertools.chain":
        return _check_iter_ok(node, env)
    return _OK


def _check_call_alloc_and_iters(
    node: ast.Call, call: ast.Call, fname: str, attr: str, fq: str, env: _ScanEnv
) -> tuple[bool, str]:
    if fq in _ALLOC_ARG_SPECS:
        val = _int_arg(call, *_ALLOC_ARG_SPECS[fq], env)
        if val is not None and val > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
    if fq in _ITER_ARG_SPECS:
        it_node = _call_arg(call, *_ITER_ARG_SPECS[fq])
        if it_node is not None:
            res = _check_iter_ok(it_node, env)
            if not res[0]:
                return res
    for res in (
        _check_iters_ok(call.args, env) if fq in _UNBOUNDED_FQ_CONSUMERS else _OK,
        _check_attr_iter_arg(node, call, attr, env),
        _check_iters_ok(call.args, env, block_unbounded=fname in _UNBOUNDED_CONSUMERS)
        if fname in _RANGE_CONSUMERS
        else _OK,
    ):
        if not res[0]:
            return res
    return _OK


def _check_dos_call(
    node: ast.Call,
    env: _ScanEnv,
    *,
    partial_depth: int = 0,
    seen_fns: frozenset[str] = frozenset(),
    call_depth: int = 0,
) -> tuple[bool, str]:
    call = _expand_call(node, env)
    fn = call.func
    fname, attr, fq = _name_id(fn), _attr_id(fn), _resolve_fq(fn, env)
    has_star = any(isinstance(a, ast.Starred) for a in call.args) or any(kw.arg is None for kw in call.keywords)
    if has_star and (fname in _STAR_GUARDED_NAMES or fq in _STAR_GUARDED_FQS):
        return False, "code_scan_dos_dynamic_args"
    if fq == "functools.partial" and call.args and partial_depth < _MAX_PARTIAL_DEPTH:
        syn = ast.Call(func=call.args[0], args=list(call.args[1:]), keywords=list(call.keywords))
        syn_res = _check_dos_node(syn, env, partial_depth=partial_depth + 1, seen_fns=seen_fns, call_depth=call_depth)
        if not syn_res[0]:
            return syn_res
        it_sz = _itertools_size(syn, env)
        if (_range_len(syn, env) or 0) > _MAX_SEQ_ALLOC or (type(it_sz) is int and it_sz > _MAX_SEQ_ALLOC):
            return False, "code_scan_dos_alloc"
    for res in (
        _check_call_alloc_and_iters(node, call, fname, attr, fq, env),
        _check_math_regex_decimal_call(call, fq, attr, env),
        _check_format_and_text_call(call, fname, attr, env),
    ):
        if not res[0]:
            return res
    return _check_user_call_dos(call, env, seen_fns=seen_fns, depth=call_depth) if fname in env.fn_defs else _OK


def _check_dos_augassign(node: ast.AugAssign, env: _ScanEnv) -> tuple[bool, str]:
    rhs_num = _const_num(node.value, env)
    if isinstance(node.op, ast.Pow):
        bad = _pow_pair(node.value, env) is not None or (rhs_num is not None and abs(rhs_num) > _MAX_CONST_EXP)
        return (False, "code_scan_dos_power") if bad else _OK
    if isinstance(node.op, ast.LShift):
        return (False, "code_scan_dos_shift") if (rhs_num is not None and abs(rhs_num) > _MAX_CONST_EXP) else _OK
    if isinstance(node.op, ast.Mult):
        big_num = rhs_num is not None and abs(rhs_num) > _MAX_SEQ_ALLOC
        big_seq = (_const_seq_len(node.value, env) or 0) > _MAX_SEQ_ALLOC
        return (False, "code_scan_dos_alloc") if (big_num or big_seq) else _OK
    if isinstance(node.op, ast.Add):
        if (_const_seq_len(node.value, env) or 0) > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
        return _check_iter_ok(node.value, env)
    return _OK


def _check_dos_pow(pair: tuple[ast.AST, ast.AST], env: _ScanEnv) -> tuple[bool, str]:
    exp = _const_num(pair[1], env)
    nested = _pow_pair(pair[0], env) is not None or _pow_pair(pair[1], env) is not None
    if nested or (exp is not None and abs(exp) > _MAX_CONST_EXP):
        return False, "code_scan_dos_power"
    if type(exp) is int and exp > 1:
        base_bits = _shift_bits(pair[0], env)
        if base_bits is not None and base_bits > 1 and (base_bits - 1) * exp > 4096:
            return False, "code_scan_dos_power"
    if exp is not None and abs(exp) > 1:
        dec_exp = _decimal_exp_mag(pair[0], env)
        if dec_exp is not None and dec_exp * abs(exp) > _MAX_DECIMAL_EXP:
            return False, "code_scan_dos_decimal"
    return _OK


def _check_dos_binop(node: ast.BinOp, env: _ScanEnv) -> tuple[bool, str]:
    if isinstance(node.op, ast.LShift) and (_shift_bits(node, env) or 0) > _MAX_CONST_EXP:
        return False, "code_scan_dos_shift"
    if isinstance(node.op, ast.Mult):
        if (_const_seq_len(node, env) or 0) > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
        return (False, "code_scan_dos_shift") if (_shift_bits(node, env) or 0) > _MAX_CONST_EXP else _OK
    if isinstance(node.op, ast.Add) and (_const_seq_len(node, env) or 0) > _MAX_SEQ_ALLOC:
        return False, "code_scan_dos_alloc"
    return _check_printf_mod(node, env) if isinstance(node.op, ast.Mod) else _OK


def _check_dos_comp(
    node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp, env: _ScanEnv
) -> tuple[bool, str]:
    product, gen_known = 1, 0
    for gen in node.generators:
        res = _check_iter_ok(gen.iter, env)
        if not res[0]:
            return res
        sz = _iter_len(gen.iter, env)
        if type(sz) is int and sz > 0:
            product *= sz
            gen_known += 1
            if gen_known >= 2 and product > _MAX_LOOP_ITERS:
                return False, "code_scan_dos_loop_budget"
    if gen_known >= 1 and not isinstance(node, ast.GeneratorExp):
        if isinstance(node, ast.DictComp):
            elem_len = (_const_seq_len(node.key, env) or 0) + (_const_seq_len(node.value, env) or 0)
        else:
            elem_len = _const_seq_len(node.elt, env) or 0
        if elem_len > 0 and product * elem_len > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
    return _OK


def _check_dos_formatted_value(node: ast.FormattedValue, env: _ScanEnv) -> tuple[bool, str]:
    if not isinstance(node.format_spec, ast.JoinedStr):
        return _OK
    for part in node.format_spec.values:
        spec_str: str | None = None
        if isinstance(part, ast.FormattedValue):
            sval = _const_scalar(part.value, env)
            if type(sval) in (int, float) and abs(sval) > _MAX_SEQ_ALLOC:
                return False, "code_scan_dos_alloc"
            spec_val = _const_str(part.value, env)
            spec_str = spec_val if isinstance(spec_val, str) else (sval if isinstance(sval, str) else None)
        elif isinstance(part, ast.Constant) and isinstance(part.value, str):
            spec_str = part.value
        if spec_str is not None:
            res = _check_format_string(spec_str, 1)
            if not res[0]:
                return res
    return _OK


def _check_dos_starred_seq(node: ast.List | ast.Tuple | ast.Set, env: _ScanEnv) -> tuple[bool, str]:
    return _check_iters_ok([elt.value for elt in node.elts if isinstance(elt, ast.Starred)], env)


def _check_dos_loop(node: ast.For | ast.While, env: _ScanEnv) -> tuple[bool, str]:
    if isinstance(node, ast.For):
        size = _iter_len(node.iter, env)
        if size == "unbounded" and not _has_loop_exit(node.body, env):
            return False, "code_scan_infinite_loop"
        if type(size) is int and size > _MAX_SEQ_ALLOC:
            return False, "code_scan_dos_alloc"
    elif _const_bool(node.test, env) is True and not _has_loop_exit(node.body, env):
        return False, "code_scan_infinite_loop"
    return _check_loop_growth(node, env)


_NODE_CHECKERS: dict[type[ast.AST], Callable[[Any, _ScanEnv], tuple[bool, str]]] = {
    ast.BinOp: _check_dos_binop, ast.AugAssign: _check_dos_augassign,
    ast.List: _check_dos_starred_seq, ast.Tuple: _check_dos_starred_seq, ast.Set: _check_dos_starred_seq,
    ast.ListComp: _check_dos_comp, ast.SetComp: _check_dos_comp,
    ast.DictComp: _check_dos_comp, ast.GeneratorExp: _check_dos_comp,
    ast.For: _check_dos_loop, ast.While: _check_dos_loop, ast.FormattedValue: _check_dos_formatted_value,
}


def _check_dos_node(
    node: ast.AST,
    env: _ScanEnv,
    *,
    partial_depth: int = 0,
    seen_fns: frozenset[str] = frozenset(),
    call_depth: int = 0,
) -> tuple[bool, str]:
    pair = _pow_pair(node, env)
    if pair is not None:
        return _check_dos_pow(pair, env)
    if isinstance(node, ast.Call):
        return _check_dos_call(node, env, partial_depth=partial_depth, seen_fns=seen_fns, call_depth=call_depth)
    checker = _NODE_CHECKERS.get(type(node))
    return checker(node, env) if checker is not None else _OK


def check_source_dos(
    tree: ast.AST,
    nodes: list[ast.AST],
    parent_map: dict[int, ast.AST],
    mod_aliases: dict[str, str],
    from_aliases: dict[str, str],
    safe_builtins: frozenset[str],
) -> tuple[bool, str]:
    """Run constant-propagation and static resource-exhaustion checks across parsed AST nodes."""
    env = _collect_scan_env(nodes, mod_aliases, from_aliases, safe_builtins)
    res = _check_nested_loop_budget(nodes, parent_map, env)
    if not res[0]:
        return res
    if isinstance(tree, ast.Module):
        res = _check_block_growth(tree.body, env)
        if not res[0]:
            return res
    for node in nodes:
        if isinstance(node, ast.Call):
            res = _check_unbounded_iter_confinement(node, parent_map, env)
            if not res[0]:
                return res
        for res in (_check_guarded_value_ref(node, parent_map, env), _check_dos_node(node, env)):
            if not res[0]:
                return res
    return True, "code_scan_ok"
