"""Airtight AST capability gate (GUIDE-3) for Python and shell code execution.

Enforces a per-(module, symbol) allowlist over 24 pure computation stdlib modules,
a strict builtin allowlist, module-alias confinement, closure of Python 3.12
hidden attribute-traversal surfaces, strict single-invocation shell parsing with
zero Bash denylisting, and anti-TOCTOU SHA-256 provenance verification for scripts.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import hmac
import os
import shlex
import stat
import string
import unicodedata
from typing import Any

MAX_SOURCE_BYTES = 65536
MAX_AST_NODES = 2000
MAX_AST_DEPTH = 32
_MAX_FORMAT_DEPTH = 4

# Per-(module, symbol) allowlist across 24 pure computation modules.
# Zero whole-module exposure; excludes os, sys, io, codecs, importlib, uuid,
# enum, operator, time, zoneinfo, subprocess, socket, ctypes, builtins, etc.
SAFE_PY_SYMBOLS: dict[str, frozenset[str]] = {
    "math": frozenset({
        "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cbrt",
        "ceil", "comb", "copysign", "cos", "cosh", "degrees", "dist", "e",
        "erf", "erfc", "exp", "exp2", "expm1", "fabs", "factorial", "floor",
        "fmod", "frexp", "fsum", "gamma", "gcd", "hypot", "inf", "isclose",
        "isfinite", "isinf", "isnan", "isqrt", "lcm", "ldexp", "lgamma", "log",
        "log10", "log1p", "log2", "modf", "nan", "nextafter", "perm", "pi",
        "pow", "prod", "radians", "remainder", "sin", "sinh", "sqrt", "sumprod",
        "tan", "tanh", "tau", "trunc", "ulp",
    }),
    "cmath": frozenset({
        "acos", "acosh", "asin", "asinh", "atan", "atanh", "cos", "cosh", "e",
        "exp", "inf", "infj", "isclose", "isfinite", "isinf", "isnan", "log",
        "log10", "nan", "nanj", "phase", "pi", "polar", "rect", "sin", "sinh",
        "sqrt", "tan", "tanh", "tau",
    }),
    "itertools": frozenset({
        "accumulate", "batched", "chain", "combinations",
        "combinations_with_replacement", "compress", "count", "cycle",
        "dropwhile", "filterfalse", "groupby", "islice", "pairwise",
        "permutations", "product", "repeat", "starmap", "takewhile", "tee",
        "zip_longest",
    }),
    "json": frozenset({"loads", "dumps", "JSONDecodeError"}),
    "re": frozenset({
        "match", "search", "fullmatch", "findall", "finditer", "sub", "subn",
        "split", "escape", "compile", "IGNORECASE", "MULTILINE", "DOTALL",
        "VERBOSE", "ASCII", "I", "M", "S", "X", "A", "error",
    }),
    "fractions": frozenset({"Fraction"}),
    "statistics": frozenset({
        "StatisticsError", "NormalDist", "LinearRegression", "correlation",
        "covariance", "fmean", "geometric_mean", "harmonic_mean",
        "linear_regression", "mean", "median", "median_grouped", "median_high",
        "median_low", "mode", "multimode", "pstdev", "pvariance", "quantiles",
        "stdev", "variance",
    }),
    "string": frozenset({
        "ascii_letters", "ascii_lowercase", "ascii_uppercase", "digits",
        "hexdigits", "octdigits", "punctuation", "printable", "whitespace",
        "capwords",
    }),
    "hashlib": frozenset({
        "sha256", "sha512", "sha1", "sha3_256", "blake2b", "blake2s", "md5",
    }),
    "decimal": frozenset({
        "Decimal", "InvalidOperation", "ROUND_CEILING", "ROUND_DOWN",
        "ROUND_FLOOR", "ROUND_HALF_DOWN", "ROUND_HALF_EVEN", "ROUND_HALF_UP",
        "ROUND_UP", "ROUND_05UP",
    }),
    "random": frozenset({
        "random", "uniform", "randint", "randrange", "choice", "choices",
        "sample", "shuffle", "gauss", "normalvariate", "seed", "Random",
    }),
    "datetime": frozenset({"date", "time", "datetime", "timedelta", "timezone"}),
    "collections": frozenset({"Counter", "deque", "defaultdict", "OrderedDict"}),
    "functools": frozenset({"reduce", "lru_cache", "cache", "partial", "cmp_to_key"}),
    "bisect": frozenset({
        "bisect", "bisect_left", "bisect_right", "insort", "insort_left",
        "insort_right",
    }),
    "heapq": frozenset({
        "heapify", "heappop", "heappush", "heappushpop", "heapreplace", "merge",
        "nlargest", "nsmallest",
    }),
    "textwrap": frozenset({
        "TextWrapper", "dedent", "fill", "indent", "shorten", "wrap",
    }),
    "unicodedata": frozenset({
        "bidirectional", "category", "combining", "decimal", "decomposition",
        "digit", "east_asian_width", "is_normalized", "lookup", "mirrored",
        "name", "normalize", "numeric", "unidata_version",
    }),
    "hmac": frozenset({"compare_digest", "digest", "new"}),
    "base64": frozenset({
        "a85decode", "a85encode", "b16decode", "b16encode", "b32decode",
        "b32encode", "b32hexdecode", "b32hexencode", "b64decode", "b64encode",
        "b85decode", "b85encode", "decodebytes", "encodebytes",
        "standard_b64decode", "standard_b64encode", "urlsafe_b64decode",
        "urlsafe_b64encode",
    }),
    "csv": frozenset({"reader", "writer", "DictReader", "DictWriter"}),
    "difflib": frozenset({
        "Differ", "IS_CHARACTER_JUNK", "IS_LINE_JUNK", "Match",
        "SequenceMatcher", "context_diff", "diff_bytes", "get_close_matches",
        "ndiff", "restore", "unified_diff",
    }),
    "copy": frozenset({"copy", "deepcopy"}),
    "calendar": frozenset({
        "APRIL", "AUGUST", "DECEMBER", "FEBRUARY", "FRIDAY", "JANUARY", "JULY",
        "JUNE", "MARCH", "MAY", "MONDAY", "NOVEMBER", "OCTOBER", "SATURDAY",
        "SEPTEMBER", "SUNDAY", "THURSDAY", "TUESDAY", "WEDNESDAY", "day_abbr",
        "day_name", "firstweekday", "isleap", "leapdays", "mdays", "month",
        "month_abbr", "month_name", "monthcalendar", "monthrange", "timegm",
        "weekday", "weekheader", "calendar",
    }),
}

SAFE_BUILTINS: frozenset[str] = frozenset({
    # Pure constants
    "False", "None", "True",
    # Pure data types and numeric/sequence functions
    "abs", "all", "any", "ascii", "bin", "bool", "bytes", "chr", "complex",
    "dict", "divmod", "enumerate", "filter", "float", "format", "frozenset",
    "hash", "hex", "int", "isinstance", "issubclass", "iter", "len", "list",
    "map", "max", "min", "next", "oct", "ord", "pow", "print", "range", "repr",
    "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip",
    # Pure computation exceptions (never BaseException, OSError, SystemExit, etc.)
    "ArithmeticError", "AssertionError", "AttributeError", "Exception",
    "FloatingPointError", "IndexError", "KeyError", "LookupError",
    "NotImplementedError", "OverflowError", "RuntimeError", "StopIteration",
    "TypeError", "UnicodeDecodeError", "UnicodeEncodeError", "UnicodeError",
    "ValueError", "ZeroDivisionError",
})

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(dir(builtins)) - SAFE_BUILTINS

FORBIDDEN_ATTRS: frozenset[str] = frozenset({
    "format_map",
    "tb_frame", "tb_next",
    "f_globals", "f_locals", "f_builtins", "f_back", "f_code",
    "f_trace", "f_trace_lines", "f_trace_opcodes",
    "gi_frame", "gi_code", "gi_yieldfrom",
    "cr_frame", "cr_code", "cr_await",
    "ag_frame", "ag_code", "ag_await",
    "co_consts", "co_names", "co_code",
    "func_globals", "func_code",
    "im_func", "im_self", "im_class",
    "with_traceback", "mro",
    "fileno", "detach", "getbuffer",
})

BANNED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.Global,
    ast.With,
)

PYTHON_EXEC_TOOLS: frozenset[str] = frozenset({
    "python_exec", "run_python", "execute_code", "eval_python", "run_code",
    "exec_code", "python", "py_exec", "execute_python", "eval_code",
    "run_script", "execute_script",
})

SHELL_EXEC_TOOLS: frozenset[str] = frozenset({
    "shell_exec", "bash", "sh", "run_command", "execute_command", "run_shell",
    "terminal", "shell", "exec_shell", "cmd_exec", "run_bash", "exec_command",
})

_INLINE_CODE_KEYS: tuple[str, ...] = ("code", "source", "script")
_PATH_KEYS: tuple[str, ...] = ("path", "file", "script_path")
_SHELL_CMD_KEYS: tuple[str, ...] = ("cmd", "command")
_LANGUAGE_KEYS: tuple[str, ...] = ("language", "lang", "runtime")
_ALLOWED_LANGUAGES: frozenset[str] = frozenset({"python", "python3", "py"})
_ALLOWED_PYTHON_BINS: frozenset[str] = frozenset({"python", "python3"})

_META_OUTSIDE_SINGLE: frozenset[str] = frozenset(";|&`><\n\r*?~$\\\x00!")
_META_UNQUOTED_ONLY: frozenset[str] = frozenset("(){}[]#")

_FORMATTER = string.Formatter()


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
        return False, f"code_scan_dunder_{kind}:{name}"
    if name in FORBIDDEN_BUILTINS:
        return False, f"code_scan_forbidden_builtin:{name}"
    if check_alias_shadow and mod_aliases and name in mod_aliases:
        return False, f"code_scan_module_alias_shadow:{name}"
    return True, ""


def _check_format_string(template: str, depth: int = 0) -> tuple[bool, str]:
    if depth > _MAX_FORMAT_DEPTH:
        return False, "code_scan_format_nesting_too_deep"
    try:
        parts = list(_FORMATTER.parse(template))
    except ValueError:
        return False, "code_scan_invalid_format_string"
    for _literal, field_name, format_spec, _conversion in parts:
        if field_name is not None:
            if any(ch in field_name for ch in (".", "[", "]", "{", "}")):
                return False, "code_scan_unsafe_format_field"
        if format_spec:
            ok, reason = _check_format_string(format_spec, depth + 1)
            if not ok:
                return False, reason
    return True, ""


def _collect_tree_and_imports(
    tree: ast.AST,
) -> tuple[bool, str, list[ast.AST], dict[int, ast.AST], dict[str, str]]:
    """Iteratively validate DoS bounds, build parent map, and collect imports."""
    nodes: list[ast.AST] = []
    parent_map: dict[int, ast.AST] = {}
    mod_aliases: dict[str, str] = {}
    from_aliases: set[str] = set()

    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_AST_DEPTH:
            return False, "code_scan_ast_depth_exceeded", [], {}, {}
        nodes.append(node)
        if len(nodes) > MAX_AST_NODES:
            return False, "code_scan_ast_too_large", [], {}, {}

        if isinstance(node, BANNED_AST_NODES):
            return False, f"code_scan_banned_node:{type(node).__name__}", [], {}, {}

        if isinstance(node, ast.Import):
            for alias in node.names:
                raw_mod = alias.name
                mod_name = _norm_ident(raw_mod)
                if "." in mod_name:
                    return False, f"code_scan_dotted_import:{mod_name}", [], {}, {}
                if mod_name not in SAFE_PY_SYMBOLS:
                    return False, f"code_scan_forbidden_module:{mod_name}", [], {}, {}
                bound = _norm_ident(alias.asname or raw_mod)
                ok, reason = _check_ident(bound, kind="import_alias")
                if not ok:
                    return False, reason, [], {}, {}
                if bound in mod_aliases or bound in from_aliases:
                    return False, f"code_scan_import_alias_collision:{bound}", [], {}, {}
                mod_aliases[bound] = mod_name

        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                return False, "code_scan_relative_import", [], {}, {}
            if not node.module:
                return False, "code_scan_forbidden_module:", [], {}, {}
            mod_name = _norm_ident(node.module)
            if "." in mod_name or mod_name not in SAFE_PY_SYMBOLS:
                return False, f"code_scan_forbidden_module:{mod_name}", [], {}, {}
            allowed = SAFE_PY_SYMBOLS[mod_name]
            for alias in node.names:
                sym = _norm_ident(alias.name)
                if sym == "*":
                    return False, f"code_scan_wildcard_import:{mod_name}", [], {}, {}
                if sym not in allowed:
                    return False, f"code_scan_forbidden_symbol:{mod_name}.{sym}", [], {}, {}
                bound = _norm_ident(alias.asname or alias.name)
                ok, reason = _check_ident(bound, kind="import_alias")
                if not ok:
                    return False, reason, [], {}, {}
                if bound in mod_aliases:
                    return False, f"code_scan_import_alias_collision:{bound}", [], {}, {}
                from_aliases.add(bound)

        children = list(ast.iter_child_nodes(node))
        for child in reversed(children):
            parent_map[id(child)] = node
            stack.append((child, depth + 1))

    return True, "", nodes, parent_map, mod_aliases


def _validate_node(
    node: ast.AST,
    parent_map: dict[int, ast.AST],
    mod_aliases: dict[str, str],
) -> tuple[bool, str]:
    if isinstance(node, ast.ClassDef):
        if node.bases or node.keywords:
            return False, "code_scan_class_inheritance_or_metaclass"
        return _check_ident(
            node.name, kind="name", check_alias_shadow=True, mod_aliases=mod_aliases
        )

    if isinstance(node, ast.FunctionDef):
        return _check_ident(
            node.name, kind="name", check_alias_shadow=True, mod_aliases=mod_aliases
        )

    if isinstance(node, ast.arg):
        return _check_ident(
            node.arg, kind="arg", check_alias_shadow=True, mod_aliases=mod_aliases
        )

    if isinstance(node, ast.ExceptHandler):
        if node.name is not None:
            return _check_ident(
                node.name, kind="name", check_alias_shadow=True, mod_aliases=mod_aliases
            )
        return True, ""

    if isinstance(node, (ast.MatchAs, ast.MatchStar)):
        if node.name is not None:
            return _check_ident(
                node.name, kind="name", check_alias_shadow=True, mod_aliases=mod_aliases
            )
        return True, ""

    if isinstance(node, ast.MatchMapping):
        if node.rest is not None:
            return _check_ident(
                node.rest, kind="name", check_alias_shadow=True, mod_aliases=mod_aliases
            )
        return True, ""

    if isinstance(node, ast.MatchClass):
        for raw_attr in node.kwd_attrs:
            attr = _norm_ident(raw_attr)
            if attr.startswith("_") or attr in FORBIDDEN_ATTRS or attr == "format":
                return False, f"code_scan_forbidden_match_attr:{attr}"
        return True, ""

    if isinstance(node, ast.Nonlocal):
        for raw_name in node.names:
            ok, reason = _check_ident(
                raw_name, kind="name", check_alias_shadow=True, mod_aliases=mod_aliases
            )
            if not ok:
                return False, reason
        return True, ""

    if isinstance(node, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)):
        return _check_ident(
            node.name, kind="name", check_alias_shadow=True, mod_aliases=mod_aliases
        )

    if isinstance(node, ast.Attribute):
        attr = _norm_ident(node.attr)
        if attr.startswith("_"):
            return False, f"code_scan_private_attr:{attr}"
        if attr in FORBIDDEN_ATTRS:
            return False, f"code_scan_forbidden_attr:{attr}"
        if attr == "format":
            parent = parent_map.get(id(node))
            if not (isinstance(parent, ast.Call) and parent.func is node):
                return False, "code_scan_unbound_format"
            if not (
                isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                return False, "code_scan_dynamic_format_receiver"
            ok, reason = _check_format_string(node.value.value)
            if not ok:
                return False, reason
        return True, ""

    if isinstance(node, ast.Name):
        ident = _norm_ident(node.id)
        if _is_dunder(ident):
            return False, f"code_scan_dunder_name:{ident}"
        if ident in FORBIDDEN_BUILTINS:
            return False, f"code_scan_forbidden_builtin:{ident}"
        if ident in mod_aliases:
            if not isinstance(node.ctx, ast.Load):
                return False, f"code_scan_module_alias_shadow:{ident}"
            parent = parent_map.get(id(node))
            if not (isinstance(parent, ast.Attribute) and parent.value is node):
                return False, f"code_scan_module_escape:{ident}"
            if not isinstance(parent.ctx, ast.Load):
                return False, f"code_scan_module_mutation:{ident}"
            mod_name = mod_aliases[ident]
            sym = _norm_ident(parent.attr)
            if sym not in SAFE_PY_SYMBOLS[mod_name]:
                return False, f"code_scan_forbidden_symbol:{mod_name}.{sym}"
        return True, ""

    return True, ""


def scan_python_source(source: str) -> tuple[bool, str]:
    """Statically verify Python source obeys the GUIDE-3 capability gate."""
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
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False, "code_scan_syntax_error"

    ok, reason, nodes, parent_map, mod_aliases = _collect_tree_and_imports(tree)
    if not ok:
        return False, reason

    for node in nodes:
        ok, reason = _validate_node(node, parent_map, mod_aliases)
        if not ok:
            return False, reason

    return True, "code_scan_ok"


def record_written_file(
    path: str, content: str | bytes, session_id: str
) -> dict[str, Any]:
    """Hash and scan a newly written file for anti-TOCTOU execution provenance."""
    realp = os.path.realpath(path)
    if isinstance(content, str):
        try:
            raw = content.encode("utf-8")
        except UnicodeEncodeError:
            return {
                "realpath": realp,
                "sha256": "",
                "session_id": session_id,
                "scan_ok": False,
                "reason": "code_scan_invalid_utf8",
            }
        digest = hashlib.sha256(raw).hexdigest()
        ok, reason = scan_python_source(content)
    elif isinstance(content, bytes):
        raw = content
        digest = hashlib.sha256(raw).hexdigest()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            ok, reason = False, "code_scan_non_utf8"
        else:
            ok, reason = scan_python_source(text)
    else:
        return {
            "realpath": realp,
            "sha256": "",
            "session_id": session_id,
            "scan_ok": False,
            "reason": "code_scan_invalid_content",
        }
    return {
        "realpath": realp,
        "sha256": digest,
        "session_id": session_id,
        "scan_ok": ok,
        "reason": reason,
    }


def _has_shell_meta_outside_single_quotes(cmd: str) -> bool:
    """Return True if cmd has shell metacharacters outside POSIX single quotes."""
    in_single = False
    in_double = False
    for ch in cmd:
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if in_single:
            continue
        if ch in _META_OUTSIDE_SINGLE:
            return True
        if not in_double and ch in _META_UNQUOTED_ONLY:
            return True
    return in_single or in_double


def _verify_file_execution(
    path: str,
    provenance: dict[str, dict[str, Any]] | None,
) -> tuple[bool, str]:
    """Verify provenance, re-read live regular file without symlinks, hash, and scan."""
    if not isinstance(path, str) or not path or "\x00" in path:
        return False, "code_scan_invalid_path"
    if not os.path.isabs(path):
        return False, "code_scan_relative_path"
    if provenance is None or not isinstance(provenance, dict):
        return False, "code_scan_missing_provenance"
    realp = os.path.realpath(path)
    entry = provenance.get(realp)
    if not isinstance(entry, dict) or entry.get("scan_ok") is not True:
        return False, "code_scan_missing_provenance"
    expected_sha = entry.get("sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        return False, "code_scan_missing_provenance"
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(realp, flags)
    except OSError:
        return False, "code_scan_unreadable_file"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return False, "code_scan_unreadable_file"
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(MAX_SOURCE_BYTES + 1)
    except OSError:
        if fd >= 0:
            os.close(fd)
        return False, "code_scan_unreadable_file"
    if len(raw) > MAX_SOURCE_BYTES:
        return False, "code_scan_source_too_large"
    live_sha = hashlib.sha256(raw).hexdigest()
    if not hmac.compare_digest(live_sha, expected_sha):
        return False, "code_scan_toctou_mismatch"
    try:
        live_text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False, "code_scan_non_utf8"
    return scan_python_source(live_text)


def _scan_shell_command(
    cmd: Any,
    provenance: dict[str, dict[str, Any]] | None,
) -> tuple[bool, str]:
    """Allow only a single `python[3] -c <code>` or `python[3] <abs_py_path>`."""
    if not isinstance(cmd, str) or not cmd.strip():
        return False, "code_scan_unscannable_runtime"
    if _has_shell_meta_outside_single_quotes(cmd):
        return False, "code_scan_unscannable_runtime"
    try:
        argv = shlex.split(cmd, posix=True)
    except ValueError:
        return False, "code_scan_unscannable_runtime"
    if not argv or argv[0] not in _ALLOWED_PYTHON_BINS:
        return False, "code_scan_unscannable_runtime"
    if len(argv) == 3 and argv[1] == "-c":
        return scan_python_source(argv[2])
    if len(argv) == 2 and os.path.isabs(argv[1]) and argv[1].endswith(".py"):
        return _verify_file_execution(argv[1], provenance)
    return False, "code_scan_unscannable_runtime"


def _scan_python_call(
    args: dict[str, Any],
    provenance: dict[str, dict[str, Any]] | None,
) -> tuple[bool, str]:
    for lang_key in _LANGUAGE_KEYS:
        if lang_key in args and args[lang_key] is not None:
            lang = args[lang_key]
            if not isinstance(lang, str) or lang.strip().lower() not in _ALLOWED_LANGUAGES:
                return False, "code_scan_unscannable_runtime"

    found_any = False
    for code_key in _INLINE_CODE_KEYS:
        if code_key in args and args[code_key] is not None:
            found_any = True
            code = args[code_key]
            if not isinstance(code, str):
                return False, "code_scan_missing_code"
            ok, reason = scan_python_source(code)
            if not ok:
                return False, reason

    for path_key in _PATH_KEYS:
        if path_key in args and args[path_key] is not None:
            found_any = True
            path = args[path_key]
            if not isinstance(path, str):
                return False, "code_scan_invalid_path"
            ok, reason = _verify_file_execution(path, provenance)
            if not ok:
                return False, reason

    for cmd_key in _SHELL_CMD_KEYS:
        if cmd_key in args and args[cmd_key] is not None:
            found_any = True
            ok, reason = _scan_shell_command(args[cmd_key], provenance)
            if not ok:
                return False, reason

    if not found_any:
        return False, "code_scan_missing_code"
    return True, "code_scan_ok"


def scan_code_call(
    tool: str,
    args: dict[str, Any],
    *,
    provenance: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    """Gate Python execution and shell tool calls under GUIDE-3 rules."""
    tool_norm = tool.strip().lower() if isinstance(tool, str) else ""
    is_python_tool = tool_norm in PYTHON_EXEC_TOOLS
    is_shell_tool = tool_norm in SHELL_EXEC_TOOLS
    has_code_arg = isinstance(args, dict) and any(k in args for k in _INLINE_CODE_KEYS)
    has_cmd_arg = isinstance(args, dict) and any(k in args for k in _SHELL_CMD_KEYS)

    if not (is_python_tool or is_shell_tool or has_code_arg or has_cmd_arg):
        return True, "code_scan_not_code_tool"
    if not isinstance(args, dict):
        return False, "code_scan_unscannable_runtime"

    if is_shell_tool or (has_cmd_arg and not is_python_tool and not has_code_arg):
        if any(k in args for k in _INLINE_CODE_KEYS):
            return False, "code_scan_unscannable_runtime"
        cmd_keys = [k for k in _SHELL_CMD_KEYS if k in args]
        if not cmd_keys:
            return False, "code_scan_unscannable_runtime"
        for k in cmd_keys:
            ok, reason = _scan_shell_command(args[k], provenance)
            if not ok:
                return False, reason
        return True, "code_scan_ok"

    return _scan_python_call(args, provenance)
