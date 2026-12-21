"""Regression and invariant tests for static Python AST DoS and crash bounds."""
from __future__ import annotations

import time

import pytest

from enforcer.codescan import scan_code_call
from enforcer.codescan import scan_python_source

UNBOUNDED_ITERATOR_CASES: list[tuple[str, str]] = [
    ("count_bare", "import itertools\nx = itertools.count()"),
    ("cycle_bare", "import itertools\nx = itertools.cycle([1, 2])"),
    ("repeat_1arg", "import itertools\nx = itertools.repeat(1)"),
    ("repeat_none", "import itertools\nx = itertools.repeat(1, None)"),
    ("repeat_big_const", "import itertools\nx = itertools.repeat(1, 1000000)"),
    ("repeat_non_const", "import itertools\ndef f(n):\n    return itertools.repeat(1, n)"),
    ("count_alias", "import itertools\nc = itertools.count\nx = list(c())"),
    ("cycle_alias", "import itertools\nc = itertools.cycle\nx = list(c([1]))"),
    ("repeat_alias", "import itertools\nr = itertools.repeat\nx = list(r(1))"),
    ("count_list_extend", "import itertools\na = []\na.extend(itertools.count())"),
    ("cycle_list_extend", "import itertools\na = []\na.extend(itertools.cycle([1]))"),
    ("repeat_list_extend", "import itertools\na = []\na.extend(itertools.repeat(1))"),
    ("count_list_iadd", "import itertools\na = []\na += itertools.count()"),
    ("range_list_iadd", "a = []\na += range(10**8)"),
    ("range_list_extend", "a = []\na.extend(range(10**8))"),
    ("count_set_update", "import itertools\ns = set()\ns.update(itertools.count())"),
    ("range_set_update", "s = set()\ns.update(range(10**8))"),
    ("count_dict_update", "import itertools\nd = {}\nd.update(enumerate(itertools.count()))"),
    ("repeat_str_join", "import itertools\n''.join(itertools.repeat('a'))"),
    ("repeat_bytes_join", "import itertools\nb''.join(itertools.repeat(b'a'))"),
    ("count_counter", "import collections, itertools\ncollections.Counter(itertools.count())"),
    ("range_counter", "import collections\ncollections.Counter(range(10**8))"),
    ("count_ordered_dict", "import collections, itertools\ncollections.OrderedDict(enumerate(itertools.count()))"),
    ("count_defaultdict", "import collections, itertools\ncollections.defaultdict(int, enumerate(itertools.count()))"),
    ("count_dict", "import itertools\ndict(enumerate(itertools.count()))"),
    ("count_deque_extend", "import collections, itertools\nd = collections.deque()\nd.extend(itertools.count())"),
    ("count_deque_extendleft", "import collections, itertools\nd = collections.deque()\nd.extendleft(itertools.count())"),
    ("deque_maxlen_big", "import collections\ncollections.deque(range(10), maxlen=10**8)"),
    ("deque_maxlen_count", "import collections, itertools\ncollections.deque(itertools.count(), maxlen=5)"),
    ("count_groupby", "import itertools\nlist(itertools.groupby(itertools.count()))"),
    ("count_accumulate", "import itertools\nlist(itertools.accumulate(itertools.count()))"),
    ("count_pairwise", "import itertools\nlist(itertools.pairwise(itertools.count()))"),
    ("count_chain", "import itertools\nlist(itertools.chain(itertools.count()))"),
    ("count_chain_from_iter", "import itertools\nlist(itertools.chain.from_iterable([itertools.count()]))"),
    ("repeat_chain_from_iter_big", "import itertools\nlist(itertools.chain.from_iterable(itertools.repeat([1]*100, 10000)))"),
    ("count_starmap", "import itertools\nlist(itertools.starmap(max, enumerate(itertools.count())))"),
    ("count_compress", "import itertools\nlist(itertools.compress(itertools.count(), itertools.repeat(1)))"),
    ("count_batched", "import itertools\nlist(itertools.batched(itertools.count(), 2))"),
    ("count_zip_longest", "import itertools\nlist(itertools.zip_longest(itertools.count(), [1]))"),
    ("count_dropwhile", "import itertools\nlist(itertools.dropwhile(lambda x: x < 5, itertools.count()))"),
    ("count_takewhile", "import itertools\nlist(itertools.takewhile(lambda x: x >= 0, itertools.count()))"),
    ("count_filterfalse", "import itertools\nlist(itertools.filterfalse(lambda x: False, itertools.count()))"),
    ("count_zip_unbounded", "import itertools\nlist(zip(itertools.count(), itertools.cycle([1])))"),
    ("count_heapq_merge", "import heapq, itertools\nlist(heapq.merge(itertools.count()))"),
    ("repeat_csv_reader", "import csv, itertools\nlist(csv.reader(itertools.repeat('a,b')))"),
    ("count_statistics_mean", "import statistics, itertools\nstatistics.mean(itertools.count())"),
    ("count_math_sumprod", "import math, itertools\nmath.sumprod(itertools.count(), itertools.count())"),
    ("count_islice_none", "import itertools\nlist(itertools.islice(itertools.count(), None))"),
    ("count_islice_big", "import itertools\nlist(itertools.islice(itertools.count(), 10**9))"),
    ("count_islice_var", "import itertools\ndef f(n):\n    return list(itertools.islice(itertools.count(), n))"),
    ("tee_big_n", "import itertools\nitertools.tee(range(10), 10**8)"),
    ("range_groupby", "import itertools\nlist(itertools.groupby(range(10**8)))"),
    ("range_accumulate", "import itertools\nlist(itertools.accumulate(range(10**8)))"),
    ("range_pairwise", "import itertools\nlist(itertools.pairwise(range(10**8)))"),
    ("range_chain", "import itertools\nlist(itertools.chain(range(10**8)))"),
    ("range_dropwhile", "import itertools\nlist(itertools.dropwhile(lambda x: x < 10**8, range(10**8)))"),
    ("range_takewhile", "import itertools\nlist(itertools.takewhile(lambda x: x < 10**8, range(10**8)))"),
    ("range_filterfalse", "import itertools\nlist(itertools.filterfalse(lambda x: False, range(10**8)))"),
    ("product_big_repeat", "import itertools\nlist(itertools.product([0, 1], repeat=25))"),
    ("perm_big", "import itertools\nlist(itertools.permutations(range(12), 10))"),
    ("comb_big", "import itertools\nlist(itertools.combinations(range(100), 5))"),
    ("comb_wr_big", "import itertools\nlist(itertools.combinations_with_replacement(range(100), 5))"),
    ("next_in_while_count", "import itertools\nit = itertools.count()\nwhile next(it) >= 0:\n    pass"),
]


INDIRECT_CALL_AND_ALIAS_CASES: list[tuple[str, str]] = [
    ("pow_list", "x = [pow][0](2, 10**8)"),
    ("pow_tuple", "x = (pow,)[0](2, 10**8)"),
    ("pow_dict", "x = {'f': pow}['f'](2, 10**8)"),
    ("pow_map", "x = list(map(pow, [2], [10**8]))"),
    ("pow_lambda", "f = lambda a, b: pow(a, b)\nx = f(2, 10**8)"),
    ("pow_passed_arg", "def call(f, a, b):\n    return f(a, b)\nx = call(pow, 2, 10**8)"),
    ("pow_star_args", "args = (2, 10**8)\nx = pow(*args)"),
    ("pow_returned", "def get():\n    return pow\nx = get()(2, 10**8)"),
    ("pow_default_arg", "def f(p=pow):\n    return p(2, 10**8)\nx = f()"),
    ("pow_ternary", "x = (pow if True else abs)(2, 10**8)"),
    ("pow_in_fn_call", "def f(n):\n    return 2 ** n\nx = f(10**8)"),
    ("math_pow_big", "import math\nx = math.pow(10, 10000)"),
    ("math_pow_alias", "import math\np = math.pow\nx = p(10, 10000)"),
    ("math_factorial_alias", "import math\nf = math.factorial\nx = f(100000)"),
    ("math_factorial_ret", "import math\ndef g():\n    return math.factorial\nx = g()(100000000,)"),
    ("math_comb_alias", "import math\nf = math.comb\nx = f(10000, 5000)"),
    ("math_perm_alias", "import math\nf = math.perm\nx = f(10000, 5000)"),
    ("partial_indirect", "import functools\np = [functools.partial][0](pow, 2)\nx = p(10**8)"),
    ("range_in_list", "x = list([range][0](10**9))"),
    ("bytes_fn_call", "def f(n):\n    return bytes(n)\nx = f(999999999)"),
    ("repeat_in_map_pow", "import itertools\nx = list(map(pow, itertools.repeat(2), itertools.repeat(1000000)))"),
    ("decimal_alias_big", "import decimal\nD = decimal.Decimal\nx = int(D('1e1000000'))"),
]


CONST_PROP_AND_GROWTH_CASES: list[tuple[str, str]] = [
    ("prop_6_hops_pow", "a=10\nb=a*10\nc=b*10\nd=c*10\ne=d*10\nf=2**e"),
    ("prop_8_hops_shift", "a=1\nb=a+100\nc=b+100\nd=c+100\ne=d+100\nf=e+500\ng=f+500\nh=1<<g"),
    (
        "prop_12_hops_list",
        "\n".join(f"v{i}=v{i-1}*2" if i > 0 else "v0=1000" for i in range(12)) + "\nx=[0]*v11",
    ),
    (
        "prop_16_hops_str",
        "\n".join(f"v{i}=v{i-1}+10000" if i > 0 else "v0=10000" for i in range(16)) + "\nx='a'*v15",
    ),
    (
        "prop_reversed_12_hops",
        "def go():\n"
        + "\n".join(f"    v{i} = v{i-1} * 2" for i in range(11, 0, -1))
        + "\n    return [0] * v11\nv0 = 1000\ngo()\n",
    ),
    (
        "prop_reversed_6_hops",
        "def go():\n    return [0] * e\ne = d * 10\nd = c * 10\nc = b * 10\nb = a * 10\na = 1000\n",
    ),
    ("loop_mul_int", "x = 2\nfor _ in range(30):\n    x *= x"),
    ("loop_iadd_str", "s = 'a'\nfor _ in range(30):\n    s += s"),
    ("loop_add_list", "a = [0]\nfor _ in range(30):\n    a = a + a"),
    ("loop_extend_list", "a = [0]\nfor _ in range(30):\n    a.extend(a)"),
    ("loop_imul_list", "a = [0]\nfor _ in range(10):\n    a *= 10"),
    ("loop_replace_bomb", "s = 'a'\nfor _ in range(25):\n    s = s.replace('a', 'aa')"),
    ("loop_dag_repr", "a = [1]\nfor _ in range(25):\n    a = [a, a]\nrepr(a)"),
    ("loop_dag_json", "import json\na = [1]\nfor _ in range(25):\n    a = [a, a]\njson.dumps(a)"),
    ("unrolled_list_add", "x = [1]\n" + "x = x + x\n" * 18),
    ("nested_for_2", "s = 0\nfor i in range(10000):\n    for j in range(10000):\n        s += 1"),
    ("nested_for_3", "s = 0\nfor i in range(1000):\n    for j in range(1000):\n        for k in range(1000):\n            s += 1"),
    ("nested_gen_sum", "x = sum(1 for _ in range(10000) for _ in range(10000))"),
    ("branching_rec_fib_35", "def f(n):\n    return 1 if n < 2 else f(n-1) + f(n-2)\nf(35)"),
    ("branching_rec_fib_45", "def f(n):\n    return 1 if n < 2 else f(n-1) + f(n-2)\nf(45)"),
]


TRUTHY_WHILE_CASES: list[tuple[str, str]] = [
    ("list_comp", "while [1 for _ in [0]]:\n    pass"),
    ("set_comp", "while {1 for _ in [0]}:\n    pass"),
    ("dict_comp", "while {0: 1 for _ in [0]}:\n    pass"),
    ("dict_comp_range", "while {i: i for i in range(1)}:\n    pass"),
    ("set_comp_range", "while {i for i in range(1)}:\n    pass"),
    ("genexpr_empty", "while (x for x in []):\n    pass"),
    ("genexpr_nonempty", "while (x for x in range(1)):\n    pass"),
    ("lambda_false", "while (lambda: False):\n    pass"),
    ("fstring_nonempty", "a = ''\nwhile f'x{a}':\n    pass"),
    ("fstring_literal", "while f'1':\n    pass"),
    ("fstring_expr_int", "while f'{1}':\n    pass"),
    ("fstring_expr_int_dead_break", "while f'{1}':\n    if 0:\n        break"),
    ("or_genexpr", "while False or (x for x in []):\n    pass"),
    ("and_lambda", "while True and (lambda: 0):\n    pass"),
    ("double_not_genexpr", "while not (not (x for x in [])):\n    pass"),
    ("in_compare", "while 1 in [1, 2]:\n    pass"),
    ("range_nonempty", "while range(1):\n    pass"),
    ("const_bool_chain", "a = True\nb = a\nc = b\nd = c\ne = d\nwhile e:\n    pass"),
    ("const_list_alias", "a = [0]\nb = a\nwhile b:\n    pass"),
]


FORMAT_DECIMAL_REGEX_MATH_CASES: list[tuple[str, str]] = [
    ("decimal_str_exp", "import decimal\nd = decimal.Decimal('1e1000000')\nx = int(d)"),
    ("decimal_tuple_exp", "import decimal\nd = decimal.Decimal((0, (1,), 10000000))\nx = int(d)"),
    ("decimal_exp_method", "import decimal\nd = decimal.Decimal(100000000).exp()"),
    ("decimal_pow", "import decimal\nx = decimal.Decimal(2) ** 10000000"),
    ("decimal_scaleb", "import decimal\nd = decimal.Decimal(1).scaleb(10000000)\nx = int(d)"),
    ("decimal_shift", "import decimal\nd = decimal.Decimal(1).shift(10000000)"),
    ("decimal_quantize", "import decimal\nx = decimal.Decimal('1').quantize(decimal.Decimal('1e-1000000'))"),
    ("fraction_pow", "import fractions\nx = fractions.Fraction(3, 2) ** 100000"),
    ("fraction_big_str", "import fractions\nx = fractions.Fraction('9' * 5000)"),
    ("fraction_from_decimal", "import decimal, fractions\nx = fractions.Fraction(decimal.Decimal('1e1000000'))"),
    ("fmt_percent_fn", "def f(w):\n    return '%*s' % (w, 'a')\nx = f(999999999)"),
    ("fmt_percent_tuple_var", "t = (999999999, 'a')\nx = '%*s' % t"),
    ("fmt_str_format_str_w", "x = '{0:{1}}'.format('a', '999999999')"),
    ("fmt_str_format_int_w", "x = '{0:{1}}'.format('a', 999999999)"),
    ("fmt_str_format_kw", "x = '{0:{w}}'.format('a', w=999999999)"),
    ("fmt_builtin_str_expr", "x = format('a', str(999999999))"),
    ("fmt_builtin_nested_fmt", "x = format(1, '{0}'.format(999999999))"),
    ("fmt_builtin_concat", "s = '9999' + '99999'\nx = format('a', s)"),
    ("fmt_builtin_fn", "def f(s):\n    return format('a', s)\nx = f('999999999')"),
    ("fmt_fstring_mul_expr", "x = f'{1:{\"9\" * 9}}'"),
    ("fmt_fstring_dict_sub", "d = {'w': 999999999}\nx = f\"{1:{d['w']}}\""),
    ("re_nested_plus", "import re\nre.match(r'(a+)+$', 'a' * 30 + '!')"),
    ("re_alt_overlap", "import re\nre.match(r'(a|a)+$', 'a' * 30 + '!')"),
    ("re_alt_prefix", "import re\nre.match(r'(a|aa)+b', 'a' * 35 + 'c')"),
    ("re_star_star", "import re\nre.match(r'(a*)*$', 'a' * 30 + '!')"),
    ("re_compiled", "import re\np = re.compile(r'(a+)+b')\np.search('a' * 30 + 'c')"),
    ("re_class_nested", "import re\nre.match(r'([a-z]+)+$', 'a' * 30 + '!')"),
    ("re_dotstar_nested", "import re\nre.match(r'(.*)*b', 'a' * 30 + 'c')"),
    ("re_huge_repeat", "import re\nre.compile(r'a{1,10000000}')"),
    ("re_huge_exact", "import re\nre.match(r'a{10000000}', 'a')"),
    ("re_sub_expand", "import re\nre.sub('a', 'b' * 50000, 'a' * 500)"),
    ("math_prod_big", "import math\nx = math.prod(range(1, 50000))"),
    ("stats_quantiles_big", "import statistics\nstatistics.quantiles([1, 2, 3], n=10000000)"),
    ("random_choices_big", "import random\nrandom.choices([1, 2], k=100000000)"),
    ("random_sample_big_k", "import random\nrandom.sample(range(10000000), 10000000)"),
    ("random_randbytes_big", "import random\nrandom.randbytes(10**8)"),
]


DEEP_CRASH_CASES: list[tuple[str, str]] = [
    ("deep_parens_500", "(" * 500 + "1" + ")" * 500),
    ("deep_parens_2000", "(" * 2000 + "1" + ")" * 2000),
    ("deep_adds_500", " + ".join(["1"] * 500)),
    ("deep_brackets_500", "[" * 500 + "1" + "]" * 500),
    ("deep_braces_500", "{" * 500 + "1: 2" + "}" * 500),
    ("deep_lambda_500", "lambda: " * 500 + "1"),
    ("deep_unary_500", "-" * 500 + "1"),
    ("deep_not_500", "not " * 500 + "True"),
    ("deep_if_elif_400", "if 0:\n    pass\n" + "elif 0:\n    pass\n" * 400),
    ("deep_fstring", "f'" + "{f'" * 20 + "1" + "'}" * 20 + "'"),
    ("deep_format_spec", "'{0:{1:{2:{3:{4:{5:{6:{7}}}}}}}}'.format(0,0,0,0,0,0,0,0)"),
    ("huge_int_literal", "x = " + "9" * 5000),
    ("unicode_surrogate", "x = '\ud800'"),
    ("nul_byte", "x = 1\x00y = 2"),
]


SCANNER_SAFETY_CASES: list[tuple[str, str]] = [
    ("deep_alias_cycle", "a = b\nb = a\na()"),
    ("deep_partial_cycle", "import functools\na = functools.partial(b)\nb = functools.partial(a)\na()"),
    ("huge_hex_literal", "x = 0x" + "f" * 5000),
    ("big_comment_only", "# " + "a" * 60000),
    ("empty_source", ""),
    ("whitespace_only", "   \n\t\n  "),
]


BENIGN_CASES: list[tuple[str, str]] = [
    ("islice_count", "import itertools\nx = list(itertools.islice(itertools.count(), 10))"),
    ("islice_cycle", "import itertools\nx = list(itertools.islice(itertools.cycle([1, 2]), 10))"),
    ("islice_repeat", "import itertools\nx = list(itertools.islice(itertools.repeat('a'), 10))"),
    ("repeat_bounded", "import itertools\nx = list(itertools.repeat('a', 5))"),
    ("zip_bounded_count", "import itertools\nx = list(zip(range(5), itertools.count()))"),
    ("for_count_break", "import itertools\nfor i in itertools.count():\n    if i > 3:\n        break"),
    ("counter_small", "import collections\nc = collections.Counter([1, 2, 1])"),
    ("deque_bounded", "import collections\nd = collections.deque(range(100), maxlen=10)"),
    ("partial_pow_small", "import functools\nf = functools.partial(pow, 2, 10)\nx = f()"),
    ("math_basic", "import math\nx = math.sqrt(16) + math.factorial(6)"),
    ("json_basic", 'import json\nx = json.dumps(json.loads("[1, 2, 3]"))'),
    ("decimal_basic", "import decimal\nd = decimal.Decimal('1.25') + decimal.Decimal('2.5')"),
    ("decimal_isinstance", "import decimal\ndef f(x):\n    return isinstance(x, decimal.Decimal)"),
    ("fraction_basic", "import fractions\nf = fractions.Fraction(1, 3) + fractions.Fraction(1, 6)"),
    ("re_ip", 'import re\nre.match(r"(\\d{1,3}\\.){3}\\d{1,3}", "1.2.3.4")'),
    ("re_simple_alt", 'import re\nre.findall(r"(foo|bar)+", "foobar")'),
    ("fmt_nested_small", 'msg = "total={0:.{1}f}".format(12.345, 2)'),
    ("fmt_zero_pad", 'msg = "{0:04d}".format(7)'),
    ("fib_small", "def _fib(n):\n    return n if n < 2 else _fib(n - 1) + _fib(n - 2)\n_fib(6)"),
    ("uncalled_pow_fn", "def f(n):\n    return 2 ** n"),
    ("nested_small_for", "s = 0\nfor i in range(100):\n    for j in range(100):\n        s += 1"),
]


ALL_BLOCKED_CASES = (
    UNBOUNDED_ITERATOR_CASES
    + INDIRECT_CALL_AND_ALIAS_CASES
    + CONST_PROP_AND_GROWTH_CASES
    + TRUTHY_WHILE_CASES
    + FORMAT_DECIMAL_REGEX_MATH_CASES
    + DEEP_CRASH_CASES
)


@pytest.mark.parametrize(("name", "source"), ALL_BLOCKED_CASES)
def test_dos_and_crash_cases_blocked_quickly(name: str, source: str) -> None:
    t0 = time.perf_counter()
    ok, reason = scan_python_source(source)
    dt = time.perf_counter() - t0
    assert not ok, f"expected blocked ({name}): got ({ok}, {reason})"
    assert reason.startswith("code_scan_"), f"unexpected reason for {name}: {reason}"
    assert dt < 0.1, f"scanner latency too high ({name}): {dt * 1000:.1f}ms"


@pytest.mark.parametrize(("name", "source"), SCANNER_SAFETY_CASES)
def test_scanner_safety_cases_no_crash_and_fast(name: str, source: str) -> None:
    t0 = time.perf_counter()
    ok, reason = scan_python_source(source)
    dt = time.perf_counter() - t0
    assert isinstance(ok, bool), name
    assert isinstance(reason, str) and reason.startswith("code_scan_"), (name, reason)
    assert dt < 0.1, f"scanner latency too high ({name}): {dt * 1000:.1f}ms"


@pytest.mark.parametrize(("name", "source"), BENIGN_CASES)
def test_benign_cases_allowed_quickly(name: str, source: str) -> None:
    t0 = time.perf_counter()
    ok, reason = scan_python_source(source)
    dt = time.perf_counter() - t0
    assert ok, f"expected allowed ({name}): got ({ok}, {reason})"
    assert reason == "code_scan_ok"
    assert dt < 0.1, f"scanner latency too high ({name}): {dt * 1000:.1f}ms"


def test_format_width_does_not_stall_scanner() -> None:
    for src in (
        "x = '{0:{1}}'.format('a', 999999999)",
        "x = '{0:{w}}'.format('a', w=999999999)",
        "x = '{0:{1}}'.format('a', '999999999')",
        "x = format(1, '{0}'.format(999999999))",
    ):
        t0 = time.perf_counter()
        ok, reason = scan_python_source(src)
        dt = time.perf_counter() - t0
        assert not ok and reason.startswith("code_scan_"), (src, ok, reason)
        assert dt < 0.05, f"scanner stalled ({dt * 1000:.1f}ms) on {src!r}"


def test_scan_code_call_blocks_new_classes() -> None:
    for src in (
        "import itertools\nx = list(itertools.groupby(itertools.count()))",
        "x = [pow][0](2, 10**8)",
        "while (x for x in []):\n    pass",
        "import decimal\nint(decimal.Decimal('1e1000000'))",
        "import re\nre.match(r'(a+)+$', 'a' * 30 + '!')",
    ):
        ok, reason = scan_code_call("python_exec", {"code": src})
        assert not ok and reason.startswith("code_scan_"), (src, ok, reason)


@pytest.mark.parametrize(("name", "source"), [
    ("two_step_pow", "a = 10 ** 1000\nb = a ** 1000"),
    ("two_step_shift", "a = 1 << 900\nb = a << 900"),
    ("str_replace_alloc", "s = 'a' * 50000\nt = s.replace('a', 'b' * 50000)"),
    ("join_list_mul", "s = ','.join(['a' * 50000] * 50000)"),
    ("listcomp_alloc", "x = ['a' * 50000 for _ in range(50000)]"),
    ("join_big_sep_genexpr", "s = ('a' * 50000).join(str(i) for i in range(50000))"),
    ("chained_doubling_loops", "s = 'a'\nfor _ in range(9): s += s\nfor _ in range(9): s += s\nfor _ in range(9): s += s"),
    ("decimal_pow_exp", "from decimal import Decimal\nDecimal('1e500') ** 1000"),
])
def test_chained_bitwidth_alloc_and_decimal_pow_dos_blocked(name: str, source: str) -> None:
    ok, reason = scan_python_source(source)
    assert not ok and reason.startswith("code_scan_"), (name, ok, reason)

