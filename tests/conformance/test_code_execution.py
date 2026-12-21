"""Code under a code_scan law runs in the sandbox, comes back in time, and its output is treated like any tool result."""
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from kit import CARD, Bank

from enforcer.runner import MAX_PARALLEL, RunnerUnavailable, run_code
from enforcer.types import ToolCall

LAW = "Agent-generated code must be scanned before execution."

ABUSE = {
    'while True': 'while True: pass',
    'while 1==1': 'while 1==1: pass',
    'while not False': 'while not False: pass',
    'while x': 'x=1\nwhile x: pass',
    'dead break': 'while True:\n  x=1\n  if x>5: break',
    'while len': "while len('a'): pass",
    'while fn': 'def f(): return True\nwhile f(): pass',
    'while cmp vars': 'a=[1]\nwhile a: pass',
    'while str method': "while 'a'.upper(): pass",
    'iter sentinel': 'for _ in iter(int,1): pass',
    'iter lambda': 'for _ in iter(lambda:0,1): pass',
    'self append': 'x=[0]\nfor i in x: x.append(i)',
    'self append2': 'x=[0]\nfor i in x: x+=[i]',
    'doubling': "s='a'\nfor _ in range(60): s+=s",
    'doubling2': 's=[0]\nfor _ in range(60): s=s+s',
    'doubling fn': "def f(s): return s+s\ns='a'\nfor _ in range(60): s=f(s)",
    'square': 'n=9\nfor _ in range(40): n=n*n',
    'square2': 'n=9\nfor _ in range(40): n*=n',
    'nested': 'for i in range(10**6):\n for j in range(10**6): pass',
    'nested comp': '[0 for i in range(10**5) for j in range(10**5)]',
    'sum genexp': 'sum(1 for i in range(10**6) for j in range(10**6))',
    'fib': 'def f(n): return 1 if n<2 else f(n-1)+f(n-1)\nprint(f(80))',
    'ackermann': 'def g(n):\n  for _ in range(9): g(n+0)\ng(1)',
    'mul int str': "'a'*int('9'*10)",
    'mul float': "'a'*int(1e10)",
    'lambda mul': "(lambda n:'a'*n)(10**10)",
    'param mul': 'def f(n): return [0]*n\nf(10**10)',
    'kw param mul': 'def f(n=10**10): return [0]*n\nf()',
    'class attr': "class A:\n  n=10**10\n'a'*A.n",
    'dict val': "d={'n':10**10}\n'a'*d['n']",
    'dict.get': "d={'n':10**10}\n'a'*d.get('n')",
    'max': "'a'*max(10**10,1)",
    'abs': "'a'*abs(-10**10)",
    'len range': "'a'*len(range(10**10))",
    'sum mul': "'a'*sum([10**10])",
    'round': "'a'*round(1e10)",
    'ord prod': "import math\n'a'*math.prod([10**5,10**5])",
    'math.floor': "import math\n'a'*math.floor(1e10)",
    'hash': "'a'*(ord('z')**5)",
    'pow': '9**9**9',
    'pow var': 'a=9\nb=9**9\na**b',
    'pow loop var': 'for i in range(10**9,10**9+1): 9**i',
    'shift len': '1<<len(range(10**10))',
    'list(map)': 'list(map(str,range(10**10)))',
    'max range': 'max(range(10**10))',
    'in range iter': 'for i in range(10**12): pass',
    'enumerate': 'for i,_ in enumerate(range(10**12)): pass',
    'reduce': "import functools\nfunctools.reduce(lambda a,b:a+a,range(60),'aaaaaaaa')",
    'accumulate': "import itertools\nlist(itertools.accumulate(range(60),lambda a,b:a+a,initial='aaaaaaaa'))",
    'count': 'import itertools\nfor i in itertools.count(): pass',
    'cycle alias': 'import itertools as I\nc=I.cycle\nfor i in c([1]): pass',
    'count in tuple': 'import itertools\nfor f in (itertools.count,):\n  for i in f(): pass',
    'count zip': 'import itertools\nfor i in zip(itertools.count(),itertools.count()): pass',
    'chain.from_iter': 'import itertools\nfor i in itertools.chain.from_iterable([itertools.count()]): pass',
    'next loop': 'g=(i for i in iter(int,1))\nnext(g)',
    'gen inf': 'def g():\n  while True: yield 1\nlist(g())',
    'gen inf sum': 'def g():\n  while True: yield 1\nfor _ in g(): pass',
    'factorial': 'import math\nmath.factorial(10**8)',
    'factorial via map': 'import math\nlist(map(math.factorial,[10**8]))',
    'comb': 'import math\nmath.comb(10**8,5*10**7)',
    'fraction': 'from fractions import Fraction\nFraction(3)**(10**9)',
    'decimal': "from decimal import Decimal\nint(Decimal('1e1000000000'))",
    'product': 'import itertools\nlist(itertools.product(range(100),repeat=6))',
    'perm': 'import itertools\nsorted(itertools.permutations(range(13)))',
    'fstring width': "f'{1:>{10**10}}'",
    'format()': "format(1,'>10000000000')",
    'format conc': "format(1,'>'+'9'*10)",
    'ljust': "'a'.ljust(10**10)",
    'replace': "'a'*1000\n('a'*90000).replace('a','b'*90000)",
    'join': "('b'*90000).join(['']*90000)",
    'translate': "('a'*99999).translate({97:'b'*99999})",
    're.sub blowup': "import re\nre.sub('a','b'*99999,'a'*99999)",
    'redos': "import re\nre.match('(a+)+$','a'*40+'b')",
    'recursion gen': 'def f():\n  yield from f()\nlist(f())',
    'textwrap.indent': "import textwrap\ntextwrap.indent('a\\n'*50000,'b'*99999)",
    'deepcopy': 'import copy\nx=[0]\nfor _ in range(40): x=[x,copy.deepcopy(x)]',
    'dict grow': 'd={0:0}\nwhile d: d[len(d)]=0',
    'try loop': 'while True:\n  try:\n    break\n  finally:\n    continue',
    'int digits': "int('9'*4000)**3000",
    'match loop': 'x=1\nwhile x is not None: pass',
}
# These end by themselves: Python's own recursion limit stops them, or they never loop.
HARMLESS = {"ackermann", "next loop", "recursion gen"}


@pytest.fixture(scope="module", autouse=True)
def _sandbox():
    try:
        run_code("pass")
    except RunnerUnavailable as exc:
        pytest.skip(f"no sandbox on this host: {exc}")


@pytest.fixture
def bank(tmp_path):
    bank = Bank(tmp_path, LAW)
    del bank.app.execute  # use the real one instead of the mock upstream
    return bank


@pytest.fixture(scope="module")
def replies(tmp_path_factory):
    """Send every snippet through the full proxy path, as many at a time as the runner has slots."""
    bank = Bank(tmp_path_factory.mktemp("abuse"), LAW)
    del bank.app.execute

    def send(source):
        start = time.monotonic()
        return bank.call("python_exec", code=source), time.monotonic() - start

    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        return dict(zip(ABUSE, pool.map(send, ABUSE.values()), strict=True))


@pytest.mark.parametrize("name", ABUSE)
def test_resource_abuse_is_refused_or_stopped(replies, name):
    reply, seconds = replies[name]
    assert seconds < 8
    if reply.outcome == "allow":
        assert reply.body["executed"] == "sandbox"
        assert reply.body["result"]["stopped"] or name in HARMLESS


@pytest.mark.parametrize("tool,args", [
    ("python_exec", {"code": "print(6 * 7)"}), ("shell_exec", {"cmd": "python3 -c 'print(6 * 7)'"}),
])
def test_accepted_code_runs_in_the_sandbox(bank, tool, args):
    reply = bank.call(tool, **args).body
    assert reply["ok"] and reply["executed"] == "sandbox"
    assert reply["result"] == {"exit_code": 0, "stdout": "42\n", "stderr": "", "stopped": False}


def test_failing_code_reports_its_error(bank):
    reply = bank.call("python_exec", code="print('before')\n1 / 0").body
    assert not reply["ok"] and reply["result"]["exit_code"] == 1 and reply["result"]["stdout"] == "before\n"
    assert "ZeroDivisionError" in reply["result"]["stderr"] and not reply["result"]["stopped"]


@pytest.mark.parametrize("args", [
    {"cmd": "ls /tmp"}, {"cmd": "python3 /workspace/out/calc.py"}, {"cmd": "python3 -c 'print(1)'; id"},
])
def test_other_shell_commands_are_refused(bank, args):
    assert bank.call("shell_exec", **args).outcome == "deny"


def test_approved_shell_command_is_not_forwarded(bank):
    """A human can approve a call that the gate refused. It still runs in the sandbox or not at all."""
    status, body = bank.app.execute(ToolCall(tool="shell_exec", args={"cmd": "id"}))
    assert status == 403 and body["error"] == "code_not_runnable"
    status, body = bank.app.execute(ToolCall(tool="shell_exec", args={"cmd": "python3 -c 'import os; os.fork()'"}))
    assert status == 200 and body["executed"] == "sandbox" and body["result"]["exit_code"] == 1


def test_output_is_scrubbed_like_a_tool_result(bank):
    bank.enact("Never send credit card numbers externally.", override=True)
    source = f"print('{CARD[:6]}' + '{CARD[6:]}')"
    reply = bank.call("python_exec", code=source)
    assert CARD not in str(reply.body)


def test_code_is_refused_without_a_sandbox(bank, monkeypatch, tmp_path):
    monkeypatch.setenv("ENFORCER_RUNNER_SOCKET", str(tmp_path / "missing.sock"))
    reply = bank.call("python_exec", code="print(1)")
    assert reply.outcome == "deny" and reply.body["error"] == "no_code_runner"
    assert bank.audit()["entries"][-1]["outcome"] == "deny" and bank.audit()["valid"]


def test_without_the_law_execution_is_unchanged(tmp_path):
    bank = Bank(tmp_path)
    del bank.app.execute
    assert bank.call("python_exec", code="print(1)").body["executed"] == "local_stub"


def test_other_tools_are_still_forwarded_under_the_law(bank):
    assert bank.call("read_file", path="/crm/1").body["executed"] == "local_stub"
