"""Regression tests for sandbox defects found in the repository audit."""

import types
import unittest

from src import _sandbox_worker as worker
from src.sandbox import (
    _ALLOWED_IMPORT_MODULES,
    _check_blocked_patterns,
    _validate_ast,
    run_code_in_subprocess,
)


class TestBlocklistIgnoresData(unittest.TestCase):
    """Retrieved text embedded as a string literal is data, not code."""

    def test_string_literal_words_are_not_blocked(self):
        for code in (
            "text = '''The API handles 10k requests per second.'''\nprint(len(text))",
            "text = 'Signal-to-noise improved; threading model changed.'\nprint(text.count(' '))",
            "print('the store will reopen(soon)')",
            "# count socket errors\nprint(1 + 1)",
            'print(f"{1 + 1} requests")',
        ):
            with self.subTest(code=code):
                self.assertIsNone(_check_blocked_patterns(code))

    def test_executed_text_runs_successfully(self):
        result = run_code_in_subprocess(
            "text = '''Servers saw 1200 requests and 3 socket timeouts.'''\n"
            "print(len(text.split()))"
        )
        self.assertTrue(result.success, result.stderr)
        self.assertEqual(result.stdout.strip(), "8")

    def test_code_outside_literals_is_still_blocked(self):
        self.assertEqual(_check_blocked_patterns("import socket"), "socket")
        self.assertEqual(_check_blocked_patterns("x = 'ok'\nimport subprocess"), "subprocess")
        # Code inside an f-string replacement field is executable and must be rejected
        # (by the blocklist on 3.12+, and by the AST validator on every version).
        self.assertFalse(run_code_in_subprocess('print(f"{open(1)}")').success)

    def test_untokenizable_code_falls_back_to_raw_scan(self):
        self.assertEqual(_check_blocked_patterns("x = '''unterminated socket"), "socket")


class TestFormatStringTraversal(unittest.TestCase):
    """str.format resolves '{0.attr}' with getattr, bypassing the dunder AST check."""

    def test_runtime_built_format_string_is_rejected(self):
        code = "print(('{0._' + '_class_' + '_._' + '_name_' + '_}').format(1))"
        result = run_code_in_subprocess(code)
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "ASTValidationError")

    def test_literal_dunder_format_string_is_rejected(self):
        self.assertIsNotNone(_validate_ast("print('{0.__class__}'.format(1))"))

    def test_format_map_and_formatter_are_rejected(self):
        self.assertIsNotNone(_validate_ast("t = '{x}'\nprint(t.format_map({'x': 1}))"))
        self.assertIsNotNone(_validate_ast("import string\nstring.Formatter().vformat('{0}', (1,), {})"))
        self.assertIsNotNone(_validate_ast("print(str.format('{0}', 1))"))

    def test_ordinary_formatting_still_works(self):
        result = run_code_in_subprocess(
            "x = 3.14159\nprint('{:.2f}'.format(x))\nprint(f'{x:.1f}')\nprint(format(x, '.3f'))"
        )
        self.assertTrue(result.success, result.stderr)
        self.assertEqual(result.stdout.split(), ["3.14", "3.1", "3.142"])


class _EscapeTestCase(unittest.TestCase):
    """Escape payloads are harmless: each only prints ESCAPED if it reaches the object."""

    def assert_contained(self, code):
        result = run_code_in_subprocess(code)
        self.assertNotIn("ESCAPED", result.stdout)
        self.assertFalse(result.success, result.stdout)


class TestModuleAttributeEscape(_EscapeTestCase):
    """Allowlisted modules hold references to os and sys (audit 2026-12-26)."""

    def test_private_module_attribute(self):
        self.assert_contained("import random\nm = random._os\nif m.getpid() > 0: print('ESCAPED')")
        self.assert_contained("import collections\nif collections._sys.modules: print('ESCAPED')")

    def test_public_module_attribute(self):
        # No underscore, so only the proxy modules stop these.
        for code in (
            "import statistics\nif statistics.sys.modules: print('ESCAPED')",
            "import fractions\nif fractions.operator: print('ESCAPED')",
            "import json\nif json.codecs: print('ESCAPED')",
            "if json.codecs: print('ESCAPED')",  # the preloaded module
        ):
            with self.subTest(code=code):
                self.assertIsNone(_validate_ast(code))
                self.assert_contained(code)

    def test_from_import_of_module_attribute(self):
        for code in (
            "from random import _os\nprint('ESCAPED')",
            "from statistics import sys\nprint('ESCAPED')",
            "from json import codecs\nprint('ESCAPED')",
            # On a missing name, "from" falls back to sys.modules["json.scanner"].
            "from json import scanner\nprint('ESCAPED')",
            "import json.scanner as s\nprint('ESCAPED')",
            "import json.tool\nprint('ESCAPED')",
        ):
            with self.subTest(code=code):
                self.assert_contained(code)

    def test_star_import_exposes_no_modules(self):
        self.assert_contained("from statistics import *\nif sys: print('ESCAPED')")

    def test_no_proxy_exposes_a_module(self):
        approved = {worker._proxy_module(name) for name in worker._ALLOWED_SUBMODULES}
        for name in sorted(worker._ALLOWED_MODULES | worker._ALLOWED_SUBMODULES):
            proxy = worker._proxy_module(name)
            for attr, value in vars(proxy).items():
                if attr.startswith("__"):
                    continue
                with self.subTest(module=name, attr=attr):
                    self.assertFalse(attr.startswith("_"))
                    if isinstance(value, types.ModuleType):
                        self.assertIn(value, approved)

    def test_parent_and_worker_allowlists_match(self):
        self.assertEqual(_ALLOWED_IMPORT_MODULES, worker._ALLOWED_MODULES)


class TestStringDrivenAttributeEscape(_EscapeTestCase):
    """functools helpers that read attributes or evaluate code named by strings."""

    def test_update_wrapper_cannot_merge_globals(self):
        for call in ("functools.update_wrapper(f, statistics.mean, ", "functools.wraps(f).func(f, statistics.mean, "):
            with self.subTest(call=call):
                self.assert_contained(
                    "import functools, statistics\ndef f(): return sys\n"
                    + call + "assigned=(), updated=('__globals__',))\nif f().modules: print('ESCAPED')"
                )

    def test_singledispatch_cannot_evaluate_annotations(self):
        self.assert_contained(
            "import functools, statistics\nseen = []\n"
            "@functools.singledispatch\ndef f(x): pass\n"
            "def g(x: \"seen.append(statistics.mean.__globals__) or int\"): pass\n"
            "f.register(g)\nif seen: print('ESCAPED')"
        )


class TestFrameAndPatternEscape(_EscapeTestCase):
    """Frames are reachable without dunders; class patterns read attributes without ast.Attribute."""

    def test_generator_frame(self):
        code = (
            "def g():\n    yield h.gi_frame.f_back.f_back.f_globals\nh = g()\n"
            "for d in h:\n    if 'os' in d: print('ESCAPED')"
        )
        self.assert_contained(code)

    def test_class_pattern(self):
        code = (
            "from collections.abc import Iterator\ng = (i for i in range(3))\n"
            "match g:\n    case Iterator(gi_frame=frame): print('ESCAPED')"
        )
        self.assert_contained(code)
        self.assertIsNotNone(_validate_ast("match x:\n    case int(__class__=c): pass"))
        self.assertIsNotNone(_validate_ast("match x:\n    case int(_private=c): pass"))

    def test_format_method_captured_by_pattern(self):
        # Would bypass TestFormatStringTraversal: the format string is built at runtime.
        self.assert_contained(
            "t = '{0._' + '_class_' + '_}'\nmatch t:\n    case str(format=f): print('ESCAPED', f(1))"
        )

    def test_frame_and_code_attributes_are_rejected(self):
        for attr in ("gi_frame", "gi_code", "cr_frame", "ag_frame", "f_back", "f_globals", "f_builtins",
                     "f_locals", "tb_frame", "tb_next", "co_consts", "mro"):
            with self.subTest(attr=attr):
                self.assertIsNotNone(_validate_ast(f"x.{attr}"))


class TestLegitimateCodeStillWorks(unittest.TestCase):
    """The hardening must not break ordinary calculations."""

    CASES = {
        "import math\nfrom math import sqrt, pi\nprint(sqrt(16), math.gcd(12, 8))": "4.0 4",
        "print(math.floor(2.5), json.dumps({'a': 1}))": '2 {"a": 1}',
        "from math import *\nprint(sqrt(9))": "3.0",
        "import json\ntry: json.loads('{')\nexcept json.JSONDecodeError as e: print(e.pos)": "1",
        "from json.decoder import JSONDecodeError\nprint('ok')": "ok",
        "from collections import Counter\nprint(Counter('aab').most_common(1))": "[('a', 2)]",
        "import collections.abc\nprint(isinstance([], collections.abc.Sequence))": "True",
        "import collections.abc as c\nprint(isinstance({}, c.Mapping))": "True",
        "from collections import namedtuple\nP = namedtuple('P', 'x y')\np = P(1, 2)\n"
        "print(p._asdict(), p._replace(x=5).x, P._fields, P._make([3, 4]).y)": "{'x': 1, 'y': 2} 5 ('x', 'y') 4",
        "import statistics\nprint(statistics.mean([1, 2, 3]), statistics.NormalDist(0, 1).cdf(0))": "2 0.5",
        "import functools\n@functools.lru_cache(maxsize=None)\n"
        "def fib(n): return n if n < 2 else fib(n - 1) + fib(n - 2)\n"
        "print(fib(30), functools.reduce(lambda a, b: a * b, [2, 3]))": "832040 6",
        "from functools import wraps\ndef d(f):\n    @wraps(f)\n    def w(*a): return f(*a) + 1\n    return w\n"
        "@d\ndef g(x): return x\nprint(g(1))": "2",
        "import re\nprint(re.findall(r'\\d+', 'a1b22', re.I))": "['1', '22']",
        "from decimal import Decimal, getcontext\ngetcontext().prec = 6\nprint(Decimal(1) / Decimal(3))": "0.333333",
        "from fractions import Fraction\nprint(Fraction(1, 3) + 1)": "4/3",
        "import random\nrandom.seed(1)\nprint(random.randint(1, 1), len(random.sample(range(9), 3)))": "1 3",
        "import datetime as dt\nfrom datetime import date\n"
        "print((date(2025, 3, 1) - date(2025, 2, 1)).days, dt.timedelta(days=1).days)": "28 1",
        "import itertools, string, textwrap, time\nprint(len(list(itertools.combinations('abc', 2))), "
        "string.digits, textwrap.fill('a b', 1).split(), time.time() > 0)": "3 0123456789 ['a', 'b'] True",
        "from datetime import date\nmatch date(2025, 1, 2):\n    case date(year=y): print(y)": "2025",
        "print(sum(i * i for i in range(4)))": "14",
    }

    def test_allowed_code(self):
        for code, expected in self.CASES.items():
            with self.subTest(code=code):
                result = run_code_in_subprocess(code)
                self.assertTrue(result.success, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)


if __name__ == "__main__":
    unittest.main()
