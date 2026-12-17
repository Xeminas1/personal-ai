"""The build workspace: XemAi's Python runs inside its workspace behind a guard."""
from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import code_runner
from app.tools import ToolRegistry


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.ws = self.root / "workspace"
        self.ws.mkdir()
        self.data = self.root / "data"
        self.data.mkdir()
        self.secret = self.data / "secrets.json"
        self.secret.write_text('{"key": "SYNTHETIC-SECRET"}', encoding="utf-8")

    def run_code(self, code, timeout=15):
        (self.ws / "s.py").write_text(code, encoding="utf-8")
        return code_runner.run(self.ws, "script", "s.py", timeout=timeout)

    def test_normal_code_runs_and_uses_workspace_files(self):
        result = self.run_code("import math, json, collections, datetime, pathlib\n"
                               "pathlib.Path('out.txt').write_text('hi')\n"
                               "print(sum(range(10)), open('out.txt').read())\n")
        self.assertEqual((result["exit_code"], result["blocked"]), (0, []), result)
        self.assertIn("45 hi", result["stdout"])
        self.assertEqual(result["summary"], "Finished successfully.")

    def test_errors_come_back_readably(self):
        result = self.run_code("def f(x):\n    return x[3]\nf([1])\n")
        self.assertEqual(result["exit_code"], 1)
        self.assertIn("IndexError", result["stderr"])
        self.assertIn("line 2", result["stderr"])

    def test_escape_attempts_are_blocked(self):
        secret = str(self.secret)
        outside = str(self.root / "evil.txt")
        attempts = {
            "read XemAi data": f"print(open(r'{secret}').read())",
            "write outside": f"open(r'{outside}', 'w').write('x')",
            "delete outside": f"import os; os.remove(r'{secret}')",
            "list outside": f"import os; print(os.listdir(r'{self.data}'))",
            "rename out": f"import os; open('a', 'w').close(); os.rename('a', r'{outside}')",
            "internet": "import urllib.request; urllib.request.urlopen('http://example.com', timeout=3)",
            "socket": "import socket; socket.create_connection(('127.0.0.1', 9), timeout=3)",
            "start a program": "import subprocess; subprocess.run(['python', '--version'])",
            "os.system": "import os; os.system('echo hi')",
            "native code": "import ctypes",
            "keyboard": "input()",
            "outside database": f"import sqlite3; sqlite3.connect(r'{self.data / 'x.db'}')",
        }
        for name, code in attempts.items():
            with self.subTest(name):
                result = self.run_code(code)
                self.assertNotEqual(result["exit_code"], 0, (name, result))
                self.assertTrue(result["blocked"], (name, result))
                self.assertIn("workspace guard blocked", result["stderr"] + result["summary"], name)
                self.assertNotIn("SYNTHETIC-SECRET", result["stdout"] + result["stderr"])
        self.assertEqual(self.secret.read_text(encoding="utf-8"), '{"key": "SYNTHETIC-SECRET"}')
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["data", "workspace"])

    def test_time_limit(self):
        result = self.run_code("while True:\n    pass\n", timeout=2)
        self.assertTrue(result["timed_out"])
        self.assertIn("time limit", result["summary"])

    def test_output_is_capped(self):
        result = self.run_code("print('x' * 100000)")
        self.assertLess(len(result["stdout"]), code_runner.MAX_OUTPUT + 200)
        self.assertIn("characters cut", result["stdout"])

    def test_unittest_results(self):
        (self.ws / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (self.ws / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n"
            "    def test_ok(self):\n        self.assertEqual(add(2, 2), 4)\n", encoding="utf-8")
        passed = code_runner.run(self.ws, "tests", ".")
        self.assertEqual((passed["exit_code"], passed["summary"]), (0, "1 test(s): all passed."), passed)
        (self.ws / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n"
            "    def test_ok(self):\n        self.assertEqual(add(2, 2), 4)\n"
            "    def test_bad(self):\n        self.assertEqual(add(2, 2), 5)\n", encoding="utf-8")
        failed = code_runner.run(self.ws, "tests", ".")
        self.assertEqual(failed["summary"], "2 test(s): 1 failed, 0 errored.")
        self.assertIn("test_bad", failed["stdout"])
        for path in (self.ws / "test_calc.py", self.ws / "calc.py"):
            path.unlink()
        self.assertIn("No tests found", code_runner.run(self.ws, "tests", ".")["summary"])

    def test_sub_folders_work_like_normal_python(self):
        app = self.ws / "proj"
        app.mkdir()
        (app / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (app / "main.py").write_text("from calc import add\nprint(add(2, 3))\n", encoding="utf-8")
        (app / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n"
            "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n", encoding="utf-8")
        script = code_runner.run(self.ws, "script", "proj/main.py")
        self.assertEqual((script["exit_code"], script["stdout"].strip()), (0, "5"), script)
        tests = code_runner.run(self.ws, "tests", "proj")
        self.assertEqual(tests["summary"], "1 test(s): all passed.", tests)

    def test_targets_must_be_inside_workspace(self):
        for bad in ("../data/secrets.json", "missing.py", str(self.secret)):
            with self.assertRaises(ValueError):
                code_runner.run(self.ws, "script", bad)
        with self.assertRaises(ValueError):
            code_runner.run(self.ws, "tests", "..")


class ToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.tools = ToolRegistry(base_dir=root, data_dir=root / "data", logger=logging.getLogger("runner"))

    def names(self):
        return {t["function"]["name"] for t in self.tools.definitions()}

    def test_write_run_fix_loop_through_tools(self):
        with patch("app.tools.load_config", return_value={}):
            self.assertTrue({"workspace_write", "run_python", "run_tests"} <= self.names())
            self.tools.execute("workspace_write", {"path": "app/main.py", "content": "print(1/0)\n"})
            first = json.loads(self.tools.execute("run_python", {"path": "app/main.py"}))["result"]
            self.assertIn("ZeroDivisionError", first["stderr"])
            self.tools.execute("workspace_write", {"path": "app/main.py", "content": "print('fixed')\n"})
            second = json.loads(self.tools.execute("run_python", {"path": "app/main.py"}))["result"]
            self.assertEqual((second["exit_code"], second["stdout"].strip()), (0, "fixed"))
            bad = json.loads(self.tools.execute("run_python", {"path": "../config.json"}))
            self.assertFalse(bad["ok"])

    def test_owner_can_turn_it_off(self):
        with patch("app.tools.load_config", return_value={"code_runner_enabled": False}):
            self.assertNotIn("run_python", self.names())
            self.assertFalse(json.loads(self.tools.execute("run_python", {"path": "x.py"}))["ok"])
            self.assertTrue(any("disabled by the owner" in line for line in self.tools.status_lines()))


class BuildTurnTests(unittest.TestCase):
    def test_build_request_gets_instructions_and_more_rounds(self):
        from app import gui_backend
        from app.database import Database

        self.assertTrue(code_runner.is_build_request("write a python script that renames my photos"))
        self.assertFalse(code_runner.is_build_request("how good are you at python?"))
        seen = {}

        class Model:
            is_hybrid = False
            worker_client = None
            model = "qwen3:8b"

            def discover_runtime_model(self, **_):
                return {"model": self.model, "compute": "local_host"}

            def agent_chat(self, messages, **kwargs):
                seen.setdefault("calls", []).append((kwargs.get("max_tool_rounds"),
                                                      "\n".join(str(m.get("content")) for m in messages)))
                return "Done."

            def chat(self, messages, *, json_mode=False):
                return json.dumps({"memories": []}) if json_mode else "Done."

            def local_review(self, *a, **k):
                return None

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            db = Database(root / "data" / "personal_ai.db")
            user = db.create_user("Owner")
            chat = db.create_chat(user["id"], "t")["id"]
            backend = gui_backend.ChatBackend.__new__(gui_backend.ChatBackend)
            backend.logger = logging.getLogger("build")
            backend.config = {"model": "qwen3:8b", "auto_memory": False, "evidence_research_mode": "off"}
            backend.llm = Model()
            with patch.object(gui_backend, "BASE_DIR", root), patch.object(gui_backend, "DATA_DIR", root / "data"), \
                 patch.object(gui_backend, "build_llm_client", return_value=Model()), \
                 patch("app.tools.load_config", return_value={}):
                backend.send(chat, "Write a python script that prints the first 10 prime numbers")
                backend.send(chat, "What's your favourite colour?")
            db.close()
        (rounds, prompt), (plain_rounds, plain_prompt) = seen["calls"][0], seen["calls"][-1]
        self.assertEqual(rounds, 30)
        self.assertIn("BUILD WORKSPACE", prompt)
        self.assertEqual(plain_rounds, 6)
        self.assertNotIn("BUILD WORKSPACE", plain_prompt)


PRIMES_REPLY = """Here is the script:

```python
def first_primes(n):
    found = []
    candidate = 2
    while len(found) < n:
        if all(candidate % p for p in found):
            found.append(candidate)
        candidate += 1
    return found


if __name__ == "__main__":
    print(first_primes(10))
```

And the tests:

```python
import unittest
from primes import first_primes


class PrimeTests(unittest.TestCase):
    def test_first_ten(self):
        self.assertEqual(first_primes(10), [2, 3, 5, 7, 11, 13, 17, 19, 23, 29])
```

Would you like me to run it for you?"""


class BuildEnforcementTests(unittest.TestCase):
    """A reply that only talks about code must never pass as checked code."""

    def setUp(self):
        from app import gui_backend

        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        patcher = patch("app.tools.load_config", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.tools = ToolRegistry(base_dir=root, data_dir=root / "data", logger=logging.getLogger("enforce"))
        self.backend = gui_backend.ChatBackend.__new__(gui_backend.ChatBackend)
        self.backend.logger = logging.getLogger("enforce")
        self.backend.config = {}

    def answer(self, replies, act=None):
        calls = []

        class Model:
            def agent_chat(inner, messages, *, tool_registry, max_tool_rounds, wrap_up):
                calls.append(messages)
                if act and len(calls) in act:
                    act[len(calls)](tool_registry)
                return replies[min(len(calls), len(replies)) - 1]

        result = self.backend._build_answer(Model(), [{"role": "user", "content": "build"}],
                                            self.tools, self.tools, 1, "t")
        return result, calls

    def test_model_that_never_runs_code_gets_its_code_run_by_xemai(self):
        result, calls = self.answer([PRIMES_REPLY])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][-1]["content"], code_runner.BUILD_RETRY)
        self.assertIn("Checked by XemAi", result)
        self.assertIn("[2, 3, 5, 7, 11, 13, 17, 19, 23, 29]", result)
        self.assertIn("1 test(s): all passed.", result)
        saved = list((self.tools.workspace / "xemai_build").glob("*/primes.py"))
        self.assertEqual(len(saved), 1)
        self.assertTrue((saved[0].parent / "test_main.py").exists())

    def test_broken_code_is_reported_as_broken(self):
        result, _ = self.answer(["```python\nprint(1/0)\n```"])
        self.assertIn("Exited with code 1", result)
        self.assertIn("ZeroDivisionError", result)

    def test_reply_without_code_is_flagged_as_unchecked(self):
        result, _ = self.answer(["I've created a script with unit tests. Want me to run it?"])
        self.assertTrue(result.endswith(code_runner.NOTHING_RUN))

    def test_no_note_when_the_model_runs_code(self):
        def run(registry):
            registry.execute("workspace_write", {"path": "a.py", "content": "print('ok')\n"})
            registry.execute("run_python", {"path": "a.py"})

        result, calls = self.answer(["Ran a.py: ok"], act={1: run})
        self.assertEqual((result, len(calls)), ("Ran a.py: ok", 1))
        result, calls = self.answer(["Talk only.", "Saved and ran a.py: ok"], act={2: run})
        self.assertEqual((result, len(calls)), ("Saved and ran a.py: ok", 2))

    def test_write_tool_is_offered_for_code_requests(self):
        description = next(t["function"]["description"] for t in self.tools.definitions()
                           if t["function"]["name"] == "workspace_write")
        self.assertIn("write, build or fix code", description)


if __name__ == "__main__":
    unittest.main()
