"""Build jobs: file search/edit, steps limit, garbled tool requests and the coding model.

Each case reproduces a failure seen in the owner's 2026-12-17 coding test, with invented code.
"""
from __future__ import annotations

import json
import logging
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from app import code_runner, coding_model, gui_backend, hybrid, llm as llm_module, worker_server
from app.llm import OllamaClient, OllamaError
from app.tools import ToolRegistry

LOG = logging.getLogger("coding-harness-test")
MOVES = "".join(f"def move_{i}(hp):\n    \"\"\"Move {i}.\"\"\"\n    return hp - {i}\n\n\n" for i in range(150))


def tool_call(name, **arguments):
    return {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}}


def say(text):
    return {"message": {"role": "assistant", "content": text}}


class FakeOllama:
    """A real HTTP server that replays a list of replies; an int means that HTTP error."""

    def __init__(self, models, replies):
        outer = self
        self.requests, self.replies, self.models = [], list(replies), models

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, value, status=200):
                raw = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self.reply({"models": [{"name": name} for name in outer.models] if self.path == "/api/tags" else []})

            def do_POST(self):
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                step = outer.replies.pop(0) if outer.replies else say("Finished.")
                step = step(outer.requests[-1]) if callable(step) else step
                if isinstance(step, str):
                    self.reply({"error": step}, 500)
                else:
                    self.reply(step)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        patcher = patch("app.tools.load_config", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)
        root = Path(tmp.name)
        self.tools = ToolRegistry(base_dir=root, data_dir=root / "data", logger=LOG)
        self.ws = self.tools.workspace

    def use(self, name, **arguments):
        return json.loads(self.tools.execute(name, arguments))

    def ollama(self, models, replies):
        fake = FakeOllama(models, replies)
        self.addCleanup(fake.close)
        return fake

    def backend(self, **config):
        backend = gui_backend.ChatBackend.__new__(gui_backend.ChatBackend)
        backend.logger, backend.config = LOG, config
        return backend

    def build(self, client, **config):
        return self.backend(**config)._build_answer(client, [{"role": "user", "content": "build it"}], self.tools, self.tools, 1, "t")


class WorkspaceFileTests(Case):
    def test_edit_changes_one_place_and_nothing_else(self):
        (self.ws / "moves.py").write_bytes(MOVES.encode())
        result = self.use("workspace_edit", path="moves.py", old_text="    return hp - 97\n", new_text="    return hp - 194\n")
        self.assertTrue(result["ok"], result)
        self.assertEqual((self.ws / "moves.py").read_bytes(), MOVES.replace("hp - 97\n", "hp - 194\n").encode())

    def test_windows_line_endings_survive(self):
        (self.ws / "a.py").write_bytes(b"x = 1\r\ny = 2\r\nz = 3\r\n")
        self.assertTrue(self.use("workspace_edit", path="a.py", old_text="x = 1\ny = 2\n", new_text="x = 1\ny = 5\n")["ok"])
        self.assertEqual((self.ws / "a.py").read_bytes(), b"x = 1\r\ny = 5\r\nz = 3\r\n")

    def test_unclear_edits_are_refused_and_explained(self):
        original = "a = 1\nb = 1\nname = 'total'\n"
        (self.ws / "a.py").write_bytes(original.encode())
        for old, expected in (("= 1", "appears 2 times"), ("nam = 'total'", "closest place is line 3"), ("", "empty"), ("a = 1", "same")):
            with self.subTest(old):
                result = self.use("workspace_edit", path="a.py", old_text=old, new_text="a = 1")
                self.assertFalse(result["ok"])
                self.assertIn(expected, result["error"])
        self.assertEqual((self.ws / "a.py").read_bytes(), original.encode())
        self.assertEqual(self.use("workspace_edit", path="a.py", old_text="= 1", new_text="= 2", replace_all=True)["result"]["places_changed"], 2)

    def test_one_of_many_identical_places_can_be_changed(self):
        source = "".join(f"def move_{i}(hp):\n    hp = max(0, hp)\n    return hp\n\n" for i in range(150))
        (self.ws / "moves.py").write_bytes(source.encode())
        edit = {"path": "moves.py", "old_text": "    return hp\n", "new_text": "    return hp * 2\n"}
        refused = self.use("workspace_edit", **edit)["error"]
        self.assertIn("appears 150 times, at lines 3 (in move_0), 7 (in move_1)", refused)
        self.assertIn("near_line", refused)
        self.assertEqual(self.use("workspace_edit", near_line=389, **edit)["result"]["places_changed"], 1)
        expected = source.split("\n")
        expected[390] = "    return hp * 2"
        self.assertEqual((self.ws / "moves.py").read_text(encoding="utf-8").split("\n"), expected)
        self.assertEqual(expected[388], "def move_97(hp):")
        (self.ws / "moves.py").write_bytes(source.encode())
        self.assertTrue(self.use("workspace_edit", near_line=391, **edit)["ok"])
        self.assertEqual((self.ws / "moves.py").read_text(encoding="utf-8").split("\n"), expected)
        self.assertFalse(self.use("workspace_edit", near_line=5000, **edit)["ok"])

    def test_losing_a_function_is_pointed_out(self):
        (self.ws / "saves.py").write_text("def save(p):\n    return p\n\n\ndef load(p):\n    return p\n", encoding="utf-8")
        result = self.use("workspace_write", path="saves.py", content="def load(p):\n    return 1\n\n\ndef upgrade(s):\n    return s\n")["result"]
        self.assertEqual(result["no_longer_in_file"], ["save"])
        self.assertNotIn("warning", self.use("workspace_edit", path="saves.py", old_text="return 1", new_text="return 2")["result"])

    def test_spaces_at_line_ends_do_not_block_an_edit(self):
        (self.ws / "a.py").write_bytes(b"def f():   \n    return 1\n")
        self.assertTrue(self.use("workspace_edit", path="a.py", old_text="def f():\n    return 1\n", new_text="def f():\n    return 2\n")["ok"])
        self.assertEqual((self.ws / "a.py").read_bytes(), b"def f():\n    return 2\n")

    def test_a_long_file_cannot_be_wiped_by_accident(self):
        (self.ws / "moves.py").write_bytes(MOVES.encode())
        result = self.use("workspace_write", path="moves.py", content="def move_97(hp):\n    return 0\n")
        self.assertFalse(result["ok"])
        self.assertIn("workspace_edit", result["error"])
        self.assertEqual((self.ws / "moves.py").read_bytes(), MOVES.encode())
        self.assertTrue(self.use("workspace_write", path="moves.py", content="x = 1\n", overwrite=True)["ok"])
        self.assertTrue(self.use("workspace_write", path="small.py", content="x = 1\n" * 50)["ok"])
        self.assertTrue(self.use("workspace_write", path="small.py", content="x = 1\n")["ok"])

    def test_broken_python_is_reported_straight_away(self):
        result = self.use("workspace_write", path="battle.py", content="x = 1\n*** End of File\n")["result"]
        self.assertIn("line 2", result["python_syntax_error"])
        self.assertNotIn("python_syntax_error", self.use("workspace_write", path="battle.py", content="x = 1\n")["result"])
        self.assertNotIn("python_syntax_error", self.use("workspace_write", path="notes.txt", content="not ( python")["result"])

    def test_search_finds_text_across_files(self):
        (self.ws / "sub").mkdir()
        (self.ws / "sub" / "b.py").write_text("from a import GET_HP\n", encoding="utf-8")
        (self.ws / "a.py").write_text("def get_hp(c):\n    return c\n", encoding="utf-8")
        (self.ws / "image.bin").write_bytes(b"\0get_hp")
        found = self.use("workspace_search", text="get_hp")["result"]
        self.assertEqual([(m["path"], m["line"]) for m in found["matches"]], [("a.py", 1), ("sub/b.py", 1)])

    def test_reading_some_lines(self):
        (self.ws / "moves.py").write_bytes(MOVES.encode())
        part = self.use("workspace_read", path="moves.py", start_line=6, end_line=8)["result"]
        self.assertEqual(part["content"], "def move_1(hp):\n    \"\"\"Move 1.\"\"\"\n    return hp - 1\n")
        self.assertEqual(part["total_lines"], 750)
        self.assertFalse(self.use("workspace_read", path="moves.py", start_line=9999)["ok"])

    def test_new_tools_stay_inside_the_workspace(self):
        outside = self.ws.parent / "secret.py"
        outside.write_text("key = 1\n", encoding="utf-8")
        for name, arguments in (("workspace_edit", {"path": "../secret.py", "old_text": "key = 1", "new_text": "key = 2"}),
                                ("workspace_edit", {"path": str(outside), "old_text": "key = 1", "new_text": "key = 2"}),
                                ("workspace_search", {"text": "key", "path": ".."}), ("workspace_search", {"text": "key", "path": str(outside)})):
            with self.subTest(arguments):
                result = self.use(name, **arguments)
                self.assertFalse(result["ok"])
                self.assertIn("escapes", result["error"])
        self.assertEqual(outside.read_text(encoding="utf-8"), "key = 1\n")

    def test_a_made_up_tool_name_gets_the_real_names(self):
        self.assertIn("workspace_search", self.use("search", text="x")["error"])


class BuildLoopTests(Case):
    def test_changing_a_python_file_counts_as_a_build(self):
        for text in ("shop.py is very long and holds every item. Set the price of the rope to 5 and leave the rest alone.",
                     "Please rename total to amount in receipt.py", "write a python script"):
            with self.subTest(text):
                self.assertTrue(code_runner.is_build_request(text))
        for text in ("What does shop.py do?", "How would I change shop.py?", "Change the subject please", "Add milk to my list"):
            with self.subTest(text):
                self.assertFalse(code_runner.is_build_request(text))

    def test_running_out_of_steps_still_gives_an_honest_answer(self):
        (self.ws / "a.py").write_text("print(1 / 0)\n", encoding="utf-8")
        fake = self.ollama(["qwen3:8b"], [tool_call("run_python", path="a.py")] * 3 + [say("It doesn't work yet.")])
        answer = self.build(OllamaClient(fake.url, "qwen3:8b", LOG), build_tool_rounds=3)
        self.assertTrue(answer.startswith("It doesn't work yet."))
        self.assertIn("this isn't finished", answer)
        self.assertIn("ZeroDivisionError", answer)
        self.assertNotIn("tools", fake.requests[-1])
        self.assertEqual(fake.requests[-1]["messages"][-1]["content"], code_runner.BUILD_WRAP_UP)

    def test_a_false_claim_is_corrected(self):
        (self.ws / "test_a.py").write_text("import unittest\nclass T(unittest.TestCase):\n    def test(self):\n        self.fail('no')\n", encoding="utf-8")
        fake = self.ollama(["qwen3:8b"], [tool_call("run_tests", path="."), say("All tests pass!")])
        answer = self.build(OllamaClient(fake.url, "qwen3:8b", LOG))
        self.assertIn("this isn't finished", answer)
        self.assertIn("1 failed", answer)

    def test_changes_after_the_last_run_are_run_again(self):
        (self.ws / "a.py").write_text("print('one')\n", encoding="utf-8")
        steps = [tool_call("run_python", path="a.py"), tool_call("workspace_edit", path="a.py", old_text="print('one')", new_text="boom("), say("Done and working.")]
        fake = self.ollama(["qwen3:8b"], steps)
        self.assertIn("this isn't finished", self.build(OllamaClient(fake.url, "qwen3:8b", LOG)))

    def test_wide_changes_and_lost_functions_are_told_to_the_user(self):
        (self.ws / "a.py").write_text("def save():\n    pass\n\n\n" + "x = 1\n" * 12, encoding="utf-8")
        steps = [tool_call("workspace_edit", path="a.py", old_text="x = 1", new_text="x = 2", replace_all=True),
                 tool_call("workspace_edit", path="a.py", old_text="def save():\n    pass\n", new_text="y = 1\n"),
                 tool_call("run_python", path="a.py"), say("I changed one line.")]
        fake = self.ollama(["qwen3:8b"], steps)
        self.assertEqual(self.build(OllamaClient(fake.url, "qwen3:8b", LOG)), "I changed one line.\n\n**Worth checking:** "
                         "one edit changed 12 places in `a.py`; `a.py` no longer contains `save`.")
        steps = [tool_call("workspace_write", path="a.py", content="z = 1\n"), tool_call("workspace_write", path="b.py", content="def keep():\n    pass\n"),
                 tool_call("workspace_write", path="b.py", content="z = 1\n"), tool_call("workspace_edit", path="b.py", old_text="z = 1", new_text="def keep():\n    pass"),
                 tool_call("run_python", path="b.py"), say("Done.")]
        self.assertEqual(self.build(OllamaClient(self.ollama(["qwen3:8b"], steps).url, "qwen3:8b", LOG)), "Done.")

    def test_one_garbled_request_does_not_end_the_job(self):
        garbled = "error parsing tool call: raw='{\"path\"' err=unexpected end of JSON input"
        steps = [garbled, tool_call("workspace_write", path="a.py", content="print('ok')\n"), tool_call("run_python", path="a.py"), say("a.py prints ok.")]
        fake = self.ollama(["qwen3:8b"], steps)
        self.assertEqual(self.build(OllamaClient(fake.url, "qwen3:8b", LOG)), "a.py prints ok.")
        self.assertEqual(fake.requests[1]["messages"][-1]["content"], llm_module.GARBLED_NOTE)

    def test_other_errors_and_endless_garble_still_stop(self):
        client = OllamaClient(self.ollama(["qwen3:8b"], ["out of memory"]).url, "qwen3:8b", LOG)
        with self.assertRaises(OllamaError):
            client.chat_raw([], tools=[{}])
        fake = self.ollama(["qwen3:8b"], ["error parsing tool call"] * 9)
        with self.assertRaises(OllamaError):
            OllamaClient(fake.url, "qwen3:8b", LOG).chat_raw([], tools=[{}])
        self.assertEqual(len(fake.requests), 3)

    def test_long_jobs_drop_the_oldest_output_only(self):
        conversation = [{"role": "system", "content": "s" * 500}, {"role": "user", "content": "u" * 500}]
        conversation += [{"role": "tool", "content": str(i) * 5000} for i in range(8)]
        llm_module.trim_old_results(conversation, 25_000)
        kept = [m["content"] != llm_module.OLD_RESULT for m in conversation]
        self.assertEqual(kept[:2] + kept[-4:], [True] * 6)
        self.assertFalse(kept[2])
        self.assertLessEqual(sum(len(m["content"]) for m in conversation), 25_000)

    def test_ordinary_chat_still_reports_its_step_limit(self):
        fake = self.ollama(["qwen3:8b"], [tool_call("workspace_list")] * 5)
        with self.assertRaisesRegex(OllamaError, "limit"):
            OllamaClient(fake.url, "qwen3:8b", LOG).agent_chat([], tool_registry=self.tools, max_tool_rounds=2)


class CodingModelTests(Case):
    STEPS = [tool_call("workspace_write", path="a.py", content="print('ok')\n"), tool_call("run_python", path="a.py"), say("Works.")]

    def test_choice(self):
        choose = coding_model.choose
        self.assertEqual(choose(["qwen3:8b", "gpt-oss:20b"]), "gpt-oss:20b")
        self.assertEqual(choose(["qwen3:8b", "gpt-oss:120b"]), "")
        self.assertEqual(choose(["gpt-oss:20b"], "off"), "")
        self.assertEqual(choose(["qwen3-coder:30b", "gpt-oss:20b"], "qwen3-coder:30b"), "qwen3-coder:30b")
        self.assertEqual(choose(["gpt-oss:20b"], "not-installed:1b"), "")

    def test_builds_use_it_and_chat_does_not(self):
        fake = self.ollama(["qwen3:8b", "gpt-oss:20b"], list(self.STEPS))
        client = OllamaClient(fake.url, "qwen3:8b", LOG)
        self.assertEqual(self.build(client), "Works.")
        self.assertEqual({(r["model"], r["options"]["num_ctx"]) for r in fake.requests}, {("gpt-oss:20b", 32768)})
        self.assertEqual(client.build_model, "gpt-oss:20b")
        client.chat_raw([{"role": "user", "content": "hello"}])
        self.assertEqual((fake.requests[-1]["model"], fake.requests[-1]["options"]["num_ctx"]), ("qwen3:8b", 16384))

    def test_not_installed_or_turned_off(self):
        for models, config in ((["qwen3:8b"], {}), (["qwen3:8b", "gpt-oss:20b"], {"coding_model": "off"})):
            with self.subTest(config):
                fake = self.ollama(models, list(self.STEPS))
                self.build(OllamaClient(fake.url, "qwen3:8b", LOG), **config)
                self.assertEqual({r["model"] for r in fake.requests}, {"qwen3:8b"})

    def test_if_it_fails_the_everyday_model_does_the_job(self):
        fake = self.ollama(["qwen3:8b", "gpt-oss:20b"], ["not enough memory", *self.STEPS])
        client = OllamaClient(fake.url, "qwen3:8b", LOG)
        self.assertEqual(self.build(client), "Works.")
        self.assertEqual([r["model"] for r in fake.requests], ["gpt-oss:20b"] + ["qwen3:8b"] * 3)
        self.assertEqual(client.build_model, "qwen3:8b")

    def paired(self, models, replies, worker_patch=None):
        """A laptop host and a real PC worker, each with its own pretend Ollama."""
        pc, laptop = self.ollama(models, replies), self.ollama(["qwen3:1.7b"], [])
        server = ThreadingHTTPServer(("127.0.0.1", 0), worker_server.XemAiWorkerHandler)
        server.worker_token, server.ollama_client = "t" * 43, OllamaClient(pc.url, "qwen3:8b", LOG)
        server.generation_lock, server.xemai_logger = threading.Lock(), LOG
        patches = [patch.object(worker_server, "load_config", return_value={}), patch.object(worker_server.weight_training, "busy", return_value=""),
                   patch.object(worker_server.scoreboard, "busy", return_value=""), patch.object(worker_server, "_teacher_health_snapshot", return_value=("", {}))]
        for item in patches + ([worker_patch] if worker_patch else []):
            item.start()
            self.addCleanup(item.stop)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = hybrid.HybridOllamaClient(
            local_client=OllamaClient(laptop.url, "qwen3:1.7b", LOG), logger=LOG, local_fallback_model="qwen3:1.7b",
            worker_client=hybrid.HybridWorkerClient(f"http://127.0.0.1:{server.server_port}", "t" * 43, "qwen3:8b", LOG))
        client.discover_runtime_model()
        return client, pc, laptop

    def test_laptop_asks_the_pc_to_build_with_it(self):
        client, pc, laptop = self.paired(["qwen3:8b", "gpt-oss:20b"], list(self.STEPS))
        self.assertEqual(client.route_info["coding_model"], "gpt-oss:20b")
        self.assertEqual(self.build(client), "Works.")
        self.assertEqual({(r["model"], r["options"]["num_ctx"]) for r in pc.requests}, {("gpt-oss:20b", 32768)})
        self.assertEqual((client.build_model, client.worker_client.model, laptop.requests), ("gpt-oss:20b", "qwen3:8b", []))
        client.chat_raw([{"role": "user", "content": "hello"}])
        self.assertEqual(pc.requests[-1]["model"], "qwen3:8b")

    def test_pc_falls_back_to_its_own_everyday_model_not_the_laptop(self):
        client, pc, laptop = self.paired(["qwen3:8b", "gpt-oss:20b"], ["not enough memory", *self.STEPS])
        self.assertEqual(self.build(client), "Works.")
        self.assertEqual([r["model"] for r in pc.requests], ["gpt-oss:20b"] + ["qwen3:8b"] * 3)
        self.assertEqual((client.build_model, laptop.requests), ("qwen3:8b", []))

    def test_pc_without_it_works_as_before(self):
        client, pc, _ = self.paired(["qwen3:8b"], list(self.STEPS))
        self.assertEqual(self.build(client), "Works.")
        self.assertEqual({r["model"] for r in pc.requests}, {"qwen3:8b"})

    def test_pc_still_refuses_every_other_model(self):
        client, pc, _ = self.paired(["qwen3:8b", "gpt-oss:20b", "llama3:8b"], [])
        for name in ("llama3:8b", "gpt-oss:120b"):
            client.worker_client.model = name
            with self.subTest(name), self.assertRaises(OllamaError):
                client.worker_client.chat_raw([{"role": "user", "content": "x"}])
        self.assertEqual(pc.requests, [])


if __name__ == "__main__":
    unittest.main()
