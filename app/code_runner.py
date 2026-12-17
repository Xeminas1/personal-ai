"""Run Python that XemAi wrote, inside its workspace folder, behind a guard.

Tools: run_python (one script) and run_tests (unittest discovery). The code runs
in a separate Python process with:

* a time limit (default 20 s, at most 60 s) and capped output;
* a Python audit hook (PEP 578), installed before the code starts and impossible
  to remove, that refuses:
    - writing, deleting or renaming anything outside the workspace;
    - reading files outside the workspace and Python's own installation
      (so chats, memories, settings and secrets are out of reach);
    - network connections, starting other programs, loading native code
      (ctypes), the Windows registry and opening web browsers;
* no stdin, and a minimal environment.

Audit hooks are a strong guard against mistakes, not a security boundary
against deliberately malicious code (Python's documentation says so). The code
run here is only ever code XemAi itself wrote at the owner's request.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT = 20
MAX_TIMEOUT = 60
MAX_OUTPUT = 12000

# Runs inside the child process. argv: workspace, mode ("script"|"tests"),
# target, read-only roots (JSON), then script arguments.
_GUARD = r'''
import json, os, sys

WORKSPACE = os.path.realpath(sys.argv[1])
MODE, TARGET = sys.argv[2], sys.argv[3]
READ_ROOTS = [os.path.realpath(p) for p in json.loads(sys.argv[4])] + [WORKSPACE]
# Python's own module search path (stdlib, site/dist-packages); taken before the
# workspace is added, so it is library code only.
READ_ROOTS += [os.path.realpath(p) for p in sys.path if p and os.path.isdir(p) and os.path.realpath(p) != WORKSPACE]
ARGS = sys.argv[5:]
BLOCKED = []
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

def _inside(path, roots):
    try:
        real = os.path.realpath(os.fsdecode(path))
    except Exception:
        return False
    for root in roots:
        if real == root or real.startswith(root.rstrip(os.sep) + os.sep):
            return True
    return False

def _deny(what, exc=PermissionError):
    BLOCKED.append(what)
    raise exc("XemAi workspace guard blocked: " + what)

DENY_EVENTS = {
    "socket.connect": "network access", "socket.bind": "network access", "socket.sendto": "network access",
    "socket.getaddrinfo": "network access", "socket.gethostbyname": "network access",
    "subprocess.Popen": "starting programs", "os.system": "starting programs", "os.exec": "starting programs",
    "os.posix_spawn": "starting programs", "os.spawn": "starting programs", "os.startfile": "starting programs",
    "os.fork": "starting programs", "os.forkpty": "starting programs", "_winapi.CreateProcess": "starting programs",
    "os.kill": "stopping other programs", "ctypes.dlopen": "native code", "ctypes.dlsym": "native code",
    "ctypes.cdata": "native code", "webbrowser.open": "opening a browser", "urllib.Request": "network access",
    "winreg.OpenKey": "the Windows registry", "winreg.CreateKey": "the Windows registry",
    "winreg.ConnectRegistry": "the Windows registry", "builtins.input": "waiting for keyboard input",
}
PATH_EVENTS = {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate", "os.utime",
               "shutil.rmtree", "shutil.copyfile", "shutil.copytree", "shutil.move", "os.chdir"}
TWO_PATH_EVENTS = {"os.rename", "os.symlink", "os.link"}
# Native code and the registry; raised as ImportError so optional imports degrade
# gracefully. Process-starting modules may load: starting a program is blocked by
# the subprocess/_winapi/os events above.
BLOCKED_IMPORTS = {"ctypes", "_ctypes", "winreg", "_winreg"}

def hook(event, args):
    if event in DENY_EVENTS:
        _deny(DENY_EVENTS[event])
    elif event == "import" and args and str(args[0]).split(".")[0] in BLOCKED_IMPORTS:
        _deny("importing " + str(args[0]), ImportError)
    elif event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path, mode, flags = args[0], args[1] if len(args) > 1 else "r", args[2] if len(args) > 2 else 0
        writing = any(c in str(mode or "") for c in "wax+") or bool((flags or 0) & WRITE_FLAGS)
        if not _inside(path, [WORKSPACE] if writing else READ_ROOTS):
            _deny(("writing " if writing else "reading ") + os.fsdecode(path))
    elif event in PATH_EVENTS and args and isinstance(args[0], (str, bytes, os.PathLike)):
        if not _inside(args[0], [WORKSPACE]):
            _deny(event + " outside the workspace")
    elif event in TWO_PATH_EVENTS and len(args) >= 2:
        for item in args[:2]:
            if isinstance(item, (str, bytes, os.PathLike)) and not _inside(item, [WORKSPACE]):
                _deny(event + " outside the workspace")
    elif event in ("os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes, os.PathLike)):
        if not _inside(args[0], READ_ROOTS):
            _deny("listing " + os.fsdecode(args[0]))
    elif event == "sqlite3.connect" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        if str(args[0]) != ":memory:" and not _inside(args[0], [WORKSPACE]):
            _deny("opening a database outside the workspace")

import runpy, unittest, io, traceback  # load before the hook so their own setup isn't blocked
sys.addaudithook(hook)
os.chdir(WORKSPACE)
sys.path[:0] = [WORKSPACE]
code = 0
try:
    if MODE == "tests":
        start = os.path.join(WORKSPACE, TARGET)
        # The test folder is the import root (like running "python -m unittest" there),
        # so plain sub-folders work without __init__.py files.
        suite = unittest.defaultTestLoader.discover(start, pattern="test*.py", top_level_dir=start)
        result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
        print("\nTESTS_RUN=%d FAILURES=%d ERRORS=%d" % (result.testsRun, len(result.failures), len(result.errors)))
        code = 0 if result.wasSuccessful() and result.testsRun else 1
    else:
        sys.argv = [TARGET] + ARGS
        script = os.path.join(WORKSPACE, TARGET)
        # Like "python folder/script.py": the script's folder comes first on the
        # import path so it can import the modules saved beside it.
        sys.path.insert(0, os.path.dirname(script))
        runpy.run_path(script, run_name="__main__")
except SystemExit as exc:
    code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
except BaseException:
    traceback.print_exc()
    code = 1
finally:
    sys.stdout.flush()
    if BLOCKED:
        sys.stderr.write("\nXEMAI_BLOCKED=" + json.dumps(sorted(set(BLOCKED))) + "\n")
    sys.stderr.flush()
os._exit(code)
'''


def _console_python() -> str:
    exe = Path(sys.executable)
    if os.name == "nt" and exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").exists():
        return str(exe.with_name("python.exe"))
    return str(exe)


def read_roots() -> list[str]:
    """Python's own files (stdlib, installed packages) may be read; nothing else outside the workspace."""
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix}
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        try:
            roots.add(sysconfig.get_paths()[key])
        except KeyError:
            pass
    return sorted(str(Path(r).resolve()) for r in roots if r)


def _clip(text: str) -> str:
    text = text or ""
    if len(text) <= MAX_OUTPUT:
        return text
    half = MAX_OUTPUT // 2
    return text[:half] + f"\n… [{len(text) - MAX_OUTPUT} characters cut] …\n" + text[-half:]


def _safe_target(workspace: Path, relative: str, *, directory: bool) -> str:
    relative = (relative or ".").strip().replace("\\", "/")
    target = (workspace / relative).resolve()
    if target != workspace and workspace not in target.parents:
        raise ValueError("Path escapes the workspace.")
    if directory and not target.is_dir():
        raise ValueError(f"Folder not found in the workspace: {relative}")
    if not directory and (not target.is_file() or target.suffix != ".py"):
        raise ValueError(f"Python file not found in the workspace: {relative}")
    return str(target.relative_to(workspace)) or "."


def run(workspace: Path, mode: str, target: str, args: list[str] | None = None,
        timeout: int = DEFAULT_TIMEOUT) -> dict[str, Any]:
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    rel = _safe_target(workspace, target, directory=(mode == "tests"))
    timeout = max(1, min(MAX_TIMEOUT, int(timeout or DEFAULT_TIMEOUT)))
    scratch = workspace / ".tmp"
    scratch.mkdir(exist_ok=True)
    env = {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "TEMP": str(scratch),
           "TMP": str(scratch), "TMPDIR": str(scratch), "PATH": os.environ.get("PATH", ""),
           "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9", "NO_PROXY": ""}
    if os.name == "nt":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    clean_args = [str(a)[:500] for a in (args or [])][:20]
    with tempfile.TemporaryDirectory(prefix="xemai_guard_") as guard_dir:
        guard = Path(guard_dir) / "xemai_guard.py"
        guard.write_text(_GUARD, encoding="utf-8")
        command = [_console_python(), "-I", "-X", "utf8", str(guard), str(workspace), mode, rel,
                   json.dumps(read_roots() + [str(Path(guard_dir).resolve())]), *clean_args]
        kwargs: dict[str, Any] = {"cwd": str(workspace), "env": env, "stdin": subprocess.DEVNULL,
                                  "capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace",
                                  "timeout": timeout}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        started = time.monotonic()
        try:
            proc = subprocess.run(command, **kwargs)
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
            err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
            return {"exit_code": None, "timed_out": True, "seconds": timeout, "stdout": _clip(out),
                    "stderr": _clip(err), "blocked": [],
                    "summary": f"Stopped after {timeout} s (time limit). Look for an endless loop or waiting."}
    seconds = round(time.monotonic() - started, 2)
    stderr = proc.stderr or ""
    blocked: list[str] = []
    match = re.search(r"\nXEMAI_BLOCKED=(\[.*\])\s*$", stderr)
    if match:
        try:
            blocked = json.loads(match.group(1))
        except ValueError:
            blocked = []
        stderr = stderr[:match.start()]
    tests = re.search(r"TESTS_RUN=(\d+) FAILURES=(\d+) ERRORS=(\d+)", proc.stdout or "")
    if mode == "tests" and tests:
        run_count, failures, errors = map(int, tests.groups())
        summary = (f"{run_count} test(s): all passed." if proc.returncode == 0 else
                   "No tests found (files must be named test*.py with unittest.TestCase classes)." if not run_count else
                   f"{run_count} test(s): {failures} failed, {errors} errored.")
    else:
        summary = "Finished successfully." if proc.returncode == 0 else f"Exited with code {proc.returncode}."
    if blocked:
        summary += " The workspace guard blocked: " + "; ".join(blocked) + "."
    return {"exit_code": proc.returncode, "timed_out": False, "seconds": seconds, "summary": summary,
            "stdout": _clip(proc.stdout or ""), "stderr": _clip(stderr), "blocked": blocked}


_BUILD = re.compile(
    r"(?i)\b(write|build|make|create|code|program|script|implement|fix|debug|refactor|test|run)\b.{0,60}"
    r"\b(python|script|program|code|function|class|app|tool|game|bot|tests?|bug|error|\.py)\b"
    r"|\b(run_python|run_tests|workspace)\b")


# "Change the price in shop.py" is a coding job too, in either order and however
# far apart the words are. Questions about a file are not.
_PY_FILE = re.compile(r"(?i)\b[\w-]+\.py\b")
_CHANGE = re.compile(r"(?i)\b(change|changes|update|edit|add|remove|delete|rename|replace|set|move|correct|improve|"
                     r"write|build|make|create|implement|fix|debug|refactor|test|run)\b")
_QUESTION = re.compile(r"(?i)^\s*(what|why|how|who|when|where|which|is|are|does|do|did|explain|describe|tell me)\b")


def is_build_request(text: str) -> bool:
    text = str(text or "")
    if _BUILD.search(text):
        return True
    return bool(_PY_FILE.search(text) and _CHANGE.search(text) and not _QUESTION.search(text))


# --- Build-turn enforcement -------------------------------------------------
# Small models often describe code (or offer to "run it for you") without
# calling the tools. On a build turn XemAi must not rely on the model choosing
# to run code: it checks a run happened, pushes the model once, and otherwise
# runs the code from the reply itself and reports the real result.

RUN_TOOLS = {"run_python", "run_tests"}
CHANGE_TOOLS = {"workspace_write", "workspace_edit"}
MASS_EDIT = 10  # places changed by one edit before the user is told

BUILD_INSTRUCTIONS = (
    "BUILD WORKSPACE: You can create and run Python here. Work like this: "
    "1) if the request is about existing files, look at them first with workspace_list, workspace_search and "
    "workspace_read; a problem can come from a different file than the one that shows it; "
    "2) write new files with workspace_write, and change existing files with workspace_edit so everything you "
    "weren't asked to change stays exactly as it is; keep existing functions and names unless told otherwise; "
    "3) add a test*.py file with unittest tests when it makes sense, covering every rule in the request, "
    "including the edge cases; 4) run it with run_python or run_tests and read the output and errors; "
    "5) fix and run again until it works; 6) before you finish, go through the request once more and check each "
    "point against the files. Only claim code works if a run you just did shows it. "
    "In your final reply say which files you made or changed, what the last run printed or whether the tests "
    "passed, and how to run it. The code can only use files in the workspace, has no internet "
    "and cannot start other programs; if the task needs those, say so."
)

BUILD_WRAP_UP = (
    "You have used all your steps, so you can't use any more tools. Tell the user plainly where this job has got "
    "to: which files you made or changed, what the last run showed, and what still doesn't work or wasn't checked. "
    "Don't claim anything passed unless a run above shows it."
)

BUILD_RETRY = (
    "You have not created or run any files yet, so nothing has been checked. Do it now, "
    "without asking: 1) save the code with workspace_write (and a test_*.py file with "
    "unittest tests if tests make sense); 2) run it with run_python and/or run_tests; "
    "3) fix and run again until it works. Then reply with the file names, what the last "
    "run actually printed or whether the tests passed, and how to run it."
)


class RunRecorder:
    """Pass-through tool registry that remembers whether code was run."""

    def __init__(self, inner):
        self._inner = inner
        self.ran = False
        self.changed = False  # files changed since the last run
        self.last_run = None  # (tool, arguments, result) of the last run
        self.lost: dict[str, list[str]] = {}  # file -> functions that disappeared and haven't come back
        self.mass_edits: dict[str, int] = {}  # file -> places changed by one replace-all

    def definitions(self):
        return self._inner.definitions()

    def execute(self, name, arguments):
        result = self._inner.execute(name, arguments)
        if name in RUN_TOOLS:
            self.ran = True
            self.last_run, self.changed = (name, dict(arguments or {}), self._parse(result)), False
        elif name in CHANGE_TOOLS:
            done = self._parse(result)
            if isinstance(done, dict):
                self.changed = True
                self._note_change(done, str((arguments or {}).get("new_text") or (arguments or {}).get("content") or ""))
        return result

    def _note_change(self, done, added):
        path = str(done.get("path") or "")
        back = set(re.findall(r"^(?:async[ \t]+def|def|class)[ \t]+(\w+)", added, re.M))
        missing = [n for n in self.lost.pop(path, []) if n not in back] + list(done.get("no_longer_in_file") or [])
        if missing:
            self.lost[path] = list(dict.fromkeys(missing))
        places = done.get("places_changed")
        if isinstance(places, int) and places >= MASS_EDIT:
            self.mass_edits[path] = max(places, self.mass_edits.get(path, 0))

    def side_effects(self) -> str:
        """Plain facts about wide changes, so a reply can't present them as a small edit."""
        facts = [f"one edit changed {count} places in `{path}`" for path, count in self.mass_edits.items()]
        facts += [f"`{path}` no longer contains {', '.join(f'`{n}`' for n in names[:10])}" for path, names in self.lost.items()]
        return "**Worth checking:** " + "; ".join(facts) + "." if facts else ""

    @staticmethod
    def _parse(result):
        """The tool's result, or None if the call itself failed."""
        try:
            data = json.loads(result)
        except (TypeError, ValueError):
            return None
        return data.get("result") if isinstance(data, dict) and data.get("ok") is True else None

    def real_outcome(self) -> str:
        """What the code really does now, or '' when the last run succeeded and nothing changed after it."""
        if self.last_run is None:
            return ""
        name, arguments, outcome = self.last_run
        if self.changed:
            outcome = self._parse(self._inner.execute(name, arguments))
        elif isinstance(outcome, dict) and outcome.get("exit_code") == 0:
            return ""
        target = str(arguments.get("path") or "the tests")
        what = f"`{target}`" if name == "run_python" else "the tests" if target in {".", "the tests"} else f"the tests in `{target}`"
        if not isinstance(outcome, dict):
            return f"**Checked by XemAi:** {what} could not be run, so the finished code hasn't been checked."
        if outcome.get("exit_code") == 0:
            return f"**Checked by XemAi:** files changed after the last run, so XemAi ran {what} again: {outcome.get('summary')}"
        detail = (str(outcome.get("stderr") or "").strip() or str(outcome.get("stdout") or "").strip())[-800:]
        return (f"**Checked by XemAi: this isn't finished.** The last run of {what}: {outcome.get('summary')}"
                + (f"\n```\n{detail}\n```" if detail else ""))

    def __getattr__(self, item):
        return getattr(self._inner, item)


_FENCE = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\r?\n(.*?)```", re.S | re.I)
_STDLIB_GUESS = {"unittest", "sys", "os", "math", "re", "json", "random", "itertools", "typing",
                 "collections", "functools", "pathlib", "time", "datetime", "io", "string"}


def code_blocks(text: str) -> list[str]:
    return [b.strip("\n") + "\n" for b in _FENCE.findall(str(text or "")) if b.strip()]


def run_reply_code(workspace: Path, texts: list[str]) -> str | None:
    """Save the Python in a reply to the workspace, run it, and describe the real result.

    Returns None when the reply contains no code.
    """
    blocks: list[str] = []
    for text in texts:
        for block in code_blocks(text):
            if block not in blocks:
                blocks.append(block)
    blocks = [b for b in blocks if re.search(r"^\s*(def |class |import |from |print\(|for |if |while )", b, re.M)]
    if not blocks:
        return None
    tests = [b for b in blocks if "unittest" in b]
    programs = [b for b in blocks if b not in tests][:3]
    wanted: list[str] = []
    for test in tests:
        for name in re.findall(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", test, re.M):
            if name not in _STDLIB_GUESS and name not in wanted:
                wanted.append(name)
    folder_rel = "xemai_build/" + time.strftime("%Y%m%d-%H%M%S")
    folder = Path(workspace).resolve() / folder_rel
    folder.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for index, block in enumerate(programs):
        stem = wanted[index] if index < len(wanted) else ("main" if index == 0 else f"main{index + 1}")
        (folder / f"{stem}.py").write_text(block, encoding="utf-8")
        written.append(f"{stem}.py")
    for index, block in enumerate(tests[:3]):
        name = "test_main.py" if index == 0 else f"test_main{index + 1}.py"
        (folder / name).write_text(block, encoding="utf-8")
        written.append(name)
    lines = [f"**Checked by XemAi:** the reply above wasn't run by the model, so XemAi saved its code "
             f"to `workspace/{folder_rel}` ({', '.join(written)}) and ran it:"]
    for name in written:
        if name.startswith("test_"):
            continue
        result = run(Path(workspace), "script", f"{folder_rel}/{name}")
        lines.append(f"- `{name}`: {result['summary']}")
        shown = (result.get("stdout") or "").strip() or (result.get("stderr") or "").strip()
        if shown:
            lines.append("```\n" + shown[-1500:] + "\n```")
    if tests:
        result = run(Path(workspace), "tests", folder_rel)
        lines.append(f"- Tests: {result['summary']}")
        if result.get("exit_code") not in (0, None) and (result.get("stderr") or "").strip():
            lines.append("```\n" + result["stderr"].strip()[-1500:] + "\n```")
    return "\n".join(lines)


NOTHING_RUN = ("**Note from XemAi:** no files were created and no code was run in this reply, "
               "so nothing above has been checked. Ask again and say \"save it and run it\".")
