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
        suite = unittest.defaultTestLoader.discover(start, pattern="test*.py", top_level_dir=WORKSPACE)
        result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
        print("\nTESTS_RUN=%d FAILURES=%d ERRORS=%d" % (result.testsRun, len(result.failures), len(result.errors)))
        code = 0 if result.wasSuccessful() and result.testsRun else 1
    else:
        sys.argv = [TARGET] + ARGS
        runpy.run_path(os.path.join(WORKSPACE, TARGET), run_name="__main__")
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


def is_build_request(text: str) -> bool:
    return bool(_BUILD.search(str(text or "")))
