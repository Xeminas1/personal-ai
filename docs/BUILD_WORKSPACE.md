# Build workspace — XemAi writes, runs and fixes code

XemAi can create Python files in its workspace folder, run them, read the output
and errors, and fix the code until it works. Owner-approved on 2026-12-11.

## Using it

Ask for something to be built, for example *"write a Python script that renames my
photos by date"* or *"make a function that checks prime numbers, with tests"*.
XemAi writes the files, runs them (`run_python`) and its tests (`run_tests`), and
repeats until they work, using up to 30 tool steps for build requests. Its reply
says which files it made and what the last run showed.

XemAi checks that a run really happened. If the model only describes code or
offers to run it, XemAi asks it once more to save and run the code. If it still
doesn't, XemAi saves the code from the reply into `workspace/xemai_build/<time>/`,
runs it and its tests itself, and adds the real result under **Checked by
XemAi**. A reply with no code at all is marked as unchecked.

The files are in the `workspace` folder inside XemAi's install folder on the
computer that runs XemAi's tools (normally the always-on laptop).

For existing files, XemAi searches them (`workspace_search`), reads the lines it
needs (`workspace_read`) and changes only those (`workspace_edit`). Build requests
use `gpt-oss:20b` where it is installed; set `"coding_model": "off"` in
`config.json` to keep the everyday model.

## What the code can and can't do

| Allowed | Blocked |
| --- | --- |
| Read and write files inside `workspace` | Reading or changing anything else (chats, memories, settings, your files) |
| Python's standard library and installed packages | Internet access |
| Printing output, running `unittest` tests | Starting other programs, native code (`ctypes`), the Windows registry |
| Up to 60 seconds per run (default 20) | Waiting for keyboard input |

Output is capped at 12,000 characters per run.

**Honest limit:** the guard uses Python's audit hooks (PEP 578). They catch every
file open, network connection and program launch made through Python, which
makes them a strong safety net against mistakes. They are not a security boundary
against deliberately malicious code; Python's own documentation says so. The code
run here is only ever code XemAi wrote at your request.

## Turning it off

Set `"code_runner_enabled": false` in `config.json`. Build requests then go back
to writing code in the reply only.

## For developers

`app/code_runner.py` (runner and guard), tools in `app/tools.py`, build-turn
handling in `app/gui_backend.py`. Tests: `test_code_runner.py` (including escape
attempts) runs in CI on Windows and Linux.
