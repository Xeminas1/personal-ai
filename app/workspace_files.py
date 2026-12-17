"""Search, partial reads and exact edits for XemAi's own workspace files.

Pure helpers used by app/tools.py, which keeps every path inside the workspace.
They exist because replacing whole files is how a small model loses code: in the
owner's 2026-12-17 coding test one build wiped 149 of 150 functions that way.
"""

from __future__ import annotations

import ast
import difflib
import os
from pathlib import Path
from typing import Any

MAX_FILE = 2_000_000
MAX_MATCHES = 60
SKIP_DIRS = {".tmp", "__pycache__", ".git"}
# A rewrite that drops most of a long file is nearly always a mistake.
SHRINK_MIN_CHARS = 4000
SHRINK_RATIO = 0.5


class EditError(ValueError):
    pass


def read_text(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return handle.read()


def write_text(path: Path, text: str) -> None:
    """Write exactly these characters (no newline translation), all or nothing."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(tmp, path)


def syntax_problem(name: str, text: str) -> str:
    """Why a Python file can't run at all, or '' if it parses (or isn't Python)."""
    if not str(name).lower().endswith(".py"):
        return ""
    try:
        ast.parse(text)
    except SyntaxError as e:
        line = (e.text or "").strip()
        return f"line {e.lineno}: {e.msg}" + (f": {line[:120]}" if line else "")
    except ValueError as e:
        return str(e)
    return ""


def shrink_problem(old: str, new: str) -> str:
    if len(old) >= SHRINK_MIN_CHARS and len(new) < len(old) * SHRINK_RATIO:
        return (f"This would cut the file from {len(old)} to {len(new)} characters and lose existing content. "
                "Use workspace_edit to change only the part you need. If the user really asked for most of "
                "the file to go, call workspace_write again with overwrite set to true.")
    return ""


def read_part(text: str, start_line: int | None, end_line: int | None, max_chars: int) -> dict[str, Any]:
    lines = text.splitlines(keepends=True)
    total = len(lines)
    start = max(1, int(start_line or 1))
    if start > max(total, 1):
        raise EditError(f"The file has only {total} lines.")
    end = min(total, int(end_line)) if end_line else total
    if end < start and total:
        raise EditError("end_line is before start_line.")
    content = "".join(lines[start - 1:end])
    truncated = len(content) > max_chars
    result: dict[str, Any] = {"content": content[:max_chars], "truncated": truncated or end < total,
                              "start_line": start, "total_lines": total}
    if truncated:
        result["next_start_line"] = start + content[:max_chars].count("\n")
        result["note"] = "Only part of the file is shown. Use workspace_search to find code, or read from next_start_line."
    return result


def _count(text: str, part: str) -> int:
    return text.count(part) if part else 0


def _loose_match(text: str, old: str) -> str:
    """The one place that equals `old` apart from spaces at line ends, else ''."""
    lines = text.splitlines(keepends=True)
    wanted = [line.rstrip() for line in old.strip("\n").splitlines()]
    if not wanted or not any(wanted):
        return ""
    bare = [line.rstrip() for line in lines]
    hits = [i for i in range(len(bare) - len(wanted) + 1) if bare[i:i + len(wanted)] == wanted]
    if len(hits) != 1:
        return ""
    found = "".join(lines[hits[0]:hits[0] + len(wanted)])
    return found if old.endswith("\n") else found.rstrip("\r\n")


def _hint(text: str, old: str) -> str:
    first = next((line.strip() for line in old.splitlines() if line.strip()), "")
    if not first:
        return ""
    lines = text.splitlines()
    close = difflib.get_close_matches(first, [line.strip() for line in lines], n=1, cutoff=0.6)
    if not close:
        return ""
    number = next(i for i, line in enumerate(lines, 1) if line.strip() == close[0])
    shown = "\n".join(lines[max(0, number - 2):number + 6])
    return f" The closest place is line {number}:\n{shown}"


def apply_edit(text: str, old: str, new: str, replace_all: bool = False) -> tuple[str, int]:
    """Replace `old` with `new`, refusing anything ambiguous. Keeps the file's line endings."""
    crlf = "\r\n" in text and "\n" not in text.replace("\r\n", "")
    body = text.replace("\r\n", "\n") if crlf else text
    old, new = (part.replace("\r\n", "\n") if crlf else part for part in (str(old), str(new)))
    if not old:
        raise EditError("old_text is empty. Copy the exact lines to change from the file.")
    if old == new:
        raise EditError("old_text and new_text are the same, so nothing would change.")
    found = _count(body, old)
    if not found:
        loose = _loose_match(body, old)
        if not loose:
            raise EditError("old_text was not found in the file. Read that part again and copy it exactly,"
                            " including the spaces at the start of lines." + _hint(body, old))
        old, found = loose, _count(body, loose)
    if found > 1 and not replace_all:
        raise EditError(f"old_text appears {found} times. Include more of the surrounding lines so it matches one"
                        " place, or set replace_all to true to change every one.")
    result = body.replace(old, new) if replace_all else body.replace(old, new, 1)
    return (result.replace("\n", "\r\n") if crlf else result), (found if replace_all else 1)


def search(workspace: Path, target: Path, text: str) -> dict[str, Any]:
    """Case-insensitive plain-text search, with line numbers."""
    key = str(text or "").strip("\r\n").lower()
    if not key.strip():
        raise EditError("Give the text to search for.")
    files = [target] if target.is_file() else sorted(target.rglob("*"))
    matches: list[dict[str, Any]] = []
    total = searched = 0
    for path in files:
        rel = path.relative_to(workspace)
        if any(part in SKIP_DIRS for part in rel.parts) or path.is_symlink() or not path.is_file():
            continue
        if path.stat().st_size > MAX_FILE:
            continue
        raw = path.read_bytes()
        if b"\0" in raw[:4096]:
            continue
        searched += 1
        for number, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
            if key in line.lower():
                total += 1
                if len(matches) < MAX_MATCHES:
                    matches.append({"path": rel.as_posix(), "line": number, "text": line.strip()[:200]})
    return {"matches": matches, "total_matches": total, "files_searched": searched}
