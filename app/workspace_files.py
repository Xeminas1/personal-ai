"""Search, partial reads and exact edits for XemAi's own workspace files.

Pure helpers used by app/tools.py, which keeps every path inside the workspace.
They exist because replacing whole files is how a small model loses code: in the
owner's 2026-12-17 coding test one build wiped 149 of 150 functions that way.
"""

from __future__ import annotations

import ast
import difflib
import os
import re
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


_TOP_LEVEL = re.compile(r"^(?:async[ \t]+def|def|class)[ \t]+([A-Za-z_]\w*)", re.M)
_ANY_LEVEL = re.compile(r"^[ \t]*(?:async[ \t]+def|def|class)[ \t]+([A-Za-z_]\w*)")


def top_level_names(name: str, text: str) -> list[str]:
    """Functions and classes in a Python file. Text-based, so it also works while the file is broken."""
    return list(dict.fromkeys(_TOP_LEVEL.findall(text))) if str(name).lower().endswith(".py") else []


def lost_names(name: str, before: str, after: str) -> list[str]:
    kept = set(top_level_names(name, after))
    return [item for item in top_level_names(name, before) if item not in kept]


def _count(text: str, part: str) -> int:
    return text.count(part) if part else 0


def _places(text: str, part: str) -> list[tuple[int, int, str]]:
    """(position, line number, enclosing function) of each match."""
    lines, found, at = text.split("\n"), [], text.find(part)
    while at >= 0:
        number = text.count("\n", 0, at) + 1
        owner = next((m.group(1) for line in reversed(lines[:number]) if (m := _ANY_LEVEL.match(line))), "")
        found.append((at, number, owner))
        at = text.find(part, at + len(part))
    return found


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


def apply_edit(text: str, old: str, new: str, replace_all: bool = False,
               near_line: int | None = None) -> tuple[str, int]:
    """Replace `old` with `new`, refusing anything ambiguous. Keeps the file's line endings.

    `near_line` picks one of several matches: the one containing that line, else the
    nearest, but only within 15 lines so a wrong number can't change the wrong place.
    """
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
    at = body.find(old)
    if found > 1 and near_line:
        line, span = int(near_line), old.rstrip("\n").count("\n")

        def distance(place):
            return max(place[1] - line, line - (place[1] + span), 0)

        places, lines = _places(body, old), body.split("\n")
        if 1 <= line <= len(lines) and _ANY_LEVEL.match(lines[line - 1]):
            # A def line means "inside this function", never the one above it.
            places = [place for place in places if place[1] + span >= line] or places
        places.sort(key=distance)
        if distance(places[0]) > 15 or (len(places) > 1 and distance(places[0]) == distance(places[1])):
            raise EditError(f"Line {line} doesn't point clearly at one match. The nearest is at line {places[0][1]}.")
        at, replace_all = places[0][0], False
    elif found > 1 and not replace_all:
        shown = ", ".join(f"{number}" + (f" (in {owner})" if owner else "")
                          for _, number, owner in _places(body, old)[:8])
        raise EditError(f"old_text appears {found} times, at lines {shown}{', ...' if found > 8 else ''}. Nothing was"
                        " changed. To change one place, send this again with near_line set to its line number, or"
                        " start old_text from the def line above it. Use replace_all only if the user asked for"
                        f" all {found} places to change.")
    result = body.replace(old, new) if replace_all else body[:at] + new + body[at + len(old):]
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
