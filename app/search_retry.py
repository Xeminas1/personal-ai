"""Make search requests act, instead of letting the model repeat an old failure.

* '/webtest' (or 'web test', 'test search') runs a real search and reports it.
* 'give it a go', 'try again', 'search now'... right after XemAi talked about
  searching re-runs the earlier question with live research, or a demo search
  when there was no question to look up.
"""

from __future__ import annotations

import re

WEBTEST = re.compile(r"(?i)^\s*(?:/webtest|web\s*test|test\s+(?:the\s+)?(?:web\s+)?search|search\s+test)\s*[.!?]*\s*$")
RETRY = re.compile(
    r"(?i)^\s*(?:ok(?:ay)?[,!.]?\s+|yes[,!.]?\s+|yeah[,!.]?\s+|sure[,!.]?\s+|right[,!.]?\s+|so\s+)?"
    r"(?:give\s+it\s+a\s+(?:go|try|shot)|have\s+a\s+(?:go|try)|go\s+for\s+it|try\s+(?:it\s+)?(?:again|now)|try\s+again\s+now"
    r"|(?:do\s+a\s+)?search\s+(?:it\s+|for\s+it\s+|that\s+)?(?:now|again)|search\s+(?:for\s+)?(?:it|that)|look\s+it\s+up"
    r"|show\s+me|do\s+it|demo(?:nstrate)?(?:\s+it)?)"
    r"(?:\s+(?:now|again|then|please))*\s*[.!?😊🙂]*\s*$")
_ABOUT_SEARCH = re.compile(r"(?i)\b(search\w*|web|online|internet|look(?:ing)?\s+(?:it\s+)?up|sources?|browse|fetch)\b")
_META = re.compile(r"(?i)\b(you|your|xemai)\b.{0,40}\b(online|search\w*|internet|web|browse|see)\b")
DEMO_QUERY = "What is the capital of Australia?"


def is_webtest(text: str) -> bool:
    return bool(WEBTEST.match(str(text or "")))


def retry_target(text: str, history: list[dict]) -> tuple[str, str]:
    """('research', earlier question) | ('demo', '') | ('', '') for ordinary messages.

    `history` is the conversation before the current message.
    """
    if not RETRY.match(str(text or "")):
        return "", ""
    rows = [r for r in history if r.get("role") in {"user", "assistant"}]
    last_reply = next((str(r.get("content") or "") for r in reversed(rows) if r.get("role") == "assistant"), "")
    if not _ABOUT_SEARCH.search(last_reply):
        return "", ""
    for row in reversed(rows):
        content = " ".join(str(row.get("content") or "").split())
        if row.get("role") != "user" or RETRY.match(content) or is_webtest(content) or content.startswith("/"):
            continue
        words = re.findall(r"[A-Za-z]{3,}", content)
        if len(words) >= 3 and not _META.search(content):
            return "research", content
    return "demo", ""


def format_search_report(result: dict, *, heading: str) -> str:
    lines = [heading]
    for item in result.get("results", [])[:5]:
        lines.append(f"• [{item.get('title', '')}]({item.get('url', '')})")
    failed = result.get("failed") or []
    if failed:
        lines.append(f"(Couldn't reach: {', '.join(failed)} — the other sources still answered.)")
    lines.append("")
    lines.append("This is XemAi's own search: Wikipedia, GOV.UK, PubMed, arXiv, Crossref, Stack Overflow and GitHub, "
                 "with no account or subscription. It can't search news, shops or general websites yet. "
                 "Ask me a factual question and I'll look it up and cite the sources.")
    return "\n".join(lines)


def live_check(tools, query: str = DEMO_QUERY) -> str:
    try:
        result = tools.web_search(query, max_results=5)
    except Exception as exc:  # noqa: BLE001 - report plainly, never a traceback
        return (f"I tried a live search just now and it failed: {str(exc)[:300]}\n\n"
                "This usually means this computer is offline or the sources are blocked by a firewall.")
    if not result.get("results"):
        return "I ran a live search just now but got no results back. The sources may be temporarily unavailable."
    return format_search_report(result, heading=f"Search is working. I just searched for \"{query}\" and found:")
