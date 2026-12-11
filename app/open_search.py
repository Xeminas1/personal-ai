"""XemAi's own web search: free, keyless, reputable sources only.

No account, API key or subscription. Each query goes straight from this computer
to the sources' public APIs:

  Wikipedia        general knowledge (every query)
  GOV.UK           UK government guidance, rules, benefits, tax, travel
  PubMed           health and medical research
  arXiv, Crossref  science and published research
  Stack Overflow   programming questions
  GitHub           code projects and libraries

Sources are chosen from the wording of the query and asked in parallel; any
source that fails or times out is skipped, so one outage never breaks search.
It cannot search the whole web (news, shops, arbitrary sites).
"""

from __future__ import annotations

import gzip
import html
import json
import re
import threading
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Callable

from .version import VERSION

USER_AGENT = f"XemAi/{VERSION} (personal assistant; keyless open-source search)"
TIMEOUT = 8.0

_CODING = re.compile(
    r"(?i)\b(python|javascript|typescript|java|c\+\+|c#|rust|golang|sql|html|css|bash|powershell|regex|api|json|"
    r"code|coding|programming|traceback|stack trace|compile|compiler|syntax|npm|pip|git|github|repo|"
    r"repository|docker|linux|script|framework|django|flask|react|node\.?js|godot|unity|unreal|lua|papyrus|skse|"
    r"\w+(?:Error|Exception))\b")
_HEALTH = re.compile(
    r"(?i)\b(health|medical|medicine|symptoms?|disease|illness|infection|virus|vaccine|drug|dose|treatment|"
    r"therapy|diet|nutrition|protein|vitamin|supplement|exercise|injury|pain|sleep|blood|heart|cancer|diabetes|"
    r"mental health|anxiety|depression|pregnan\w*|muscle|creatine|study|studies|clinical|trial)\b")
_SCIENCE = re.compile(
    r"(?i)\b(research|paper|papers|study|studies|evidence|scientific|science|physics|chemistry|biology|"
    r"astronomy|quantum|neural|machine learning|deep learning|llm|language model|transformer|algorithm|"
    r"climate|genetics?|evolution|maths?|mathematics|theorem|journal|peer[- ]reviewed|preprint)\b")
_UK_GOV = re.compile(
    r"(?i)\b(uk|u\.k\.|britain|british|england|wales|scotland|gov\.uk|government|council|hmrc|dvla|nhs|"
    r"passport|visa|tax|vat|national insurance|benefits?|universal credit|pension|driving licen[cs]e|mot|"
    r"tenancy|landlord|rent|law|legal|rights|employment|minimum wage|holiday entitlement|school|council tax|"
    r"self[- ]employed|business|registration|election)\b")


class SourceError(Exception):
    pass


_STOP = set("""
a an the and or but if of to in on at by for with from about into over under as is are was were be been being am
do does did done doing have has had having can could should would will shall may might must not no yes it its this
that these those there here what which who whom whose when where why how i me my mine we us our you your yours he
him his she her they them their please tell explain show give find search look up out much many more most some any
all each every best good really very just also than then so such like know need want get got make made use using
used way ways thing things there's what's who's how's it's i'm i've you're vs versus
""".split())


def keywords(query: str) -> list[str]:
    """The meaningful words of a question, in order, without duplicates."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.'-]*", query)
    seen, kept = set(), []
    for word in words:
        bare = word.strip(".'-").lower()
        if len(bare) < 2 or bare in _STOP or bare in seen:
            continue
        seen.add(bare)
        kept.append(word.strip(".'-"))
    return kept


def search_text(query: str) -> str:
    """What to send to keyword search engines (falls back to the question itself)."""
    kept = keywords(query)
    return " ".join(kept) if kept else query


def relevance(query: str, item: dict) -> int:
    """How many of the question's keywords a result mentions (prefix match for word forms)."""
    text = f"{item.get('title', '')} {item.get('content', '')}".lower()
    score = 0
    for word in keywords(query):
        stem = word.lower()[:5] if len(word) >= 6 else word.lower()
        if re.search(r"(?<![a-z0-9])" + re.escape(stem), text):
            score += 1
    return score


def _get(url: str, *, accept: str = "application/json") -> bytes:
    request = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Accept": accept, "Accept-Encoding": "gzip",
    })
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            raw = response.read(2_000_000)
            if response.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            return raw
    except Exception as exc:  # noqa: BLE001 - reported per source, never fatal
        raise SourceError(f"{type(exc).__name__}: {str(exc)[:160]}") from exc


def _json(url: str) -> Any:
    try:
        return json.loads(_get(url).decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise SourceError("invalid JSON") from exc


def clean(text: Any, limit: int = 1200) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(text or "")))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _q(query: str) -> str:
    return urllib.parse.quote(query)


# ------------------------------------------------------------------- sources

def wikipedia(query: str, limit: int) -> list[dict]:
    data = _json(f"https://en.wikipedia.org/w/rest.php/v1/search/page?q={_q(query)}&limit={limit}")
    results = []
    for index, page in enumerate(data.get("pages") or []):
        key = str(page.get("key") or "").strip()
        if not key:
            continue
        content = clean(page.get("excerpt"))
        description = clean(page.get("description"), 200)
        if index < 2:  # richer text for the best matches
            try:
                summary = _json(f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(key, safe='')}")
                content = clean(summary.get("extract"), 2500) or content
            except SourceError:
                pass
        results.append({
            "title": f"{page.get('title') or key} — Wikipedia",
            "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(key, safe='/:()_,-')}",
            "content": (f"{description}. " if description else "") + content,
        })
    return results


def gov_uk(query: str, limit: int) -> list[dict]:
    data = _json(f"https://www.gov.uk/api/search.json?q={_q(query)}&count={limit}"
                 "&fields=title&fields=description&fields=link")
    results = []
    for item in data.get("results") or []:
        link = str(item.get("link") or "")
        if not link:
            continue
        url = link if link.startswith("http") else "https://www.gov.uk" + link
        results.append({"title": f"{clean(item.get('title'), 200)} — GOV.UK", "url": url,
                        "content": clean(item.get("description"))})
    return results


def pubmed(query: str, limit: int) -> list[dict]:
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    ids = (_json(f"{base}/esearch.fcgi?db=pubmed&retmode=json&sort=relevance&retmax={limit}&term={_q(query)}")
           .get("esearchresult", {}).get("idlist") or [])
    ids = [i for i in ids if str(i).isdigit()]
    if not ids:
        return []
    summary = _json(f"{base}/esummary.fcgi?db=pubmed&retmode=json&id={','.join(ids)}").get("result", {})
    results = []
    for pmid in ids:
        item = summary.get(pmid) or {}
        title = clean(item.get("title"), 300)
        if not title:
            continue
        journal, date = clean(item.get("fulljournalname") or item.get("source"), 150), clean(item.get("pubdate"), 40)
        types = ", ".join(clean(t, 40) for t in (item.get("pubtype") or [])[:3])
        results.append({"title": f"{title} — PubMed", "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                        "content": f"Peer-reviewed article in {journal} ({date}). {types}.".strip()})
    return results


def arxiv(query: str, limit: int) -> list[dict]:
    terms = "+AND+".join(f"all:{_q(word)}" for word in re.findall(r"[A-Za-z0-9]{3,}", query)[:6]) or f"all:{_q(query)}"
    raw = _get(f"https://export.arxiv.org/api/query?search_query={terms}&start=0&max_results={limit}",
               accept="application/atom+xml")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise SourceError("invalid XML") from exc
    ns = {"a": "http://www.w3.org/2005/Atom"}
    results = []
    for entry in root.findall("a:entry", ns):
        url = clean(entry.findtext("a:id", default="", namespaces=ns), 200).replace("http://", "https://")
        title = clean(entry.findtext("a:title", default="", namespaces=ns), 300)
        if url and title:
            results.append({"title": f"{title} — arXiv preprint", "url": url,
                            "content": "Preprint (not peer reviewed). "
                                       + clean(entry.findtext("a:summary", default="", namespaces=ns))})
    return results


def crossref(query: str, limit: int) -> list[dict]:
    data = _json(f"https://api.crossref.org/works?query={_q(query)}&rows={limit}"
                 "&select=DOI,title,abstract,container-title,issued,type")
    results = []
    for item in (data.get("message") or {}).get("items") or []:
        doi, titles = str(item.get("DOI") or ""), item.get("title") or []
        if not doi or not titles:
            continue
        journal = clean((item.get("container-title") or [""])[0], 150)
        year = ((item.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        lead = f"Published {item.get('type') or 'work'}" + (f" in {journal}" if journal else "") + (f" ({year})" if year else "")
        results.append({"title": f"{clean(titles[0], 300)} — published research", "url": f"https://doi.org/{doi}",
                        "content": f"{lead}. {clean(item.get('abstract'))}".strip()})
    return results


def stack_overflow(query: str, limit: int) -> list[dict]:
    data = _json("https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance&site=stackoverflow"
                 f"&accepted=True&pagesize={limit}&filter=withbody&q={_q(query)}")
    results = []
    for item in data.get("items") or []:
        if not item.get("link"):
            continue
        results.append({"title": f"{clean(item.get('title'), 300)} — Stack Overflow", "url": item["link"],
                        "content": f"Score {item.get('score', 0)}, accepted answer. Question: {clean(item.get('body'), 900)}"})
    return results


def github(query: str, limit: int) -> list[dict]:
    data = _json(f"https://api.github.com/search/repositories?q={_q(query)}&sort=stars&per_page={limit}")
    results = []
    for item in data.get("items") or []:
        if not item.get("html_url"):
            continue
        results.append({"title": f"{item.get('full_name')} — GitHub", "url": item["html_url"],
                        "content": f"{clean(item.get('description'), 400)} ({item.get('stargazers_count', 0)} stars, "
                                   f"{item.get('language') or 'unknown language'})."})
    return results


SOURCES: dict[str, Callable[[str, int], list[dict]]] = {
    "wikipedia": wikipedia, "gov_uk": gov_uk, "pubmed": pubmed, "arxiv": arxiv,
    "crossref": crossref, "stack_overflow": stack_overflow, "github": github,
}


def choose_sources(query: str) -> list[str]:
    """Most authoritative first. Wikipedia is always included."""
    chosen = []
    if _HEALTH.search(query):
        chosen.append("pubmed")
    if _UK_GOV.search(query):
        chosen.append("gov_uk")
    if _CODING.search(query):
        chosen += ["stack_overflow", "github"]
    if _SCIENCE.search(query) and not _CODING.search(query):
        chosen += ["crossref", "arxiv"]
    chosen.append("wikipedia")
    return list(dict.fromkeys(chosen))


def search(query: str, max_results: int = 5, *, sources: list[str] | None = None,
           logger=None) -> dict[str, Any]:
    query = " ".join(str(query or "").split())
    if not query:
        raise SourceError("Search query is empty.")
    max_results = max(1, min(10, int(max_results)))
    names = [n for n in (sources or choose_sources(query)) if n in SOURCES]
    per_source = max(2, min(5, max_results))
    found: dict[str, list[dict]] = {}
    errors: dict[str, str] = {}

    terms = search_text(query)

    def run(name: str) -> None:
        try:
            found[name] = SOURCES[name](terms, per_source)
        except Exception as exc:  # noqa: BLE001 - one source failing must not break search
            errors[name] = str(exc)[:200]

    threads = [threading.Thread(target=run, args=(n,), daemon=True) for n in names]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT * 2 + 2)

    # Interleave in source priority order so the most relevant source leads but
    # every source chosen is represented.
    merged, seen = [], set()
    for rank in range(per_source):
        for name in names:
            items = found.get(name) or []
            if rank < len(items) and items[rank]["url"] not in seen:
                seen.add(items[rank]["url"])
                merged.append({**items[rank], "source": name})
    # Relevant results first; drop results that mention none of the question's
    # keywords (e.g. the Wikipedia article "Question" for "What is ...?").
    needed = 1 if keywords(query) else 0
    order = {id(item): index for index, item in enumerate(merged)}
    scored = [(relevance(query, item), item) for item in merged]
    kept = [item for score, item in scored if score >= needed]
    merged = sorted(kept, key=lambda item: (-relevance(query, item), order[id(item)]))
    if logger:
        logger.info("Open search | sources=%s results=%s failed=%s", ",".join(names),
                    ",".join(f"{n}:{len(found.get(n) or [])}" for n in names), ",".join(errors) or "none")
    if not merged and errors and len(errors) == len(names):
        raise SourceError("None of XemAi's search sources could be reached ("
                          + "; ".join(f"{n}: {e}" for n, e in errors.items())[:400] + ").")
    return {"query": query, "results": merged[:max_results], "sources": names, "failed": sorted(errors)}
