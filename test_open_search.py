"""XemAi's own keyless search: parsing, source choice, failure isolation, tool wiring.

Uses invented responses shaped like each public API's documented format; no
network access is needed or made.
"""
from __future__ import annotations

import gzip
import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import open_search
from app.tools import ToolError, ToolRegistry

ATOM = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/abs/2401.00001v1</id><title>Attention Is Still
  All You Need</title><summary>We study <b>transformers</b>.</summary></entry>
</feed>"""

RESPONSES = {
    "en.wikipedia.org/w/rest.php": {"pages": [
        {"key": "Canberra", "title": "Canberra", "excerpt": "<span class=\"searchmatch\">Canberra</span> is the capital",
         "description": "Capital city of Australia"},
        {"key": "Australian_Capital_Territory", "title": "Australian Capital Territory", "excerpt": "Territory",
         "description": ""},
        {"key": "Canberra_Raiders", "title": "Canberra Raiders", "excerpt": "Rugby league club", "description": ""},
    ]},
    "en.wikipedia.org/api/rest_v1/page/summary/Canberra": {"extract": "Canberra is the capital city of Australia."},
    "en.wikipedia.org/api/rest_v1/page/summary/Australian_Capital_Territory": {"extract": "The ACT is a territory."},
    "www.gov.uk/api/search.json": {"results": [
        {"title": "Get a passport", "description": "Apply for a <b>passport</b>", "link": "/apply-renew-passport"}]},
    "eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch": {"esearchresult": {"idlist": ["111", "222"]}},
    "eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary": {"result": {
        "uids": ["111", "222"],
        "111": {"title": "Creatine and strength: a meta-analysis", "fulljournalname": "Sports Med",
                "pubdate": "2024 Jan", "pubtype": ["Meta-Analysis", "Journal Article"]},
        "222": {"title": "", "source": "x"}}},
    "api.crossref.org/works": {"message": {"items": [
        {"DOI": "10.1000/xyz", "title": ["Photosynthesis revisited"], "container-title": ["Nature Plants"],
         "issued": {"date-parts": [[2023, 5]]}, "type": "journal-article", "abstract": "<jats:p>Light.</jats:p>"},
        {"DOI": "", "title": ["no doi"]}]}},
    "api.stackexchange.com/2.3/search/advanced": {"items": [
        {"title": "How do I flatten a list?", "link": "https://stackoverflow.com/q/952914", "score": 5000,
         "body": "<p>I have a list of lists</p>"}]},
    "api.github.com/search/repositories": {"items": [
        {"full_name": "ollama/ollama", "html_url": "https://github.com/ollama/ollama", "description": "Run LLMs",
         "stargazers_count": 100000, "language": "Go"}]},
}


def fake_get(fail=(), gzip_hosts=()):
    calls = []

    def get(url, *, accept="application/json"):
        calls.append(url)
        bare = url.split("://", 1)[1]
        if any(h in bare for h in fail):
            raise open_search.SourceError("HTTPError: 503")
        if "export.arxiv.org" in bare:
            return ATOM
        for key in sorted(RESPONSES, key=len, reverse=True):
            if bare.startswith(key):
                raw = json.dumps(RESPONSES[key]).encode()
                return raw
        raise open_search.SourceError("HTTPError: 404")

    get.calls = calls
    return get


class SourceParsingTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(open_search, "_get", fake_get())
        self.get = patcher.start()
        self.addCleanup(patcher.stop)

    def test_wikipedia_uses_summary_for_top_matches(self):
        rows = open_search.wikipedia("canberra", 3)
        self.assertEqual(rows[0]["url"], "https://en.wikipedia.org/wiki/Canberra")
        self.assertIn("capital city of Australia", rows[0]["content"])
        self.assertTrue(rows[0]["content"].startswith("Capital city of Australia."))
        self.assertEqual(rows[2]["content"], "Rugby league club")  # 3rd: excerpt only, no extra request
        self.assertNotIn("<span", json.dumps(rows))
        self.assertEqual(sum("summary" in c for c in self.get.calls), 2)

    def test_each_source_parses_its_documented_shape(self):
        gov = open_search.gov_uk("passport", 3)[0]
        self.assertEqual((gov["url"], gov["content"]), ("https://www.gov.uk/apply-renew-passport", "Apply for a passport"))
        med = open_search.pubmed("creatine", 3)
        self.assertEqual(len(med), 1)  # untitled record skipped
        self.assertEqual(med[0]["url"], "https://pubmed.ncbi.nlm.nih.gov/111/")
        self.assertIn("Meta-Analysis", med[0]["content"])
        paper = open_search.arxiv("transformers attention", 3)[0]
        self.assertEqual(paper["url"], "https://arxiv.org/abs/2401.00001v1")
        self.assertIn("not peer reviewed", paper["content"])
        self.assertNotIn("\n", paper["title"])
        doi = open_search.crossref("photosynthesis", 3)
        self.assertEqual(len(doi), 1)
        self.assertEqual(doi[0]["url"], "https://doi.org/10.1000/xyz")
        self.assertIn("Nature Plants (2023)", doi[0]["content"])
        so = open_search.stack_overflow("python flatten list", 3)[0]
        self.assertIn("accepted answer", so["content"])
        gh = open_search.github("ollama", 3)[0]
        self.assertIn("100000 stars", gh["content"])

    def test_gzip_and_bad_payloads(self):
        raw = gzip.compress(b'{"ok": 1}')

        class Resp:
            headers = {"Content-Encoding": "gzip"}

            def read(self, n):
                return raw

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        patch.stopall()
        with patch("urllib.request.urlopen", return_value=Resp()):
            self.assertEqual(json.loads(open_search._get("https://x.invalid")), {"ok": 1})
        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            with self.assertRaises(open_search.SourceError):
                open_search._get("https://x.invalid")


class ChoiceAndMergeTests(unittest.TestCase):
    def test_sources_follow_the_question(self):
        c = open_search.choose_sources
        self.assertEqual(c("What is the capital of Australia?"), ["wikipedia"])  # GOV.UK only for UK topics
        self.assertEqual(c("python TypeError list index"), ["stack_overflow", "github", "wikipedia"])
        self.assertEqual(c("does creatine help muscle strength")[0], "pubmed")
        self.assertIn("gov_uk", c("how do I renew my UK passport"))
        self.assertEqual(c("latest research on quantum error correction")[:2], ["crossref", "arxiv"])

    def test_one_failing_source_never_breaks_search(self):
        with patch.object(open_search, "_get", fake_get(fail=("gov.uk",))):
            log = logging.getLogger("open-search-test")
            with self.assertLogs(log, "INFO") as seen:
                result = open_search.search("What is the capital of Australia in the UK sense?", 5, logger=log)
        self.assertEqual(result["failed"], ["gov_uk"])
        self.assertEqual(result["results"][0]["url"], "https://en.wikipedia.org/wiki/Canberra")
        self.assertIn("failed=gov_uk", seen.output[0])

    def test_interleaves_sources_and_dedupes(self):
        with patch.object(open_search, "_get", fake_get()):
            result = open_search.search("python flatten list", 4)
        # The fake GitHub hit ("Run LLMs") mentions none of the keywords, so it is dropped.
        self.assertEqual(result["results"][0]["source"], "stack_overflow")
        self.assertNotIn("github", [r["source"] for r in result["results"]])
        urls = [r["url"] for r in result["results"]]
        self.assertEqual(len(urls), len(set(urls)))
        self.assertLessEqual(len(urls), 4)

    def test_keywords_are_searched_and_irrelevant_results_dropped(self):
        # Owner's live /webtest (2026-12-11): searching the whole question returned
        # "Question — Wikipedia" and unrelated GOV.UK pages, with Canberra last.
        self.assertEqual(open_search.search_text("What is the capital of Australia?"), "capital Australia")
        asked = []
        rows = {
            "wikipedia": [{"title": "Question — Wikipedia", "url": "u1", "content": "An utterance asking for information"},
                          {"title": "Australian Capital Territory — Wikipedia", "url": "u2",
                           "content": "Home to the national capital of Australia"},
                          {"title": "Canberra — Wikipedia", "url": "u3", "content": "Canberra is the capital city of Australia"},
                          {"title": "Australia — Wikipedia", "url": "u4", "content": "A country"}],
        }
        fake = {"wikipedia": lambda q, n: asked.append(q) or rows["wikipedia"]}
        with patch.dict(open_search.SOURCES, fake):
            result = open_search.search("What is the capital of Australia?", 5)
        self.assertEqual(asked, ["capital Australia"])
        self.assertEqual([r["url"] for r in result["results"]], ["u2", "u3", "u4"])

    def test_all_sources_down_is_a_clear_error(self):
        with patch.object(open_search, "_get", fake_get(fail=("wikipedia",))):
            with self.assertRaises(open_search.SourceError) as caught:
                open_search.search("capital of Australia", 3)
        self.assertIn("None of XemAi's search sources", str(caught.exception))
        with self.assertRaises(open_search.SourceError):
            open_search.search("   ")


class ToolWiringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.tools = ToolRegistry(base_dir=root, data_dir=root / "data", logger=logging.getLogger("tools"))

    def test_search_needs_no_key_or_subscription(self):
        with patch("app.tools.load_config", return_value={}), \
             patch("app.tools.load_ollama_api_key", return_value=""), \
             patch.object(open_search, "_get", fake_get()):
            self.assertTrue(self.tools.web_search_enabled)
            result = self.tools.web_search("capital of Australia", 3)
            ok, message = self.tools.test_saved_web_search()
        self.assertEqual(result["results"][0]["title"], "Canberra — Wikipedia")
        self.assertTrue(ok, message)
        self.assertTrue(any("own keyless search" in line for line in self.tools.status_lines()))

    def test_ollama_provider_falls_back_when_subscription_refused(self):
        with patch("app.tools.load_config", return_value={"search_provider": "ollama"}), \
             patch("app.tools.load_ollama_api_key", return_value="key"), \
             patch.object(ToolRegistry, "_ollama_web_search_request",
                          side_effect=ToolError("Ollama web search HTTP 403: subscription required")), \
             patch.object(open_search, "_get", fake_get()):
            result = self.tools.web_search("capital of Australia", 3)
        self.assertEqual(result["results"][0]["url"], "https://en.wikipedia.org/wiki/Canberra")

    def test_outage_is_a_tool_error(self):
        with patch("app.tools.load_config", return_value={}), \
             patch.object(open_search, "_get", fake_get(fail=("wikipedia", "gov.uk"))):
            with self.assertRaises(ToolError):
                self.tools.web_search("capital of Australia", 3)


if __name__ == "__main__":
    unittest.main()


class SearchRetryTests(unittest.TestCase):
    """Replays the owner's 2026-12-11 chat shape with invented wording."""

    FAILED = ("It seems I'm currently unable to perform live web searches due to a subscription limitation. "
              "Would you like me to help with something else?")

    def test_detection(self):
        from app import search_retry as sr

        for text in ["/webtest", "web test", "test search", "Test the web search"]:
            self.assertTrue(sr.is_webtest(text), text)
        self.assertFalse(sr.is_webtest("what is a web test in software"))
        history = [{"role": "user", "content": "What are you able to see online?"},
                   {"role": "assistant", "content": "I can search the web. Want a demo?"}]
        for text in ["give it ago now".replace("ago", "a go"), "Yeah go for it", "try again", "ok search now please",
                     "give it a go now"]:
            self.assertEqual(sr.retry_target(text, history), ("demo", ""), text)
        asked = [{"role": "user", "content": "How much protein should I eat to build muscle?"},
                 {"role": "assistant", "content": self.FAILED}]
        self.assertEqual(sr.retry_target("try again now", asked),
                         ("research", "How much protein should I eat to build muscle?"))
        # Not about searching: an ordinary "go for it" is left to the model.
        chat = [{"role": "user", "content": "Shall I book the trip?"}, {"role": "assistant", "content": "Sounds fun!"}]
        self.assertEqual(sr.retry_target("go for it", chat), ("", ""))
        self.assertEqual(sr.retry_target("what's the weather like", history), ("", ""))

    def backend(self, root):
        from app import gui_backend
        from app.database import Database

        db = Database(root / "data" / "personal_ai.db")
        user = db.create_user("Owner")
        chat = db.create_chat(user["id"], "t")["id"]
        backend = gui_backend.ChatBackend.__new__(gui_backend.ChatBackend)
        backend.logger = logging.getLogger("retry")
        backend.config = {"model": "qwen3:8b", "auto_memory": False}
        return db, chat, backend

    def test_owner_conversation_now_searches_instead_of_repeating_failure(self):
        from app import gui_backend

        class NoModel:
            is_hybrid = False
            worker_client = None
            model = "qwen3:8b"

            def discover_runtime_model(self, **_):
                return {"model": self.model, "compute": "local_host"}

            def __getattr__(self, name):
                raise AssertionError(f"model should not be asked: {name}")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            db, chat, backend = self.backend(root)
            db.add_message(chat, "user", "What are you able to see online?")
            db.add_assistant_message(chat, "I can search the web. Want me to demonstrate?", compute_source="remote_worker")
            db.add_message(chat, "user", "Yeah go for it")
            db.add_assistant_message(chat, self.FAILED, compute_source="remote_worker")
            backend.llm = NoModel()
            with patch.object(gui_backend, "BASE_DIR", root), patch.object(gui_backend, "DATA_DIR", root / "data"), \
                 patch.object(gui_backend, "build_llm_client", return_value=NoModel()), \
                 patch("app.tools.load_config", return_value={}), \
                 patch.object(open_search, "_get", fake_get()):
                demo = backend.send(chat, "give it a go now")
                test = backend.send(chat, "/webtest")
            db.close()
        for reply in (demo, test):
            self.assertIn("Search is working", reply)
            self.assertIn("https://en.wikipedia.org/wiki/Canberra", reply)
            self.assertNotIn("subscription limitation", reply.lower())

    def test_retry_with_earlier_question_researches_it(self):
        from app import gui_backend

        seen = {}

        class Model:
            is_hybrid = False
            worker_client = None
            model = "qwen3:8b"

            def discover_runtime_model(self, **_):
                return {"model": self.model, "compute": "local_host"}

            def agent_chat(self, messages, **_):
                seen["prompt"] = "\n".join(str(m.get("content")) for m in messages)
                return "Answer with sources."

            def chat(self, messages, *, json_mode=False):
                return json.dumps({"memories": []}) if json_mode else "Answer with sources."

            def local_review(self, *a, **k):
                return None

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            db, chat, backend = self.backend(root)
            db.add_message(chat, "user", "Which city is the capital of Australia and why was it chosen?")
            db.add_assistant_message(chat, self.FAILED, compute_source="remote_worker")
            backend.llm = Model()
            with patch.object(gui_backend, "BASE_DIR", root), patch.object(gui_backend, "DATA_DIR", root / "data"), \
                 patch.object(gui_backend, "build_llm_client", return_value=Model()), \
                 patch("app.tools.load_config", return_value={}), \
                 patch.object(open_search, "_get", fake_get()), \
                 patch.object(ToolRegistry, "web_fetch", side_effect=ToolError("offline test")):
                backend.send(chat, "try again now")
            db.close()
        self.assertIn("SEARCH RETRY", seen["prompt"])
        self.assertIn("en.wikipedia.org/wiki/Canberra", seen["prompt"])
