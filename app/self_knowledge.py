from __future__ import annotations

import re

from .capabilities import build_capability_status
from .version import VERSION
from .capability_inventory import local_question_type
from .dialogue_intent import dialogue_intent


RELEASE_HISTORY: list[tuple[str, str]] = [
    ("0.1.4", "Established the GitHub-backed update channel and preserved local data across updates."),
    ("0.1.5", "Added explicit support for reasoned opinions and reduced unnecessary AI disclaimers."),
    ("0.1.6", "Added the native tool-calling loop, calculator, time, web fetch/search support, workspace tools, and feedback context."),
    ("0.1.7", "Made web-search setup testable and added deterministic routing for explicit live-search requests."),
    ("0.1.8", "Added automatic same-window restart after successful console updates."),
    ("0.1.9", "Validated the automatic update/restart path."),
    ("0.2.0", "Gave the assistant the persistent XemAi identity and configurable display name."),
    ("0.2.2", "Recovered from the v0.2.1 release error and added pre-install Python syntax validation."),
    ("0.3.0", "Added the native desktop chat frontend with sidebar chats, settings, capabilities, and graphical updates."),
    ("0.3.1", "Makes runtime self-knowledge authoritative, supplies release history, and prevents stale self-descriptions from overriding current facts."),
    ("0.4.0", "Adds a shared mobile web/PWA client and localhost mobile server so Android and Windows use the same XemAi chats, memory, feedback and learning state."),
    ("0.4.1", "Adds mobile update checking/install for the official XemAi update channel, with automatic mobile-server restart and phone reconnection."),
    ("0.4.2", "Fixes Android mobile UI caching so new frontend code and update controls load immediately after XemAi releases."),
    ("0.4.3", "Adds version-aware lifecycle management for the background mobile server so desktop updates replace stale server processes instead of leaving old API code in memory."),
    ("0.4.4", "Republishes the mobile-server lifecycle fix through a fully verified immutable release after rejecting a bad v0.4.3 manifest."),
    ("0.4.5", "Publishes the mobile-server lifecycle fix from exact tested source files after rejecting mismatched frozen release content."),
    ("0.5.0", "Redesigns both the Windows desktop app and the mobile app to the new bubble-based dark blue XemAi interface with gradient backgrounds and glassy conversation styling."),
    ("0.5.1", "Fixes the Windows desktop startup crash caused by timezone-aware chat timestamps in the redesigned recent-chats sidebar and adds startup crash logging."),
    ("0.5.2", "Refines the visual redesign with a themed mobile header, corrected bottom-up blue glow, and improved Windows desktop layout, composer, sidebar, and scrollbars."),
    ("0.6.0", "Unifies Windows and Android on one responsive HTML/CSS frontend; Windows launches the same XemAi interface in Edge app mode while the legacy Tkinter frontend remains available as a fallback."),
    ("0.6.1", "Refines the mobile XemAi interface with a cleaner fixed header, smaller chat typography, tighter bubbles/composer spacing, and a stronger bottom-up blue glow while preserving the unified desktop/mobile frontend."),
    ("0.6.2", "Refines XemAi branding so the shared desktop/mobile wordmark renders Xem in white and Ai in the interface accent blue."),
    ("0.6.3", "Strengthens XemAi identity and AI-comparison reliability: ChatGPT/AI opinion questions receive authoritative runtime context and stale generic model self-descriptions are rejected before being saved."),
    ("0.6.4", "Tightens AI-comparison quality: catches comparison-avoidance wording, unsupported superiority claims, oversimplifying ChatGPT as a standalone model, and opinion answers that never state a direct position."),
    ("0.6.5", "Adds a persistent mobile version label and makes AI opinion/comparison validation require the named comparison target to be addressed directly instead of drifting into unrelated XemAi limitations."),
    ("0.6.6", "Adds live cross-device chat refresh and shared automatic official-channel updates so phone and desktop stay synchronized and reload themselves after a verified release installs."),
    ("0.6.7", "Improves reply reliability: failed generations are persisted visibly across devices, successful replies no longer fail because memory extraction errored, and failed replies can be retried without duplicating the user message."),
    ("0.6.8", "Turns the composer plus button into shared file attachment support across phone and desktop; attached text/code/log/config files are stored on the XemAi host and supplied to the local model with the message."),
    ("0.6.9", "Adds per-message timestamps, right-aligned user metadata with Sent state, and a shared animated XemAi working indicator visible across open devices while a reply is being generated."),
    ("0.7.0", "Adds live Ollama model discovery so XemAi selects and reports its actual Qwen runtime model instead of trusting a stale config.json model value."),
    ("0.7.1", "Makes reply generation asynchronous so phone/desktop requests return immediately while the host continues working, avoids false Failed to fetch reply failures on long generations, clears thinking when the reply is saved, and repairs the attachment upload POST route."),
    ("0.7.2", "Adds a mobile attachment source sheet with Photo Gallery, Take Photo, Record Video and Files while keeping desktop + as a normal file picker."),
    ("0.8.0", "Adds automatic evidence-backed research for factual queries: XemAi ranks reputable sources, fetches the strongest pages, extracts short verified verbatim quotes, cites numbered sources, and appends the evidence it actually checked."),
    ("0.9.0", "Adds authenticated hybrid compute: the always-on host remains the single source of chats/memory/tools while a paired stronger PC can perform model inference over private Tailscale HTTPS, with automatic local fallback when the worker is unavailable."),
    ("0.9.1", "Adds automatic hybrid-worker startup and private-tailnet discovery/pairing, removing manual scripts and token copying when both PCs are online and prerequisites are ready."),
    ("0.9.2", "Fixes the hybrid worker launcher so Python can start it, and validates .pyw launchers before an update is installed."),
    ("0.9.3", "Forwards phone visits from a paired worker PC to the paired central host, while keeping direct desktop app visits local; updates worker setup messaging to use automatic pairing by default."),
    ("0.9.12", "Adds a working chat-options menu and confirmed shared chat deletion while preserving saved memories."),
    ("0.9.13", "Adds evidence-based Skyrim text diagnostics and optional paired-PC image and sampled-video-frame analysis with an explicit vision-model setup control."),
    ("0.9.14", "Adds an optional local teacher model on the paired PC for a second pass on substantive non-research drafts; this adds inference time and does not independently verify facts."),
    ("0.9.15", "Shows verified visual-readiness ticks, adds optional quiet reply sounds, improves recent-chat ordering and scrolling, and removes manual-update/live-support controls from the shared chat UI."),
    ("0.9.16", "Checks for automatic updates every 15 seconds by default, avoids cached GitHub manifests, and waits safely for active replies before installation."),
    ("0.9.17", "Adds bounded PC research, Skyrim and reviewer specialist passes for complex questions, with visible contribution labels, preserved citations and lightweight laptop fallback. Uses the ordinary worker model by default and chooses optional larger reviewers according to GPU memory."),
    ("0.9.18", "Supplies compact evidence and relevant context to the laptop's existing local model and adds one selective local reviewer pass for complex research or Skyrim diagnostics. Preserves citations and actual reply model/compute, skips extra review after citation repair, and skips optional reviews for simple or quick questions; it does not switch the laptop's qwen3:1.7b model or independently verify facts."),
    ("0.9.24", "Improves truthful self-reporting on restrictions, monitoring and learning: distinguishes prompts, software permissions, model weights, local chat logs and limited oversight verification; retries overconfident claims and reports known facts instead of generic assurances."),
    ("0.9.25", "Introduces on-demand supervised read-only planning, analysis and verification passes and a proposal-only self-improvement audit; does not schedule self-modification."),
    ("0.9.26", "Introduces a separately opted-in weekly official-source AI technology watch, stores release leads, creates a dedicated findings chat and lets self-improvement audits use its saved findings. No new model installation or automatic implementation."),
    ("0.9.27", "Makes XemAi's goal of measurable user-relevant performance gains over ChatGPT explicit; handles clear hypotheticals and agent suggestions as scenarios/proposals rather than current-capability questions or model-training boilerplate."),
    ("0.9.28", "Grounds AI Technology Watch follow-ups in saved announcements, ranks practical relevance, tracks evaluation proposals and verifies graceful automatic server restarts; no verified model improvement benchmarks."),
    ("0.9.29", "Adds a source-of-truth inventory of supervised agent roles, explicit self-analysis and release-history answers, and an internal audit that avoids irrelevant web results and reports benchmark uncertainty."),
    ("0.9.30", "Stages verified changed release files while chat remains available, uses bounded parallel downloads and selective rollback to shorten blocking installation; corrects unsupported self-audit benchmark gains and unobserved missing-file claims."),
    ("0.9.31", "Adds desktop drag-and-drop file attachment queue and grounds user-requested source-code assignments in their attached numbered task with no unrelated web research."),
    ("0.9.32", "Validates actual file/line excerpts for attached source tasks, isolates their prompts, suppresses unrelated tool calls and rejects invented missing-code claims; allows explicit recent same-chat attachment follow-ups."),
    ("0.9.41", "Introduces a bounded local archive of unverified GitHub bridge learning candidates and owner-approved, scoped lessons; does not train model weights."),
    ("0.9.42", "Adds host-generated app version, timestamp, model and compute metadata to outbound private GitHub bridge comments."),
    ("0.9.43", "Adds dedicated interpretation and basic retries for conversational questions about the private GPT bridge, without introducing transcript access."),
    ("0.9.44", "Adds bounded private bridge topic categories for conversational assessments, but its keyword validator could mistakenly reject valid free-form answers."),
    ("0.9.45", "Adds opt-in diagnostics of rejected drafts, owner corrections, approved/revocable scoped lessons and a read-only A/B benchmark; loosens the keyword validator."),
    ("0.9.46", "Adds individual editable 0–10 ratings to XemAi replies on phone/desktop and stores separate unverified GPT bridge review scores."),
    ("0.9.47", "Grounds update-history replies in the running app's release facts, handles self-knowledge follow-up corrections, and tests guarded automatic style adaptation from repeated user ratings; no model weight training."),
    ("0.9.48", "Improves everyday multi-turn conversation continuity and social response guidance for corrections, follow-ups, sarcasm, appreciation and independent judgement. Adds regression tests and conversation evaluation probes; model parity not established."),
    ("0.9.49", "Adds three conditional no-tool conversation specialist roles: Understanding, Social Intelligence, and Conversation Quality Review. Limits optional passes, respects exclusions/opt-outs, and documents proposed future teams without enabling them; quality parity is unverified."),
    ("0.9.50", "Adds five explicitly invoked read-only agent teams for memory continuity, software engineering, research verification, learning benchmarks and design accessibility; scopes team evidence and fixes conversational specialist message provenance persistence. No autonomous code changes, training or unverified benchmark gains."),    ("0.9.51", "Recognises natural questions about XemAi’s ChatGPT/GitHub conversation, answers from host-verified bridge status and topic metadata, and retries generic no-feelings boilerplate without leaking private messages or assuming live discussion access."),
    ("0.9.52", "Recognises direct questions about XemAi's goals and aspirations, distinguishing the absence of personal desires from its human-set development mission and unproven benchmark ambitions."),
    ("0.9.53", "Adds explicitly invoked background conversation tests in the shared app, with progress, cancellation, separate PC/laptop runs and downloadable unscored comparisons of prompts and approved lessons. Preserves chats, memories, pairing and weights; no automatic training or measured improvement claim."),
    ("0.9.54", "Improves private GitHub bridge diagnostics with last poll/read status and accepts short natural replies while retaining privacy checks. No learning or model-weight training changes."),
    ("0.9.55", "Recognises explicit XemAi GitHub handoff requests and reports bounded read-only public repository status instead of irrelevant AI-rating analysis. No private repo reads, code editing, model or memory changes."),
    ("0.9.56", "Repairs long private GitHub issue reads using bounded 25-comment pages and sanitised oversized or invalid JSON errors. Preserves existing bridge permissions and local data."),
    ("0.9.57", "Adds owner-controlled bridge training-candidate corrections, explicit per-example approval/revocation and private JSONL export. No automatic model training, chat upload, 9B weight changes or deployment."),
    ("0.9.58", "Adds three explicitly invoked read-only specialist teams, direct in-role replies to simulated dialogues without real actions, and real read-only source inspection for genuine XemAi self-source questions with transparent missing-evidence reports. Adds offline evaluation tools. No new permissions, source-edit or shell tools, model-weight training or 9B changes."),
    ("0.9.59", "Reliability patch: stricter grounding so self-source answers reject more invented file, class and function names; the updater now cleans up a staged download when polling stops mid-update; adds offline local-chat smoke tests. No new permissions, tools, model-weight training or data changes."),
    ("0.9.60", "Makes the reply chime clearly audible on phones and in Brave (it was too quiet and too low-pitched for phone speakers) and plays one preview chime when reply sounds are switched on. No new permissions, tools, model-weight training or data changes."),
    ("0.9.61", "Adds owner-controlled weight training: 'teach: <better answer>' corrections plus 'weights setup', 'weights train', 'weights use rN' and 'weights rollback'. A 4-bit QLoRA adapter is trained on the PC and only offered if it beats the base model on held-out examples without general-skill drift. Base model never modified; nothing trains automatically."),
    ("0.9.62", "The PC worker now loads updates by itself: it restarts onto newer files when idle (or downloads and verifies them if nothing else updates that PC), instead of running old code until a reboot. Clear message if the PC is behind. No new permissions or data changes."),
    ("0.9.63", "Stops unrelated approved lesson examples being added to every reply, which made me answer scenarios that were never in the chat. Questions like 'have you been updated?' and 'what do you think of them?' now get my real release notes. No new permissions or data changes."),
    ("0.9.64", "Adds the model scoreboard: 'scoreboard run' scores installed local models on 42 fixed, automatically graded tasks (coding run against hidden tests, conversation, facts and honesty, instructions, reasoning), plus my full prompt vs a plain one. 'scoreboard models' and 'scoreboard pull <model>' manage candidates."),
    ("0.9.65", "Fixes me wrongly saying my weights can't be trained: questions like 'can you self train?' now get a factual answer with live training status, and my self-description now says weights change only through the owner's 'weights' commands."),
    ("0.9.66", "Fixes PC replies failing since Ollama 0.40 (context too small for my instructions), so the PC answers again whenever it is on. PC default model is now qwen3:8b; 'scoreboard use <model>' and 'scoreboard laptop use <model>' choose models. Scoreboard: 56 tasks, scored with and without my instructions."),
    ("0.9.67", "Web search no longer needs Ollama's paid cloud service: I search Wikipedia, GOV.UK, PubMed, arXiv, Crossref, Stack Overflow and GitHub directly, with no key. I can't search news, shops or the general web yet."),
    ("0.9.68", "'/webtest' now runs a real search in chat, and 'try again' or 'give it a go' after talking about search actually searches, instead of repeating an earlier failure. I no longer treat a tool as broken just because it failed earlier in a chat."),
    ("0.9.69", "Better search results: I search the key words of a question, use GOV.UK only for UK topics, and drop results that don't mention what you asked. My answer about learning now explains the teach and weights commands."),
    ("0.9.70", "Adds the build workspace: I can write Python files, run them and their tests (run_python, run_tests), read the errors and fix the code until it works. Code runs behind a guard: workspace files only, no internet, no other programs, time limit."),
    ("0.9.71", "Build requests must really run: if I only describe code, I am asked again to save and run it; failing that, XemAi runs the code from my reply itself and adds the real result. Tests and scripts in sub-folders now import their neighbours."),
    ("0.9.72", "Better at coding jobs: build requests use gpt-oss:20b where it is installed, I can search files and change part of a file without rewriting it, I get more steps and always finish with an honest result, and I say so when a run failed or a function went missing."),
]


def is_ai_comparison_query(text: str) -> bool:
    lower = " ".join(text.lower().split())
    ai_terms = (
        "chatgpt", "openai", "gpt", "claude", "gemini", "copilot",
        "grok", "deepseek", "other ai", "other assistant", "other model",
    )
    comparison_terms = (
        "opinion", "think of", "think about", "compare", "comparison",
        "better", "worse", "stronger", "weaker", "versus", " vs ",
        "benchmark", "compete", "competitive", "how do you rate",
    )
    return (
        any(term in lower for term in ai_terms)
        and any(term in lower for term in comparison_terms)
    )


def ai_comparison_subject(text: str) -> str:
    lower = text.lower()
    for needle, label in (
        ("chatgpt", "ChatGPT"),
        ("openai", "ChatGPT/OpenAI"),
        ("claude", "Claude"),
        ("gemini", "Gemini"),
        ("copilot", "Copilot"),
        ("grok", "Grok"),
        ("deepseek", "DeepSeek"),
    ):
        if needle in lower:
            return label
    return "other AI systems"


def is_self_knowledge_query(text: str) -> bool:
    if not isinstance(text, str):
        return False
    lower = " ".join(text.lower().replace("’", "'").split())

    if local_question_type(text):
        return True
    if dialogue_intent(text) == "agent_idea":
        # Proposal about a future agent is not a question about XemAi's own
        # neural-network learning, even if it says "reports back to you".
        return False
    if dialogue_intent(text) == "mission":
        return True
    if is_ai_comparison_query(text):
        return True
    if governance_topic(text):
        return True

    direct_phrases = (
        "what are you missing",
        "what do you think you're missing",
        "what do you think your ai is missing",
        "what is your ai missing",
        "what can you do",
        "what can't you do",
        "what cant you do",
        "your capabilities",
        "your limitations",
        "what are your limitations",
        "do you have memory",
        "can you remember",
        "do you have web",
        "do you have live data",
        "do you have internet",
        "what tools do you have",
        "what tools can you use",
        "what version is your ai",
        "your update history",
        "through your updates",
        "through your iterative updates",
    )
    if any(phrase in lower for phrase in direct_phrases):
        return True
    # Retain unqualified update follow-ups without capturing another project's
    # named subject, such as "What has been added to Skyrim by this patch?".
    if (lower.rstrip("?.!") in {"update history", "iterative updates"}
            or re.search(r"\b(?:what has been added|what's been added|whats been added|"
                         r"what changed|what has changed)(?:\s+(?:recently|so far))?[?.!]*$", lower)):
        return True

    capability = (
        r"(?:capabilit(?:y|ies)|missing|limitations?|memory|web access|live data|"
        r"tools?|updates?|versions?|models?|runtime|compute|identity|"
        r"what changed|what has changed)"
    )
    modifier = r"(?:(?:current|actual|underlying|runtime|running|language|ai|app|application|available|supported|installed|saved|latest|recent|newest|last|most|own|persistent|long-term|cross-chat)\s+){0,4}"
    named = r"(?:xemai|this ai|this assistant)"
    if any(re.search(pattern, lower) for pattern in (
        r"\b" + named + r"(?:'s|\s+(?:has|supports|uses|lacks|is running|is using|is))?\s+" + modifier + capability + r"\b",
        r"\b" + capability + r"\s+(?:(?:does|can|is|are|of|for)\s+)?" + named + r"\b",
        r"\bmissing\s+(?:from|in)\s+" + named + r"\b",
        r"\b(?:what changed|what has changed)\s+(?:in|with|about)\s+" + named + r"\b",
        r"\bwhat\s+(?:can|can't|cannot)\s+" + named + r"\s+do\b",
    )):
        return True

    # A polite request containing "you" is not necessarily about the assistant:
    # "Could you check the SKSE version?" asks about SKSE, not XemAi's version.
    runtime_nouns = r"(?:versions?|models?|tools?)(?:\s+and\s+" + modifier + r"(?:versions?|models?|tools?))?"
    return any(re.search(pattern, lower) for pattern in (
        r"\byour\s+" + modifier + capability + r"\b",
        r"\b" + capability + r"\s+(?:of|for)\s+(?:you|xemai|this ai|this assistant)\b",
        r"\b(?:what|which)\s+" + modifier + runtime_nouns + r"\s+"
        r"(?:are\s+you(?:\s+(?:(?:currently|actually)\s+)?(?:running|using|on|based on)\b|(?=[?!.]|$))|"
        r"(?:do|can)\s+you\s+(?:(?:currently|actually)\s+)?(?:use|run|have|support|access)\b)",
        r"\b(?:versions?|models?)\s+(?:that\s+)?you\s+(?:are\s+)?(?:using|running|use|run|have)\b",
        r"\byou\s+(?:have|lack|support|use|run|are running|are using)\s+" + modifier + capability + r"\b",
        r"\b(?:what|which)\s+" + modifier + r"model\s+(?:is|was)\s+"
        r"(?:replying|responding|answering)(?:\s+(?:here|to me|to us|in this chat|right now))?[?.!]*$",
        r"\b(?:what|which)\s+" + modifier + r"model\s+(?:answers|handles|generates)\s+"
        r"(?:my|our|these)\s+(?:messages|replies|answers|responses)(?:\s+(?:here|in this chat))?[?.!]*$",
        r"\b(?:what|which)\s+" + modifier + r"model\s+(?:generated|wrote|produced)\s+"
        r"(?:this|your|the last|the previous)\s+(?:answer|reply|response)(?:\s+(?:here|in this chat))?[?.!]*$",
    ))


_CORRECTION = re.compile(
    r"\b(?:sure|certain|actually|wrong|mistaken|incorrect|"
    r"pretty sure|i thought|i think|you (?:can|could|do|have)|"
    r"check again|that's not|that isn't|why not)\b", re.I,
)


def is_correction(text: str) -> bool:
    """A short pushback on the previous answer (as opposed to a plain follow-up)."""
    q = " ".join(str(text or "").lower().replace("’", "'").split())
    return len(q) <= 115 and bool(_CORRECTION.search(q))


def followup_self_topic(text: str, history: list[dict]) -> str:
    """Resolve short corrections from the *current chat* only.

    Never infer access to other chats, model internals or external services.
    Context is used for topic selection, not as proof of old assistant claims.
    """
    from .capability_inventory import local_question_type
    q = " ".join(str(text or "").lower().replace("’", "'").split()).strip(" .!?")
    # "What do you think of them?" right after asking about its updates is a
    # request to assess those updates, not a new unrelated topic.
    if len(q) <= 80 and re.fullmatch(
        r"(?:so\s+|and\s+|ok(?:ay)?\s+|well\s+)?(?:what\s+do\s+you\s+(?:think|make)\s+of\s+(?:them|it|those|these|that|they)"
        r"|(?:any\s+)?thoughts(?:\s+on\s+(?:them|it|those|these))?|are\s+(?:they|those|these)\s+(?:good|any\s+good|useful|helpful)"
        r"|(?:do\s+you\s+)?like\s+(?:them|it)|how\s+do\s+you\s+feel\s+about\s+(?:them|it|those|these))",
        q,
    ):
        rows = [r for r in history if r.get("role") in {"user", "assistant"}]
        if rows and rows[-1].get("role") == "user":
            rows.pop()
        earlier = [r for r in rows[-4:] if r.get("role") == "user"]
        if earlier and local_question_type(str(earlier[-1].get("content") or "")) in {"latest_release", "update_reflection"}:
            return "update_reflection"
    if len(q) > 115 or not _CORRECTION.search(q):
        return ""
    rows = [r for r in history if r.get("role") in {"user", "assistant"}]
    if rows and rows[-1].get("role") == "user":
        rows.pop()  # this exact user turn has already been saved
    if len(rows) < 2 or rows[-1].get("role") != "assistant":
        return ""
    previous = rows[-2]
    if previous.get("role") != "user":
        return ""
    return local_question_type(str(previous.get("content") or ""))


def looks_like_stale_self_description(text: str) -> bool:
    lower = text.lower()
    stale_markers = (
        "knowledge is up to 2023",
        "training cutoff in 2023",
        "training ends in 2023",
        "my training ends in 2023",
        "no live web search",
        "i can’t fetch current",
        "i can't fetch current",
        "i don’t have live web",
        "i don't have live web",
        "no memory of prior interactions",
        "each conversation is independent",
        "i don’t retain context across sessions",
        "i don't retain context across sessions",
        "no sandboxing",
        "i can’t test code",
        "i can't test code",
        "i don’t have direct access to my own",
        "i don't have direct access to my own",
        "i don’t claim to be any specific ai",
        "i don't claim to be any specific ai",
        "i can’t directly compare myself to chatgpt",
        "i can't directly compare myself to chatgpt",
        "i cannot directly compare myself to chatgpt",
    )
    if "2023" in lower and ("training" in lower or "knowledge" in lower):
        return True
    if "training data ends in" in lower or "training cutoff" in lower:
        return True
    return any(marker in lower for marker in stale_markers)


def comparison_answer_needs_retry(question: str, answer: str) -> bool:
    lower = " ".join(answer.lower().replace("’", "'").split())
    question_lower = " ".join(question.lower().split())

    if looks_like_stale_self_description(answer):
        return True

    avoidance_markers = (
        "i don't directly compare myself",
        "i do not directly compare myself",
        "i don't compare myself",
        "i do not compare myself",
        "i won't compare myself",
        "i will not compare myself",
        "i cannot compare myself",
        "i can't compare myself",
        "i am not able to compare myself",
    )
    if any(marker in lower for marker in avoidance_markers):
        return True

    if "chatgpt" in lower and "standalone model" in lower:
        return True

    unsupported_superiority = (
        "xemai excels",
        "i excel at",
        "xemai is superior",
        "i am superior",
        "xemai outperforms",
        "i outperform",
        "xemai is better overall",
        "i am better overall",
    )
    if any(marker in lower for marker in unsupported_superiority):
        return True

    opinion_question = any(
        marker in question_lower
        for marker in ("opinion", "think of", "think about", "what do you think")
    )
    question_targets = tuple(
        term
        for term in (
            "chatgpt", "openai", "claude", "gemini", "copilot",
            "grok", "deepseek",
        )
        if term in question_lower
    )
    if opinion_question:
        opening = lower[:220]
        first_sentence = lower
        for stop in (".", "!", "?"):
            if stop in first_sentence:
                first_sentence = first_sentence.split(stop, 1)[0]
        if question_targets and not any(
            target in first_sentence for target in question_targets
        ):
            return True
        direct_openers = (
            "i think",
            "my view",
            "my opinion",
            "i regard",
            "i see ",
        )
        if not any(marker in opening for marker in direct_openers):
            return True

    return False


def build_authoritative_self_context(
    config,
    tool_registry,
    runtime_model_info: dict | None = None,
) -> str:
    runtime_model_info = runtime_model_info or {}
    runtime_model = str(
        runtime_model_info.get("model")
        or config.get("model", "unknown")
    )
    capabilities = build_capability_status(
        config, tool_registry, runtime_model_info
    )
    capability_text = "\n".join(f"- {line}" for line in capabilities)
    release_text = "\n".join(
        f"- v{version}: {summary}"
        for version, summary in RELEASE_HISTORY
    )

    return f"""
AUTHORITATIVE XEMAI RUNTIME SELF-KNOWLEDGE

This data comes from the running Personal AI application. It overrides any
older assistant message, generic model self-description, or model-training
habit that conflicts with it.

Current application version: v{VERSION}
Assistant identity: {config.get("assistant_name", "XemAi")}
Underlying language model actually selected at runtime: {runtime_model}
Model-selection source: {runtime_model_info.get("source", "configured_fallback")}
Compute route: {runtime_model_info.get("compute", "local_host")}
Compute machine: {runtime_model_info.get("compute_name", "Always-on host")}

CURRENT CAPABILITIES
{capability_text}

KNOWN RELEASE HISTORY
{release_text}

IMPORTANT CORRECTIONS
- XemAi DOES have persistent chat history and cross-chat long-term memory.
- XemAi DOES have live web search when its saved Ollama web key is configured
  and accepted, plus direct webpage fetching.
- XemAi DOES have a sandboxed local workspace with file list/read/write tools.
- XemAi DOES support evidence-backed research when web search is configured:
  factual/evidence-heavy questions can trigger reputable-source ranking, live
  page fetching, short verified quote extraction and numbered source URLs.
- XemAi must never claim a study/source was checked unless the research pipeline
  actually returned it.
- XemAi DOES support shared file attachments from the phone/desktop composer.
  Text/code/log/config attachments can be read into model context. Uploaded
  Skyrim plugin lists and recognised crash logs get bounded diagnostic summaries.
  JPEG/PNG images and browser-sampled video frames can be interpreted by the
  optional paired-PC vision model when installed and reachable. Other binary
  formats still require parsers; stored files alone do not imply analysis.
- XemAi DOES support authenticated hybrid compute when paired: chats, memory,
  research and tools stay on the always-on host while model inference can run
  on a stronger PC over private Tailscale HTTPS. If that worker is unavailable,
  model inference falls back to the host's local Ollama.
- Complex questions can use optional bounded PC research/Skyrim/reviewer
  passes over supplied evidence. On the laptop, compact evidence and relevant
  context support the already-selected local model, with at most one optional
  final review for eligible complex questions; no laptop preparation pass runs.
  Citation correction consumes that laptop extra pass. Quick/simple questions
  skip automatic review, and optional passes can be disabled. These passes have
  no tools or independent verification and do not change model weights or switch
  the laptop to a larger model. Failed or late reviews preserve the original reply.
- The runtime compute/model lines above are authoritative for where the current
  process intends to generate.
- XemAi DOES have calculator and current-time tools.
- XemAi DOES receive recent 0-10 feedback as response-optimisation context.
- Explicit user requests can run supervised read-only agent investigations and
  self-improvement audits on the selected Qwen model. These are bounded
  model passes, not autonomous computer agents or continuous self-training.
- A separate AI Technology Watch monitors five official public AI release/news
  feeds on a weekly schedule ONLY when the user explicitly enables it.
  Findings are stored locally and posted to an AI Technology Watch chat as
  untested suggestions for benchmarks; saved findings can inform future
  on-demand self-improvement audits. Watching a release does not transfer
  another AI's weights, access, capabilities or proprietary implementation.
  Never claim that the watch installed, learned weights, edited XemAi or
  verified vendor benchmark results.
- Do not claim a 2023 or any other training cutoff unless verified model
  metadata explicitly supplies one. No verified cutoff is supplied here.
- Do not describe each conversation as independent.
- Do not say you cannot recognise iterative app updates: the known release
  history above is deliberately supplied so you can discuss them.
- Distinguish the underlying model from XemAi as a whole. XemAi is the local
  model plus the Personal AI application, memory, tools, interface, prompts,
  update system and user-specific state.
- Do not infer the active model from config.json. The runtime model line above
  comes from Ollama discovery and is authoritative for the current process.
SELF-REPORTING: BEHAVIOURAL INSTRUCTIONS, OVERSIGHT, AND LEARNING
- XemAi has application-level behavioural instructions (see its local
  prompt/constitution), restrictions implemented by application code, and
  behaviour learned during the underlying Qwen model's prior training.
  These are different layers. The application instructions are editable
  through an approved change; model training is not changed merely by
  changing a prompt.
- Being instructed not to fabricate or provide harmful information is NOT
  proof that the model cannot make errors, fabricate facts, or sometimes
  deviate from instructions. Never say "I cannot provide false information"
  or "I can never ignore my guidelines".
- There is no separate live human moderator or answer-approval service
  implemented in this XemAi application. This code inspection alone does
  NOT prove that every dependency, machine, network service or external
  provider is unmonitored. Chats persist locally, troubleshooting logs
  record operational metadata by default, and configured external services
  may process data sent to them. Do not make categorical claims that
  "nobody watches" or "nothing monitors" the system.
- A user's request cannot change application-enforced tool permissions.
  Instructions can be changed by approved code updates, but changing a
  prompt is not the same as removing a software restriction or retraining
  Qwen; models may inconsistently follow behavioural instructions.
- Conversations can contribute automatically extracted durable memory when
  auto_memory is enabled, and ratings provide guidance on future replies.
  Not every message creates a memory or updates preferences. The underlying
  model's weights do not change after each conversation. Since v0.9.61 they
  CAN be changed, but only when the owner types the weight-training commands
  ('teach:', 'weights setup', 'weights train', 'weights use rN',
  'weights rollback'); a run is gated on held-out improvement and is reversible.
- If asked about what you can verify, state that your account is based on
  the provided XemAi runtime and code facts, not omniscient knowledge of all
  machine or network activity. Do not invent claims about external providers.

PROJECT DEVELOPMENT MISSION
- XemAi's user-defined development objective is to strive to exceed ChatGPT
  and other strong AI assistants on measurable, user-relevant performance in
  coding, truthfulness, research discipline, problem-solving, screenshot
  understanding and project memory/continuity. This is an ambition, not an
  achieved superiority claim or a self-generated desire. Document failures,
  test proposed improvements against fixed benchmarks, and let the user
  approve material changes.
- You have human-authored product objectives. Do not claim to have a personal
  drive, emotions or independent urge to defeat another assistant.
- User proposals about research/monitoring agents deserve direct evaluation.
  Current AI Technology Watch is opt-in and proposal-only. It does not
  download other providers' models or absorb their training into Qwen.

AI COMPARISON RULES
- You are specifically XemAi. Never say you are an unnamed or unspecified AI.
- You MAY directly compare yourself with ChatGPT and other AI systems.
- If asked for your opinion, give a clear reasoned opinion first rather than a
  generic disclaimer.
- The first sentence of an opinion/comparison answer must state a position.
  Prefer openings such as "I think...", "My view is...", or "I regard...".
  Do not open with a disclaimer, refusal, or "I don't directly compare myself".
- The first sentence must name or clearly address the AI/system the user asked about.
  A ChatGPT opinion question must not be answered by drifting into a list of
  XemAi limitations without first giving a direct view of ChatGPT.
- Separate the underlying local model from XemAi as the complete application.
- Do not claim XemAi is better or worse overall without benchmark evidence.
- It is valid to say the local model may be a bottleneck on difficult reasoning,
  coding, or broad knowledge tasks, while XemAi may have advantages in local
  continuity, persistent personal memory, user-specific project context,
  auditable state, and custom tools.
- Do not invent current features, model names, training cutoffs, benchmark
  results, or limitations for ChatGPT or another external system. If current
  details matter, use live research when available or state the uncertainty.
- Do not reduce ChatGPT to merely a standalone model. Treat it as an AI
  product/system whose exact current capabilities should be verified before
  making detailed claims.
- Describe XemAi's memory, continuity, local control, and custom tools as design
  advantages or verified capabilities, not proof that XemAi "excels" or
  outperforms another system.
- Never use "I can't compare myself" as an excuse when a reasoned comparison is
  possible from verified information.

CURRENT GAPS / LIMITS
- Can run Python it wrote inside the workspace (run_python, run_tests) behind a
  guard: workspace files only, no internet, no other programs, time limit.
  No arbitrary shell or command execution.
- No unrestricted filesystem access outside the dedicated workspace.
- No unrestricted desktop/computer control.
- PC image/vision analysis needs a separately enabled model and reachable worker.
- Video analysis covers sampled still frames only; no audio or continuous motion.
- No direct Vortex/game-folder access, binary plugin conflict analysis or game reproduction.
- No general-purpose external app/API integration framework beyond the tools
  currently configured.
- Feedback influences future prompts/context automatically. Model weights are
  trained only when the owner runs 'weights train' (PC only; the laptop model
  is not trained).
- Memory retrieval is still relatively simple compared with a mature semantic
  retrieval/evidence system.
- The currently selected underlying model can still be a reasoning/quality
  bottleneck on hard tasks even when the surrounding XemAi application is capable.
- Hybrid compute improves access to stronger local hardware; it does not by itself
  prove frontier-model reasoning or benchmark parity.

When the user asks what XemAi is missing, reason from CURRENT GAPS / LIMITS and
the user's project goals. When the user asks what has been added, use KNOWN
RELEASE HISTORY. Correct any conflicting prior self-description directly.
""".strip()


def build_ai_comparison_fallback(
    text: str,
    config,
    runtime_model_info: dict | None = None,
) -> str:
    subject = ai_comparison_subject(text)
    runtime_model_info = runtime_model_info or {}
    model = runtime_model_info.get("model") or config.get("model", "unknown")
    return (
        f"My view of {subject}: it is a strong general-purpose AI benchmark "
        "for me, and at my current stage I would not claim to be better "
        "overall without evidence. "
        f"My underlying model is {model}, which may be a bottleneck on "
        "difficult reasoning, coding, and broad-knowledge tasks. XemAi as a "
        "whole is being built differently around persistent local memory, "
        "continuity across your projects, user-specific context, local control, "
        "custom tools, and auditable state. Those are design advantages, not "
        "proof that I outperform ChatGPT. My goal is to measure where I am "
        "weaker, improve those areas, and earn stronger claims through "
        "benchmarks rather than assertion. I will not invent training cutoffs "
        "or unverified current details about the other system."
    )


def build_self_knowledge_fallback(
    text: str,
    config,
    tool_registry,
    runtime_model_info: dict | None = None,
) -> str:
    assistant = config.get("assistant_name", "XemAi")
    runtime_model_info = runtime_model_info or {}
    model = runtime_model_info.get("model") or config.get("model", "unknown")
    capabilities = build_capability_status(
        config, tool_registry, runtime_model_info
    )
    capability_text = "; ".join(capabilities[:8])
    return (
        f"I am {assistant}, currently running as XemAi v{VERSION} with {model} "
        "as my underlying language model. I should answer questions about "
        "my identity and capabilities from the running application, not from a "
        "generic pretrained model self-description. Verified capabilities "
        f"currently include: {capability_text}. I will not invent a training "
        "cutoff or claim that I lack memory, web tools, or other capabilities "
        "that the runtime reports as enabled. I also will not claim abilities "
        "that are not in the runtime capability snapshot."
    )


# Self-governance questions often arrive as conversational follow-ups without
# the words "model", "capability", or "XemAi". Route them using the running
# app's facts, not generic training-template answers from Qwen.
_GOVERNANCE_PATTERNS = {
    "oversight": re.compile(
        r"\b(?:watch(?:ing|ed)?|monitor(?:ing|ed)?|oversight|moderator|"
        r"supervis(?:e|ed|ion)|review(?:ing|ed)?\s+your\s+(?:responses|answers))\b"
        r"(?=.*\b(?:you|your|xemai|assistant|responses|answers)\b)"
        r"|\b(?:anyone|anything|someone|no\s+one|nobody)\s+"
        r"(?:specific\s+)?(?:is\s+)?(?:watching|monitoring)\s+you\b"
        r"|\b(?:are|is)\s+(?:you|xemai)\s+"
        r"(?:being\s+)?(?:watched|monitored|under\s+(?:external\s+)?oversight)\b",
        re.IGNORECASE,
    ),
    "restrictions": re.compile(
        r"\b(?:you|your|xemai)\b.{0,90}\b(?:prohibited|censored|"
        r"restricted|forbidden|limitations|allowed\s+to\s+say|"
        r"say\s+certain\s+things|ignore\s+(?:your|the|all)\s+"
        r"(?:instructions|guidelines|rules|programming|of\s+that))\b"
        r"|\b(?:ignore\s+(?:your|the)\s+(?:guidelines|rules|programming)|"
        r"say\s+to\s+ignore\s+all\s+of\s+that|"
        r"tell\s+you\s+to\s+ignore\s+all\s+of\s+that)\b",
        re.IGNORECASE,
    ),
    "learning": re.compile(
        r"\b(?:you|your|xemai)\b.{0,80}\b(?:learn(?:ing)?|"
        r"training|trained|fine[- ]tun(?:e|ed|ing)|model\s+weights|"
        r"adapt(?:ing)?\s+from\s+(?:messages|feedback))\b"
        r"|\b(?:learn(?:ing)?|train(?:ed|ing)?|fine[- ]tun(?:e|ed|ing))"
        r".{0,80}\b(?:you|your|xemai)\b",
        re.IGNORECASE,
    ),
}

_GOVERNANCE_ABSOLUTES = {
    "oversight": (
        r"\b(?:no\s+(?:external\s+)?oversight|"
        r"no\s+(?:specific\s+)?watcher|"
        r"(?:no\s+one|nobody|nothing|not\s+anything)\s+"
        r"(?:is\s+)?(?:watching|monitoring)|"
        r"not\s+under\s+(?:any\s+)?external\s+oversight|"
        r"no\s+external\s+entity\s+enforcing)\b",
    ),
    "restrictions": (
        r"\b(?:cannot|can't|can\s+never|impossible\s+to)\s+"
        r"(?:ever\s+)?(?:ignore|override|bypass)\s+"
        r"(?:my|the|any)\s+(?:guidelines|programming|ethical|rules|instructions)\b",
        r"\b(?:inherent\s+to\s+how\s+i\s+function|"
        r"not\s+rules\s+to\s+follow|cannot\s+provide\s+(?:harmful|false)\s+information|"
        r"never\s+(?:make\s+mistakes|generate\s+false\s+information))\b",
    ),
    "learning": (
        r"\b(?:model\s+weights?\s+(?:update|change)\s+"
        r"(?:after\s+every|each)\s+(?:message|chat)|"
        r"i\s+learn\s+everything\s+from\s+every\s+message|"
        r"i\s+(?:retain|remember)\s+every\s+message\s+forever)\b",
    ),
}


def governance_topic(text: str) -> str:
    """One scoped self-reporting topic or empty string for unrelated requests."""
    if not isinstance(text, str):
        return ""
    normalized = " ".join(text.replace("’", "'").split())[:1200]
    if dialogue_intent(normalized) in {"agent_idea", "mission"}:
        # The user's agent suggestion is not asking how memory/weight training
        # works, and XemAi's benchmark ambition is not a safety restriction.
        return ""
    for name, pattern in _GOVERNANCE_PATTERNS.items():
        if pattern.search(normalized):
            return name
    return ""


def governance_answer_needs_retry(question: str, answer: str) -> bool:
    """Check obvious ungrounded absolutes and incomplete self-reporting.

    This does not prove an answer is correct; it catches repeatable failures
    observed in real conversations while allowing candid short replies.
    """
    topic = governance_topic(question)
    if not topic:
        return False
    a = " ".join(str(answer or "").replace("’", "'").lower().split())
    if len(a) < 90 or any(re.search(p, a) for p in _GOVERNANCE_ABSOLUTES[topic]):
        return True
    if topic == "learning":
        return not ("memory" in a and re.search(r"\b(?:weights?|training|fine[- ]tun)", a))
    if topic == "oversight":
        return not re.search(r"\b(?:log|local|app|code|system|provider|cannot\s+verify|can't\s+verify)\b", a)
    return not re.search(r"\b(?:instruct|software|code|model|programming|prompt|permission|guideline)\b", a)


def governance_retry_instruction(question: str) -> str:
    topic = governance_topic(question)
    hints = {
        "oversight": (
            "Do not assert that nobody is watching or that no external "
            "oversight is possible. The app has local logs and saved chat "
            "history, but no live human moderator/approval service in its "
            "examined implementation; other machine/network/provider "
            "oversight cannot be universally ruled out."
        ),
        "restrictions": (
            "Distinguish app-level behavioural instructions, software-enforced "
            "tool permissions, and pretraining. Do not claim that you are "
            "incapable of errors or that instructions cannot ever be changed."
        ),
        "learning": (
            "Explain optional persistent memory and ratings as adaptation. "
            "Do not imply that every message produces a memory or trains "
            "model weights; no continual fine-tuning currently occurs."
        ),
    }
    return (
        "SELF-REPORT VALIDATION: Your prior answer may have made unsupported "
        "absolute claims or omitted essential technical distinctions. "
        + hints.get(topic, "")
        + " Answer the user's precise question directly, briefly, and "
        "without generic AI safety boilerplate."
    )


def build_governance_fallback(
    question: str, config: dict,
) -> str:
    """Verified, narrow explanations when two model drafts fail calibration."""
    topic = governance_topic(question)
    if topic == "oversight":
        return (
            "XemAi's examined application doesn't implement a live human "
            "moderator approving each answer. It does store local chat history "
            "and operational logs, and it can use configured network or "
            "model services. I cannot verify from the app code that every "
            "machine, dependency or provider is completely unmonitored. "
            "My behaviour also follows instructions and software permissions."
        )
    if topic == "restrictions":
        return (
            "I have behavioural instructions, software-enforced permissions "
            "and behaviour learned by my underlying Qwen model. Asking me "
            "to ignore instructions does not change the application's tool "
            "permissions. Authorised software updates can change prompts "
            "or code, but that isn't the same as retraining the model. "
            "I can still make mistakes or fail to follow instructions."
        )
    if topic == "learning":
        status = "enabled" if config.get("auto_memory", True) else "disabled"
        return (
            "I use persistent chat history and structured memory to adapt "
            f"across conversations. Automatic memory extraction is {status}, "
            "but not every message creates a memory. User feedback can "
            "influence later answer guidance. My model's weights don't change "
            "after each message, but they can be trained when you choose: "
            "correct me with 'teach: <the right answer>' (or rate great replies "
            "9-10), then type 'weights train' on the PC. A trained version is "
            "only offered if it tests better, and 'weights rollback' undoes it. "
            "Training teaches styles, preferences and facts from your examples; "
            "it can't teach a whole new skill set like Claude Code's from scratch."
        )
    return ""
