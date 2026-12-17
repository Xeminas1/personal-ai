"""Use a stronger coding model for build requests, and only for build requests.

Owner-approved 2026-12-17 after a blind-marked coding test on the owner's PC:
the same XemAi passed 7 of 20 jobs with qwen3:8b and 12 of 20 with gpt-oss:20b.
Everyday chat, memory and reviews stay on the everyday model.

Nothing is ever downloaded here. If the coding model isn't installed where the
answer is being generated, the build simply uses the everyday model as before.
'coding_model' in config.json: "auto" (default), an installed model's name, or "off".
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterable

PREFERENCE = ("gpt-oss:20b",)
# Reading and fixing files needs more room than chat. 32k with gpt-oss:20b was
# measured at 100% on the owner's 16 GB GPU.
CONTEXT_TOKENS = 32768


def _key(name: Any) -> str:
    return str(name or "").strip().lower().removesuffix(":latest")


def setting(config: dict[str, Any] | None) -> str:
    return str((config or {}).get("coding_model") or "auto").strip()


def choose(installed: Iterable[str], wanted: str = "auto") -> str:
    """The installed coding model to use, exactly as Ollama names it, or ''."""
    if _key(wanted) in {"off", "none", "false"}:
        return ""
    preferred = PREFERENCE if _key(wanted) == "auto" else (wanted,)
    names = [str(name) for name in installed]
    for choice in preferred:
        found = next((name for name in names if _key(name) == _key(choice)), "")
        if found:
            return found
    return ""


def _target(llm, config) -> tuple[Any, str]:
    """(client that will generate this answer, coding model to give it or '')."""
    wanted = setting(config)
    if getattr(llm, "is_hybrid", False) is True:
        route = getattr(llm, "route_info", None) or {}
        worker = getattr(llm, "worker_client", None)
        if worker is not None and getattr(llm, "active_client", None) is worker:
            # The PC reports its own coding model; older PCs report none.
            offered = route.get("coding_model")
            return worker, choose([offered], wanted) if isinstance(offered, str) and offered else ""
        client = getattr(llm, "local_client", None)
    else:
        client = llm
    inventory = getattr(client, "installed_models", None)
    if not callable(inventory):
        return client, ""
    names = [str(item.get("name") or item.get("model") or "") for item in inventory() if isinstance(item, dict)]
    return client, choose(names, wanted)


@contextmanager
def use(llm, config, logger=None):
    """Switch the answering client to the coding model for one build, then switch back.

    Yields the coding model's name, or '' when the everyday model is being used.
    """
    try:
        client, model = _target(llm, config)
    except Exception as e:
        if logger:
            logger.info("Coding model check failed; using the everyday model | error=%r", e)
        client, model = None, ""
    if not model or client is None or _key(getattr(client, "model", "")) == _key(model):
        yield ""
        return
    everyday, context = client.model, getattr(client, "context_tokens", None)
    client.model, client.context_tokens, client.fallback_model = model, CONTEXT_TOKENS, everyday
    if logger:
        logger.info("Build turn uses the coding model | model=%s everyday=%s", model, everyday)
    try:
        yield model
    finally:
        client.fallback_model = ""
        client.context_tokens = context
        if client.model == model:
            client.model = everyday
        if llm is not client:
            llm.model = getattr(getattr(llm, "active_client", None), "model", None) or everyday
