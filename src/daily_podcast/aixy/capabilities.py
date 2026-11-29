"""What the pipeline may use, discovered from Aixy at runtime.

No provider or action is named here. The pipeline describes the capability it needs (reading a
web page, generating speech, listing voices) and Aixy's discovery picks whichever connected
provider serves it, so a connector can be swapped — or go down and be replaced — in Aixy without
touching this code. The agent still discovers actions itself; these helpers only scope what it
is allowed to run.
"""

from __future__ import annotations

import logging

from daily_podcast.aixy.mcp import Action, AixyToolError, AixyTools

log = logging.getLogger(__name__)

#: Aixy's discovery is a semantic search over action descriptions, so queries are in English.
WEB_QUERY = "read the readable content of a web page given its URL, and search the web"
WEB_CATEGORY = "web_search"

#: Browser automation acts on the page and is metered. The researcher only reads.
INTERACTIVE = ("automation", "browser", "click", "login", "screenshot")


def is_interactive(name: str) -> bool:
    lowered = name.lower()
    return any(marker in lowered for marker in INTERACTIVE)


async def web_actions(tools: AixyTools, *, limit: int = 10) -> list[Action]:
    """Every action Aixy offers for the web, whatever provider serves it."""
    return await tools.search(WEB_QUERY, category=WEB_CATEGORY, limit=limit)


async def web_providers(tools: AixyTools, *, limit: int = 10) -> frozenset[str]:
    """The providers that can read the web for this account, as Aixy reports them."""
    actions = await web_actions(tools, limit=limit)
    return frozenset(a.provider for a in actions if a.provider and not is_interactive(a.name))


async def resolve_action(
    tools: AixyTools,
    *,
    query: str,
    provider: str | None = None,
    fallback_queries: tuple[str, ...] = (),
    intent: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
) -> Action:
    """The action Aixy chooses for a capability, with no tool name assumed.

    Aixy's semantic search is the contract: the best-matching connected action for the query,
    optionally pinned to one provider. ``intent`` keeps only actions whose name or description
    mentions the capability (e.g. "speech"), and ``exclude`` drops adjacent-but-different ones
    (e.g. "transcribe") — capability words, never tool names. ``fallback_queries`` cover the
    catalog index drifting or returning unrelated neighbours for a phrasing.
    """
    for search_query in (query, *fallback_queries):
        for action in await tools.search(search_query, provider=provider, limit=5):
            if provider is not None and action.provider.lower() != provider.lower():
                continue
            # Names use underscores ("generate_speech"); intent phrases use spaces.
            raw = f"{action.name} {action.description}".lower()
            haystack = raw.replace("_", " ").replace("-", " ")
            if intent and not any(word in haystack for word in intent):
                continue
            if any(word in haystack for word in exclude):
                continue
            log.info("Using the discovered action %s for %r", action.name, search_query)
            return action
    queries = ", ".join(repr(q) for q in (query, *fallback_queries))
    raise AixyToolError(
        f"Aixy exposes no action for {queries}"
        + (f" from {provider}" if provider else "")
        + ". The provider may be unavailable right now, or none is connected: check Aixy."
    )
