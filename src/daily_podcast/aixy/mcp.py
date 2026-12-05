"""Tools through the Aixy MCP gateway.

Aixy exposes every connected provider (TinyFish, ElevenLabs, …) behind one MCP endpoint and
four helpers: ``aixy_search_tools`` discovers actions, ``aixy_execute_tool`` runs them,
``aixy_connections`` lists accounts and ``aixy_connect`` returns a link to connect one.
Provider credentials never touch this code: they live in Aixy.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Self

import httpx2
from mcp import ClientSession, types
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

from daily_podcast import __version__
from daily_podcast.config import Settings
from daily_podcast.errors import PodcastError

SEARCH = "aixy_search_tools"
EXECUTE = "aixy_execute_tool"
CONNECTIONS = "aixy_connections"
SKILLS = "aixy_skills"
MAX_SKILL_DOCUMENT_BYTES = 100_000

_URL = re.compile(r"https?://[^\s\"'<>)\]]+")
_SCHEMA_KEYS = ("inputSchema", "input_schema")

# Discovery answers these while it refreshes the caller's catalog; retrying is the documented fix.
_TRANSIENT_DISCOVERY = ("capacity is busy", "awaiting authorized reconciliation", "scope changed")
# The gateway answers this when its worker pool for a connector cannot take the request: nothing
# ran, so an execute retry cannot repeat paid work. Any other execute failure may have started
# something billable, and stays unretried.
_REFUSED_EXECUTE = ("processing capacity is unavailable",)
# What a dropped connection, an unreachable gateway or an HTTP error looks like from the MCP client.
_TRANSPORT_ERRORS = (MCPError, httpx2.HTTPError, OSError, ExceptionGroup)
log = logging.getLogger(__name__)


class AixyToolError(PodcastError):
    """The MCP gateway failed a request (protocol error, auth, discovery unavailable…)."""

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


@dataclass(frozen=True)
class Action:
    """A provider action discovered through Aixy, e.g. ``tinyfish.fetch_content``."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] | None = None

    @property
    def provider(self) -> str:
        return self.name.split(".", 1)[0] if "." in self.name else ""


@dataclass(frozen=True)
class SkillDocument:
    """One bounded text document returned by ``aixy_skills``.

    The root response stores ``SKILL.md`` in ``instructions`` and lists its files. A reference
    document has a ``path`` and the file's UTF-8 text in ``content``. Skill text is never logged.
    """

    name: str
    version: str
    content: str
    path: str | None = None
    files: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return len(self.content.encode("utf-8"))


@dataclass
class ToolOutput:
    texts: list[str] = field(default_factory=list)
    blobs: list[tuple[str, bytes]] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    structured: Any = None
    is_error: bool = False

    @property
    def text(self) -> str:
        return "\n".join(self.texts)

    @classmethod
    def from_result(cls, result: types.CallToolResult) -> ToolOutput:
        out = cls(structured=result.structured_content, is_error=bool(result.is_error))
        for item in result.content:
            if isinstance(item, types.TextContent):
                out.texts.append(item.text)
            elif isinstance(item, types.AudioContent | types.ImageContent):
                out.blobs.append((item.mime_type, base64.b64decode(item.data)))
            elif isinstance(item, types.EmbeddedResource):
                resource = item.resource
                if isinstance(resource, types.BlobResourceContents):
                    mime = resource.mime_type or "application/octet-stream"
                    out.blobs.append((mime, base64.b64decode(resource.blob)))
                else:
                    out.texts.append(resource.text)
            elif isinstance(item, types.ResourceLink):
                out.links.append(str(item.uri))
        return out

    def urls(self) -> list[str]:
        """Every URL in the output, explicit links first, without duplicates."""
        found = list(self.links)
        haystacks = list(self.texts)
        if self.structured is not None:
            haystacks.append(json.dumps(self.structured))
        for text in haystacks:
            found.extend(url.rstrip(".,;") for url in _URL.findall(text))
        return list(dict.fromkeys(found))


def parse_actions(text: str) -> list[Action]:
    """Extract actions from an ``aixy_search_tools`` reply, whatever its exact JSON shape."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []

    found: dict[str, Action] = {}

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for value in node:
                walk(value)
            return
        if not isinstance(node, dict):
            return
        name = node.get("name")
        # A bare "provider.action" name is still an action: the catalog sometimes lists entries
        # with no description or schema, and discovery must not drop them (drifted indexes have
        # returned nothing but stubs).
        if isinstance(name, str) and (
            "description" in node or any(k in node for k in _SCHEMA_KEYS) or "." in name
        ):
            schema = next((node[k] for k in _SCHEMA_KEYS if isinstance(node.get(k), dict)), None)
            previous = found.get(name)
            if previous is None or (schema and not previous.input_schema):
                found[name] = Action(name, str(node.get("description") or ""), schema)
        for key, value in node.items():
            if key not in _SCHEMA_KEYS and isinstance(value, dict | list):
                walk(value)

    walk(data)
    return list(found.values())


def _describe(exc: BaseException) -> str:
    """One readable line for an exception, unwrapping the groups anyio raises."""
    while isinstance(exc, ExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return str(exc) or type(exc).__name__


def _is_transient(message: str, *, execute: bool = False) -> bool:
    """Is this failure safe to retry? Executions only retry outright refusals."""
    lowered = message.lower()
    if execute:
        return any(marker in lowered for marker in _REFUSED_EXECUTE)
    return any(marker in lowered for marker in _TRANSIENT_DISCOVERY)


class AixyTools:
    """One MCP session against Aixy, shared by every stage of a run."""

    #: Seconds to wait before each retry of a discovery call that failed transiently.
    retry_delays: tuple[float, ...] = (2, 5, 10, 20)

    #: Seconds to wait before retrying an execution the gateway refused outright. Short, because
    #: the refusal is usually a short saturation window on one connector.
    execute_retry_delays: tuple[float, ...] = (2, 5, 10)

    def __init__(self, settings: Settings, *, session: ClientSession | None = None) -> None:
        self._settings = settings
        self._session = session
        self._stack: AsyncExitStack | None = None
        self._described: dict[str, Action] = {}
        self.helpers: dict[str, types.Tool] = {}

    async def __aenter__(self) -> Self:
        if self._session is None:
            self._settings.require_tools()
            stack = AsyncExitStack()
            try:
                http = httpx2.AsyncClient(
                    headers={"Authorization": f"Bearer {self._settings.aixy_mcp_token}"},
                    # Provider actions such as text-to-speech can take minutes to answer.
                    timeout=httpx2.Timeout(30, read=600),
                )
                await stack.enter_async_context(http)
                streams = await stack.enter_async_context(
                    streamable_http_client(self._settings.aixy_mcp_url, http_client=http)
                )
                session = ClientSession(
                    streams[0],
                    streams[1],
                    client_info=types.Implementation(name="ai-daily-podcast", version=__version__),
                )
                self._session = await stack.enter_async_context(session)
                await self._session.initialize()
                listing = await self._session.list_tools()
            except _TRANSPORT_ERRORS as exc:
                await stack.aclose()
                raise AixyToolError(
                    f"Cannot reach the Aixy MCP gateway at {self._settings.aixy_mcp_url}: "
                    f"{_describe(exc)}. Check AIXY_MCP_TOKEN: a revoked or expired token fails "
                    "exactly like this."
                ) from exc
            except BaseException:
                await stack.aclose()
                raise
            self._stack = stack
        else:
            listing = await self._session.list_tools()
        self.helpers = {tool.name: tool for tool in listing.tools}
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._stack is not None:
            await self._stack.aclose()

    def helper(self, name: str) -> types.Tool:
        try:
            return self.helpers[name]
        except KeyError as exc:
            raise AixyToolError(f"The Aixy MCP server does not expose {name!r}") from exc

    async def _call_once(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        if self._session is None:
            raise AixyToolError("AixyTools must be used as an async context manager")
        try:
            result = await self._session.call_tool(name, arguments)
        except _TRANSPORT_ERRORS as exc:
            if name == SKILLS:
                raise AixyToolError(
                    "aixy_skills request failed [skill_request_failed]. Check AIXY_MCP_TOKEN "
                    "and the Aixy MCP connection.",
                    transient=_is_transient(_describe(exc)),
                ) from None
            raise AixyToolError(f"{name} failed: {_describe(exc)}") from exc
        if not isinstance(result, types.CallToolResult):
            if name == SKILLS:
                raise AixyToolError(
                    "aixy_skills returned an unsupported response [skill_response_invalid]. "
                    "Check the published package under Agents → Skills."
                )
            raise AixyToolError(f"{name} returned an unsupported result: {type(result).__name__}")
        return ToolOutput.from_result(result)

    async def call_helper(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        """Call an Aixy helper, retrying while Aixy reports a transient state.

        Discovery and status helpers retry on any transient answer. Executions retry only on an
        outright refusal ("processing capacity is unavailable"): anything else may have started
        paid work, and a blind retry could pay twice.
        """
        delays = self.execute_retry_delays if name == EXECUTE else self.retry_delays
        refusal_only = name == EXECUTE
        for delay in (*delays, None):
            try:
                out = await self._call_once(name, arguments)
            except AixyToolError as exc:
                transient = (
                    exc.transient
                    if name == SKILLS
                    else _is_transient(str(exc), execute=refusal_only)
                )
                if delay is None or not transient:
                    raise
                message = str(exc)
            else:
                transient = out.is_error and _is_transient(out.text, execute=refusal_only)
                if delay is None or not transient:
                    return out
                message = out.text
            if name == SKILLS:
                # Skill replies can contain private editorial text; never put them in logs.
                log.info("Aixy is not ready for %s; retrying in %ss", name, delay)
            else:
                log.info("Aixy is not ready for %s (%s); retrying in %ss", name, message, delay)
            await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def search(
        self,
        query: str = "",
        *,
        provider: str | None = None,
        category: str | None = None,
        limit: int = 5,
    ) -> list[Action]:
        arguments: dict[str, Any] = {"query": query, "limit": limit}
        if provider:
            arguments["provider"] = provider
        if category:
            arguments["category"] = category
        out = await self.call_helper(SEARCH, arguments)
        if out.is_error:
            raise AixyToolError(f"{SEARCH} failed: {out.text}")
        return parse_actions(out.text)

    async def describe(self, name: str) -> Action:
        """Full definition of one action, input schema included. Cached for the session."""
        if name in self._described:
            return self._described[name]
        out = await self.call_helper(SEARCH, {"name": name})
        if out.is_error:
            raise AixyToolError(f"{SEARCH} could not describe {name!r}: {out.text}")
        for action in parse_actions(out.text):
            if action.name == name:
                self._described[name] = action
                return action
        raise AixyToolError(f"Action {name!r} was not found in the Aixy catalog")

    async def aixy_skills(self, name: str, *, path: str | None = None) -> SkillDocument:
        """Load and validate one remote skill document without exposing its text in errors."""
        arguments: dict[str, Any] = {"name": name}
        if path is not None:
            arguments["path"] = path
        out = await self.call_helper(SKILLS, arguments)
        if out.is_error:
            raise AixyToolError(
                "Aixy could not load the skill [skill_helper_failed]. Check PODCAST_SKILL and "
                "make sure the skill is available to this MCP token under Agents → Skills."
            )
        if out.structured is not None:
            data = out.structured
        else:
            try:
                data = json.loads(out.text)
            except ValueError:
                raise AixyToolError(
                    "Aixy returned malformed JSON for the skill [skill_malformed_json]; the "
                    "skill was not loaded. Check the published package under Agents → Skills."
                ) from None
        if not isinstance(data, dict):
            raise AixyToolError(
                "Aixy returned a non-object skill document [skill_invalid_document]. Check the "
                "published package under Agents → Skills."
            )

        def required_text(field_name: str, *, nonempty: bool = False) -> str:
            value = data.get(field_name)
            if not isinstance(value, str) or (nonempty and not value.strip()):
                raise AixyToolError(
                    f"Aixy skill document is missing a valid {field_name!r} field "
                    "[skill_invalid_document]; the skill was not loaded. Check the published "
                    "package under Agents → Skills."
                )
            return value

        def bounded_content(value: str) -> str:
            # Limit the document itself, not JSON quoting/UTF-8 escape overhead around it.
            try:
                size = len(value.encode("utf-8"))
            except UnicodeEncodeError:
                raise AixyToolError(
                    "Aixy returned invalid Unicode skill text [skill_invalid_text]. Replace it "
                    "with UTF-8 text under Agents → Skills and publish a new version."
                ) from None
            if size > MAX_SKILL_DOCUMENT_BYTES:
                raise AixyToolError(
                    f"Aixy skill document exceeds the {MAX_SKILL_DOCUMENT_BYTES} bytes document "
                    "limit [skill_document_too_large]; shorten it in Agents → Skills and publish "
                    "a new version."
                )
            return value

        document_name = required_text("name", nonempty=True)
        version = required_text("version", nonempty=True)
        if document_name != name:
            raise AixyToolError(
                "Aixy returned a different skill document [skill_identity_mismatch]. Check "
                "PODCAST_SKILL and reload the published package under Agents → Skills."
            )
        if path is None:
            instructions = bounded_content(required_text("instructions"))
            raw_files = data.get("files")
            if not isinstance(raw_files, list):
                raise AixyToolError(
                    "Aixy skill document is missing a valid 'files' field "
                    "[skill_invalid_document]. Check the published package under Agents → Skills."
                )
            files: list[str] = []
            for item in raw_files:
                file_path = item.get("path") if isinstance(item, dict) else None
                if not isinstance(file_path, str) or not file_path:
                    raise AixyToolError(
                        "Aixy skill document has an invalid 'files' entry "
                        "[skill_invalid_document]. Check the package under Agents → Skills."
                    )
                files.append(file_path)
            return SkillDocument(document_name, version, instructions, files=tuple(files))

        document_path = required_text("path", nonempty=True)
        if document_path != path:
            raise AixyToolError(
                "Aixy returned a different skill document [skill_identity_mismatch]. Check "
                "PODCAST_SKILL and reload the published package under Agents → Skills."
            )
        if data.get("encoding", "utf-8") != "utf-8":
            raise AixyToolError(
                "Aixy skill reference is not UTF-8 text [skill_invalid_text]; replace it with "
                "a text reference under Agents → Skills."
            )
        return SkillDocument(
            document_name,
            version,
            bounded_content(required_text("content")),
            path=document_path,
        )

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        return await self.call_helper(EXECUTE, {"name": name, "arguments": arguments})

    async def connections(self) -> list[dict[str, Any]]:
        out = await self.call_helper(CONNECTIONS, {})
        try:
            data = json.loads(out.text)
        except json.JSONDecodeError as exc:
            raise AixyToolError(f"Unexpected {CONNECTIONS} reply: {out.text[:200]}") from exc
        return data if isinstance(data, list) else []
