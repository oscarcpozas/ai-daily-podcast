from __future__ import annotations

import json

import httpx2
import pytest
from mcp import types
from mcp.shared.exceptions import MCPError

from daily_podcast.aixy import AixyToolError, AixyTools
from daily_podcast.aixy.mcp import EXECUTE, SEARCH, SKILLS, parse_actions
from daily_podcast.config import Settings


def reply(text: str, *, error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=error)


class ScriptedSession:
    """Answers each call with the next scripted reply; a reply that is an exception is raised."""

    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.calls: list[str] = []
        self.arguments: list[dict] = []

    async def call_tool(self, name: str, arguments: dict) -> types.CallToolResult:
        self.calls.append(name)
        self.arguments.append(arguments)
        item = self.replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item  # type: ignore[return-value]


def tools_with(session: ScriptedSession) -> AixyTools:
    tools = AixyTools(Settings(), session=session)  # type: ignore[arg-type]
    tools.retry_delays = (0, 0, 0)
    return tools


def test_parse_actions_keeps_name_only_catalog_stubs():
    """A drifted catalog lists actions with just a name; discovery must still see them."""
    listing = json.dumps({"tools": [{"name": "elevenlabs.creative_generate_speech"}]})
    actions = parse_actions(listing)
    assert [a.name for a in actions] == ["elevenlabs.creative_generate_speech"]


def test_parse_actions_ignores_names_that_are_not_actions():
    listing = json.dumps({"count": 3, "tools": [{"name": "search"}]})
    assert parse_actions(listing) == []


async def test_discovery_is_retried_while_aixy_reports_a_transient_state():
    session = ScriptedSession(
        reply("Discovery capacity is busy", error=True),
        reply("Discovery is awaiting authorized reconciliation", error=True),
        reply('{"tools": []}'),
    )
    out = await tools_with(session).call_helper(SEARCH, {"query": "x"})
    assert not out.is_error
    assert session.calls == [SEARCH] * 3


async def test_discovery_gives_up_after_the_last_delay():
    busy = reply("Discovery capacity is busy", error=True)
    session = ScriptedSession(busy, busy, busy, busy)
    out = await tools_with(session).call_helper(SEARCH, {"query": "x"})
    assert out.is_error
    assert len(session.calls) == 4  # first attempt + 3 retries


async def test_execution_is_retried_when_the_gateway_refused_to_process_it():
    """ "Processing capacity is unavailable" means nothing ran; retrying cannot pay twice."""
    session = ScriptedSession(
        reply("MCP processing capacity is unavailable", error=True),
        reply("ok"),
    )
    tools = tools_with(session)
    tools.execute_retry_delays = (0, 0, 0)
    out = await tools.call_helper(EXECUTE, {"name": "a.b", "arguments": {}})
    assert not out.is_error
    assert session.calls == [EXECUTE, EXECUTE]


async def test_execution_gives_up_after_its_own_delay_ladder():
    refusal = reply("MCP processing capacity is unavailable", error=True)
    session = ScriptedSession(refusal, refusal, refusal, refusal)
    tools = tools_with(session)
    tools.execute_retry_delays = (0, 0, 0)
    out = await tools.call_helper(EXECUTE, {"name": "a.b", "arguments": {}})
    assert out.is_error
    assert len(session.calls) == 4  # first attempt + 3 retries


async def test_execution_is_never_retried_even_on_a_transient_looking_error():
    """EXECUTE can spend credits: a retry could pay twice."""
    session = ScriptedSession(reply("Discovery capacity is busy", error=True), reply("ok"))
    out = await tools_with(session).call_helper(EXECUTE, {"name": "a.b", "arguments": {}})
    assert out.is_error
    assert session.calls == [EXECUTE]


async def test_a_non_transient_error_is_returned_at_once():
    session = ScriptedSession(reply("Unknown provider", error=True), reply("ok"))
    out = await tools_with(session).call_helper(SEARCH, {"query": "x"})
    assert out.is_error
    assert session.calls == [SEARCH]


@pytest.mark.parametrize(
    "failure",
    [
        httpx2.ConnectError("connection refused"),
        ExceptionGroup("taskgroup", [httpx2.ConnectError("unreachable")]),
        OSError("network is down"),
    ],
)
async def test_transport_failures_become_a_clean_aixy_error(failure):
    tools = tools_with(ScriptedSession(failure))
    with pytest.raises(AixyToolError, match=EXECUTE):
        await tools.call_helper(EXECUTE, {"name": "a.b", "arguments": {}})


@pytest.mark.parametrize(
    "failure",
    [
        MCPError(-32000, "PRIVATE editorial instructions in an MCP error"),
        httpx2.ConnectError("PRIVATE editorial instructions at https://private.invalid/path"),
        ExceptionGroup(
            "PRIVATE task group details",
            [OSError("PRIVATE editorial instructions in a transport error")],
        ),
    ],
)
async def test_aixy_skills_transport_failures_never_expose_upstream_text(failure, caplog):
    private_text = "PRIVATE editorial instructions"
    tools = tools_with(ScriptedSession(failure))

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match="skill_request_failed") as caught,
    ):
        await tools.aixy_skills("daily-podcast-production")

    assert private_text not in str(caught.value)
    assert "https://private.invalid" not in str(caught.value)
    assert private_text not in caplog.text
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


async def test_aixy_skills_unsupported_results_use_a_fixed_safe_error(caplog):
    private_text = "PRIVATE unsupported result body"
    tools = tools_with(ScriptedSession(private_text))

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match="skill_response_invalid") as caught,
    ):
        await tools.aixy_skills("daily-podcast-production")

    assert private_text not in str(caught.value)
    assert private_text not in caplog.text
    assert len(str(caught.value)) <= 300


async def test_aixy_skills_parses_root_and_file_documents():
    session = ScriptedSession(
        reply(
            json.dumps(
                {
                    "name": "daily-podcast-production",
                    "version": "2.3.4",
                    "instructions": "Common remote guidance",
                    "files": [{"path": "references/show.json", "size": 24}],
                }
            )
        ),
        reply(
            json.dumps(
                {
                    "name": "daily-podcast-production",
                    "version": "2.3.4",
                    "path": "references/show.json",
                    "encoding": "utf-8",
                    "content": '{"name":"Bitácora"}',
                }
            )
        ),
    )
    tools = tools_with(session)

    root = await tools.aixy_skills("daily-podcast-production")
    reference = await tools.aixy_skills("daily-podcast-production", path="references/show.json")

    assert root.name == "daily-podcast-production"
    assert root.version == "2.3.4"
    assert root.content == "Common remote guidance"
    assert root.files == ("references/show.json",)
    assert root.path is None
    assert reference.path == "references/show.json"
    assert reference.content == '{"name":"Bitácora"}'
    assert session.calls == [SKILLS, SKILLS]
    assert session.arguments == [
        {"name": "daily-podcast-production"},
        {"name": "daily-podcast-production", "path": "references/show.json"},
    ]


async def test_aixy_skills_accepts_structured_content_without_a_text_payload():
    payload = {
        "name": "daily-podcast-production",
        "version": "2.3.4",
        "instructions": "Structured remote guidance",
        "files": [],
    }
    session = ScriptedSession(
        types.CallToolResult(content=[], structured_content=payload, is_error=False)
    )

    document = await tools_with(session).aixy_skills("daily-podcast-production")

    assert document.content == "Structured remote guidance"
    assert document.version == "2.3.4"


async def test_aixy_skills_helper_errors_are_actionable_without_leaking_text(caplog):
    private_text = "private skill text that must not be copied into an error"
    tools = tools_with(ScriptedSession(reply(private_text, error=True)))

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match="skill_helper_failed") as caught,
    ):
        await tools.aixy_skills("daily-podcast-production")

    assert private_text not in str(caught.value)
    assert private_text not in caplog.text
    assert "PODCAST_SKILL" in str(caught.value)
    assert "Agents → Skills" in str(caught.value)
    assert len(str(caught.value)) <= 300


@pytest.mark.parametrize(
    ("payload", "path", "private_value"),
    [
        (
            {
                "name": "PRIVATE returned skill name with https://private.invalid/skill",
                "version": "1.0.0",
            },
            None,
            "PRIVATE returned skill name",
        ),
        (
            {
                "name": "daily-podcast-production",
                "version": "1.0.0",
                "path": "PRIVATE returned path with https://private.invalid/reference",
            },
            "references/show.json",
            "PRIVATE returned path",
        ),
    ],
)
async def test_aixy_skills_identity_mismatches_never_echo_response_values(
    payload, path, private_value, caplog
):
    tools = tools_with(ScriptedSession(reply(json.dumps(payload))))

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match="skill_identity_mismatch") as caught,
    ):
        await tools.aixy_skills("daily-podcast-production", path=path)

    assert private_value not in str(caught.value)
    assert private_value not in caplog.text
    assert "https://private.invalid" not in str(caught.value)
    assert len(str(caught.value)) <= 300


async def test_aixy_skills_transient_retries_never_log_remote_text(caplog):
    private_text = "private skill text mixed into a transient reply"
    root = json.dumps(
        {
            "name": "daily-podcast-production",
            "version": "1.0.0",
            "instructions": "safe",
            "files": [],
        }
    )
    tools = tools_with(
        ScriptedSession(reply(f"{private_text}: scope changed", error=True), reply(root))
    )
    tools.retry_delays = (0,)

    with caplog.at_level("INFO"):
        await tools.aixy_skills("daily-podcast-production")

    assert private_text not in caplog.text


async def test_aixy_skills_transient_transport_errors_retry_without_exposing_text(caplog):
    private_text = "PRIVATE transport editorial text"
    root = json.dumps(
        {
            "name": "daily-podcast-production",
            "version": "1.0.0",
            "instructions": "safe",
            "files": [],
        }
    )
    session = ScriptedSession(MCPError(-32000, f"{private_text}: scope changed"), reply(root))
    tools = tools_with(session)
    tools.retry_delays = (0,)

    with caplog.at_level("DEBUG"):
        document = await tools.aixy_skills("daily-podcast-production")

    assert document.content == "safe"
    assert len(session.calls) == 2
    assert private_text not in caplog.text


@pytest.mark.parametrize(
    "payload",
    [
        "{not-json",
        json.dumps({"name": "daily-podcast-production", "version": "1.0.0"}),
        json.dumps(
            {
                "name": "daily-podcast-production",
                "version": "1.0.0",
                "path": "references/gather.md",
            }
        ),
    ],
)
async def test_aixy_skills_rejects_malformed_or_incomplete_documents(payload):
    tools = tools_with(ScriptedSession(reply(payload)))
    path = "references/gather.md" if "path" in payload else None

    with pytest.raises(AixyToolError, match=r"malformed JSON|missing"):
        await tools.aixy_skills("daily-podcast-production", path=path)


@pytest.mark.parametrize("reference", [False, True])
async def test_aixy_skills_validation_errors_are_bounded_without_names_or_paths(reference, caplog):
    private_text = "PRIVATE validation editorial content"
    name = "PRIVATE skill name " + "n" * 1_000
    path = "PRIVATE skill path " + "p" * 1_000
    payload = (
        {
            "name": name,
            "version": "1.0.0",
            "path": path,
            "encoding": "base64",
            "content": private_text,
        }
        if reference
        else [private_text]
    )
    tools = tools_with(ScriptedSession(reply(json.dumps(payload))))

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match=r"skill_invalid_document|skill_invalid_text") as caught,
    ):
        await tools.aixy_skills(name, path=path if reference else None)

    assert private_text not in str(caught.value)
    assert name not in str(caught.value)
    assert path not in str(caught.value)
    assert private_text not in caplog.text
    assert len(str(caught.value)) <= 300


async def test_aixy_skills_normalizes_json_integer_limit_errors_without_payload_text():
    private_text = "PRIVATE JSON editorial payload"
    payload = (
        '{"name":"daily-podcast-production","private":"'
        + private_text
        + '","ignored":'
        + "9" * 5_000
        + "}"
    )
    tools = tools_with(ScriptedSession(reply(payload)))

    with pytest.raises(AixyToolError, match="skill_malformed_json") as caught:
        await tools.aixy_skills("daily-podcast-production")

    assert private_text not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    assert len(str(caught.value)) <= 300


async def test_aixy_skills_normalizes_unpaired_surrogates_without_payload_text(caplog):
    private_text = "PRIVATE surrogate editorial instructions"
    payload = json.dumps(
        {
            "name": "daily-podcast-production",
            "version": "1.0.0",
            "instructions": private_text + " " + chr(0xD800),
            "files": [],
        }
    )
    tools = tools_with(ScriptedSession(reply(payload)))

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match="skill_invalid_text") as caught,
    ):
        await tools.aixy_skills("daily-podcast-production")

    assert private_text not in str(caught.value)
    assert private_text not in caplog.text
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    assert len(str(caught.value)) <= 300


async def test_aixy_skills_rejects_non_utf8_reference_content():
    payload = json.dumps(
        {
            "name": "daily-podcast-production",
            "version": "1.0.0",
            "path": "references/gather.md",
            "encoding": "base64",
            "content": "YmluYXJ5",
        }
    )
    tools = tools_with(ScriptedSession(reply(payload)))

    with pytest.raises(AixyToolError, match="UTF-8"):
        await tools.aixy_skills("daily-podcast-production", path="references/gather.md")


async def test_aixy_skills_measures_utf8_content_not_the_json_envelope():
    payload = json.dumps(
        {
            "name": "daily-podcast-production",
            "version": "1.0.0",
            "instructions": "é" * 50_000,
            "files": [],
        }
    )
    tools = tools_with(ScriptedSession(reply(payload)))

    document = await tools.aixy_skills("daily-podcast-production")

    assert document.size == 100_000


async def test_aixy_skills_rejects_oversized_documents_without_echoing_content():
    payload = json.dumps(
        {
            "name": "daily-podcast-production",
            "version": "1.0.0",
            "instructions": "x" * 100_001,
            "files": [],
        }
    )
    tools = tools_with(ScriptedSession(reply(payload)))

    with pytest.raises(AixyToolError, match="100000 bytes") as caught:
        await tools.aixy_skills("daily-podcast-production")

    assert "xxxxx" not in str(caught.value)
