"""Speech is a capability, not a connector: the provider and its model come from discovery."""

from __future__ import annotations

import pytest

from daily_podcast.aixy.mcp import Action, AixyToolError
from daily_podcast.config import Settings
from daily_podcast.models import Script, ScriptSegment
from daily_podcast.pipeline import voice
from tests.conftest import GENERATE, GENERATE_ACTION, STATUS_ACTION, FakeTools

SCRIPT = Script(title="t", segments=[ScriptSegment(kind="intro", text="Hola, boletín de hoy.")])
VOICE = voice.Voice(voice_id="V1")


def test_the_model_is_inferred_from_the_discovered_action_not_from_a_default():
    assert voice.model_for_action(GENERATE_ACTION, Settings()) == "acme-1"
    pinned = Settings(tts_model="acme-2")
    assert voice.model_for_action(GENERATE_ACTION, pinned) == "acme-2"
    schema_less = Action("acme.speak")
    assert voice.model_for_action(schema_less, Settings()) is None


def test_arguments_use_the_names_the_action_declares():
    renamed = Action(
        "other.tts",
        "Generate speech",
        {"properties": {"text": {}, "voice": {}, "model": {"enum": ["m1"]}}},
    )
    assert voice.speech_arguments(renamed, text="hola", voice_id="V1", model_id="m1") == {
        "text": "hola",
        "voice": "V1",
        "model": "m1",
    }


def test_a_known_schema_drops_parameters_the_provider_does_not_have():
    assert "flow_id" not in voice.speech_arguments(
        Action("other.tts", "Generate speech", {"properties": {"prompt": {}, "voice_id": {}}}),
        text="hola",
        voice_id="V1",
        model_id=None,
        flow_id="F1",
    )


async def test_an_episode_runs_on_the_provider_aixy_discovered(tmp_path):
    tools = FakeTools()
    manifest = await voice.synthesize(tools, SCRIPT, VOICE, audio_dir=tmp_path, settings=Settings())
    assert manifest.action == GENERATE
    assert manifest.model_id == "acme-1"  # offered by the action, never written in the repo
    generation = tools.calls[0]
    assert generation[1]["model_id"] == "acme-1"
    assert generation[1]["generations_count"] == 1


async def test_the_status_action_belongs_to_the_same_provider_as_the_generation(tmp_path):
    tools = FakeTools()
    await voice.synthesize(tools, SCRIPT, VOICE, audio_dir=tmp_path, settings=Settings())
    # FakeTools only knows acme.*: had the status lookup been pinned elsewhere it would fail.
    assert [name for name, _ in tools.calls] == [GENERATE, "acme.speech_status"]


async def test_pinning_a_provider_that_serves_no_speech_fails_clearly(tmp_path):
    tools = FakeTools()  # serves acme only
    with pytest.raises(AixyToolError, match="from other"):
        await voice.synthesize(
            tools, SCRIPT, VOICE, audio_dir=tmp_path, settings=Settings(tts_provider="other")
        )
    assert tools.calls == []  # nothing was paid for


async def test_a_narrated_walkthrough_is_never_mistaken_for_a_speech_engine(tmp_path):
    """Seen live: the index answered a speech query with a Miro boardcast. Never pay for that."""

    class Noise(FakeTools):
        async def search(self, query="", **kwargs):
            return [
                Action(
                    "miro.create_boardcast",
                    "Trigger a Boardcast playback: an audio-narrated walkthrough of the board",
                )
            ]

    tools = Noise()
    with pytest.raises(AixyToolError, match="no action"):
        await voice.synthesize(tools, SCRIPT, VOICE, audio_dir=tmp_path, settings=Settings())
    assert tools.calls == []


async def test_a_schema_less_speech_stub_is_described_before_generating(tmp_path):
    """The catalog sometimes lists only the action name; its schema comes from describing it."""

    class Stub(FakeTools):
        async def search(self, query="", **kwargs):
            return [STATUS_ACTION] if "status" in query else [Action(GENERATE)]

    tools = Stub()
    manifest = await voice.synthesize(tools, SCRIPT, VOICE, audio_dir=tmp_path, settings=Settings())
    assert manifest.action == GENERATE
    assert manifest.model_id == "acme-1"  # inferred once the stub was described
