from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest

from daily_podcast.aixy import AixyToolError
from daily_podcast.config import Settings
from daily_podcast.errors import CheckpointError
from daily_podcast.models import (
    Article,
    ArticleSet,
    AudioChunk,
    AudioManifest,
    Category,
    Classification,
    Script,
    ScriptSegment,
    Selection,
    Sentiment,
    Story,
    StorySet,
)
from daily_podcast.pipeline import voice
from daily_podcast.pipeline.voice import Voice
from daily_podcast.runner import EpisodeRun, RunOptions, Stage
from daily_podcast.workspace import Workspace
from tests.conftest import GENERATE_ACTION, STATUS, FakeTools
from tests.skill_fixtures import SHOW_PATH, SkillDocuments
from tests.test_script import ScriptLLM

DAY = date(2026, 11, 20)


def story(title: str, relevance: int) -> Story:
    return Story(
        article=Article(
            url=f"https://example.com/{relevance}", source="T", title=title, summary="s"
        ),
        classification=Classification(
            category=Category.GENERAL, sentiment=Sentiment.NEUTRAL, relevance=relevance
        ),
    )


def seeded(tmp_path, **options) -> EpisodeRun:
    """A run whose gather and classify checkpoints exist: nothing needs a network."""
    settings = Settings(output_dir=tmp_path)
    run = EpisodeRun(settings, RunOptions(day=DAY, until=Stage.SELECT, **options))
    stories = StorySet(
        stories=[
            story("El Congreso debate la reforma electoral", 5),
            story("Moncloa anuncia un plan de vivienda", 4),
            story("Hacienda revisa los impuestos autonómicos", 3),
        ]
    )
    run.workspace.save(
        Workspace.ARTICLES, ArticleSet(articles=[s.article for s in stories.stories])
    )
    run.workspace.save(Workspace.STORIES, stories)
    return run


async def test_checkpointed_stages_are_reported_as_cached_not_done(tmp_path):
    report = await seeded(tmp_path).run()
    assert report.stages[Stage.GATHER] == {"status": "cached"}
    assert report.stages[Stage.CLASSIFY] == {"status": "cached"}
    assert report.stages[Stage.SELECT]["status"] == "done"


async def test_a_run_that_only_reads_checkpoints_never_opens_the_gateway(tmp_path):
    # No AIXY_MCP_TOKEN is configured: opening a tools session would raise ConfigError.
    run = seeded(tmp_path)
    await run.run()
    assert run._tools is None


async def test_instruction_set_is_cached_per_run_and_reloaded_by_a_later_run(tmp_path):
    tools = SkillDocuments(version="1.0.0")
    first = seeded(tmp_path / "first")
    first._tools = tools  # type: ignore[assignment]

    one = await first._instruction_set()
    two = await first._instruction_set()

    assert one is two
    assert len(tools.skill_calls) == 8

    tools.version = "2.0.0"
    later = seeded(tmp_path / "later")
    later._tools = tools  # type: ignore[assignment]
    reloaded = await later._instruction_set()

    assert reloaded.version == "2.0.0"
    assert len(tools.skill_calls) == 16


@pytest.mark.parametrize(
    "skill_options",
    [
        {"error": AixyToolError("remote skill unavailable")},
        {"overrides": {SHOW_PATH: "{malformed"}},
        {"overrides": {"references/voice.md": "Broken $unknown"}},
    ],
    ids=["unavailable", "malformed", "malformed-template"],
)
async def test_bad_remote_instructions_fail_before_paid_audio_or_paid_state_reset(
    tmp_path, skill_options
):
    run = seeded(tmp_path, regenerate_audio=True)
    run.options.until = Stage.VOICE
    run.settings = Settings(output_dir=tmp_path, voice_id="pinned-voice")
    run._llm = SimpleNamespace(model="test", usage=SimpleNamespace(as_dict=lambda: {}))
    tools = FakeTools(**skill_options)
    run._tools = tools
    run.workspace.save(
        Workspace.SCRIPT, Script(title="t", segments=[ScriptSegment(kind="intro", text="Hola")])
    )
    jobs_file = run.workspace.audio_dir / "jobs.json"
    voice.save_jobs(
        jobs_file,
        {1: voice.SpeechJob(index=1, fingerprint="paid", flow_id="PAID", session_ids=["S"])},
    )
    audio_part = run.workspace.audio_dir / "part-001-paid.mp3"
    audio_part.write_bytes(b"existing paid audio")
    before = (jobs_file.read_bytes(), audio_part.read_bytes())

    with pytest.raises(AixyToolError):
        await run.run()

    assert tools.generations() == 0
    assert tools.calls == []
    assert (jobs_file.read_bytes(), audio_part.read_bytes()) == before


async def test_a_fully_cached_completed_episode_reuses_notes_and_audio_offline(tmp_path):
    run = seeded(tmp_path)
    run.options.until = Stage.PUBLISH
    run.workspace.save(
        Workspace.SCRIPT, Script(title="t", segments=[ScriptSegment(kind="intro", text="Hola")])
    )
    run.workspace.save(
        Workspace.AUDIO_MANIFEST,
        AudioManifest(
            action="acme.generate_speech",
            chunks=[AudioChunk(index=1, file="part-001.mp3", characters=4)],
        ),
    )
    run.workspace.write_text(Workspace.EPISODE, "existing episode")
    run.workspace.write_text(Workspace.SHOW_NOTES, "existing listener notes")

    report = await run.run()

    assert run._tools is None  # no MCP token exists, so any instruction fetch would fail
    assert report.stages[Stage.PUBLISH] == {"status": "cached"}
    assert report.outputs == {
        "episode": str(run.workspace.path(Workspace.EPISODE)),
        "show_notes": str(run.workspace.path(Workspace.SHOW_NOTES)),
    }
    assert run.workspace.path(Workspace.EPISODE).read_text() == "existing episode"
    assert run.workspace.path(Workspace.SHOW_NOTES).read_text() == "existing listener notes"


async def test_a_new_script_invalidates_published_outputs_without_touching_paid_audio(tmp_path):
    run = seeded(tmp_path)
    run.options.until = Stage.SCRIPT
    run._llm = ScriptLLM()
    run._tools = FakeTools()
    run.workspace.write_text(Workspace.EPISODE, "stale episode")
    run.workspace.write_text(Workspace.SHOW_NOTES, "stale notes")
    paid_part = run.workspace.audio_dir / "part-001-paid.mp3"
    paid_part.parent.mkdir(parents=True, exist_ok=True)
    paid_part.write_bytes(b"paid audio remains")

    await run.run()

    assert not run.workspace.has(Workspace.EPISODE)
    assert not run.workspace.has(Workspace.SHOW_NOTES)
    assert paid_part.read_bytes() == b"paid audio remains"


async def test_regenerated_audio_invalidates_only_the_mastered_episode(tmp_path):
    run = seeded(tmp_path, regenerate_audio=True)
    run.options.until = Stage.VOICE
    run.settings = Settings(output_dir=tmp_path, voice_id="pinned-voice")
    run._llm = SimpleNamespace(model="test", usage=SimpleNamespace(as_dict=lambda: {}))
    run._tools = FakeTools()
    run.workspace.save(
        Workspace.SCRIPT, Script(title="t", segments=[ScriptSegment(kind="intro", text="Hola")])
    )
    run.workspace.write_text(Workspace.EPISODE, "stale episode")
    run.workspace.write_text(Workspace.SHOW_NOTES, "notes still match the script")

    await run.run()

    assert not run.workspace.has(Workspace.EPISODE)
    assert run.workspace.path(Workspace.SHOW_NOTES).read_text() == "notes still match the script"


async def test_changing_the_lineup_discards_the_stale_script_and_audio(tmp_path):
    first = seeded(tmp_path, max_stories=3)
    await first.run()
    ws = first.workspace
    ws.save(Workspace.SCRIPT, Script(title="t", segments=[ScriptSegment(kind="intro", text="x")]))
    ws.write_text(Workspace.SCRIPT_TEXT, "x")
    ws.write_text(Workspace.AUDIO_MANIFEST, "{}")

    again = seeded(tmp_path, max_stories=3)
    await again.run()
    assert ws.has(Workspace.SCRIPT) and ws.has(Workspace.AUDIO_MANIFEST)  # same lineup: kept

    narrower = EpisodeRun(
        Settings(output_dir=tmp_path), RunOptions(day=DAY, until=Stage.SELECT, max_stories=1)
    )
    await narrower.run()
    assert not ws.has(Workspace.SCRIPT)
    assert not ws.has(Workspace.SCRIPT_TEXT)
    assert not ws.has(Workspace.AUDIO_MANIFEST)
    assert len(ws.load(Workspace.SELECTION, Selection).stories) == 1


async def test_a_legacy_unchecked_voice_is_reselected_before_synthesis(tmp_path, monkeypatch):
    run = seeded(tmp_path)
    run.options.until = Stage.VOICE
    run._llm = SimpleNamespace(model="test", usage=SimpleNamespace(as_dict=lambda: {}))
    tools = FakeTools()
    run._tools = tools
    run.workspace.save(
        Workspace.SCRIPT, Script(title="t", segments=[ScriptSegment(kind="intro", text="Hola")])
    )
    run.workspace.write_text(
        "audio/voice.json", '{"voice_id":"stale-voice","name":"Stale","reason":"old"}'
    )
    fresh = Voice(voice_id="listed-voice", name="Listed host", catalog_verified=True)
    selections = []

    async def select_verified(llm, tools, settings, **kwargs):
        selections.append((llm, tools, settings))
        return fresh

    monkeypatch.setattr("daily_podcast.runner.choose_voice", select_verified)

    await run.run()

    assert len(selections) == 1
    assert run.workspace.load("audio/voice.json", Voice) == fresh
    assert tools.generations() == 1
    assert tools.calls[0][1]["voice_id"] == "listed-voice"


async def test_a_legacy_voice_with_a_saved_job_resumes_without_reselection(tmp_path, monkeypatch):
    run = seeded(tmp_path)
    run.options.until = Stage.VOICE
    run._llm = SimpleNamespace(model="test", usage=SimpleNamespace(as_dict=lambda: {}))
    tools = FakeTools()
    run._tools = tools
    script = Script(title="t", segments=[ScriptSegment(kind="intro", text="Hola")])
    run.workspace.save(Workspace.SCRIPT, script)
    original = Voice(voice_id="original-voice", name="Original host")
    run.workspace.save("audio/voice.json", original)
    model = voice.model_for_action(GENERATE_ACTION, run.settings) or ""
    print_ = voice.fingerprint(script.segments[0].text, voice_id=original.voice_id, model_id=model)
    voice.save_jobs(
        run.workspace.audio_dir / "jobs.json",
        {1: voice.SpeechJob(index=1, fingerprint=print_, flow_id="OLD", session_ids=["SX"])},
    )
    selections = []

    async def select_another_voice(llm, tools, settings, **kwargs):
        selections.append((llm, tools, settings))
        return Voice(voice_id="different-voice", catalog_verified=True)

    monkeypatch.setattr("daily_podcast.runner.choose_voice", select_another_voice)

    await run.run()

    assert tools.generations() == 0
    assert [a for n, a in tools.calls if n == STATUS] == [{"flow_id": "OLD", "session_ids": ["SX"]}]
    assert selections == []
    assert run.workspace.load("audio/voice.json", Voice) == original


async def test_a_changed_voice_pin_does_not_replace_a_legacy_paid_job(tmp_path, monkeypatch):
    run = seeded(tmp_path)
    run.options.until = Stage.VOICE
    run.settings = Settings(output_dir=tmp_path, voice_id="changed-pin")
    run._llm = SimpleNamespace(model="test", usage=SimpleNamespace(as_dict=lambda: {}))
    tools = FakeTools()
    run._tools = tools
    script = Script(title="t", segments=[ScriptSegment(kind="intro", text="Hola")])
    run.workspace.save(Workspace.SCRIPT, script)
    original = Voice(voice_id="original-voice", name="Original host")
    run.workspace.save("audio/voice.json", original)
    model = voice.model_for_action(GENERATE_ACTION, run.settings) or ""
    print_ = voice.fingerprint(script.segments[0].text, voice_id=original.voice_id, model_id=model)
    jobs_file = run.workspace.audio_dir / "jobs.json"
    voice.save_jobs(
        jobs_file,
        {1: voice.SpeechJob(index=1, fingerprint=print_, flow_id="OLD", session_ids=["SX"])},
    )
    jobs_before = jobs_file.read_bytes()
    audio_part = run.workspace.audio_dir / "part-999-existing.mp3"
    audio_part.write_bytes(b"existing paid audio")
    selections = []

    async def select_changed_pin(llm, tools, settings, **kwargs):
        selections.append((llm, tools, settings))
        return Voice(voice_id="changed-pin", catalog_verified=True)

    monkeypatch.setattr("daily_podcast.runner.choose_voice", select_changed_pin)

    await run.run()

    assert tools.generations() == 0
    assert [a for n, a in tools.calls if n == STATUS] == [{"flow_id": "OLD", "session_ids": ["SX"]}]
    assert selections == []
    assert run.workspace.load("audio/voice.json", Voice) == original
    assert jobs_file.read_bytes() == jobs_before
    assert audio_part.read_bytes() == b"existing paid audio"


async def test_a_changed_voice_pin_does_not_replace_legacy_audio_without_jobs(
    tmp_path, monkeypatch
):
    run = seeded(tmp_path)
    run.options.until = Stage.VOICE
    run.settings = Settings(output_dir=tmp_path, voice_id="changed-pin")
    run._llm = SimpleNamespace(model="test", usage=SimpleNamespace(as_dict=lambda: {}))
    tools = FakeTools()
    run._tools = tools
    run.workspace.save(
        Workspace.SCRIPT, Script(title="t", segments=[ScriptSegment(kind="intro", text="Hola")])
    )
    original = Voice(voice_id="original-voice", name="Original host")
    run.workspace.save("audio/voice.json", original)
    audio_part = run.workspace.audio_dir / "part-999-existing.mp3"
    audio_part.write_bytes(b"existing paid audio")
    state_before = {
        path.name: path.read_bytes() for path in run.workspace.audio_dir.iterdir() if path.is_file()
    }
    selections = []

    async def select_changed_pin(llm, tools, settings, **kwargs):
        selections.append((llm, tools, settings))
        return Voice(voice_id="changed-pin", catalog_verified=True)

    monkeypatch.setattr("daily_podcast.runner.choose_voice", select_changed_pin)

    with pytest.raises(voice.VoiceError, match="new paid generation"):
        await run.run()

    assert tools.generations() == 0
    assert selections == []
    assert run.workspace.load("audio/voice.json", Voice) == original
    assert {
        path.name: path.read_bytes() for path in run.workspace.audio_dir.iterdir() if path.is_file()
    } == state_before


async def test_regenerate_audio_resets_legacy_paid_state_before_new_generation(
    tmp_path, monkeypatch
):
    run = seeded(tmp_path, regenerate_audio=True)
    run.options.until = Stage.VOICE
    run.settings = Settings(output_dir=tmp_path, voice_id="changed-pin")
    run._llm = SimpleNamespace(model="test", usage=SimpleNamespace(as_dict=lambda: {}))
    run.workspace.save(
        Workspace.SCRIPT, Script(title="t", segments=[ScriptSegment(kind="intro", text="Hola")])
    )
    run.workspace.save("audio/voice.json", Voice(voice_id="original-voice", name="Original host"))
    jobs_file = run.workspace.audio_dir / "jobs.json"
    voice.save_jobs(
        jobs_file,
        {
            1: voice.SpeechJob(
                index=1, fingerprint="old-fingerprint", flow_id="OLD", session_ids=["SX"]
            )
        },
    )
    audio_part = run.workspace.audio_dir / "part-999-existing.mp3"
    audio_part.write_bytes(b"existing paid audio")
    raw_reply = run.workspace.audio_dir / "reply-001.json"
    raw_reply.write_text("old reply")
    state_at_generation = []

    class ResetObservingTools(FakeTools):
        async def execute(self, name, arguments):
            if name == GENERATE_ACTION.name:
                state_at_generation.append(
                    (
                        jobs_file.exists(),
                        audio_part.exists(),
                        raw_reply.exists(),
                        voice.has_paid_audio_state(run.workspace.audio_dir),
                    )
                )
            return await super().execute(name, arguments)

    tools = ResetObservingTools()
    run._tools = tools
    selections = []

    async def select_changed_pin(llm, tools, settings, **kwargs):
        selections.append((llm, tools, settings))
        return Voice(voice_id="changed-pin", catalog_verified=True)

    monkeypatch.setattr("daily_podcast.runner.choose_voice", select_changed_pin)

    await run.run()

    assert state_at_generation == [(False, False, False, False)]
    assert tools.generations() == 1
    assert len(selections) == 1
    assert run.workspace.load("audio/voice.json", Voice).voice_id == "changed-pin"
    assert [job.flow_id for job in voice.load_jobs(jobs_file).values()] == ["F1"]


async def test_legacy_resume_with_an_uncovered_chunk_fails_before_new_paid_generation(
    tmp_path, monkeypatch
):
    run = seeded(tmp_path)
    run.options.until = Stage.VOICE
    run._llm = SimpleNamespace(model="test", usage=SimpleNamespace(as_dict=lambda: {}))
    tools = FakeTools()
    run._tools = tools
    run.workspace.save(
        Workspace.SCRIPT, Script(title="t", segments=[ScriptSegment(kind="intro", text="Hola")])
    )
    original = Voice(voice_id="original-voice", name="Original host")
    run.workspace.save("audio/voice.json", original)
    jobs_file = run.workspace.audio_dir / "jobs.json"
    voice.save_jobs(
        jobs_file,
        {
            1: voice.SpeechJob(
                index=1, fingerprint="another-fingerprint", flow_id="OLD", session_ids=["SX"]
            )
        },
    )
    jobs_before = jobs_file.read_bytes()
    audio_part = run.workspace.audio_dir / "part-999-existing.mp3"
    audio_part.write_bytes(b"existing paid audio")
    selections = []

    async def select_another_voice(llm, tools, settings, **kwargs):
        selections.append((llm, tools, settings))
        return Voice(voice_id="different-voice", catalog_verified=True)

    monkeypatch.setattr("daily_podcast.runner.choose_voice", select_another_voice)

    with pytest.raises(voice.VoiceError, match="new paid generation"):
        await run.run()

    assert tools.generations() == 0
    assert selections == []
    assert run.workspace.load("audio/voice.json", Voice) == original
    assert jobs_file.read_bytes() == jobs_before
    assert audio_part.read_bytes() == b"existing paid audio"


def test_a_corrupt_checkpoint_names_the_file_and_the_way_out(tmp_path):
    ws = Workspace(tmp_path, DAY)
    ws.write_text(Workspace.STORIES, "{broken")
    with pytest.raises(CheckpointError, match="--fresh"):
        ws.load(Workspace.STORIES, StorySet)


def test_checkpoints_are_written_atomically(tmp_path):
    ws = Workspace(tmp_path, DAY)
    ws.write_text(Workspace.SCRIPT_TEXT, "hola")
    assert [p.name for p in ws.dir.iterdir()] == [Workspace.SCRIPT_TEXT]
