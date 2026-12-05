from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import pytest

from daily_podcast.config import Settings
from daily_podcast.models import AudioManifest, Script, ScriptSegment, Selection
from daily_podcast.pipeline.publish import master_episode, show_notes
from daily_podcast.skill import ProductionSkill
from tests.skill_fixtures import (
    PUBLISH_PATH,
    ROOT_INSTRUCTIONS,
    SHOW_PATH,
    SKILL_NAME,
    SkillDocuments,
)
from tests.test_select import story

DAY = date(2026, 11, 20)


async def test_show_notes_use_only_the_remote_publish_template_and_remote_show_name():
    instructions = await ProductionSkill.load(
        SkillDocuments(
            overrides={
                SHOW_PATH: '{"name": "Bitácora Remota"}',
                PUBLISH_PATH: (
                    "REMOTE PRESENTATION\n$title\n$show_name\n$today\n$stories\n$good_news"
                ),
            }
        ),
        SKILL_NAME,
    )
    selected = story("Noticia remota", url="https://example.com/remote")
    script = Script(title="Título remoto", segments=[ScriptSegment(kind="intro", text="Hola")])

    notes = show_notes(
        script,
        Selection(stories=[selected]),
        day=DAY,
        settings=Settings(),
        instructions=instructions,
    )

    assert notes.startswith("REMOTE PRESENTATION\nTítulo remoto\nBitácora Remota\n")
    assert "[Noticia remota](https://example.com/remote)" in notes
    assert ROOT_INSTRUCTIONS not in notes
    assert "Episodio producido" not in notes
    assert "Aixy" not in notes


def test_there_is_no_local_prompt_package_to_fall_back_to():
    assert importlib.util.find_spec("daily_podcast.prompts") is None


def test_interrupted_export_is_not_reusable_and_the_next_mastering_succeeds(tmp_path, monkeypatch):
    from pydub import AudioSegment

    monkeypatch.setattr("daily_podcast.pipeline.publish.shutil.which", lambda name: "/ffmpeg")
    target = tmp_path / "episode.mp3"
    manifest = AudioManifest(action="acme.generate_speech", chunks=[])

    def interrupted_export(self, out_f, **kwargs):
        Path(out_f).write_bytes(b"partial episode")
        raise RuntimeError("export interrupted")

    monkeypatch.setattr(AudioSegment, "export", interrupted_export)
    with pytest.raises(RuntimeError, match="export interrupted"):
        master_episode(manifest, audio_dir=tmp_path, target=target, intro=None)

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []

    exported_paths = []

    def successful_export(self, out_f, **kwargs):
        path = Path(out_f)
        exported_paths.append(path)
        path.write_bytes(b"complete episode")

    monkeypatch.setattr(AudioSegment, "export", successful_export)
    assert master_episode(manifest, audio_dir=tmp_path, target=target, intro=None) == target

    assert target.read_bytes() == b"complete episode"
    assert len(exported_paths) == 1
    assert exported_paths[0].parent == target.parent
    assert exported_paths[0] != target
    assert exported_paths[0].suffix == ".mp3"
    assert list(tmp_path.iterdir()) == [target]


def test_failed_remastering_preserves_a_valid_existing_episode(tmp_path, monkeypatch):
    from pydub import AudioSegment

    monkeypatch.setattr("daily_podcast.pipeline.publish.shutil.which", lambda name: "/ffmpeg")
    target = tmp_path / "episode.mp3"
    target.write_bytes(b"known-good episode")
    manifest = AudioManifest(action="acme.generate_speech", chunks=[])

    def interrupted_export(self, out_f, **kwargs):
        Path(out_f).write_bytes(b"partial replacement")
        raise RuntimeError("export interrupted")

    monkeypatch.setattr(AudioSegment, "export", interrupted_export)
    with pytest.raises(RuntimeError, match="export interrupted"):
        master_episode(manifest, audio_dir=tmp_path, target=target, intro=None)

    assert target.read_bytes() == b"known-good episode"
    assert list(tmp_path.iterdir()) == [target]
