"""Stage 6 — publish: master the episode and write the show notes.

Upload to Google Drive will plug in here once the Drive connector is enabled in Aixy.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from datetime import date
from pathlib import Path

from daily_podcast.config import Settings
from daily_podcast.errors import PodcastError
from daily_podcast.models import AudioManifest, Script, Selection, Story
from daily_podcast.skill import ProductionSkill
from daily_podcast.textutil import spanish_date

log = logging.getLogger(__name__)

INTRO_SECONDS = 4.1
GAP_MS = 350


class MasteringError(PodcastError):
    """The episode audio could not be assembled."""


def master_episode(
    manifest: AudioManifest, *, audio_dir: Path, target: Path, intro: Path | None
) -> Path:
    if shutil.which("ffmpeg") is None:
        raise MasteringError("ffmpeg is required to assemble the episode (brew install ffmpeg)")
    from pydub import AudioSegment  # imported lazily: pydub warns at import without ffmpeg

    episode = AudioSegment.empty()
    if intro is not None and intro.is_file():
        episode += AudioSegment.from_file(intro)[: int(INTRO_SECONDS * 1000)]
    elif intro is not None:
        log.warning("Intro jingle %s not found: publishing the episode without it", intro)
    gap = AudioSegment.silent(duration=GAP_MS)
    for chunk in sorted(manifest.chunks, key=lambda c: c.index):
        episode += AudioSegment.from_file(audio_dir / chunk.file) + gap
    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=f".{target.stem}.", suffix=".mp3", delete=False
    ) as temporary_file:
        temporary = Path(temporary_file.name)
    try:
        episode.export(temporary, format="mp3", bitrate="192k", tags={"title": target.stem})
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _story_line(story: Story) -> str:
    article, category = story.article, story.classification.category
    return f"- [{article.title}]({article.url}) · {article.source} · {category.label_es}"


def show_notes(
    script: Script,
    selection: Selection,
    *,
    day: date,
    settings: Settings,
    instructions: ProductionSkill,
) -> str:
    """Render listener-facing presentation exclusively from the remote publish reference."""
    return instructions.publish(
        title=script.title,
        show_name=instructions.show_name(settings.show_name),
        today=spanish_date(day),
        stories="\n".join(_story_line(story) for story in selection.stories),
        good_news=_story_line(selection.good_news) if selection.good_news else "",
    )
