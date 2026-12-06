"""The episode run: wires every stage, checkpoints each one and reports the result."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from daily_podcast import __version__
from daily_podcast.aixy import AixyLLM, AixyTools
from daily_podcast.config import Settings
from daily_podcast.errors import CheckpointError, PodcastError
from daily_podcast.models import ArticleSet, AudioManifest, Script, Selection, StorySet
from daily_podcast.pipeline.classify import classify
from daily_podcast.pipeline.gather import gather
from daily_podcast.pipeline.publish import master_episode, show_notes
from daily_podcast.pipeline.script import write_script
from daily_podcast.pipeline.select import editorial_pass, runners_up, select
from daily_podcast.pipeline.voice import (
    Voice,
    choose_voice,
    has_paid_audio_state,
    reset_audio,
    synthesize,
)
from daily_podcast.skill import ProductionSkill
from daily_podcast.sources import load_sources
from daily_podcast.workspace import Workspace

log = logging.getLogger(__name__)

VOICE = "audio/voice.json"


class Stage(StrEnum):
    GATHER = "gather"
    CLASSIFY = "classify"
    SELECT = "select"
    SCRIPT = "script"
    VOICE = "voice"
    PUBLISH = "publish"


STAGES = tuple(Stage)


class EmptyEpisodeError(PodcastError):
    """There is nothing to put on air."""


@dataclass
class RunOptions:
    day: date
    until: Stage = Stage.PUBLISH
    fresh: bool = False
    editorial: bool = False  # an agent reviews the deterministic lineup (one extra model call)
    max_stories: int = 10
    per_category: int = 3
    min_relevance: int = 2
    intro: Path | None = None
    sources_filter: list[str] = field(default_factory=list)
    regenerate_audio: bool = False  # forget generated speech: spends the provider's credits


@dataclass
class RunReport:
    session_id: str
    day: date
    started_at: datetime
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)

    def as_dict(self, llm: AixyLLM | None) -> dict[str, Any]:
        return {
            "version": __version__,
            "session_id": self.session_id,
            "episode": self.day.isoformat(),
            "started_at": self.started_at.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "model": llm.model if llm else None,
            "usage": llm.usage.as_dict() if llm else None,
            "stages": self.stages,
            "outputs": self.outputs,
        }


Notify = Callable[[Stage, str], None]


class EpisodeRun:
    def __init__(
        self,
        settings: Settings,
        options: RunOptions,
        *,
        notify: Notify | None = None,
        llm: AixyLLM | None = None,
        tools: AixyTools | None = None,
    ) -> None:
        self.settings = settings
        self.options = options
        self.notify = notify or (lambda stage, message: None)
        self.workspace = Workspace(settings.output_dir, options.day)
        self.report = RunReport(
            session_id=f"podcast-{options.day.isoformat()}-{uuid.uuid4().hex[:8]}",
            day=options.day,
            started_at=datetime.now(UTC),
        )
        self._llm = llm
        self._tools = tools
        self._instructions: ProductionSkill | None = None
        self._stack: AsyncExitStack | None = None

    @property
    def stages(self) -> list[Stage]:
        return list(STAGES[: STAGES.index(self.options.until) + 1])

    def _cached(self, stage: Stage, checkpoint: str) -> bool:
        if self.options.fresh or not self.workspace.has(checkpoint):
            return False
        self.report.stages[stage] = {"status": "cached"}
        self.notify(stage, f"reusing {checkpoint}")
        return True

    @property
    def llm(self) -> AixyLLM:
        if self._llm is None:
            self._llm = AixyLLM(self.settings, session_id=self.report.session_id)
        return self._llm

    async def run(self) -> RunReport:
        try:
            async with AsyncExitStack() as stack:
                self._stack = stack
                await self._run_stages()
        finally:
            self.workspace.write_json(Workspace.REPORT, self.report.as_dict(self._llm))
        return self.report

    async def _tools_session(self) -> AixyTools:
        """The Aixy MCP session, opened the first time a stage needs it.

        Opening it lazily means a run whose tool stages are all checkpointed (or stopped
        before them with ``--until``) never connects, and a stage that loses its checkpoint
        midway, as ``select`` can cause, still finds a session.
        """
        if self._tools is None:
            assert self._stack is not None
            self._tools = await self._stack.enter_async_context(AixyTools(self.settings))
        return self._tools

    async def _instruction_set(self) -> ProductionSkill:
        """Load one consistent remote version per run, only when a stage needs instructions."""
        if self._instructions is None:
            tools = await self._tools_session()
            self._instructions = await ProductionSkill.load(tools, self.settings.skill_name)
        return self._instructions

    async def _timed(self, stage: Stage, step: Callable[[], Any]) -> None:
        started = time.monotonic()
        detail = await step()
        if self.report.stages.get(stage, {}).get("status") == "cached":
            return  # _cached recorded it: do not overwrite it with "done"
        self.report.stages[stage] = {
            "status": "done",
            "seconds": round(time.monotonic() - started, 1),
            **(detail or {}),
        }

    async def _run_stages(self) -> None:
        steps = {
            Stage.GATHER: self._gather,
            Stage.CLASSIFY: self._classify,
            Stage.SELECT: self._select,
            Stage.SCRIPT: self._script,
            Stage.VOICE: self._voice,
            Stage.PUBLISH: self._publish,
        }
        for stage in self.stages:
            await self._timed(stage, steps[stage])

    async def _gather(self) -> dict[str, Any] | None:
        if self._cached(Stage.GATHER, Workspace.ARTICLES):
            return None
        sources = load_sources(self.settings.sources_file)
        if self.options.sources_filter:
            wanted = {name.lower() for name in self.options.sources_filter}
            sources = [s for s in sources if s.name.lower() in wanted]
        self.notify(Stage.GATHER, f"reading {len(sources)} sources through Aixy")
        instructions = await self._instruction_set()
        tools = await self._tools_session()
        articles = await gather(
            self.llm,
            tools,
            sources,
            day=self.options.day,
            max_chars=self.settings.tool_result_max_chars,
            concurrency=self.settings.concurrency,
            instructions=instructions,
            web_provider=self.settings.web_provider,
        )
        if not articles.articles:
            raise EmptyEpisodeError("No articles were gathered from any source")
        self.workspace.save(Workspace.ARTICLES, articles)
        return {"articles": len(articles.articles), "sources": len(sources)}

    async def _classify(self) -> dict[str, Any] | None:
        if self._cached(Stage.CLASSIFY, Workspace.STORIES):
            return None
        articles = self.workspace.load(Workspace.ARTICLES, ArticleSet)
        instructions = await self._instruction_set()
        self.notify(Stage.CLASSIFY, f"classifying {len(articles.articles)} articles")
        stories = await classify(
            self.llm,
            articles,
            concurrency=self.settings.concurrency,
            instructions=instructions,
        )
        if not stories.stories:
            raise EmptyEpisodeError("No article could be classified")
        self.workspace.save(Workspace.STORIES, stories)
        return {"stories": len(stories.stories)}

    async def _select(self) -> dict[str, Any] | None:
        # Selection is deterministic and instant: always recompute it so CLI options apply.
        stories = self.workspace.load(Workspace.STORIES, StorySet)
        selection = select(
            stories,
            max_stories=self.options.max_stories,
            per_category=self.options.per_category,
            min_relevance=self.options.min_relevance,
        )
        if not selection.stories:
            raise EmptyEpisodeError("No story passed the editorial selection")
        if self.options.editorial:
            instructions = await self._instruction_set()
            self.notify(Stage.SELECT, "an editorial agent is reviewing the lineup")
            selection = await editorial_pass(
                self.llm,
                selection,
                alternates=runners_up(stories, selection),
                day=self.options.day,
                settings=self.settings,
                instructions=instructions,
            )
        if self._selection_changed(selection):
            # Script and audio were written for another lineup: drop them so they are redone.
            self.workspace.discard(
                Workspace.SCRIPT, Workspace.SCRIPT_TEXT, Workspace.AUDIO_MANIFEST
            )
            self.notify(Stage.SELECT, "the lineup changed: the script and voice will be redone")
        self.workspace.save(Workspace.SELECTION, selection)
        self.notify(Stage.SELECT, f"{len(selection.stories)} stories on air")
        return {"selected": len(selection.stories), "good_news": selection.good_news is not None}

    def _selection_changed(self, selection: Selection) -> bool:
        if not self.workspace.has(Workspace.SELECTION):
            return False
        try:
            previous = self.workspace.load(Workspace.SELECTION, Selection)
        except CheckpointError:
            return True
        return previous != selection

    async def _script(self) -> dict[str, Any] | None:
        if self._cached(Stage.SCRIPT, Workspace.SCRIPT):
            return None
        selection = self.workspace.load(Workspace.SELECTION, Selection)
        instructions = await self._instruction_set()
        self.notify(Stage.SCRIPT, "writing the script with audio tags")
        script = await write_script(
            self.llm,
            selection,
            day=self.options.day,
            settings=self.settings,
            instructions=instructions,
        )
        self.workspace.save(Workspace.SCRIPT, script)
        self.workspace.write_text(Workspace.SCRIPT_TEXT, script.as_text() + "\n")
        # Published artifacts present the old script; saved paid audio remains fingerprint-safe.
        self.workspace.discard(Workspace.EPISODE, Workspace.SHOW_NOTES)
        self.report.outputs["script"] = str(self.workspace.path(Workspace.SCRIPT_TEXT))
        return {"segments": len(script.segments), "characters": len(script.as_text())}

    async def _voice(self) -> dict[str, Any] | None:
        if not self.options.regenerate_audio and self._cached(
            Stage.VOICE, Workspace.AUDIO_MANIFEST
        ):
            return None
        instructions = await self._instruction_set()
        tools = await self._tools_session()
        script = self.workspace.load(Workspace.SCRIPT, Script)
        if self.options.regenerate_audio:
            removed = reset_audio(self.workspace.audio_dir)
            self.notify(Stage.VOICE, f"discarded {removed} saved audio files; generating again")
        voice = (
            self.workspace.load(VOICE, Voice)
            if self.workspace.has(VOICE) and not self.options.fresh
            else None
        )
        legacy_resume = False
        if voice is not None and not voice.catalog_verified:
            if has_paid_audio_state(self.workspace.audio_dir):
                legacy_resume = True
                self.notify(Stage.VOICE, "resuming paid audio with the original voice")
            elif voice.voice_id != self.settings.voice_id:
                self.notify(
                    Stage.VOICE, "the saved voice predates catalog validation; choosing again"
                )
                voice = None
        if voice is None:
            self.notify(Stage.VOICE, "choosing a host voice through Aixy")
            voice = await choose_voice(self.llm, tools, self.settings, instructions=instructions)
            self.workspace.save(VOICE, voice)
        model = self.settings.tts_model or "the discovered provider's default model"
        self.notify(Stage.VOICE, f"generating speech with {model}")
        manifest = await synthesize(
            tools,
            script,
            voice,
            audio_dir=self.workspace.audio_dir,
            settings=self.settings,
            allow_new=not legacy_resume,
        )
        self.workspace.save(Workspace.AUDIO_MANIFEST, manifest)
        # Notes still match the unchanged script, but the mastered audio no longer matches.
        self.workspace.discard(Workspace.EPISODE)
        return {"chunks": len(manifest.chunks), "voice": voice.name or voice.voice_id}

    async def _publish(self) -> dict[str, Any] | None:
        episode_path = self.workspace.path(Workspace.EPISODE)
        notes_path = self.workspace.path(Workspace.SHOW_NOTES)
        reuse_episode = not self.options.fresh and self.workspace.has(Workspace.EPISODE)
        reuse_notes = not self.options.fresh and self.workspace.has(Workspace.SHOW_NOTES)
        if reuse_episode and reuse_notes:
            # A completed run is fully offline: no MCP connection merely to reload instructions.
            self.report.stages[Stage.PUBLISH] = {"status": "cached"}
            self.report.outputs.update(
                {"episode": str(episode_path), "show_notes": str(notes_path)}
            )
            self.notify(Stage.PUBLISH, "reusing the mastered episode and show notes")
            return None

        # Only regenerating notes needs the remote publish template. Remastering alone can reuse
        # the existing listener-facing notes without opening MCP.
        instructions = None if reuse_notes else await self._instruction_set()
        if reuse_episode:
            episode = episode_path
        else:
            manifest = self.workspace.load(Workspace.AUDIO_MANIFEST, AudioManifest)
            episode = master_episode(
                manifest,
                audio_dir=self.workspace.audio_dir,
                target=episode_path,
                intro=self.options.intro,
            )
        if reuse_notes:
            notes = notes_path
        else:
            assert instructions is not None
            script = self.workspace.load(Workspace.SCRIPT, Script)
            selection = self.workspace.load(Workspace.SELECTION, Selection)
            notes = self.workspace.write_text(
                Workspace.SHOW_NOTES,
                show_notes(
                    script,
                    selection,
                    day=self.options.day,
                    settings=self.settings,
                    instructions=instructions,
                ),
            )
        self.report.outputs.update({"episode": str(episode), "show_notes": str(notes)})
        self.notify(Stage.PUBLISH, f"episode ready: {episode}")
        return None
