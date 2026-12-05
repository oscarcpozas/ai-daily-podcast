"""Remote skill responses used by pipeline tests; no production prompt fallback lives here."""

from __future__ import annotations

from daily_podcast.aixy.mcp import SkillDocument

SKILL_NAME = "daily-podcast-production"
ROOT_INSTRUCTIONS = "REMOTE ROOT: follow the shared production guidance."
SHOW_PATH = "references/show.json"
PUBLISH_PATH = "references/publish.md"
TEST_REFERENCES = {
    SHOW_PATH: '{"name": "Bitácora"}',
    "references/gather.md": "REMOTE GATHER: max $max_articles on $today",
    "references/classify.md": "REMOTE CLASSIFY: classify the supplied article",
    "references/editorial.md": "REMOTE EDITORIAL: $show_name on $today",
    "references/script.md": (
        "REMOTE SCRIPT: $show_name on $today; $segment_chars chars; $target_words words. "
        "Open only with: Hola, esto es $show_name."
    ),
    "references/voice.md": "REMOTE VOICE: choose the host for $show_name",
    PUBLISH_PATH: ("REMOTE NOTES\n# $title\n$show_name · $today\n$stories\nGOOD NEWS\n$good_news"),
}


class SkillDocuments:
    """A fake ``AixyTools.aixy_skills`` backed by explicit test documents."""

    def __init__(
        self,
        *,
        version: str = "1.0.0",
        overrides: dict[str, str] | None = None,
        versions: dict[str, str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.version = version
        self.overrides = overrides or {}
        self.versions = versions or {}
        self.error = error
        self.skill_calls: list[str | None] = []

    async def aixy_skills(self, name: str, *, path: str | None = None) -> SkillDocument:
        self.skill_calls.append(path)
        if self.error is not None:
            raise self.error
        if path is None:
            return SkillDocument(
                name,
                self.version,
                ROOT_INSTRUCTIONS,
                files=tuple(TEST_REFERENCES),
            )
        return SkillDocument(
            name,
            self.versions.get(path, self.version),
            self.overrides.get(path, TEST_REFERENCES[path]),
            path=path,
        )
