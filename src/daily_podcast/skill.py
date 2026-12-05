"""The per-run, remote-only production instruction set loaded through Aixy MCP."""

from __future__ import annotations

import json
from dataclasses import dataclass
from string import Template
from typing import Any

from daily_podcast.aixy.mcp import AixyToolError, AixyTools

MAX_SKILL_TOTAL_BYTES = 500_000
SHOW_PATH = "references/show.json"
PUBLISH_PATH = "references/publish.md"
REFERENCE_PATHS = (
    SHOW_PATH,
    "references/gather.md",
    "references/classify.md",
    "references/editorial.md",
    "references/script.md",
    "references/voice.md",
    PUBLISH_PATH,
)


@dataclass(frozen=True)
class ProductionSkill:
    """One consistent published skill version, cached for a single episode run."""

    name: str
    version: str
    instructions: str
    references: dict[str, str]
    remote_show_name: str

    @classmethod
    async def load(cls, tools: AixyTools, name: str) -> ProductionSkill:
        """Fetch the root and all references afresh; callers cache the result for one run."""
        documents = [await tools.aixy_skills(name)]
        for path in REFERENCE_PATHS:
            document = await tools.aixy_skills(name, path=path)
            documents.append(document)
            if document.version != documents[0].version:
                raise AixyToolError(
                    f"Aixy skill {name!r} returned mixed versions while loading; every document "
                    "must come from the same version. Run again to load one published version."
                )
        if any(document.name != name for document in documents):
            raise AixyToolError(f"Aixy returned a different skill while loading {name!r}.")
        total = sum(document.size for document in documents)
        if total > MAX_SKILL_TOTAL_BYTES:
            raise AixyToolError(
                f"Aixy skill {name!r} exceeds the {MAX_SKILL_TOTAL_BYTES} bytes total limit; "
                "shorten its documents in Agents → Skills and publish a new version."
            )

        root = documents[0]
        references: dict[str, str] = {}
        for document in documents[1:]:
            if document.path is None:
                raise AixyToolError(f"Aixy skill {name!r} returned a reference without a path.")
            references[document.path] = document.content
        skill = cls(
            name=name,
            version=root.version,
            instructions=root.content,
            references=references,
            remote_show_name=cls._read_show_name(references[SHOW_PATH]),
        )
        # Validate every template before any model or paid voice work. Each reference may use its
        # documented runtime values and nothing else; unknown placeholders are a package error.
        placeholders = {
            "references/gather.md": ("max_articles", "today"),
            "references/classify.md": (),
            "references/editorial.md": ("show_name", "today"),
            "references/script.md": (
                "show_name",
                "today",
                "segment_chars",
                "target_words",
            ),
            "references/voice.md": ("show_name",),
            PUBLISH_PATH: ("title", "show_name", "today", "stories", "good_news"),
        }
        for path, names in placeholders.items():
            skill._render(path, {key: "validation" for key in names})
        return skill

    @staticmethod
    def _read_show_name(content: str) -> str:
        try:
            data: Any = json.loads(content)
        except ValueError:
            raise AixyToolError(
                f"Aixy skill {SHOW_PATH} is malformed JSON [skill_show_malformed_json]. "
                "Check PODCAST_SKILL and edit the show configuration under Agents → Skills, "
                "then publish a new version."
            ) from None
        name = data.get("name") if isinstance(data, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise AixyToolError(f"Aixy skill {SHOW_PATH} must be an object with a nonempty 'name'.")
        name = name.strip()
        try:
            name.encode("utf-8")
        except UnicodeEncodeError:
            raise AixyToolError(
                f"Aixy skill {SHOW_PATH} has a show 'name' that is not valid UTF-8 text "
                "[skill_show_name_invalid_text]. Check PODCAST_SKILL and replace it under "
                "Agents → Skills, then publish a new version."
            ) from None
        return name

    def show_name(self, override: str | None = None) -> str:
        """An explicit PODCAST_NAME wins; otherwise the remote show.json owns the name."""
        return override.strip() if override and override.strip() else self.remote_show_name

    def _render(self, path: str, values: dict[str, object]) -> str:
        try:
            return Template(self.references[path]).substitute(
                {key: str(value) for key, value in values.items()}
            )
        except KeyError:
            raise AixyToolError(
                f"Aixy skill template {path} references an unavailable value "
                "[skill_template_missing_value]. Check PODCAST_SKILL and the documented "
                "placeholders under Agents → Skills, then publish a new version."
            ) from None
        except ValueError:
            raise AixyToolError(
                f"Aixy skill template {path} has invalid placeholder syntax "
                "[skill_template_invalid]. Check PODCAST_SKILL and edit it under Agents → Skills, "
                "then publish a new version."
            ) from None

    def prompt(self, stage: str, **values: object) -> str:
        """Render a model-stage reference with the root's common guidance prepended."""
        path = f"references/{stage}.md"
        if stage not in {"gather", "classify", "editorial", "script", "voice"}:
            raise ValueError(f"Unknown model-stage instruction reference: {stage}")
        rendered = self._render(path, values)
        return f"{self.instructions.rstrip()}\n\n{rendered}".strip()

    def publish(self, **values: object) -> str:
        """Render listener-facing notes; root model guidance is deliberately not included."""
        return self._render(PUBLISH_PATH, values)
