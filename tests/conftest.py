"""Test fixtures: a fake Aixy tool gateway and a sample script."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from daily_podcast.aixy.mcp import Action, ToolOutput
from tests.skill_fixtures import SkillDocuments

# A provider nobody has heard of, on purpose: the pipeline must run on whatever Aixy's discovery
# returns. Naming a real connector here would re-introduce the assumption under test.
GENERATE = "acme.generate_speech"
STATUS = "acme.speech_status"
VOICES = "acme.voices"

GENERATE_ACTION = Action(
    GENERATE,
    "Generate speech audio from a text prompt with a voice",
    {
        "properties": {
            "prompt": {"type": "string"},
            "voice_id": {"type": "string"},
            "model_id": {"type": "string", "enum": ["acme-1", "acme-2"]},
            "generations_count": {"type": "integer"},
            "flow_id": {"type": "string"},
        },
        "required": ["prompt", "model_id", "voice_id"],
    },
)
STATUS_ACTION = Action(STATUS, "Check the status of a running speech generation job")
VOICES_ACTION = Action(VOICES, "List the available text-to-speech voices")


class FakeTools(SkillDocuments):
    """Stands in for AixyTools: remote skills plus a fake speech provider through Aixy.

    ``search`` mimics Aixy's semantic search: each capability query returns the matching action,
    whatever its provider is called.
    """

    def __init__(self, *, fail_status=False, **skill_options):
        super().__init__(**skill_options)
        self.calls = []  # [(action, arguments)]
        self.fail_status = fail_status
        self._flow = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def search(self, query="", *, provider=None, category=None, limit=5):
        if "status" in query.lower():
            actions = [STATUS_ACTION]
        elif "list" in query.lower():
            actions = [VOICES_ACTION]
        else:
            actions = [GENERATE_ACTION]
        return [a for a in actions if provider is None or a.provider == provider][:limit]

    async def describe(self, name):
        return next(a for a in (GENERATE_ACTION, STATUS_ACTION, VOICES_ACTION) if a.name == name)

    async def execute(self, name, arguments):
        self.calls.append((name, arguments))
        if name == GENERATE:
            self._flow += 1
            text = f'{{"flow_id": "F{self._flow}", "session_ids": ["S{self._flow}"]}}'
            return ToolOutput(texts=[text])
        if self.fail_status:
            return ToolOutput(texts=['{"run": {"status": [{"has_failures": true}]}}'])
        return ToolOutput(
            texts=['{"run": {"status": [{"all_completed": true}]}}'],
            blobs=[("audio/mpeg", b"fake-mp3-audio")],
        )

    def generations(self):
        """How many paid generation calls were made."""
        return len([c for c in self.calls if c[0] == GENERATE])
