from __future__ import annotations

from datetime import date
from types import SimpleNamespace

from daily_podcast.config import Settings
from daily_podcast.models import Script, ScriptSegment
from daily_podcast.pipeline.script import write_script
from daily_podcast.skill import ProductionSkill
from tests.skill_fixtures import ROOT_INSTRUCTIONS, SHOW_PATH, SKILL_NAME, SkillDocuments
from tests.test_select import _lineup

DAY = date(2026, 11, 20)


class ScriptLLM:
    def __init__(self) -> None:
        self.system = ""
        self.model = "test"
        self.usage = SimpleNamespace(as_dict=lambda: {})

    async def complete_json(self, *, system, user, schema, attempts=2, max_tokens=None):
        self.system = system
        return Script(title="Remote title", segments=[ScriptSegment(kind="intro", text="Hola")])


async def test_script_intro_direction_and_default_show_name_come_from_the_remote_skill():
    tools = SkillDocuments(
        overrides={
            SHOW_PATH: '{"name": "Señal Remota"}',
            "references/script.md": (
                "REMOTE INTRO CONTRACT: open only with 'Arranque remoto para $show_name'. "
                "Date $today; $segment_chars chars; $target_words words."
            ),
        }
    )
    instructions = await ProductionSkill.load(tools, SKILL_NAME)
    selection, _ = _lineup()
    llm = ScriptLLM()

    await write_script(llm, selection, day=DAY, settings=Settings(), instructions=instructions)

    assert ROOT_INSTRUCTIONS in llm.system
    assert "REMOTE INTRO CONTRACT" in llm.system
    assert "Arranque remoto para Señal Remota" in llm.system
    assert "AI Daily Podcast" not in llm.system
