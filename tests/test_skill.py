from __future__ import annotations

import json
import traceback

import pytest

from daily_podcast.aixy import AixyToolError
from daily_podcast.skill import ProductionSkill
from tests.skill_fixtures import (
    PUBLISH_PATH,
    ROOT_INSTRUCTIONS,
    SHOW_PATH,
    SKILL_NAME,
    TEST_REFERENCES,
    SkillDocuments,
)


async def load(tools: SkillDocuments) -> ProductionSkill:
    return await ProductionSkill.load(tools, SKILL_NAME)


def assert_private_text_is_hidden(error: AixyToolError, caplog, private_text: str) -> None:
    formatted_traceback = "".join(traceback.format_exception(error))
    assert private_text not in str(error)
    assert private_text not in formatted_traceback
    assert private_text not in caplog.text
    assert len(str(error)) <= 300
    assert error.__cause__ is None
    assert error.__suppress_context__


async def test_loading_fetches_the_root_and_each_reference_once_for_all_renders():
    tools = SkillDocuments()
    skill = await load(tools)

    skill.prompt("classify")
    skill.prompt("script", show_name="Bitácora", today="hoy", segment_chars=450, target_words=900)
    skill.publish(title="T", show_name="Bitácora", today="hoy", stories="S", good_news="G")

    assert tools.skill_calls == [
        None,
        SHOW_PATH,
        "references/gather.md",
        "references/classify.md",
        "references/editorial.md",
        "references/script.md",
        "references/voice.md",
        PUBLISH_PATH,
    ]
    assert skill.version == "1.0.0"


async def test_a_later_load_fetches_the_new_published_version_instead_of_using_process_cache():
    tools = SkillDocuments(version="1.0.0")
    first = await load(tools)
    tools.version = "2.0.0"
    tools.overrides[SHOW_PATH] = '{"name": "Nueva Bitácora"}'

    second = await load(tools)

    assert first.version == "1.0.0"
    assert second.version == "2.0.0"
    assert second.show_name() == "Nueva Bitácora"
    assert len(tools.skill_calls) == 16


async def test_mixed_document_versions_fail_the_whole_load():
    tools = SkillDocuments(versions={"references/script.md": "2.0.0"})

    with pytest.raises(AixyToolError, match=r"one version|same version"):
        await load(tools)


async def test_the_complete_instruction_set_is_bounded():
    tools = SkillDocuments(overrides={path: "x" * 90_000 for path in TEST_REFERENCES_WITHOUT_SHOW})

    with pytest.raises(AixyToolError, match="500000 bytes"):
        await load(tools)


async def test_common_guidance_prepends_model_prompts_but_not_show_notes():
    skill = await load(SkillDocuments())

    prompt = skill.prompt("classify")
    notes = skill.publish(title="T", show_name="Bitácora", today="hoy", stories="S", good_news="G")

    assert prompt == f"{ROOT_INSTRUCTIONS}\n\nREMOTE CLASSIFY: classify the supplied article"
    assert notes.startswith("REMOTE NOTES\n")
    assert ROOT_INSTRUCTIONS not in notes


async def test_missing_template_values_use_a_safe_actionable_diagnostic(caplog):
    private_placeholder = "PRIVATE_REMOTE_PLACEHOLDER"
    path = "references/classify.md"
    tools = SkillDocuments(overrides={path: f"Use ${private_placeholder}"})

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match="skill_template_missing_value") as caught,
    ):
        await load(tools)

    message = str(caught.value)
    assert path in message
    assert "PODCAST_SKILL" in message
    assert "Agents → Skills" in message
    assert_private_text_is_hidden(caught.value, caplog, private_placeholder)


async def test_invalid_template_syntax_uses_a_safe_actionable_diagnostic(caplog):
    private_placeholder = "PRIVATE_REMOTE_PLACEHOLDER"
    path = "references/classify.md"
    tools = SkillDocuments(overrides={path: f"Broken ${{{private_placeholder}"})

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match="skill_template_invalid") as caught,
    ):
        await load(tools)

    message = str(caught.value)
    assert path in message
    assert "PODCAST_SKILL" in message
    assert "Agents → Skills" in message
    assert_private_text_is_hidden(caught.value, caplog, private_placeholder)


async def test_malformed_show_json_uses_a_safe_actionable_diagnostic(caplog):
    private_text = "PRIVATE show.json editorial payload"
    content = '{"name":"' + private_text + '","ignored":'
    tools = SkillDocuments(overrides={SHOW_PATH: content})

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match="skill_show_malformed_json") as caught,
    ):
        await load(tools)

    message = str(caught.value)
    assert SHOW_PATH in message
    assert "PODCAST_SKILL" in message
    assert "Agents → Skills" in message
    assert_private_text_is_hidden(caught.value, caplog, private_text)


async def test_show_json_integer_limit_errors_are_normalized_at_load_level(caplog):
    private_text = "PRIVATE nested show.json payload"
    content = (
        '{"name":"Bitácora","private":"'
        + private_text
        + '","nested":{"number":'
        + "9" * 5_000
        + "}}"
    )

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match="skill_show_malformed_json") as caught,
    ):
        await load(SkillDocuments(overrides={SHOW_PATH: content}))

    assert_private_text_is_hidden(caught.value, caplog, private_text)


async def test_decoded_show_name_rejects_unpaired_surrogates_at_load_level(caplog):
    private_text = "PRIVATE decoded show name"
    content = json.dumps({"name": private_text + chr(0xD800)}, ensure_ascii=True)
    assert content.isascii()

    with (
        caplog.at_level("DEBUG"),
        pytest.raises(AixyToolError, match="skill_show_name_invalid_text") as caught,
    ):
        await load(SkillDocuments(overrides={SHOW_PATH: content}))

    assert SHOW_PATH in str(caught.value)
    assert "PODCAST_SKILL" in str(caught.value)
    assert "Agents → Skills" in str(caught.value)
    assert_private_text_is_hidden(caught.value, caplog, private_text)


@pytest.mark.parametrize("content", ["{}", '{"name": ""}', "[]"])
async def test_show_configuration_requires_a_nonempty_remote_name(content):
    tools = SkillDocuments(overrides={SHOW_PATH: content})

    with pytest.raises(AixyToolError, match=r"references/show\.json.*name"):
        await load(tools)


async def test_an_explicit_show_name_overrides_the_remote_default():
    skill = await load(SkillDocuments())
    assert skill.show_name() == "Bitácora"
    assert skill.show_name("Explicit show") == "Explicit show"


TEST_REFERENCES_WITHOUT_SHOW = tuple(path for path in TEST_REFERENCES if path != SHOW_PATH)
