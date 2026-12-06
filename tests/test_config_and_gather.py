from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from daily_podcast.config import ConfigError, Settings
from daily_podcast.models import Category, Classification, Sentiment, Source
from daily_podcast.pipeline.gather import _accept_articles, _same_site, gather_source
from daily_podcast.skill import ProductionSkill
from tests.skill_fixtures import ROOT_INSTRUCTIONS, SKILL_NAME, SkillDocuments
from tests.test_capabilities import GatewayFake

DAY = date(2026, 11, 20)
RTVE = Source(
    name="RTVE",
    url="https://www.rtve.es/noticias/ultimas-noticias/",
    link_pattern=r"^https://www\.rtve\.es/noticias/{today_compact}/[a-z0-9-]+/\d+\.shtml$",
)
OPEN = Source(name="Open", url="https://example.com/")


def test_secrets_do_not_appear_in_the_repr():
    text = repr(Settings(aixy_api_key="sk-secret-value", aixy_mcp_token="tok-secret-value"))
    assert "secret" not in text


@pytest.mark.parametrize(
    ("name", "value"),
    [("TTS_CHUNK_CHARS", "0"), ("TTS_CHUNK_CHARS", "-5"), ("PODCAST_CONCURRENCY", "0")],
)
def test_non_positive_numbers_are_rejected(name, value):
    with pytest.raises(ConfigError, match=name):
        Settings.from_env({name: value})


def test_a_non_integer_is_rejected():
    with pytest.raises(ConfigError, match="integer"):
        Settings.from_env({"TTS_CHUNK_CHARS": "lots"})


def test_the_web_provider_is_optional_and_discovered_by_default():
    assert Settings.from_env({}).web_provider is None
    assert Settings.from_env({"AIXY_WEB_PROVIDER": "exa"}).web_provider == "exa"


def test_the_remote_skill_is_configurable_and_the_show_name_has_no_local_default():
    settings = Settings.from_env({})
    assert settings.skill_name == "daily-podcast-production"
    assert settings.show_name is None

    configured = Settings.from_env({"PODCAST_SKILL": "another-skill", "PODCAST_NAME": "Explicit"})
    assert configured.skill_name == "another-skill"
    assert configured.show_name == "Explicit"


def test_cloudflare_does_not_inject_a_local_show_name_or_hide_the_skill_setting():
    root = Path(__file__).parents[1]
    worker = (root / "deploy/cloudflare/src/index.ts").read_text()
    wrangler = (root / "wrangler.jsonc").read_text()

    assert 'PODCAST_NAME: this.env.PODCAST_NAME ?? ""' in worker
    assert 'PODCAST_SKILL: this.env.PODCAST_SKILL ?? ""' in worker
    assert '"PODCAST_NAME":' not in wrangler


def test_the_speech_provider_and_model_are_discovered_unless_pinned():
    settings = Settings.from_env({})
    assert settings.tts_provider is None
    assert settings.tts_model is None
    assert Settings.from_env({"AIXY_TTS_PROVIDER": "cartesia"}).tts_provider == "cartesia"
    assert Settings.from_env({"SPEECH_MODEL": "m1"}).tts_model == "m1"
    assert Settings.from_env({"SPEECH_VOICE_ID": "v1"}).voice_id == "v1"


def test_the_old_elevenlabs_variable_names_still_work_as_aliases():
    settings = Settings.from_env({"ELEVENLABS_MODEL": "eleven_v3", "ELEVENLABS_VOICE_ID": "v1"})
    assert settings.tts_model == "eleven_v3"
    assert settings.voice_id == "v1"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://example.com/a", True),
        ("http://www.example.com/a", True),
        ("https://news.example.com/a", True),
        ("https://evil.test/a", False),
        ("https://example.com.evil.test/a", False),
        ("javascript:alert(1)", False),
        ("ftp://example.com/a", False),
        ("not a url", False),
    ],
)
def test_only_links_on_the_sources_own_site_are_accepted(url, expected):
    assert _same_site(url, OPEN) is expected


def test_articles_off_site_or_off_pattern_are_rejected_even_without_a_pattern():
    good = "https://www.rtve.es/noticias/20261120/ley/123.shtml"
    raw = {
        "articles": [
            {"url": good, "title": "ok", "summary": "s"},
            {"url": "https://evil.test/20261120/x/1.shtml", "title": "bad", "summary": "s"},
            {
                "url": "https://www.rtve.es/noticias/20261119/old/9.shtml",
                "title": "old",
                "summary": "s",
            },
        ]
    }
    accepted, rejected = _accept_articles(RTVE, DAY, raw)
    assert [a.url for a in accepted] == [good]
    assert len(rejected) == 2

    accepted, rejected = _accept_articles(
        OPEN, DAY, {"articles": [{"url": "https://evil.test/x", "title": "t", "summary": "s"}]}
    )
    assert accepted == [] and len(rejected) == 1


def test_the_researchers_classification_travels_with_the_article():
    good = "https://www.rtve.es/noticias/20261120/ley/123.shtml"
    raw = {
        "articles": [
            {
                "url": good,
                "title": "ok",
                "summary": "s",
                "category": "politics",
                "sentiment": "Positive",
                "relevance": 4,
                "reason": "reforma",
            }
        ]
    }
    accepted, _ = _accept_articles(RTVE, DAY, raw)
    assert accepted[0].classification == Classification(
        category=Category.POLITICS, sentiment=Sentiment.POSITIVE, relevance=4, reason="reforma"
    )


def test_an_invalid_classification_is_dropped_but_the_article_is_kept():
    good = "https://www.rtve.es/noticias/20261120/ley/123.shtml"
    raw = {
        "articles": [
            {"url": good, "title": "ok", "summary": "s", "category": "POLITICS", "relevance": 9}
        ]
    }
    accepted, _ = _accept_articles(RTVE, DAY, raw)
    assert accepted[0].classification is None  # the classify stage will redo it


def test_max_tokens_is_optional_and_validated(monkeypatch):
    monkeypatch.delenv("AIXY_MAX_TOKENS", raising=False)
    assert Settings.from_env().max_tokens is None
    monkeypatch.setenv("AIXY_MAX_TOKENS", "4000")
    assert Settings.from_env().max_tokens == 4000
    monkeypatch.setenv("AIXY_MAX_TOKENS", "lots")
    with pytest.raises(ConfigError, match="AIXY_MAX_TOKENS"):
        Settings.from_env()


async def test_gather_uses_the_remote_reference_and_runtime_placeholders(monkeypatch):
    instructions = await ProductionSkill.load(SkillDocuments(), SKILL_NAME)
    captured = {}

    async def fake_run_agent(llm, *, system, user, tools, max_steps):
        captured["system"] = system
        return []

    monkeypatch.setattr("daily_podcast.pipeline.gather.run_agent", fake_run_agent)
    await gather_source(
        None,
        GatewayFake(),
        OPEN,
        day=DAY,
        max_chars=1000,
        providers=frozenset({"acme"}),
        instructions=instructions,
    )

    assert captured["system"].startswith(ROOT_INSTRUCTIONS)
    assert "REMOTE GATHER: max 8 on 2026-11-20" in captured["system"]
