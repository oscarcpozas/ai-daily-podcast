"""``cli.load_environment``: the project's .env must win over a stale exported variable."""

from __future__ import annotations

import os
from datetime import UTC, datetime

from daily_podcast import cli
from daily_podcast.cli import load_environment
from daily_podcast.config import Settings
from daily_podcast.runner import RunReport


def test_the_env_file_overrides_an_exported_variable(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("AIXY_API_KEY=from-the-file\n", encoding="utf-8")
    monkeypatch.setenv("AIXY_API_KEY", "from-the-shell")

    assert load_environment(env) == str(env)
    assert os.environ["AIXY_API_KEY"] == "from-the-file"


def test_a_missing_env_file_leaves_the_environment_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("AIXY_API_KEY", "from-the-shell")

    assert load_environment(tmp_path / "nope.env") is None
    assert os.environ["AIXY_API_KEY"] == "from-the-shell"


def test_cli_uses_a_generic_label_until_remote_show_config_is_loaded(monkeypatch):
    titles: list[str] = []

    class CachedRun:
        _llm = None

        def __init__(self, settings, options, **_kwargs):
            self.report = RunReport(
                session_id="test",
                day=options.day,
                started_at=datetime.now(UTC),
            )

        async def run(self):
            return self.report

    monkeypatch.setattr(cli, "_setup", lambda _verbose: Settings())
    monkeypatch.setattr(cli, "EpisodeRun", CachedRun)
    monkeypatch.setattr(cli.console, "rule", titles.append)

    cli.run(day="2026-11-20")

    assert len(titles) == 1
    assert "Daily podcast" in titles[0]
    assert "None" not in titles[0]
