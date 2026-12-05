# AI Daily Podcast

A daily Spanish news podcast, produced end-to-end by an AI agent: it reads trusted sources,
classifies and selects the stories, writes the script, voices it and masters the episode.

**Every model call and every tool runs through [Aixy](https://aixy-gateway.com).** This project
has no direct provider keys: no OpenAI, no Anthropic, no ElevenLabs or TinyFish credentials. Aixy
provides the intelligence and the connectors behind one OpenAI-compatible endpoint and one MCP
server.

```
sources.toml ─► gather ─► classify ─► select ─► script ─► voice ─► publish
               (web tools   (sentiment,  (dedupe,   (audio      (speech       (mp3 + show
                via Aixy)    category)    balance)   tags)       via Aixy)      notes)
```

| Stage    | What it does                                                            | Reached through Aixy                        |
|----------|-------------------------------------------------------------------------|---------------------------------------------|
| gather   | One agent per trusted source reads its front page, extracts and classifies articles | MCP → whichever web connector is connected  |
| classify | Category, sentiment and relevance the researcher did not set            | inference → `aixy/podcast-agent`            |
| select   | Merges the same event across sources and balances topics; `--editorial` adds an agent | deterministic, no model call by default     |
| script   | Writes the episode with inline audio tags                               | inference → `aixy/podcast-agent`            |
| voice    | Picks a Spanish voice, then generates the speech chunk by chunk         | MCP → whichever speech provider is connected |
| publish  | Joins the chunks with the intro, masters the mp3, writes show notes     | local (ffmpeg)                              |

## Why Aixy

The agent asks Aixy for four things and nothing else:

- **One routing model.** The code requests `aixy/podcast-agent`, a virtual route in Aixy that
  decides which underlying models answer. Changing those models is configured in Aixy, not in
  this code.
- **The production skill.** Model-stage instructions, the show name and the show-notes template
  come from `daily-podcast-production` through Aixy's `aixy_skills` MCP helper. There is no local
  prompt or presentation fallback; a new published version is picked up by the next CLI invocation.
- **Connectors without provider credentials in the code.** The connectors are connected once in
  Aixy. The agent discovers their actions over MCP at runtime and runs them through Aixy's
  `aixy_execute_tool`. There is no provider SDK and no provider key here.
- **No connector is hardcoded — for anything.** Each stage describes a capability: read a web
  page, list voices, generate speech, poll a job. Aixy's discovery picks the connected provider
  that serves it. Swap the web reader or the speech provider in Aixy and the next run uses it,
  with no code change and no redeploy. The speech model and the argument names are inferred from
  the discovered action's own schema, so nothing in the repo says which provider answered.
  `AIXY_WEB_PROVIDER` / `AIXY_TTS_PROVIDER` only pin one when an account has several.
- **Visibility per run.** Each run prints its Aixy session id, the number of model calls and the
  tokens used, broken down by routed model, and records them in `run.json`.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- [ffmpeg](https://ffmpeg.org/) for mastering: `brew install ffmpeg`
- An Aixy account with a project key (for the routing model), a personal MCP token, the
  `daily-podcast-production` skill under **Agents → Skills**, and two connectors: one that can
  read the web and one that can generate speech

## Quick start

```bash
git clone https://github.com/oscarcpozas/ai-daily-podcast.git
cd ai-daily-podcast
uv sync
cp .env.example .env          # then fill in AIXY_API_KEY and AIXY_MCP_TOKEN

uv run daily-podcast doctor   # checks the config, the routing model and the connectors
uv run daily-podcast run      # writes out/<date>/episode.mp3
```

Useful options:

```bash
uv run daily-podcast run --date 2026-11-20          # another day
uv run daily-podcast run --until script             # stop after a stage
uv run daily-podcast run --source "RTVE" --fresh    # one source, ignore checkpoints
uv run daily-podcast run --editorial                # an agent reviews the lineup
uv run daily-podcast sources                        # list the trusted sources
```

Each stage writes a checkpoint under `out/<date>/`, so an interrupted run resumes at the stage
where it stopped. If you change the lineup (for example `--max-stories 5`), the script and the
audio that belonged to the old lineup are discarded and redone.

Speech is the one stage that spends credits, so it is handled conservatively:

- Each chunk's job is saved to `audio/jobs.json` before it is polled, so a retry polls the same
  job instead of generating the audio twice.
- Audio is matched to its chunk by a fingerprint of the text, the voice and the model. Audio for
  other text or another voice is never reused.
- `--fresh` redoes every stage, including the script and the voice choice. The model rewrites the
  script, so expect new audio and new credits. `--regenerate-audio` discards the saved audio and
  jobs and generates them again for the *same* script, for example after a provider outage.
- If the provider reports a job as failed, it is dropped from `jobs.json` and the next run
  generates that chunk again.

## Run it on Cloudflare

[![Deploy to Cloudflare](https://deploy.workers.cloudflare.com/button)](https://deploy.workers.cloudflare.com/?url=https://github.com/oscarcpozas/ai-daily-podcast)

One click clones the repository into your account, provisions an R2 bucket, builds the container
image and deploys a Worker whose Cron Trigger produces an episode every morning: the Workflow
drives the pipeline stage by stage, each stage with its own retries, and the audio ends up in R2.

The pipeline runs unmodified inside a Container, because ffmpeg and the Aixy SDKs need a real
Python runtime (Python Workers run on Pyodide). Add the two Aixy secrets, make the production skill
available under **Agents → Skills**, edit `sources.toml`, and it is your own show about whatever
you point it at.

Pieces, costs and known limits: [`deploy/cloudflare/README.md`](deploy/cloudflare/README.md).

## Configuration

- **`sources.toml`**: the trusted sources. Each entry has a `name`, a `url` and an optional
  `link_pattern` regex that article URLs must match. `{today}` and `{today_compact}` are replaced
  with the episode date.
- **`.env`**: credentials and overrides. See [`.env.example`](.env.example) for every variable.
  `AIXY_WEB_PROVIDER` and `AIXY_TTS_PROVIDER` pin the connectors that read the web and serve
  speech; leave them empty and Aixy's discovery picks whichever connected provider serves each
  capability. `SPEECH_VOICE_ID` pins a voice (otherwise an agent chooses one) and `SPEECH_MODEL`
  pins a speech model (otherwise the discovered action's own default is used). The file wins
  over exported variables: a stale
  `export AIXY_API_KEY=...` from another project no longer shadows it, and `doctor` prints which
  source each credential came from.

### Remote production skill

Edit and publish `daily-podcast-production` in the Aixy dashboard under **Agents → Skills**. MCP is
read-only here: it loads the published package but does not create versions or write edits. Each
new CLI invocation fetches the current package, so instruction changes need no repository
deployment.

The package has a root `SKILL.md` plus seven references:

- `references/show.json` — show metadata; its `name` is the default show name.
- `references/gather.md`, `classify.md`, `editorial.md`, `script.md` and `voice.md` — model-stage
  system prompts. Root instructions are prepended to each one.
- `references/publish.md` — the complete show-notes `string.Template` output template. Root
  instructions are not added to this listener-facing output.

`PODCAST_SKILL` selects another published skill; `PODCAST_NAME` is optional and overrides
`show.json` only when explicitly set. The local prompt-template directory has been removed: a
missing or malformed remote package fails the run instead of silently using stale instructions.
Version consistency and caching are scoped to one CLI invocation, which reuses one version for all
the work it performs. Each Cloudflare Workflow stage starts a separate CLI invocation, so a newly
published version is picked up by the next invocation; there is no workflow-wide version pin.
A completed episode whose mastered audio and show notes are both checkpointed can be reused
without opening MCP.

### Routing model targets

`AIXY_MODEL` (default `aixy/podcast-agent`) is a routing model, and the models behind it decide
whether a run can finish:

- **Point it at non-reasoning targets** (`qwen-flash`, `claude-haiku`). Reasoning targets
  (`deepseek-v4*`, `glm-5.3`) spend the whole token budget on `reasoning_content`: the gateway
  returns empty `content`, and with a real reading step (tools plus a 10–26 KB tool result) they
  reason past the 30 s per-target timeout, so every target fails and the run dies with
  `502 - Every eligible routing target failed`.
- A `502` from the route is therefore usually a configuration signal, not a transient one:
  re-check the target list before retrying.

## Layout

```
src/daily_podcast/
  aixy/        LLM client, MCP client (discovery, execution, retries, skill loading),
               capability discovery and the tool-use agent loop
  pipeline/    one module per stage; pipeline mechanics, not editorial instructions
  skill.py     validates and renders the remote production instruction set
  runner.py    wires the stages and checkpoints them
  cli.py       the `daily-podcast` command
assets/        intro jingle
docs/          architecture diagram of the first version
deploy/cloudflare/   Worker, Workflow and container image for the Cloudflare deployment
wrangler.jsonc       what the Deploy to Cloudflare button reads
```

## Development

```bash
uv run pytest        # unit tests: no network, no credentials needed
uv run ruff check    # lint
uv run ruff format   # format
uv run pyright       # type check
npm install && npm run typecheck   # the Cloudflare Worker in deploy/cloudflare
```

## License

MIT. See [LICENSE](LICENSE). © 2026 Óscar Caballero.
