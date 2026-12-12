# Hermes fleet model routing (SSoT)

**Status:** live
**Applied:** 2026-12-11
**Audience:** operators changing chat, cron, delegation, or auxiliary models
**Mirror:** `~/infrastructure/docs/superpowers/runbooks/hermes-model-routing.md`

This file wins over skills and old runbooks. Board cards run the assignee profile's `model`. `delegate_task` children run `delegation`, and they do not inherit the parent's chat fallback. A missing auxiliary block inherits the seat.

## Why this split

xAI will not hold the board. Last measured week the board profiles made about 38,000 calls and root delegation about 54,000. The Heavy pool is shared with Grokbot. Volume homes therefore have no xAI fallback: the week Ollama 429s, the card pauses instead of moving onto that pool.

`grok-4.5` is not a hop. The "request format rejected" notice is a dead API-key sibling, and the turn already lands on deepseek. `grok-build-0.1` and `grok-code-fast-1` 404. There is no local text model on this machine (only `qwen2.5vl` and `qwen3-embedding`), so a local 14b fallback 404s. The second Ollama key has no credits and is not a tier.

## Chat

| Profile | Main | Chat fallback |
|---------|------|----------------|
| default | xai-oauth / grok-4.7 | ollama-cloud / deepseek-v4.1-flash |
| athena, athena2 | xai-oauth / grok-4.7 | ollama-cloud / deepseek-v4.1-flash |
| specifier | xai-oauth / grok-4.7 | ollama-cloud / deepseek-v4.1-flash |
| researcher | xai-oauth / grok-4.20-0309-reasoning | ollama-cloud / deepseek-v4.1-flash |
| apollo | anthropic / claude-sonnet-5-5 | ollama-cloud / deepseek-v4.1-flash |
| olena | anthropic / claude-haiku-5-5 | ollama-cloud / deepseek-v4.1-flash |
| deployer, reviewer, reviewer2, orchestrator, supp-ops | ollama-cloud / deepseek-v4.1-flash | none |
| nihongo-ale, nihongo-jose | ollama-cloud / deepseek-v4.1-flash:1017 | none |
| tierprobe | anthropic / claude-opus-5-5 | none. Not in dispatch. |

Apollo stays on sonnet-5-5 and Olena on haiku-5-5. Those are the ids that are live and serving. Do not "correct" them to opus or haiku-4-5. Do not strip the nihongo `:1017` tag. It is a real catalog variant.

Root `model.base_url` and `model.api_mode` are stripped. Those keys were the Ollama transport and break an xAI main.

`model_tiers.high` is grok-4.7, not grok-4.5. Mid and low stay deepseek.

## Subagents

Every home that can fan out, including olena, nihongo, and tierprobe:

```yaml
delegation:
  provider: ollama-cloud
  model: deepseek-v4.1-flash
  fallback_providers: []
```

Where `backend: model_map` exists, both `fast` and `deep` are the same pin, and the option-level fallback lists are gone. A missing delegation block inherits the parent. That is how a Grok seat's children would land on Heavy, and how olena's first fan-out would bill Haiku.

Do not raise `max_concurrent_children`. The existing caps are a memory budget, not a routing choice.

## Auxiliary

Set on every profile. `provider: auto` with an empty model inherits the seat, so these are pinned even when the task is rare.

| Task | Model |
|------|--------|
| compression | ollama-cloud / nemotron-3-super, then mimo-v2.6-flash, then deepseek-v4.1-flash |
| vision | local qwen2.5vl:7b at http://127.0.0.1:11434/v1 (provider openai, api_key ollama). No paid fallback. |
| title_generation, tts_audio_tags, memory_query_rewrite, skills_hub, profile_describer, monitor | ollama-cloud / nemotron-3-super |
| approval, mcp, review, background_review, triage_specifier, kanban_decomposer, curator, web_extract, moa_reference, moa_aggregator | ollama-cloud / deepseek-v4.1-flash |

mimo is allowed only as the compression fallback. It is not a board worker. Vision does not fall to Grok. If local Ollama is down, the image call fails.

`kanban_decomposer` and `web_extract` are pinned because they fire on the board and on page reads. Left on auto, they would bill grok-4.7 after the seat move.

## Cron

Deterministic jobs stay `no_agent`. An LLM job with no model pin inherits the profile main. Unpinned LLM jobs are pinned to ollama-cloud / deepseek-v4.1-flash so a Grok or Claude seat does not adopt them. Jobs that already named a model were left alone, including nihongo's `:1017` pins.

## ClawMem

Not changed. Embeddings stay local `qwen3-embedding:0.6b`. Enrichment stays ollama.com / deepseek-v4.1-flash with no-think. Rerank stays off. cursor-go on :9101 is down. Do not put enrichment back on it.

## Do not route

- composer-2.5 as a fleet route. Manual `/model` for one hard card only.
- grok-4.5, grok-build-0.1, grok-code-fast-1
- mimo as a worker
- beam as a child
- local qwen3-hermes (not installed)
- cursor-acp, cursor-go, MiniMax
- an xAI fallback on a volume home

Grokbot is not in this matrix. It already shares the Heavy pool. This plan leaves that pool alone.

## Change procedure

1. Edit the target home. Profiles do not inherit root `auxiliary` or `delegation`.
2. Prove with a fresh process, not the running gateway. A gateway keeps the config it started with.
3. Restart sibling gateways first. The default gateway hosts the CLI turn. Restart it from outside the turn, or schedule it.
4. Update this file in the same change.

Workers (deployer, reviewer, reviewer2, orchestrator, researcher, specifier) have no gateway unit. They read the profile config when a card spawns.
