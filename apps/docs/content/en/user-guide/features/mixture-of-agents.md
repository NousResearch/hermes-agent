---
sidebar_position: 7
title: "Mixture of Agents"
description: "Create named MoA presets that appear as selectable models under the Mixture of Agents provider"
---

# Mixture of Agents

Mixture of Agents is a virtual model provider. Each named MoA preset appears as a selectable model under the `moa` provider.

When you select a MoA preset, the preset's aggregator is the acting model. It is the model that writes the assistant response and emits tool calls. Reference models run first and provide analysis for the aggregator to use.

:::info[Who pays for a MoA run]
The **aggregator is billed for the whole run**: it runs every step of the tool loop, so almost all of a preset's cost lands on the aggregator's provider. References only advise once per user turn (with the default `fanout`). If your main model is on a subscription provider but the aggregator sits elsewhere, the run is billed to the aggregator's provider, not to your subscription — `hermes moa configure` and `hermes moa list` print a one-line notice whenever the aggregator's provider differs from `model.provider`, and the Desktop editor, `hermes model`, and `/model` mark the aggregator slot as the acting, billed model.
:::

Use MoA when a hard task benefits from multiple model perspectives but still needs Hermes' normal agent loop: tool calls, follow-up iterations, interrupts, transcript persistence, and the same session context as any other message.

## Select a MoA preset as your model

You can select a preset through the normal model picker surfaces:

```bash
/model default --provider moa
/model review --provider moa
```

MoA presets are selectable on **every Hermes surface**, because MoA is a normal provider in the model system:

- **CLI / gateway / TUI `/model`** — `/model <preset> --provider moa`, or `/model --provider moa` for the default preset. A bare `/model <preset>` also works when the name exactly matches a configured preset.
- **`hermes model`** and the **Dashboard model picker** — a `Mixture of Agents` provider row appears with your preset names as its models.
- **Desktop GUI app** — the model dropdown lists your presets under a `Mixture of Agents` provider, like any other provider; selecting one switches the active model to that preset. The Desktop settings panel also creates and edits presets.

Configured presets therefore show up wherever you would pick any other model.

## Slash command shortcut

`/moa` is one-shot convenience sugar. It runs a single prompt through the **default** MoA preset, then restores whatever model you were on:

```bash
/moa design and implement a migration plan for this flaky test cluster
```

Hermes temporarily switches to the default MoA preset for that one turn, sends the prompt, then restores your previous model afterward. The whole argument is the prompt — `/moa` no longer interprets it as a preset name.

```bash
/moa
```

Bare `/moa` (no prompt) just prints usage.

To **switch** to a MoA preset for the rest of the session, select it from the model picker — MoA presets appear under a `Mixture of Agents` provider in every model-selection surface (see above). `/moa` is deliberately not a model switch, so a normal prompt can never accidentally change your model.

## How it works in the agent loop

For each main model call when provider `moa` is selected, Hermes:

1. resolves the selected preset by name;
2. runs the configured reference models without tool schemas (they receive only the conversation's user/assistant text — not the Hermes system prompt or tool-call transcript — so reference calls stay cheap and avoid strict-provider rejections);
3. appends the reference outputs as private context for the aggregator;
4. calls the configured aggregator with the normal Hermes tool schema;
5. treats the aggregator response as the real model response;
6. if the aggregator calls tools, Hermes executes those tools normally;
7. on the next model iteration, the same MoA process runs again over the updated conversation, including tool results.

Because MoA is selected through the normal model system, it composes automatically with `/goal`, gateway sessions, TUI sessions, and Desktop chat.

## Configure presets

You can configure named MoA presets from:

- Dashboard → Models → Model Settings → Mixture of Agents
- Desktop app → Settings → Model → Mixture of Agents
- `hermes moa configure [name]`
- `config.yaml`

The config stores explicit provider/model pairs, so you can mix providers and use multiple models from the same provider:

```yaml
moa:
  default_preset: default
  presets:
    default:
      reference_models:
        - provider: openai-codex
          model: gpt-6.1-sol
        - provider: openrouter
          model: deepseek/deepseek-v4-pro
      aggregator:
        provider: openrouter
        model: anthropic/claude-opus-4.8
      # Optional: pin sampling temperatures. When omitted (the default),
      # temperature is NOT sent and each model uses its provider default —
      # the same behavior as a single-model Hermes agent.
      # reference_temperature: 0.6
      # aggregator_temperature: 0.4

      enabled: true
```

Default preset:

- reference: `openai-codex:gpt-6.1-sol` (`gpt-6-luna` on ChatGPT Free/Go plans)
- reference: `openrouter:deepseek/deepseek-v4-pro`
- aggregator / acting model: `openrouter:anthropic/claude-opus-4.8`

The Codex advisor was `gpt-5.5` until Codex with ChatGPT sign-in retired it. A saved preset still
naming `openai-codex:gpt-5.5` moves to `gpt-6.1-sol` on the next config migration (`hermes update`
or `hermes config migrate`); other slots are left as they are.

### Advisor output

MoA uses provider-owned output limits. Preset and per-slot output-token cap
settings are no longer supported. Provider defaults vary; omission does not
always mean the model maximum. Native protocols that require an output limit
receive an internal value from Hermes.

### Advisor cadence with `fanout`

By default the advisors run **once per user turn** (`fanout: user_turn`) —
they synthesize plan-level advice on the first message of the turn, then the
acting aggregator works through the rest of the tool loop alone. This is the
cheapest cadence: advisor cost does not multiply with the number of tool
calls in a turn. Two alternative cadences trade cost for advice freshness:

- `fanout: per_iteration` — advisors re-run on **every tool iteration**, so
  their advice always tracks the latest tool results — at the cost of
  multiplying advisor latency and spend by the number of tool calls in a
  turn.
- `fanout: every_n:3` — the middle ground: advisors run on the **first**
  iteration of each user turn and then every **3rd** tool iteration (any
  `N >= 2` works). Iterations in between reuse the cached guidance from the
  last advisor run, so the aggregator still gets advice on every step — it is
  just refreshed every N steps instead of every step. The counter resets on
  each new user message, so every turn starts with fresh advice. The mapping
  form `fanout: {mode: every_n, n: 3}` is also accepted and normalized to
  the string form.

```yaml
moa:
  presets:
    fresh:
      reference_models:
        - provider: openrouter
          model: anthropic/claude-opus-4.8
      aggregator:
        provider: openrouter
        model: openai/gpt-5.5
      fanout: per_iteration   # advisors refresh on every tool iteration
```

Unknown or malformed values fall back to `user_turn`.

:::note[Default change]
Prior to July 2026 the default cadence was `per_iteration`. The default is
now `user_turn` — the cheapest, lowest-impact cadence — until per-mode
benchmarks justify a costlier default. Presets that want per-step advising
back set `fanout: per_iteration` explicitly.
:::

### Triage and deadline: keeping MoA fast enough to leave on

Two optional preset settings turn a preset into a three-layer pyramid, so it can stay selected as your everyday model instead of being reserved for hard prompts:

1. **Triage** (`triage`): a fast, cheap model reads the latest turn and picks which advisors, if any, it deserves.
   Greetings, acknowledgements and simple follow-ups get none, so the aggregator answers alone at normal speed.
   Moderate work gets one advisor, and only hard or high-stakes work gets several.
2. **Deadline** (`reference_deadline`): once this many seconds have passed and at least one advisor has answered, the fan-out stops waiting.
   Advisors still running are dropped from the guidance and named in the degraded notice.
3. **Aggregator**: unchanged. It is the acting model and sees whatever advice arrived.

```yaml
moa:
  presets:
    everyday:
      triage:
        provider: openrouter
        model: anthropic/claude-haiku-5.5
        reasoning_effort: low
        timeout: 20            # seconds; optional, default 20
      reference_deadline: 30   # seconds; optional, default: wait for every advisor
      reference_models:
        - provider: anthropic
          model: claude-sonnet-5-5
          reasoning_effort: low
          description: careful reasoning and code review
        - provider: openrouter
          model: z-ai/glm-5.4
          reasoning_effort: low
          description: fast generalist second opinion
        - provider: openrouter
          model: moonshotai/kimi-k3.1-pro
          reasoning_effort: low
          description: long-context code and debugging
      aggregator:
        provider: anthropic
        model: claude-opus-5-5
```

How each layer behaves:

- Triage runs **once per user turn**; tool iterations in the same turn reuse its decision.
  The optional `description` on each reference slot is shown to the triage model, so it can match advisors to the task.
- Triage **fails open**: a timeout, an error or a reply that is not a valid advisor list runs every enabled advisor, as if triage were not configured.
  A broken triage model can cost latency, but never silently removes advice.
- The deadline never produces an advice-less turn by itself: before the first advisor succeeds, the wait continues up to `reference_timeout`.
  Advisors cut by the deadline cannot be cancelled mid-request, so they still finish in the background and their usage is still counted.
- A deadline-cut fan-out is cached for the turn like a complete one, so later tool iterations do not re-run the advisors.
- The triage call is an auxiliary `moa_reference` call: it shows up in `pre_auxiliary_call` / `post_auxiliary_call` hooks and its cost is added to the turn's MoA spend.

Advisor latency is dominated by reasoning tokens.
Reasoning models with no `reasoning_effort` set can spend minutes thinking before they advise, so set a low effort on advisor slots when speed matters.
Check that each advisor actually honours it, because some providers ignore `low` and only respond to `none`.

### Privacy filter for advisor outputs

Advisor outputs can echo sensitive data from the conversation — emails,
formatted phone numbers, API keys, JWTs — into the reference blocks shown in
the UI, saved MoA traces, and the aggregator prompt. `moa.privacy_filter`
(off by default) redacts those surfaces:

```yaml
moa:
  privacy_filter: display   # or: full
```

- `display` — redacts **user-visible surfaces only**: the labelled reference
  blocks rendered in the UI and the records written by `save_traces`. The
  aggregator still receives the raw advisor text, so answer quality is
  unaffected.
- `full` — additionally redacts the advisor text injected into the
  aggregator prompt.

Credential shapes (API-key prefixes, JWTs, private keys, DB connection
strings) are masked by Hermes' central secret redactor; the MoA filter adds
email and clearly formatted phone-number redaction on top. Patterns are
deliberately conservative for code-review-style advice: bare digit runs, line
numbers, timestamps, git SHAs, and IP addresses are never touched — only
delimited phone formats like `(555) 123-4567` or `555-123-4567` match.

### Per-slot reasoning effort

Reference and aggregator slots may also set `reasoning_effort`. Use this when
you want the same model to contribute at different depths, or when the
aggregator should think harder than the advisory references. Valid values match
Hermes' normal reasoning controls: `none`, `minimal`, `low`, `medium`, `high`,
`xhigh`, `max`, and `ultra`.

```yaml
moa:
  presets:
    deep_review:
      reference_models:
        - provider: openai-codex
          model: gpt-5.6-sol
          reasoning_effort: low
        - provider: openai-codex
          model: gpt-5.6-sol
          reasoning_effort: xhigh
        - provider: xai-oauth
          model: grok-4.5
      aggregator:
        provider: openai-codex
        model: gpt-5.6-sol
        reasoning_effort: high
```

Omit `reasoning_effort` to use the provider/Hermes default for that slot.

## Terminal preset management

```bash
hermes moa list
hermes moa configure              # update the default preset
hermes moa configure review       # create or update a named preset
hermes moa delete review
```

`hermes moa list` marks the aggregator as the acting model that carries almost all of the cost and lists references as advising once per user turn (by default). When the aggregator's provider differs from your main `model.provider`, both `list` and `configure` add:

```text
Aggregator is on nous; the whole tool loop will be billed there, not to openai-codex.
```

## Benchmarks

On HermesBench, a two-model MoA preset — `claude-opus-4.8` aggregating over a `gpt-5.5` reference — outscores either model run on its own:

| Model | HermesBench score |
|---|---|
| **Opus aggregator (opus-4.8 + gpt-5.5 reference) — MoA** | **0.8202** |
| `anthropic/claude-opus-4.8` | 0.7607 |
| `openai/gpt-5.5` | 0.7412 |

The MoA configuration beats its strongest component (opus-4.8) by ~6 points, confirming that aggregating a second perspective lifts quality on hard tasks rather than just averaging the two.

## Prompt caching

MoA is built so the **main conversation's prompt cache is never broken**. Selecting a MoA preset is a normal model selection: it does not mutate past context, swap toolsets, or rebuild the system prompt mid-conversation. Your conversation history, system prompt, and tool schema stay byte-stable, so the cached prefix every other model relies on is preserved exactly as it would be for a plain model. Switching to or away from a MoA preset costs the same cache invalidation as any other `/model` switch — no more.

Both internal call types cache normally:

- **Reference models** receive a trimmed, deterministic view of the conversation (system prompt and tool transcript stripped — see the loop above). Because that view is a stable function of the stable history, a reference model's prompt prefix repeats across iterations and caches normally. References are short advisory calls with no tools.
- **The aggregator** is the acting model. The reference outputs are appended as their *own* trailing user message of private guidance — never merged into your message. Because that block sits at the tail — below the entire stable prefix (system prompt + your message + prior tool history) — it does not invalidate any cached prefix: every request in a tool loop is a byte-identical extension of the previous one minus its guidance block, so the aggregator gets a cache hit on everything above the injection and only the freshly appended tail is new. That is exactly how every normal turn behaves, where each new user message is also uncached tail tokens. Aggregators on the Anthropic Messages, Bedrock Converse or native Gemini wire merge the two adjacent user turns into one message, but as separate content blocks: your message's block is byte-identical to the one later iterations replay, and the guidance block follows it, so the cached prefix still runs through your message.

  On the OpenAI-compatible wire the request ends `user(your message), user(guidance)` on the first iteration of a turn. A few chat templates that enforce strict user/assistant alternation (llama.cpp and vLLM Jinja templates, some OpenRouter routes) reject that with a 400 such as `Conversation roles must alternate`. Hermes recovers on its own: it retries that one request with the two adjacent user messages merged, remembers that aggregator destination (endpoint + model) for the rest of the session so later turns are merged up front, and leaves every other destination on the split, cache-stable shape. The merge is applied only where a destination demanded it, because merging everywhere would reintroduce the prefix divergence described above.

So MoA does not sacrifice prompt caching on either call type. Its only real cost is the extra reference calls (once per user turn with the default `fanout`) — you pay for multiple model perspectives, not for broken caches. The long-lived conversation prefix shared with the rest of Hermes is fully intact.

## Notes

- MoA is no longer listed under `hermes tools`; there is no `moa` toolset to enable.
- Setting `enabled: false` on a preset disables the reference fan-out for that preset: the aggregator acts alone, exactly as if you selected it as a plain model. This is the per-preset off switch surfaced in the dashboard and desktop settings.
- A preset's aggregator cannot be another MoA preset. Recursive MoA trees are intentionally blocked.
- Credential failures on one reference model do not abort the turn. Hermes includes the failure in the reference context and continues with whatever models returned.
- MoA increases model-call count. A single model iteration can involve multiple reference calls plus the aggregator call.
- A preset can be a fallback entry (`fallback_providers: [{provider: moa, model: <preset>}]`). When the primary fails, Hermes activates the preset itself — references and aggregator, with `moa://local` as the virtual endpoint — the same way `/model <preset> --provider moa` does. The entry is skipped when the preset does not resolve or its aggregator has no credentials.
