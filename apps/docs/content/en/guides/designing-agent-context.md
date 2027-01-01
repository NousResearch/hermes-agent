---
sidebar_position: 41
title: "Designing Agent Context: Pointers, Not Prompts"
description: "An agent is oriented only by what is in the prompt at turn-build time — and how a small pre_llm_call plugin turns the words you say into pointers to your own records"
---

# Designing Agent Context: Pointers, Not Prompts

Hermes gives a session a strong context stack up front — SOUL.md, MEMORY.md and
USER.md, the project context file, the skill index, the tools — and keeps the system
prefix frozen for the session so the prompt cache holds. Everything else the agent
needs has to be fetched. That has a practical consequence most people meet only as a
vague feeling: **the agent is oriented only by what is in the prompt at the moment a
turn is built**. Nothing remembers "where we are" between turns.

Four limits follow from it:

1. **No topic state.** Nothing holds "current topic = X" except the transcript.
2. **Frozen prefix, not frozen input.** The system prefix does not change mid-session;
   skill-index additions and memory changes reach the *next request* as staged turn
   notes rather than by rewriting the prefix. Compaction can later summarise or drop
   retained material.
3. **Retrieval is pull, not push.** Skill bodies, notes, cards, past sessions — all
   behind an explicit tool call. A vague skill description means a skill is never
   loaded.
4. **Nothing pulls the reins in.** Once a file body or pointer is in a turn it is in
   the transcript, and it replays in later requests until compaction drops it. "Not
   drawing in extra stuff" is achieved by not injecting it.

You cannot fix that with a bigger system prompt. But you can make the *newest* thing in
the prompt cheaper and sharper: a pointer to the record that defines the thing the user
just named.

## A pointer, not a prompt

Keep a small hand-written index mapping **the words you actually say** (aliases) to the
path of the record that defines that thing:

```json
{
  "entries": [
    {
      "id": "house-rules",
      "aliases": ["house rules", "writing rules"],
      "path": "/home/you/notes/house-rules.md",
      "note": "Standing conventions file."
    }
  ]
}
```

A `pre_llm_call` hook matches the turn text against that index with a case-insensitive
word-boundary regex and injects a **pointer block** — never the document body — into
that turn's user message. The model decides whether to open the file.

```python
# $HERMES_HOME/plugins/context-orientation/__init__.py  (minimal)
import json, os, re
from pathlib import Path


def _aliases_path() -> Path:
    """Resolve the ACTIVE Hermes home when the callback runs (profile-aware)."""
    try:
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home())
    except Exception:
        home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
    return home / "plugin-data" / "context-orientation" / "aliases.json"


def pre_llm_call(session_id="", turn_id="", user_message="", **kw):
    text = user_message if isinstance(user_message, str) else str(user_message)
    hits = []
    for e in json.loads(_aliases_path().read_text()).get("entries", []):
        for a in e["aliases"]:
            if re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text, re.I):
                hits.append(f'- "{a}" → {e["path"]}')
                break
    if not hits:
        return None          # nothing matched: zero tokens, no injection
    return {"context": "<context-orientation>\n" + "\n".join(hits[:4]) + "\n</context-orientation>"}


def register(ctx):           # the loader calls this; `provides_hooks` only declares
    ctx.register_hook("pre_llm_call", pre_llm_call)
```

```yaml
# $HERMES_HOME/plugins/context-orientation/plugin.yaml
name: context-orientation
version: "0.1.0"
description: Alias index -> per-turn file pointers
provides_hooks: [pre_llm_call]
```

`provides_hooks` in the manifest is a declaration, not a binding — the hook only goes
live once `register(ctx)` registers the callback. Then enable it with
`hermes plugins enable context-orientation`. Hooks go live on enable; `/orient`-style
slash commands and the plugin's own tooling are yours to add — see
[Plugins](../user-guide/features/plugins.md) for the `ctx` API.

Three details worth keeping even in a minimal build:

- **The hook runs once per user turn**, at turn admission, before the request loop
  builds messages. Its result is captured and reused for every request built for that
  turn — it is a turn-level hook, not a per-request one. If you log per turn, dedupe on
  `(session_id, turn_id)` only for a retry/replay policy you choose.
- **Inject into the user message, never the system prompt.** The cached system prefix
  stays intact. The pointer is persisted with the user row (an `api_content` sidecar
  for string content, a text part for list content) so it also replays in later
  requests' history until compaction removes it — that replay is deliberate, it keeps
  the prompt cache aligned (see issue #102194). Do not treat the pointer as temporary.
- **Fail open.** The collector skips a hook callback that raises at runtime, so a
  missing or malformed index cannot kill a turn; returning `None` explicitly is the
  clean no-match path.

## Keep the write side deliberate

Automatic *reading* is safe: a wrong pointer costs about 70 tokens and the model
ignores it. Automatic *writing* is not. Instead: log every match (`inbox.jsonl`), and on
a schedule (weekly is plenty) scan the week's user messages against your record names,
propose candidates, and let a small classification pass accept only phrases that
uniquely name one record. Nothing writes canon automatically, and every change is
logged.

## What it costs

On an 18-pattern index: **0.037 ms per turn** (the hook runs once per turn), 0 tokens
when nothing matches, ~70 tokens for a one-line pointer. The agent then opens one
targeted file instead of loading a whole skill body. Deterministic, model-independent,
no embeddings, no network.

## What it is not

Not a memory provider (that is semantic recall, fuzzy on purpose), not a knowledge
graph (flat alias → path, no inference), not auto-tagging. The point is the boring
version: a controlled vocabulary, a filing system, a pointer the agent can follow.

## Reference implementation

The full plugin (caps, inbox log, `/orient` commands, weekly classifier) —
`hermes plugins install AtariCondition/hermes-context-orientation` — and the thinking
behind it are in
[AtariCondition/hermes-context-orientation](https://github.com/AtariCondition/hermes-context-orientation).
