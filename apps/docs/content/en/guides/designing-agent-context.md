---
sidebar_position: 41
title: "Designing Agent Context: Pointers, Not Prompts"
description: "An agent is oriented only by what is in the prompt at turn-build time — and how a small pre_llm_call plugin turns the words you say into pointers to your own records"
---

# Designing Agent Context: Pointers, Not Prompts

Hermes gets a rich context stack at session start — SOUL.md, a frozen snapshot of
MEMORY.md and USER.md, the project context file, the skill index, the tools. Everything
else the agent needs has to be fetched. That fact has a practical consequence most
people meet only as a vague feeling: **the agent is oriented only by what is in the
prompt at the moment a turn is built**. Nothing remembers "where we are" between turns.

Four limits follow from it:

1. **No topic state.** Nothing holds "current topic = X" except the transcript.
2. **Assembly is a snapshot.** Mid-session memory saves and new skills do not reach
   the prompt until a new session, compaction, or `hermes sessions refresh-prompts`.
3. **Retrieval is pull, not push.** Skill bodies, notes, cards, past sessions — all
   behind an explicit tool call. A vague skill description means a skill is never
   loaded.
4. **Nothing pulls the reins in.** Once a body or chunk is in the transcript it stays
   for the session. "Not drawing in extra stuff" is achieved by not injecting it.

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
import json, re
from pathlib import Path

ALIASES = Path.home() / ".hermes" / "plugin-data" / "context-orientation" / "aliases.json"

def pre_llm_call(session_id="", turn_id="", user_message="", **kw):
    text = user_message if isinstance(user_message, str) else str(user_message)
    hits = []
    for e in json.loads(ALIASES.read_text()).get("entries", []):
        for a in e["aliases"]:
            if re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text, re.I):
                hits.append(f'- "{a}" → {e["path"]}')
                break
    if not hits:
        return None          # nothing matched: zero tokens, no injection
    return {"context": "<context-orientation>\n" + "\n".join(hits[:4]) + "\n</context-orientation>"}
```

```yaml
# $HERMES_HOME/plugins/context-orientation/plugin.yaml
name: context-orientation
version: "0.1.0"
description: Alias index -> per-turn file pointers
provides_hooks: [pre_llm_call]
```

Enable it with `hermes plugins enable context-orientation`. Hooks go live on enable;
`/orient`-style slash commands and the plugin's own tooling are yours to add — see
[Plugins](../user-guide/features/plugins.md) for the `ctx` API.

Three details worth keeping even in a minimal build:

- **`pre_llm_call` fires per LLM call, not per user turn** — dedupe on `turn_id` or your
  per-turn logic runs on every loop iteration.
- **Inject into the user message, never the system prompt.** The hook's return value is
  appended to the turn's user message; the cached prompt prefix stays intact, and the
  block cannot linger into later turns.
- **Fail open.** Any error should return `None` — a context plugin must never break a turn.

## Keep the write side deliberate

Automatic *reading* is safe: a wrong pointer costs about 70 tokens and the model
ignores it. Automatic *writing* is not. Instead: log every match (`inbox.jsonl`), and on
a schedule (weekly is plenty) scan the week's user messages against your record names,
propose candidates, and let a small classification pass accept only phrases that
uniquely name one record. Nothing writes canon automatically, and every change is
logged.

## What it costs

On an 18-pattern index: **0.037 ms per call**, 0 tokens when nothing matches, ~70 tokens
for a one-line pointer. The agent then opens one targeted file instead of loading a
whole skill body. Deterministic, model-independent, no embeddings, no network.

## What it is not

Not a memory provider (that is semantic recall, fuzzy on purpose), not a knowledge
graph (flat alias → path, no inference), not auto-tagging. The point is the boring
version: a controlled vocabulary, a filing system, a pointer the agent can follow.

## Reference implementation

The full plugin (dedupe, caps, inbox log, `/orient` commands, weekly classifier) —
`hermes plugins install AtariCondition/hermes-context-orientation` — and the thinking
behind it are in
[AtariCondition/hermes-context-orientation](https://github.com/AtariCondition/hermes-context-orientation).
