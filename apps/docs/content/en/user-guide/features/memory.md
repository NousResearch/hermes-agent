---
sidebar_position: 3
title: "Persistent Memory"
description: "How Hermes Agent remembers across sessions — MEMORY.md, USER.md, and session search"
---

# Persistent Memory

Hermes Agent has bounded, curated memory that persists across sessions. This lets it remember your preferences, your projects, your environment, and things it has learned.

## How It Works

Two files make up the agent's memory:

| File | Purpose | Char Limit |
|------|---------|------------|
| **MEMORY.md** | Agent's personal notes — environment facts, conventions, things learned | 2,200 chars (~800 tokens) |
| **USER.md** | User profile — your preferences, communication style, expectations | 1,375 chars (~500 tokens) |

Both are stored in `~/.hermes/memories/` and are injected into the system prompt as a frozen snapshot at session start. The agent manages its own memory via the `memory` tool — it can add, patch, or remove entries.

:::caution[One agent per Hermes home]
Don't point two agent processes at the same Hermes home directory. Memory writes are automatic and load back into the system prompt at session start, so two writers sharing one home will compound each other's entries into state neither of them (nor you) authored. Memory is scoped per [agent](../profiles.md) by design — give the second process its own agent, and if they need shared memory, use an [external memory provider](./memory-providers.md) instead.
:::

:::info
Character limits keep memory focused. Memory does **not** auto-compact: when a
write would exceed the limit, the `memory` tool returns an error instead of
silently dropping entries. The agent then makes room itself — consolidating or
removing entries in the same turn before retrying (see [What Happens When Memory
is Full](#what-happens-when-memory-is-full)). Note that `patch` is also bound
by the limit: a patch that lengthens an entry can still overflow, so the new
text must be shortened (or another entry removed) to fit.
:::

## How Memory Appears in the System Prompt

At the start of every session, memory entries are loaded from disk and rendered into the system prompt as a frozen block:

```
══════════════════════════════════════════════
MEMORY (your personal notes) [67% — 1,474/2,200 chars]
══════════════════════════════════════════════
User's project is a Rust web service at ~/code/myapi using Axum + SQLx
§
This machine runs Ubuntu 22.04, has Docker and Podman installed
§
User prefers concise responses, dislikes verbose explanations
```

The format includes:
- A header showing which store (MEMORY or USER PROFILE)
- Usage percentage and character counts so the agent knows capacity
- Individual entries separated by `§` (section sign) delimiters
- Entries can be multiline

**Frozen snapshot pattern:** The system prompt injection is captured once at session start and never changes mid-session. This is intentional — it preserves the LLM's prefix cache for performance. When the agent adds/removes memory entries during a session, the changes are persisted to disk immediately but won't appear in the system prompt until the next session starts or the conversation is compacted. Tool responses always show the live state.

### Changes made while a chat is open

An open chat still hears about memory that changed somewhere else: saved from another chat, edited by hand in `MEMORY.md` or `USER.md`, or approved with `/memory approve`. The next message you send in that chat carries a short note for the model listing only the entries that were added, removed or changed:

```
[System: Saved memory changed after you last saw it in this conversation. What changed is listed below and supersedes the earlier copy.]
Changed in memory: "Staging uses port 8080" -> "Staging uses port 9090"
Added to user profile: "Birthday is 3 May"
```

- Each change is sent once, including after a restart or when you resume an old chat. If you undo the message that carried it, your next message carries it again.
- Nothing is added when nothing changed, or when this chat's own agent made the change with the `memory` tool.
- If most entries changed and listing the changes would be longer than the file, the note gives the current entries of that file instead.
- The note is for the model only. It isn't shown in the chat, and undo, retry and session search see just what you typed.

Chats on the Codex app-server runtime don't get the note; they pick up the change in a new session.

## Memory Needs Session Boundaries

The whole memory system is built around the moment a session **ends**: `MEMORY.md` and `USER.md` carry the essentials into the next session, and `session_search` fills the gaps once the old context is gone. Inside a single session none of that machinery has a reason to run — everything important is still in the live context, so the agent rarely consults `session_search` and mostly compacts memory entries instead of curating them.

This matters on messaging platforms (Telegram, Discord, etc.), where a chat is deliberately [one continuous session](../sessions.mdx#session-continuity) that survives restarts, gateway crashes, and machine reboots. Shutting the machine down overnight does **not** end the session — the next message picks it up exactly where it left off. If you never reset, a chat can run for weeks as a single session: convenient, but it grows expensive (compaction runs repeatedly over an ever-longer history) and the learning loop of *forget → recall from memory → search past sessions* almost never gets to fire. The running chat also keeps the memory block it started with, plus a note for each later change, until it is compacted.

**Practice:** run `/new` at natural boundaries — a finished task, a change of topic, the start of a day. Each boundary is when memory pays off: the agent re-reads the updated `MEMORY.md`/`USER.md` snapshot, starts from a cheap short context, and reaches for `session_search` when it actually needs history. On the CLI this mostly takes care of itself (every invocation is a new session); on gateways the boundary is yours to create.

## Troubleshooting: "I told it to remember, and the next session it forgot"

The most common report looks like this: you tell the agent where something lives (an Obsidian vault, a project directory, a server), it answers "Done, I'll remember that", and a fresh session has no idea what you mean. Work through these in order — the first one explains the large majority of cases.

1. **Check whether the write actually happened.** Memory only persists when the model *calls the `memory` tool*; a sentence like "I've added that to my memory" is just text. Open the file and look for the entry:

   ```bash
   cat ~/.hermes/memories/MEMORY.md
   cat ~/.hermes/memories/USER.md
   ```

   If the fact is not there, the model claimed a save it never made. Small local models (roughly under 30B parameters) and models with weak tool-calling do this often — they produce the confirmation without the tool call. Ask explicitly ("use the `memory` tool to save the vault path `/srv/vault`") and confirm the entry landed in the file. If it keeps happening, the fix is a stronger model for setup, not more instructions; once the entries exist, a smaller model reads them fine because they arrive in the system prompt.

2. **Check the write wasn't staged.** With `write_approval: true`, writes outside the interactive CLI are held for review and never reach the file until approved — run `/memory pending` and `/memory approve all`. See [Controlling memory writes](#controlling-memory-writes-write_approval).

3. **Check you are reading the same memory you wrote.** Memory is per [agent](../profiles.md): `hermes -p work` (or `work chat` / `work gateway start`) reads `~/.hermes/profiles/work/memories/`, not `~/.hermes/memories/`. A CLI session in the default agent and a Telegram bot on another agent do not share notes. `hermes profile list` shows what exists.

   To give another agent one fact you already taught this one (your time zone, say) without sharing everything, use [`hermes memory share`](#sharing-chosen-facts-with-other-agents-hermes-memory-share).

4. **Check memory is enabled.** `memory.memory_enabled: false` (or `memory` under `agent.disabled_toolsets`) removes the tool entirely — the model cannot save anything, whatever it says. See [Configuration](#configuration).

5. **Send a message in the other chat.** A chat that was already open learns about a fact saved elsewhere with the next message you send in it, not before. See [Changes made while a chat is open](#changes-made-while-a-chat-is-open).

Two things that do **not** make the agent remember: variables in `.env` (those are credentials and settings, not memory) and facts mentioned in passing without asking for them to be saved. For a location the agent needs on every run of a recurring task, a [skill](./skills.md) is often the better home than a memory entry — it loads only when relevant and does not compete for the 2,200-character budget.

## Memory Tool Actions

The agent uses the `memory` tool with these actions:

- **add** — Add a new memory entry
- **patch** — Replace one span inside an existing entry and keep the rest (`old_text` is the span, `content` its replacement)
- **remove** — Remove an entry that's no longer relevant (uses substring matching via `old_text`)

There is no `read` action — memory content is automatically injected into the system prompt at session start, and later changes made elsewhere arrive with your next message. The agent sees its memories as part of its conversation context.

Every tool call requires a top-level `target`: `"memory"` for agent notes or `"user"`
for the user profile. A batch uses that one target for every operation:

```json
{"target": "user", "operations": [{"action": "add", "content": "User prefers metric units"}]}
```

Missing or null targets, and a target inside an operation that differs from the top-level
one, return an error before writing or staging approval. Correct the payload and retry; use separate calls to update both stores.

### Substring Matching

The `patch` and `remove` actions use short unique substring matching — you don't need the full entry text. The `old_text` parameter just needs to be a unique substring that identifies exactly one entry:

```python
# If memory contains "User prefers dark mode in all editors"
memory(action="patch", target="memory",
       old_text="dark mode in all editors",
       content="light mode in VS Code, dark mode in terminal")
# -> "User prefers light mode in VS Code, dark mode in terminal"
```

If the substring matches multiple entries, an error is returned asking for a more specific match.

`patch` replaces only the `old_text` span inside the matched entry and keeps everything else. The span must
occur once in that entry; if it appears more than once, the call is rejected and the agent retries with more
surrounding text. To drop text from an entry, patch a longer span that contains it. To rewrite a whole entry,
pass the whole entry as `old_text` (an exact whole-entry match wins over substring matches).

There is no `replace` action. It overwrote the whole matched entry, and models used it as a find-and-swap,
which wiped the other facts in multi-fact entries. A `replace` call now returns an error pointing at `patch`;
writes staged for approval before this change still apply as staged.

## Two Targets Explained

### `memory` — Agent's Personal Notes

For information the agent needs to remember about the environment, workflows, and lessons learned:

- Environment facts (OS, tools, project structure)
- Project conventions and configuration
- Tool quirks and workarounds discovered
- Completed task diary entries
- Skills and techniques that worked

### `user` — User Profile

For information about the user's identity, preferences, and communication style:

- Name, role, timezone
- Communication preferences (concise vs detailed, format preferences)
- Pet peeves and things to avoid
- Workflow habits
- Technical skill level

## What to Save vs Skip

### Save These (Proactively)

The agent saves automatically — you don't need to ask. It saves when it learns:

- **User preferences:** "I prefer TypeScript over JavaScript" → save to `user`
- **Environment facts:** "This server runs Debian 12 with PostgreSQL 16" → save to `memory`
- **Corrections:** "Don't use `sudo` for Docker commands, user is in docker group" → save to `memory`
- **Conventions:** "Project uses tabs, 120-char line width, Google-style docstrings" → save to `memory`
- **Completed work:** "Migrated database from MySQL to PostgreSQL on 2026-01-15" → save to `memory`
- **Explicit requests:** "Remember that my API key rotation happens monthly" → save to `memory`

### Skip These

- **Trivial/obvious info:** "User asked about Python" — too vague to be useful
- **Easily re-discovered facts:** "Python 3.12 supports f-string nesting" — can web search this
- **Raw data dumps:** Large code blocks, log files, data tables — too big for memory
- **Session-specific ephemera:** Temporary file paths, one-off debugging context
- **Information already in context files:** SOUL.md and AGENTS.md content

## Capacity Management

Memory has strict character limits to keep system prompts bounded:

| Store | Limit | Typical entries |
|-------|-------|----------------|
| memory | 2,200 chars | 8-15 entries |
| user | 1,375 chars | 5-10 entries |

### What Happens When Memory is Full

When you try to add an entry that would exceed the limit, the tool returns an error:

```json
{
  "success": false,
  "error": "Memory at 2,100/2,200 chars; adding this entry (250 chars) would exceed the limit by 153 chars. Retry as ONE 'operations' batch that removes or shortens (patch) stale entries from current_entries below to free at least 153 chars AND adds this entry — the limit is checked only on the batch result.",
  "current_entries": ["..."],
  "usage": "2,100/2,200"
}
```

The agent then reissues one `operations` batch that frees at least the stated number of
characters (removes, or shortening `patch`es) and adds the new entry; the limit
is checked only on the batch's final result. A `patch`/`remove` whose `old_text` matches no
entry fails the same way, with the entries it most resembles under `closest_entries`.

### Long references that can never fit

A single entry longer than the whole store's limit (a full checklist, a long
reference) cannot fit however much is removed, so the tool does not ask for
compaction. This applies to every write: an add, a `patch` that grows an entry
past the limit, or an `operations` batch. A batch is judged on its final result,
so an entry added and then shortened in the same batch is fine.

The tool saves nothing, never truncates the text, and tells the agent it can
shorten the entry. The space shown assumes the retry includes the same other
changes, including any removals. If even one character per entry cannot fit,
the message reports the extra space needed, including separators. For a reusable
procedure or reference in `memory`, it also offers a way to keep the full text:

1. Save the full text as a skill with `skill_manage`. A skill shows up as one line
   in the next session's skills list and loads in full only when needed.
2. Read it back with `skill_view` to confirm it was saved.
3. Only then add a short pointer to memory, e.g. `Release checklist: see skill
   release-checklist`, so memory never points to a note that failed to save.

Personal facts do not belong in a skill, so the `user` store is only told to
shorten the entry.

If only built-in memory is selected, the message also suggests
`hermes memory setup`, which can add a provider that stores long notes outside
the system prompt. If an external provider is configured, the message names it as
an option when its tools are available in the session.

**Best practice:** When memory is above 80% capacity (visible in the system prompt header), consolidate entries before adding new ones. For example, merge three separate "project uses X" entries into one comprehensive project description entry.

### Practical Examples of Good Memory Entries

**Compact, information-dense entries work best:**

```
# Good: Packs multiple related facts
User runs macOS 14 Sonoma, uses Homebrew, has Docker Desktop and Podman. Shell: zsh with oh-my-zsh. Editor: VS Code with Vim keybindings.

# Good: Specific, actionable convention
Project ~/code/api uses Go 1.22, sqlc for DB queries, chi router. Run tests with 'make test'. CI via GitHub Actions.

# Good: Lesson learned with context
The staging server (10.0.1.50) needs SSH port 2222, not 22. Key is at ~/.ssh/staging_ed25519.

# Bad: Too vague
User has a project.

# Bad: Too verbose
On January 5th, 2026, the user asked me to look at their project which is
located at ~/code/api. I discovered it uses Go version 1.22 and...
```

## Duplicate Prevention

The memory system automatically rejects exact duplicate entries. If you try to add content that already exists, it returns success with a "no duplicate added" message.

## Security Scanning

Memory entries are scanned for injection and exfiltration patterns before being accepted, since they're injected into the system prompt. Content matching threat patterns (prompt injection, credential exfiltration, SSH backdoors) or containing invisible Unicode characters is blocked.

Credentials are not refused, but the agent never reads them back: API keys, tokens, private keys, passwords and keys in URLs, and `NAME=value` secrets are masked in the system prompt and in memory tool replies. The file on disk keeps what was saved. The agent can still edit such an entry by the text it sees, but text that contains a mask is refused, so a mask never replaces the saved value. An agent told to use a key saved in memory cannot see it. Host names, SSH user names, emails and phone numbers stay readable. `security.redact_secrets: false` turns the masking off.

## Session Search

Beyond MEMORY.md and USER.md, the agent can search its past conversations using the `session_search` tool:

- All CLI and messaging sessions are stored in SQLite (`~/.hermes/state.db`) with FTS5 full-text search
- Search queries return actual messages from the DB — no LLM summarization, no truncation
- The agent can find things it discussed weeks ago, even if they're not in its active memory
- The agent can also scroll forward/backward inside any session it finds

```bash
hermes sessions list    # Browse past sessions
```

See [Session Search Tool](../sessions.mdx#session-search-tool) for the three calling shapes (discovery / scroll / browse) and the response format.

### session_search vs memory

| Feature | Persistent Memory | Session Search |
|---------|------------------|----------------|
| **Capacity** | ~1,300 tokens total | Unlimited (all sessions) |
| **Speed** | Instant (in system prompt) | ~20ms FTS5 query, ~1ms scroll |
| **Cost** | Token cost in every prompt | Free — no LLM calls |
| **Use case** | Key facts always available | Finding specific past conversations |
| **Management** | Manually curated by agent | Automatic — all sessions stored |
| **Token cost** | Fixed per session (~1,300 tokens) | On-demand (searched when needed) |

**Memory** is for critical facts that should always be in context. **Session search** is for "did we discuss X last week?" queries where the agent needs to recall specifics from past conversations.

## Learning Journey (`/journey`)

The learning journey is a timeline view of everything Hermes has learned — saved skills and memory entries plotted over time (oldest at top, newest at bottom), with a playable "constellation" scrubber that replays the build-up. The same graph data drives three surfaces:

- **Classic CLI / standalone** — `hermes journey` (aliases: `hermes learning`, `hermes memory-graph`) renders the timeline in the terminal. Flags: `--play` animates the build-up (`--fps` to tune it), `--width`/`--height` override the render size, `--no-color` disables color, and `--json` dumps the raw graph payload.
- **TUI** — `/journey` (aliases: `/learning`, `/memory-graph`) opens the timeline as an overlay.
- **Desktop app** — `/journey` opens the Star Map / memory-graph panel, an interactive visual of the same nodes.

A skill appears on the timeline as soon as it has a learning signal: it was created in this agent (a `/learn` result or a foreground `skill_manage` create), created by the background review, or used at least once. Bundled skills and hand-written skills that have never been used stay out of the timeline.

Beyond viewing, the journey is also where you **prune and correct** what Hermes has learned:

| Command | What it does |
|---------|--------------|
| `hermes journey list` | List node ids — skill names and `memory:<source>:<index>:<fingerprint>` ids for memory chunks (pass one back exactly as printed). |
| `hermes journey delete <node> [-y]` | Delete a node. Skills are **archived** (restorable), memory chunks are removed. `-y` skips the confirmation. |
| `hermes journey edit <node>` | Open the node's content (a skill's `SKILL.md` or the memory chunk) in `$EDITOR`. |

The same `list` / `delete <id>` / `edit <id>` subcommands work from the in-chat `/journey` command on the CLI, and the desktop panel offers edit/delete on nodes directly.

## Configuration

```yaml
# In ~/.hermes/config.yaml
memory:
  memory_enabled: true
  user_profile_enabled: true
  memory_char_limit: 2200   # ~800 tokens
  user_char_limit: 1375     # ~500 tokens
  write_approval: false     # false = write freely (default) | true = require approval
  prefetch_spill_enabled: false  # external recall stays intact unless explicitly enabled
```

Setting **both** `memory_enabled` and `user_profile_enabled` to `false` turns the
built-in stores off completely: the `memory` tool is dropped from the schema and
its guidance block is dropped from the system prompt, so the model is never told
about a tool it cannot use. An external provider set via `memory.provider`
(Hindsight, Mem0, Honcho, …) is unaffected and keeps its own tools — use this
when you want a third-party memory backend *instead of* the built-in files.
Listing `memory` under `agent.disabled_toolsets` is the heavier switch: it hides
external provider tools too.

With only `memory_enabled: false` (user profile still on), the tool stays —
it backs the profile store — but the system prompt swaps the full memory
guidance for a narrower profile-only block. The tool schema advertises only the
`user` target, and direct or staged writes to disabled `MEMORY.md` are rejected.
The inverse configuration advertises only `memory` and rejects `USER.md` writes.

### Repeated and missing recall

Recall from an external provider is not injected again while the model can still see it as the
latest word: a fact recalled two turns in a row appears once, a corrected version appears right away,
a value that changes back is shown again, the same note under a different heading (or with a changed
detail, or nested under a different item) counts as new, a memory block you paste into a message never
hides real recall (and an outdated one you paste is followed by the current fact), and an unchanged fact returns after compression drops the turn that showed it. When a turn recalls
nothing, `agent.log` (`hermes logs`) says why in one line per turn, for example
`Memory recall outcome: honcho=timed_out` (other codes: `recalled`, `no_match`, `truncated`,
`skipped_stuck`, `failed`, `refused`, `skipped` for a short turn like "thanks", `already_visible`).
The line never includes your message or what was remembered.

### External recall size

External memory providers return their full prefetched context by default,
up to a safety ceiling of 100,000 characters, or 10× `hooks.output_spill.max_chars`
when you set that and it is more; recall above that still spills so a runaway provider can't overflow
the context window.
`memory.prefetch_spill_enabled: true` opts the active agent into replacing
oversized recall with a head/tail preview and a file path. This can reduce
replayed context, but the relevance-ranked middle is no longer immediately
visible to the model. Prefer your provider's own recall budget when available.

The opt-in spills recall over 10,000 characters, or over `hooks.output_spill.max_chars`
when you set it, and shares that block's preview lengths and directory; `hooks.output_spill.enabled: false` still disables it. Normal plugin
hooks continue to spill by default, independently of the memory opt-in. Settings
are captured at provider registration: restart Hermes after changing them.
See [oversized prefetch results](../../developer-guide/memory-provider-plugin.md#oversized-prefetch-results)
for the configuration details.

## Controlling memory writes (`write_approval`)

By default the agent saves memory freely — including from the background
self-improvement review that runs after a turn. If you'd rather approve saves
first, set `memory.write_approval: true`. It's a simple on/off gate applied to
**both** foreground turns and the background review:

| `write_approval` | Behaviour |
|------------------|-----------|
| `false` (default) | Write freely — the gate is off (the pre-gate behaviour). |
| `true` | Require approval before anything is saved. In the interactive CLI, foreground writes prompt you inline (entries are small enough to read in full). Everywhere else — messaging platforms, scripts, and the background self-improvement review — writes are **staged** for review with `/memory pending`. |

If `config.yaml` can't be read or parsed and there is no last good copy of it, writes are staged
when the file may turn the gate on, until you fix the file (`hermes config check`). The same holds
for `skills.write_approval`. A value set in the administrator's managed config applies either way.

> To turn memory off entirely (not just gate it), set both `memory_enabled: false` and `user_profile_enabled: false`. When both built-in stores are disabled, the built-in `memory` tool is automatically hidden.

Review staged writes from the CLI or any messaging platform:

```
/memory pending             # list staged memory writes (auto ones tagged [auto])
/memory approve <id>        # apply one (or 'all')
/memory reject <id>         # drop one (or 'all')
/memory approval on         # turn the gate on (or 'off') and persist it
```

This is the answer to "the agent saved a wrong assumption about me": set
`write_approval: true`, and every save — especially the unprompted background
ones — waits for your yes/no before it ever enters your profile.

The gate covers writes made through the `memory` tool. It is not a file-system
lock: in a foreground turn the generic file tools (`write_file`, `patch`) and the
terminal can still edit `MEMORY.md` / `USER.md` directly. The background review
cannot by default: its tool whitelist denies those write tools, so its saves
reach the gate unless you name one in `auxiliary.background_review.extra_tools`
(see [below](#allowing-a-narrowly-scoped-extra-review-tool-extra_tools)).

A staged `patch` or `remove` (the background review stages these even with the
gate off) records the full entry it targets, and `/memory pending` shows it.
Approval applies to exactly that entry: if it changed after the write was staged,
the write is refused and stays pending for you to reject. A `replace`/`patch`/`remove`
staged before this pinning existed has no verifiable target and is refused too:
reject it and recreate the change.

`/memory approve` starts with a summary: how many writes were applied, each
store's size before and after against its limit, and how many writes still wait.
Below it is the full old text of every entry it patched, overwrote or removed.
Hermes does not save that text anywhere else.

## Sharing chosen facts with other agents (`hermes memory share`)

Each [agent](../profiles.md) keeps its own memory, so a fact like your time zone has to be told to every
agent separately. `hermes memory share` copies only the user-profile (USER.md) entries you pick from the
current agent into the agents you name:

```bash
hermes memory share --list                      # number this agent's USER.md entries
hermes memory share --to family                 # pick entries in a checklist, then preview
hermes -p work memory share --to family --to coach --entry 2
```

Before anything is written, each named agent gets a preview line per entry:

```
  → family  (saved when you confirm)
      ! differs   has 'Time zone: Europe/Berlin'; replaced with 'Timezone: America/Los_Angeles' only if you confirm
```

- `+ add`: the entry is new there. `= has it`: the identical entry is already there.
- `! differs`: that agent already holds a different value for the same field (the text before the
  first `:`, ignoring case and spaces). You are asked about each one; without a yes (or `--replace`) the
  local value stays. With `--yes`, conflicts are skipped unless `--replace` is also given.
- An agent with `memory.write_approval: true` does not get a direct write: the change waits in its own
  queue (`hermes -p <agent> chat`, then `/memory pending`).

Only the source agent's USER.md is opened, and only the chosen entries are copied. Its agent notes
(MEMORY.md), chat history and every other file are never read or copied, and nothing stays in sync: a later edit here does
not reach the other agents. Each agent's new chats load what it was given; running chats keep the
memory they started with.

## Background review notifications (`display.memory_notifications`)

After a turn, the background self-improvement review may quietly save a memory
or update a skill. This is Hermes' consent-aware learning loop: repeated
corrections and durable workflow lessons become compact memory entries or
procedural skills, while `write_approval` can stage those writes for review
before they affect future sessions. By default it surfaces a short
`💾 Memory updated` line in chat so you know it happened. Control how chatty
that is:

```yaml
display:
  memory_notifications: on    # off | on (default) | verbose
```

| Value | Behaviour |
|-------|-----------|
| `off` | No chat notification. The review still runs and still writes — you just don't see a line for it. |
| `on` (default) | Generic line, e.g. `💾 Memory updated`, `💾 Skill 'foo' patched`. |
| `verbose` | Includes a compact preview of what changed, e.g. `💾 Memory ➕ User prefers terse replies` or a `"old" → "new"` skill diff snippet. |

> This only governs the **gateway** chat notification. The review itself, and
> writes to your memory/skill stores, are unaffected by this setting. Set it
> per-platform via `display.platforms.<platform>.memory_notifications`.

Successful skill batches name each applied operation in both `on` and `verbose`
mode, including supporting-file writes/removals and skill deletion. Staged writes
awaiting approval and rolled-back batches are not reported as completed changes.
Batch summaries use the applied results rather than assuming requested writes ran.

## Running the review on a cheaper model (`auxiliary.background_review`)

The review runs on your **main chat model** by default, replaying the
conversation — which is already warm in the prompt cache, so it's cheap cache
reads. On an expensive main model you can run the review on a cheaper model
instead:

```yaml
auxiliary:
  background_review:
    provider: openrouter
    model: google/gemini-3-flash-preview   # auto (default) = main chat model
```

When you point it at a model **different** from your main one, the review runs
there for substantially lower cost (~3–5× in benchmarks). Because a different
model can't reuse your main model's prompt cache anyway, the fork automatically
replays a compact **digest** of the conversation (recent turns verbatim + a
summary of older ones) rather than the full transcript — minimizing what it
writes to the new cache. Capture holds: in testing, memory capture was
identical and skill capture near-identical to the main-model review.

Leave it at `auto` (or set it to your main model) and nothing changes — the
review keeps running on the main model with the full warm-cache replay.

### Same-model review reasoning

A review using the same model as the parent **always inherits the parent's reasoning effort**. Setting `auxiliary.background_review.reasoning_effort` does not override it, whether the route is `auto` or explicitly selects the parent provider/model.

Reasoning settings, the system prompt, the full conversation snapshot, and tool definitions stay byte-identical to the parent at fork birth so the review can reuse its prompt-cache prefix. Changing only the review's thinking level would break that parity. There is no independent-effort switch for same-model reviews.

To reduce review work without changing the main conversation's effort, adjust `memory.nudge_interval` / `skills.creation_nudge_interval`, disable automatic reviews as described below, or route reviews to a different model. A different-model route uses a digest and does not share the parent's warm prefix; on that route `auxiliary.background_review.reasoning_effort` IS honored (unset = the routed provider's default). A one-time warning is printed when the key is set but the review stays on the main model. These frequency and routing controls do not decouple same-model reasoning.

### Disabling automatic reviews (`enabled`)

The review fork can burn a meaningful share of total tokens on busy hosts.
Operators can disable it without zeroing nudge intervals:

```yaml
auxiliary:
  background_review:
    enabled: true              # false = skip automatic post-turn forks
```

With `enabled: false`, automatic post-turn forks do not spawn; manual
`/refine` still works, with or without focus text.

### Capping review cost (`max_input_tokens`)

The review loop replays the conversation on every provider request it makes,
so a single review can multiply input tokens across its tool iterations.
`max_input_tokens` caps the SUM of replayed input tokens for one review; the
loop stops before crossing it. `<= 0` means unlimited.

```yaml
auxiliary:
  background_review:
    max_input_tokens: 48000  # <= 0 = unlimited
```

When the key is unset, the budget is derived from the review model's resolved
context window: 75% of the window, capped at 600,000 tokens — so it also binds
on small local models (a 65,536-token model gets 49,152), where a fixed
cloud-scale default would never bite. If the window cannot be resolved, a
conservative 120,000-token fallback applies. Note the key lives under
`auxiliary:`; a top-level `background_review:` block is not read.

Fork usage, and that of the small question that [may come before it](./skills.md#when-the-background-review-runs), is persisted in `session_model_usage` with `task='background_review'`
and a completion line is written to `agent.log`
(`Background review complete: thread=bg-review calls=… in=… out=… result=…`).

### Allowing a narrowly scoped extra review tool (`extra_tools`)

Background review can use memory, skill-management, and read-only file tools
by default. If an agent provides another tool that is safe for unattended
review, opt it in by name:

```yaml
auxiliary:
  background_review:
    extra_tools:
      - propose_shared_memory
```

The tool must already be available to the parent agent; this setting only adds
it to the review fork's runtime whitelist. It does not enable arbitrary tools,
and tools not listed here remain denied. Keep the list narrow and prefer tools
that stage a proposal for human review rather than applying external or
destructive changes directly. The default is an empty list.

### Local models: reviews wait for an idle GPU (`defer`)

On a cloud provider the review finishes in seconds and runs alongside
whatever you do next. When the review's runtime is the **managed local
llama-server** (Settings → Local models), the same fork occupies the GPU your
next prompt needs — for minutes on a large model — and sending a new prompt
cancels it, discarding the learning. So on the managed local runtime, reviews
are **deferred by default**: queued at turn end and executed once the machine
has been quiet for a short settle window. Nothing about the review itself
changes — same model, same full-transcript replay, same writes — only the
execution moment moves.

```yaml
auxiliary:
  background_review:
    defer: auto            # auto (default) | never
    defer_max_age_s: 1800  # run a queued review anyway after this long
```

| Value | Behaviour |
|-------|-----------|
| `auto` (default) | Reviews whose runtime resolves to the managed local server are queued and run at idle; every other runtime (cloud, external servers) spawns immediately as before. |
| `never` | Old behavior everywhere: spawn immediately at turn end, even on the managed local GPU. |

Queued reviews coalesce per session (a newer turn's snapshot replaces the
older one — the review replays the whole conversation, so nothing is lost —
and a queued memory review and skill review become one review of both),
a review preempted by a new prompt is re-queued instead of discarded, and a
review that has waited longer than `defer_max_age_s` runs even if the machine
never goes idle. Explicit `/refine` always runs immediately. The queue is
in-memory: reviews still pending when the app exits are dropped, same as an
in-flight fork would have been.

## Controlling skill writes (`skills.write_approval`)

Skills use the same on/off gate, but the review UX differs because a
`SKILL.md` is far too large to read in a chat bubble:

```yaml
skills:
  write_approval: false     # false = write freely (default) | true = require approval
```

When `write_approval: true`, skill writes (the `skill_manage` actions create / edit / patch / write_file /
remove_file / delete) always **stage** regardless of origin. Like the memory gate, it covers
writes made through the `skill_manage` tool, not direct edits of skill files by
the generic file tools or the terminal. You review the one-line gist inline, but
the full diff stays out-of-band:

```
/skills pending             # list staged skill writes + a one-line gist each
/skills diff <id>           # full unified diff (best viewed in CLI or dashboard)
/skills approve <id>        # apply it (or 'all')
/skills reject <id>         # drop it (or 'all')
/skills approval on         # turn the gate on (or 'off') and persist it
```

On a messaging platform, approve a skill from its gist + metadata, or open
`/skills diff` on the CLI / dashboard / the staged file under
`~/.hermes/pending/skills/<id>.json` when you want to read the whole change.
Full details in [Gating agent skill writes](./skills.md#gating-agent-skill-writes-skillswrite_approval).


## External Memory Providers

For deeper, persistent memory that goes beyond MEMORY.md and USER.md, external memory provider plugins such as Honcho, Hindsight, Supermemory, Mem0, OpenViking and Holographic (plus the unsupported Hermes Labs ByteRover and RetainDB plugins) are available from the [plugin catalog](plugins.md) via `hermes plugins install <name>`.

External providers run **alongside** built-in memory (never replacing it) and add capabilities like knowledge graphs, semantic search, automatic fact extraction, and cross-session user modeling.

```bash
hermes memory setup      # pick a provider and configure it
hermes memory status     # check what's active
```

See the [Memory Providers](./memory-providers.md) guide for full details on each provider, setup instructions, and comparison.
