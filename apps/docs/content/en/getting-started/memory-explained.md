---
sidebar_position: 5
title: "Memory in Plain English"
description: "What Hermes Agent remembers, where each profile keeps its memory files, when a saved entry reaches the system prompt, how write approval works, and when to add an external memory provider."
---

# Memory in Plain English

Start with built-in memory. A preference you use every day belongs in your profile. For the details of a conversation from last week, search your past chats.

1. **Built-in memory.** Two small files, on by default.
2. **Your own notes.** A folder of notes you keep outside the two memory files. Hermes can read it with its file tools when you point it there.
3. **An external memory provider.** A plugin that runs beside built-in memory and adds recall across sessions. Only one can run at a time.

## The two files

| File | What it holds | Default limit | Config key |
|---|---|---|---|
| `MEMORY.md` | The agent's notes: environment facts, project conventions, lessons from earlier work | 2,200 characters (about 800 tokens) | `memory.memory_char_limit` |
| `USER.md` | Your profile: name, preferences, how you like answers written | 1,375 characters (about 500 tokens) | `memory.user_char_limit` |

`memory.memory_enabled` controls `MEMORY.md`, and `memory.user_profile_enabled` controls `USER.md`. Both default to true. Setting one to false stops that file from being written and from reaching the prompt.

The limits are defaults, not fixed values. Change one with `hermes config set memory.memory_char_limit <number>` (or `memory.user_char_limit`). If you lower a limit below what the file already holds, new additions are blocked until the file is back under the limit.

Set a limit to `0` for no size budget (unlimited) — useful when an external memory provider holds the long notes and the file is only a local cache. Negative values are invalid and are treated as `0`. Unlimited never refuses a write over size, but safeguards against losing externally hand-edited text stay active: a write that drops or rewrites an entry still keeps a snapshot of the file first.

## Where the files live, by profile

- **Default profile:** `~/.hermes/memories/`.
- **A named profile:** its own memories folder under the Hermes home, `~/.hermes/profiles/<name>/memories/` on a standard install.

When checking a save, open the file for the profile that handled the conversation.

## What goes in

Save facts that will still matter next month:

- Preferences: "answers in plain text", "British English".
- Environment: where the notes folder is, which machine runs Hermes.
- Conventions: how a project is tested, which branch is the release branch.
- Corrections: a mistake the agent made that should not happen again.

Skip one-off items, anything you can look up again, raw logs, and temporary paths. A meeting next Tuesday is a one-off. A notes folder path is not.

## The character limit

A save that would go over the limit is refused. The tool returns an error that says how many characters over the limit the save would be, and the file does not change.

Hermes does not drop entries to make room. The error asks the agent to remove or shorten entries in one retry.

Pack related facts into one entry. Three short entries about one project use more of the limit than one clear entry that says the same thing.

## When Hermes sees a saved entry

At the start of a session, Hermes takes a snapshot of the enabled memory files for the system prompt. A completed save changes the file. The prompt keeps the earlier snapshot until it is rebuilt.

Hermes reads the enabled files again when the prompt is rebuilt:

- You start a new session with `/new`.
- Context compaction runs, either automatically or with `/compress`.
- You run `hermes sessions refresh-prompts`, which makes continuing sessions rebuild their prompt on their next turn.

Inside a running session, the reply to a successful save confirms the write. It reports how full the file is and how many entries it holds. It does not list the entries. To see what was saved, open the file.

## Approving writes

By default, `memory.write_approval` is `false`, and a save from the agent is written at once. To review saves first, set it to `true`:

```bash
hermes config set memory.write_approval true
```

With approval on, you may see either of these:

- **An approval prompt in the CLI.** Review the entry and approve or deny the save.
- **A pending write.** If Hermes cannot ask you directly, it stages the entry for review. For example, a background save can appear in `/memory pending` instead of the file.

In chat, use these commands to review writes or change the setting:

```text
/memory pending            list staged writes
/memory approve <id>       apply one staged write
/memory reject <id>        drop one staged write
/memory approval on        turn the gate on (or 'off') and save the setting
```

Read the entry before approving it. Replace `<id>` with the ID shown next to that entry. This setting applies to the `memory` tool.

## Checking what is saved

Open the file for the active profile. For example, on a standard default profile in a Unix shell:

```bash
cat ~/.hermes/memories/MEMORY.md
cat ~/.hermes/memories/USER.md
```

A missing entry does not, by itself, prove that the model skipped the memory tool. Check these in order:

1. **Approval.** `/memory pending` lists the write if the gate staged it.
2. **Profile.** Make sure you are reading the memories folder of the profile you are using.
3. **Enablement.** `memory.memory_enabled` (for `MEMORY.md`) or `memory.user_profile_enabled` (for `USER.md`) must be true. If the memory toolset is disabled, the tool is not available at all.
4. **Capacity.** A save over the limit returns an error and writes nothing.
5. **Errors.** The tool's reply in the chat says what happened.

Only when all five are clear should you ask again, and name the tool: "Use the memory tool to save this entry now."

## Finding an earlier conversation

Use `session_search` to look through saved conversations in the local database. For a question like “What did we decide about X last week?”, look for the original conversation rather than adding a new memory entry.

## External memory providers

Add an external provider when the two files and search are not enough, for example when you want automatic recall across many sessions without writing notes yourself.

```bash
hermes memory setup      # choose and configure a provider
hermes memory status     # see what is active
hermes memory off        # turn off the external provider (built-in memory is unchanged)
```

An external provider runs beside built-in memory and does not replace it. Only one external provider runs at a time. The catalog and setup steps are on the [Memory Providers](../user-guide/features/memory-providers.md) page.

## Where to read more

- [Persistent Memory](../user-guide/features/memory.md) covers the tool actions and the configuration keys in full.
- [Which File Does What?](../user-guide/which-file-does-what.md) maps memory, personality and context files in one table.
- [Your First Week](./first-week.md) walks you through saving a preference and trying it in a new chat.
