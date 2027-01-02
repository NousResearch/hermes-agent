---
sidebar_position: 4
title: "Your First Week"
description: "Turn notes into a daily brief, save a preference and draft a message when plans change."
---

# Your First Week

Once you've finished the [Quickstart](./quickstart.mdx), open a chat with `hermes`. Try the examples below, then swap in your own notes. You don't need to connect a calendar or an email account.

## 1. Plan your day

Paste this into the chat:

```text
Make a short daily brief from these notes. Put timed events in order,
then list anything I still need to confirm. Use only the notes.

- Pick up the cake at 16:00.
- The library books are due back by noon.
- Dinner is at 19:00. We're still waiting for the restaurant address.
```

**Check the brief:** The library comes first, then the cake, then dinner. The address belongs under things to confirm. If Hermes suggests an address, ask it to show you which note it came from.

## 2. Save one preference for next time

Think of something you often repeat, such as how you like times written. Replace the text in brackets with a preference you want to keep. Skip this step if you don't want to save anything.

```text
Use the memory tool to save this one preference to my user profile:
[my preferred time format]
If I left the brackets in place, ask me for the preference instead of saving it.
```

**Check the save:** If Hermes asks for approval, read the entry first. If the write is pending, type `/memory pending` and use `/memory approve <id>` with the ID of the entry you want.

If you use the default profile on a standard install, open `~/.hermes/memories/USER.md` in a text editor. Look for your preference before asking Hermes to save it again. If you use a different profile or can't find the entry, see [Memory in Plain English](./memory-explained.md).

## 3. Tell friends about a change of plan

Start a fresh chat with `/new`. Paste the updated details so Hermes doesn't have to guess what changed.

```text
Draft a short message for our dinner group. Don't send it.
Dinner has moved from 19:00 to 19:30 at 12 Willow Lane.
Ask people to reply if the new time doesn't work.
```

**Check the draft:** Can your friends tell when and where to meet, and who needs to reply? If you saved a time format, check how Hermes wrote the new time. You can ask for a shorter version before you copy it into the group chat.
