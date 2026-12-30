# Discord Message Pagination for History Reconstruction

## Tool: `discord` (action: `fetch_messages`)

The `fetch_messages` action returns up to 100 messages per call. To read a
full channel history, paginate using snowflake IDs.

## Forward pagination (older messages)

```
# First batch — most recent 100 messages
messages = fetch_messages(channel_id=CHANNEL, limit=100)

# Subsequent batches — pass the OLDEST message ID as `before`
oldest_id = messages[-1]["id"]
messages = fetch_messages(channel_id=CHANNEL, limit=100, before=oldest_id)
```

## Reverse pagination (newer messages)

```
# Pass the NEWEST message ID as `after`
newest_id = messages[0]["id"]
messages = fetch_messages(channel_id=CHANNEL, limit=100, after=newest_id)
```

## Tips for reconstruction

1. **Start from the most recent** — the first call (no `before`/`after`)
   returns the latest 100 messages. Work backwards from there.
2. **Collect all user messages** — filter by `author.bot == false` to get
   only the user's messages. Bot replies contain your own past responses but
   also useful context.
3. **Watch for attachments** — images, videos, and files contain project
   artifacts. Note URLs and filenames for later recovery.
4. **Track reactions** — a ✅ reaction on a user message typically means
   Hermes saw and acted on it. Messages without reactions may have been
   missed or were before the bot was online.
5. **Cross-reference with `discord_threads.json`** — this file at
   `$HERMES_HOME/discord_threads.json` maps thread IDs to session IDs. Use it
   to find which threads have Hermes session history.
6. **Use `discord_admin` `list_channels`** to discover all text channels in
   the guild, then sweep each one.

## Python helper pattern

Calling `fetch_messages` repeatedly as a `tool_call`, tracking the oldest ID
from each batch and passing it as `before` on the next call:

```python
all_messages = []
batch = fetch_messages(channel_id=CHANNEL, limit=100)
all_messages.extend(batch)
while len(batch) == 100:
    oldest = batch[-1]["id"]
    batch = fetch_messages(channel_id=CHANNEL, limit=100, before=oldest)
    all_messages.extend(batch)

# Filter to user messages only
user_msgs = [m for m in all_messages if not m["author"]["bot"]]
```
