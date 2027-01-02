# Read-aloud delivery

Reads each reply aloud once: across re-renders, transcript rewrites, windows and restarts.

| File | Responsibility |
| --- | --- |
| `turn-id.ts` | Names a turn by its owning user row, scoped to `<connection>/<profile>` |
| `content-cursor.ts` | Pure: heard text + current text → the next region to read |
| `chunk.ts` | Cuts that region into paragraph-sized clips |
| `core.ts` | The loop: claim, select, play, commit |
| `sink.ts` | Plays a clip through `voice-playback.ts` and reports what it observed |
| `live-turn-gate.ts`, `speech-messages.ts` | Which turns are live, and which rows are turns at all |
| `electron/speech-ledger.ts` | The persisted record; the main process is its only writer |

`use-auto-speak-replies.ts` drives it. A voice conversation speaks its own replies and does not use it.

## Rules

- **What to say next comes from what was heard, not from an offset.** A turn's text is rebuilt while it
  runs, and any rebuild moves the text under an offset.
- **Only an observed end counts as heard.** A clip that was cut is not committed as played.
- **One speaker per turn.** A pane claims the turn in the ledger and renews the claim while it reads.
  It releases the claim when it stops showing the chat, and the main process releases it when the page
  reloads, crashes or closes. The claim also expires, as a backstop; the cursor does not. A pane that
  finds its claim taken cuts its clip.
- **What a chat first loads is history.** Only replies that arrive while the chat is on screen are read,
  plus the rest of one that had started. The Voice setting "Read unheard replies when a chat opens"
  (off by default, `store/read-aloud-unheard.ts`) also reads the replies not heard yet.
- **Identity never contains the session id**, which changes on a restart.
- **Stop is durable.** A retired turn stays silent after a restart.
- **Retries are bounded.** A clip that cannot be synthesized is committed as failed, logged, and passed.

A committed clip is not read again. A clip that was playing when the app died was not committed, so it is
read again on the next start.

A long sentence that a speaking turn repeats verbatim from the same chat is read once: it cannot be told
apart from text that a transcript rewrite moved. Text that only another chat played is skipped only as a
run of long sentences.

## On disk

`speech-ledger.jsonl` in the app's userData directory holds the text of the replies that were read, in
plain text, readable by its owner only. A turn is dropped seven days after it last spoke, on the next start.
