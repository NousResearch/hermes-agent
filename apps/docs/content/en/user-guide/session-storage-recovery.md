---
title: "Session Storage Recovery"
description: "What to do when Hermes says another process holds an old copy of the session database's write-ahead log, and what the files beside state.db are"
---

# Session storage recovery

Hermes keeps every conversation in one SQLite file per agent, `state.db`, with two
sidecar files SQLite manages itself: `state.db-wal` (the write-ahead log) and `state.db-shm`.
Several Hermes processes can share that file safely — the gateway, the Desktop app, the
dashboard, cron, and CLI commands all write through SQLite's own locking.

One thing is not safe: **rewriting the store while another process is writing to it**.
When that happens, the processes still holding the *old* copy of the log stop writing on
purpose and every turn answers with a message like:

> another Hermes process still holds an old copy of the session database's write-ahead log,
> so Hermes stopped writing to keep the file safe …

This page is the guide that message links to. Nothing is lost when you see it; the
refusal exists precisely so nothing gets lost.

If Hermes says the chat database is damaged instead, go to
[Recovering readable rows from a damaged database](#recovering-readable-rows-from-a-damaged-database).

## The fix in three steps

1. **Quit every Hermes process on that agent.** Desktop app, gateway, dashboard, cron:

   ```bash
   hermes gateway stop          # add -p <profile> for a named profile
   ```

   then quit the Desktop app from its menu and stop any dashboard (`hermes dashboard --stop`)
   or custom service you run. Restarting *one* of them is not enough — a single process left
   holding the old log keeps every new one refusing.

2. **Ask doctor who is still holding the log.**

   ```bash
   hermes doctor                # add -p <profile> for a named profile
   ```

   While anything still holds the retired log, doctor prints each holder as
   `PID N (command)` with the same remedy, and skips its health probes and any `--fix` work
   so it cannot become another writer. Stop the listed processes and run it again until the
   line is gone.

3. **Start Hermes again** (one process first — the gateway or the Desktop app) and send your
   message once more. Your conversation resumes from where it stopped.

## Do not

- **Do not run `hermes doctor --fix` while the processes are running.** Doctor refuses the
  checkpoint while it can see a process holding the retired log, but on a host where it cannot
  inspect processes the fix path is exactly the second writer that caused the problem.
- **Do not delete `state.db-wal` or `state.db-shm`.** The log holds committed conversations
  that are not yet in `state.db`. Deleting it is the one action that turns a refusal into
  real data loss.
- **Do not copy `state.db` alone.** The three files are one image. Use a snapshot
  (`hermes backup`) or `hermes sessions recover`, never `cp state.db somewhere/`.
- **Do not ask the agent to fix it.** The agent's own session is in the same store; it will
  hit the same refusal.

## Maintenance commands refuse while someone is writing

`hermes sessions optimize`, `hermes sessions optimize-storage` and `hermes sessions prune`
rewrite the store (VACUUM, a full-text index rebuild, bulk deletes). Running one of them under
a live gateway is how a fleet of agents ends up in the refusal above, so they now check first
and refuse while another process holds the database:

```text
Refusing `hermes sessions optimize-storage`: another process is using ~/.hermes/state.db.
  PID 41230 (hermes gateway run): state.db, state.db-shm, state.db-wal
  PID 41355 (hermes serve --profile work): state.db-wal
Rewriting the database under a live writer is how every agent ends up refusing turns with the
retired state.db-wal error. Nothing is lost.
Stop them first (`hermes gateway stop`, quit the Desktop app, pause cron), then re-run.
Override with --force if you accept the risk.
```

`--dry-run` previews are never blocked. `--force` runs anyway — use it only when you know
the listed processes are idle (a reader you started yourself, for example). The same check
runs when you type `sessions optimize` in the Desktop console. `optimize-storage` keeps watching
while it runs: whenever another process holds the database (under `--force`, or one that opens it
mid-run) it pauses between chunks so that process's writes get through, which makes it much slower.

`hermes sessions prune` is the exception while the gateway is running: the gateway owns
`state.db`, so prune shows its preview from a read-only view and the gateway itself deletes
the selected sessions (skipping any with a turn still running). It refuses as above only when
no gateway is running and some other process holds the database.

## Files you may find beside `state.db`

| File or directory | What it is | What to do |
|---|---|---|
| `state.db-wal`, `state.db-shm` | SQLite's live write-ahead log and its shared-memory index. A large `-wal` is normal while the gateway or Desktop is running. | Leave them alone. They shrink on their own at the next checkpoint. |
| `state.db.retired-wal-<timestamp>-<pid>/` | A capture Hermes made of the log copy a process was still holding when it refused to write, plus a `manifest.json` describing it. Forensic evidence, not a backup you restore blindly. | Keep it. If conversations from just before the incident are missing after recovery, attach the directory to a bug report; a maintainer can tell from `manifest.json` whether those frames belong on top of the current file. |
| `state.db.pre-update-emergency-<timestamp>.bak` | A snapshot the Desktop updater takes before it touches the store. | Keep it until you have used the updated app for a while. Restore only with every Hermes process stopped: `hermes sessions recover --source <file> --inspect-only` first. |
| `state.db.corrupt.<timestamp>.bak`, `*.malformed-backup` | Copies of a file Hermes found damaged before it repaired or quarantined it. | Do not restore them over `state.db` — they are the same damage. Keep for a report; safe to delete once you are back to normal. |
| `state-snapshots/` | Quick snapshots `hermes update` and `hermes backup` take. | Restore with every Hermes process stopped; see [`hermes backup`](../reference/cli-commands.md#hermes-backup). |

## When the three steps do not work

If every Hermes process is stopped, `hermes doctor` no longer lists a holder, and the
gateway still refuses to write when you start it, the file itself may be damaged. Stop
everything again and run `hermes doctor` once more. If it says that `state.db` has structural
corruption, follow [the steps below](#recovering-readable-rows-from-a-damaged-database). The
mechanics behind all of this are in the developer guide:
[State DB recovery](../developer-guide/state-db-recovery.md) and
[Session storage](../developer-guide/session-storage.md).

## Recovering readable rows from a damaged database [#recovering-readable-rows-from-a-damaged-database]

If Hermes says the chat database is damaged, build a new file from the rows that can still be read. These steps never change the damaged one. A message about an old copy of the write-ahead log is not damage: for that one, use [the three steps above](#the-fix-in-three-steps).

1. **Quit the Desktop app from its menu, any terminal chats and any dashboard (`hermes dashboard --stop`), and stop the gateway for every agent.** One gateway can serve several agents, so do this even when only one of them is damaged. Keep Hermes closed, and do not update it, until the last step.

   ```bash
   hermes gateway stop --all
   ```

   If it asks to interrupt running work, answer `y`. `No gateway processes found` is fine. If the terminal does not know `hermes`, type `~/.local/bin/hermes` instead.

   **Then wait until Hermes has really let go of the file.** A gateway that was told to stop still finishes its work, which can take a minute or more, and the file must not be moved before that. Ask doctor (without `--fix`):

   ```bash
   hermes doctor                # add -p <name> for another agent
   ```

   Go on when its `state.db` lines say `0 process(es) holding the DB open`. With any other number, wait and run it again; if it stays, something of Hermes is still open. On Windows doctor shows no such number: go on to step 2, where Windows itself refuses to move a file that is still open.

2. **Move the damaged database and its sidecars out of the way, together.** The file is `~/.hermes/state.db`, or `~/.hermes/profiles/<name>/state.db` for another agent. The startup screen names it under **Details**; the notice in the chat list names only the agent, and `default` is the main one. For another agent, type `cd ~/.hermes/profiles/<name>` instead of `cd ~/.hermes`:

   ```bash
   cd ~/.hermes && mkdir saved && mv state.db* saved/
   ```

   If `saved` already exists, use new names in steps 2 to 4 (`saved2`, `recovered2.db`).

3. **Recover into a new file:**

   ```bash
   hermes sessions recover --source saved/state.db --output recovered.db --allow-partial
   ```

   `recovered.db.recovery.json` lists the damaged parts it had to skip. If it recovers nothing, install the `sqlite3` version it names and run it again. If that is not possible, or it says `Do not install it`, delete the output (`rm recovered.db*`) and use the newest snapshot from before the damage as the source: `state-snapshots/<folder>/state.db`.

4. **Put the new file in place and start Hermes:**

   ```bash
   mv -i recovered.db state.db
   ```

   If it asks to overwrite `state.db`, answer `n`: Hermes was opened in between. Repeat step 1 and move `state.db*` to another folder first, or the new file is damaged too. If Hermes still says the chat database is damaged, wait a minute and try again: the old gateway may still be closing.

Group chats, and messages that were still waiting for an answer, are not copied: they stay only in `saved/state.db`. Send those messages again. Keep `saved/` until you have checked your conversations. Chats named `[recovered 1] session metadata was unreadable` lost their own record: you can read their messages, but to go on you have to start a new chat. To redo the recovery, run step 3 again from `saved/state.db` into a new name (`recovered2.db`).

On Windows, use PowerShell. In step 2 first go to the folder of the damaged file, `cd $env:LOCALAPPDATA\hermes` or, for another agent, `cd $env:LOCALAPPDATA\hermes\profiles\<name>`; then type `mkdir saved` and `mv state.db* saved` one by one. If `mv` says that a file is being used by another process, Hermes is still running: move back anything it did move (`mv saved\state.db* .`) and repeat step 1. In step 4 leave out `-i`.

If the table schemas themselves are unreadable, `--allow-partial` falls back to last-resort page-level salvage through the `sqlite3` command-line shell. That lane requires `sqlite3` 3.55.0 or newer built with `sqlite_dbpage` (for example the precompiled `sqlite-tools` from sqlite.org, or `brew install sqlite` followed by `export PATH="$(brew --prefix sqlite)/bin:$PATH"`) on `PATH`. Ordinary recovery and row-range salvage run through Python's SQLite library and do not require the `sqlite3` shell.
