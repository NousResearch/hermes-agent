#!/usr/bin/env python3
"""kanban_activity_monitor — stable snapshot for a cron monitor job.

Prints one deterministic line per (non-archived) card across every board:

    <board>|<task_id>|<status>|<comment_count>|<last_comment_id>|<title>

No timestamps, sorted by board then task id — so the cron scheduler's
monitor hash changes only when a card's status changes, a comment is added,
or a card appears/disappears. On change the watcher cron job runs its agent
with the diff; unchanged output suppresses the LLM run entirely.

Board directory resolution order:
  1. argv[1] if given
  2. $HERMES_KANBAN_BOARDS_DIR
  3. $HERMES_KANBAN_HOME/boards
  4. $HERMES_HOME/kanban/boards
  5. ~/.hermes/kanban/boards
  6. /opt/data/kanban/boards  (container layouts)

If none exist, prints nothing (the watcher counts 0 cards) and exits 0.
"""
import os
import sqlite3
import sys
from pathlib import Path


def boards_dir() -> Path | None:
    if len(sys.argv) > 1 and sys.argv[1].strip():
        p = Path(sys.argv[1]).expanduser()
        return p if p.is_dir() else None
    candidates = []
    if os.environ.get("HERMES_KANBAN_BOARDS_DIR"):
        candidates.append(Path(os.environ["HERMES_KANBAN_BOARDS_DIR"]).expanduser())
    if os.environ.get("HERMES_KANBAN_HOME"):
        candidates.append(Path(os.environ["HERMES_KANBAN_HOME"]).expanduser() / "boards")
    if os.environ.get("HERMES_HOME"):
        candidates.append(Path(os.environ["HERMES_HOME"]).expanduser() / "kanban" / "boards")
    candidates.append(Path.home() / ".hermes" / "kanban" / "boards")
    candidates.append(Path("/opt/data/kanban/boards"))
    for c in candidates:
        if c.is_dir():
            return c
    return None


def main() -> None:
    root = boards_dir()
    if root is None:
        return
    lines = []
    for db in sorted(root.glob("*/kanban.db")):
        slug = db.parent.name
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            rows = con.execute(
                """select t.id, t.status,
                          (select count(*) from task_comments c where c.task_id = t.id) as n,
                          (select coalesce(max(id),0) from task_comments c where c.task_id = t.id) as last_id,
                          replace(replace(coalesce(t.title,''), '|', '/'), char(10), ' ')
                   from tasks t
                   where t.status != 'archived'
                   order by t.id"""
            ).fetchall()
            con.close()
        except Exception as e:
            lines.append(f"{slug}|ERROR|{type(e).__name__}|0|0|{e}")
            continue
        for tid, status, n, last_id, title in rows:
            lines.append(f"{slug}|{tid}|{status}|{n}|{last_id}|{title[:70]}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
