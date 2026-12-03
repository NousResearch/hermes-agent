"""Print why an update owes the desktop build, when its receipt says it does.

Usage: owed-build.py HERMES_HOME

An in-app update's build error is only in logs/desktop-update-handoff.log. When the latest
update receipt's last build stage failed, this prints the receipt's follow-up and the end of
that log, so the cause reaches the job log and leg_retry. Otherwise it prints nothing: the log
also keeps the faults of attempts that went on to succeed, and those must not make a later,
unrelated failure look like a network fault worth a rerun.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_TAIL_LINES = 150
_REASON_CHARS = 300


def owed_build(home: Path) -> str | None:
    """The follow-up an update left for its failed build stage, or None when none is owed."""
    try:
        record = json.loads((home / "logs" / "update_receipts" / "latest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    builds = [stage for stage in record.get("stages") or [] if stage.get("name") == "build"]
    if not builds or builds[-1].get("outcome") != "failed":
        return None
    reasons = [f"{item.get('step')}: {str(item.get('reason'))[:_REASON_CHARS]}"
               for item in record.get("followups") or [] if item.get("step") in ("build", "launchers", "completion")]
    return f"update {record.get('update_id')}: " + ("; ".join(reasons) or "the build stage failed")


def main(argv: list[str]) -> int:
    home = Path(argv[1])
    owed = owed_build(home)
    if owed is None:
        return 0
    print(f"  update receipt: the desktop build is owed -- {owed}")
    handoff = home / "logs" / "desktop-update-handoff.log"
    if handoff.is_file():
        lines = handoff.read_bytes().decode("utf-8", errors="replace").splitlines()[-_TAIL_LINES:]
        print(f"::group::desktop-update-handoff.log (last {_TAIL_LINES} lines)")
        print("\n".join(lines))
        print("::endgroup::")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
