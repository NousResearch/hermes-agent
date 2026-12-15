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
from datetime import datetime
from pathlib import Path

_TAIL_LINES = 150
_REASON_CHARS = 300


def owed_build(home: Path) -> str | None:
    """The follow-up an update left for its failed build stage, or None when none is owed."""
    try:
        record = json.loads((home / "logs" / "update_receipts" / "latest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    # A failed dependency sync owes the build too: the tail that builds never ran (`deps`, then `build`).
    tail = [stage for stage in record.get("stages") or [] if stage.get("name") in ("deps", "build")]
    if not tail or tail[-1].get("outcome") != "failed" or _built_since(home, record):
        return None
    reasons = [f"{item.get('step')}: {str(item.get('reason'))[:_REASON_CHARS]}"
               for item in record.get("followups") or []
               if item.get("step") in ("dependencies", "build", "launchers", "completion")]
    return f"update {record.get('update_id')}: " + ("; ".join(reasons) or f"the {tail[-1]['name']} stage failed")


def _built_since(home: Path, record: dict) -> bool:
    """Whether a later launch finished the tail this update owed. Nothing amends the receipt when
    it does, but the tail writes a fresh install stamp (an adoption's stamp builds nothing)."""
    try:
        stamp = json.loads((home / "hermes-agent" / "install-stamp.json").read_text(encoding="utf-8"))
        return "adoptedAt" not in stamp and (
            datetime.fromisoformat(stamp["builtAt"]) > datetime.fromisoformat(record["finished_at"]))
    except (OSError, ValueError, KeyError, TypeError):
        return False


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
