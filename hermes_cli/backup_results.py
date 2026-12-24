"""Keep restored tool outputs paired with the conversation database that owns them."""
from pathlib import Path

SAVED_TOOL_RESULTS = frozenset({"spillover", "pruned"})


def result_home(parts: tuple[str, ...]) -> tuple[str, ...] | None:
    start = 2 if parts and parts[0] == "profiles" else 0
    home = parts[start:]
    if len(home) >= 3 and home[0] == "cache" and home[1] in SAVED_TOOL_RESULTS:
        return parts[:start]
    return None


class ResultRestore:
    """Publish databases before saved results. A retained state.db must never receive another home's outputs."""

    def __init__(self, root: Path):
        self.root = root
        self.restored: set[Path] = set()

    def keep_existing(self, parts: tuple[str, ...]) -> bool:
        home = result_home(parts)
        if home is None:
            return False
        db = self.root.joinpath(*home, "state.db")
        return db not in self.restored and db.exists()
