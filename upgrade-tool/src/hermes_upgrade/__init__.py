"""Standalone upgrade tool for Hermes Agent data. Imports nothing from hermes-agent."""

__version__ = "0.1.0"

# Every supported release in DATA order, oldest data format first. A migration exists for each
# consecutive pair. This is not version-number order: 0.22.2 was cut from the older release branch
# after 0.22.1 had been cut from main, so its data format precedes 0.22.1's. Never sort this tuple.
RELEASES: tuple[str, ...] = (
    "0.20.0", "0.20.1", "0.20.2", "0.20.3", "0.20.4", "0.20.5", "0.20.6", "0.21.0",
    "0.21.1", "0.21.2", "0.21.3", "0.21.4", "0.21.5", "0.21.6", "0.21.7", "0.22.0",
    "0.22.2", "0.22.1", "0.22.3", "0.22.4", "0.22.5", "0.22.6", "0.22.7", "0.23.0",
    "0.23.1", "0.23.2", "0.23.3", "0.23.4", "0.23.5", "0.23.6", "1.0.0", "1.0.1",
    "1.0.2",
)

# Releases up to 0.21.5 were tagged by date in the hermes-agent repository; later ones are "v<release>".
_DATED_TAGS: dict[str, str] = {
    "0.20.0": "v2026.8.3",
    "0.20.1": "v2026.8.13",
    "0.20.2": "v2026.8.16",
    "0.20.3": "v2026.8.16.2",
    "0.20.4": "v2026.8.18",
    "0.20.5": "v2026.8.19",
    "0.20.6": "v2026.8.27",
    "0.21.0": "v2026.8.31",
    "0.21.1": "v2026.9.7",
    "0.21.2": "v2026.9.11",
    "0.21.3": "v2026.9.14",
    "0.21.4": "v2026.9.21",
    "0.21.5": "v2026.9.24",
    "0.21.6": "v0.21.6",
    "0.21.7": "v0.21.7",
}


def git_tag(release: str) -> str:
    """The hermes-agent git tag of a supported release (for provenance comments and dev tools)."""
    if release not in RELEASES:
        raise ValueError(f"unsupported release: {release!r}")
    return _DATED_TAGS.get(release, f"v{release}")
