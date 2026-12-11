"""Standalone upgrade tool for Hermes Agent data. Imports nothing from hermes-agent."""

__version__ = "0.1.0"

# Every supported release, oldest first. A migration exists for each consecutive pair.
RELEASES: tuple[str, ...] = (
    "0.22.0", "0.22.1", "0.22.2", "0.22.3", "0.22.4", "0.22.5", "0.22.6", "0.22.7",
    "0.23.0", "0.23.1", "0.23.2", "0.23.3", "0.23.4", "0.23.5", "0.23.6",
    "1.0.0", "1.0.1", "1.0.2",
)
