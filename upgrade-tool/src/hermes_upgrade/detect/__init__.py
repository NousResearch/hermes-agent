"""Read-only evidence and the conservative, marker-based chain start.

For each present, dateable datum, consider its ordered milestones. A candidate
source R may cross a milestone only if that datum proves at least the milestone.
Thus its first still-unproven milestone must be AFTER R. Absent and perpetually
undated data impose no bound. Unknown/damaged and forced-old data start at the
base. If the latest witness crosses a pending milestone, rewind to the earliest
proven level of those lagging data, not an intermediate sibling witness. A
projection compatible with its containing store need not rewind it. An unchanged
shape cannot distinguish releases between milestones. Take the earliest source across
homes. This is not the proven floor, which is the MAX over individual levels.

DESIGN §5 rule 1 makes a conservative earlier source safe; the engine's strict
later_than gate keeps older variants off newer data. A later source risks missing
the first pending change. Markers cannot establish absence of pending work in an
unversioned pass; a §6 planner must also check actual Step.needed predicates.
An empty or cache-only installation has no supported release evidence (§7):
refuse rather than bootstrap an arbitrary directory. Startup creation is valid
only inside a supported installation, where missing inputs impose no bound.
"""

from hermes_upgrade.detect.markers import markers
from hermes_upgrade.detect.report import Datum, Detection, detect

__all__ = ["Datum", "Detection", "detect", "markers"]
