"""`sed -i` / `perl -i` / `ruby -i` on a Hermes config.yaml or env file.

The dangerous-command rows this replaces searched the whole command for a protected path, so
`cd ~/.hermes && sed -i s/a/b/ config.yaml` was unflagged: after the `cd` the operand is a bare
relative word with nothing to bind it to the policy file, and the agent could rewrite its own
approvals. This package reads the command shape instead — `shell` for the words and scopes, `find` and
`launchers` for what a program is handed, `policy` for which operand is the policy file, `matcher` for
the walk — and stays inside the dangerous (approvable) layer: nothing here is a hardline floor.
"""

from approval.detection.inplace_edit.matcher import InPlaceHermesEditMatcher
from approval.detection.inplace_edit.policy import IN_PLACE_HERMES_EDIT_DESCRIPTION

__all__ = ["IN_PLACE_HERMES_EDIT_DESCRIPTION", "InPlaceHermesEditMatcher"]
