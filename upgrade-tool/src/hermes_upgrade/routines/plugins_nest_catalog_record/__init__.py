from hermes_upgrade.passes.api import Deviation, Variant

from . import since_0_21_6, since_0_23_5

_NO_LOCK = Deviation(
    "plugin-receipts-lock",
    "Do not create plugins/.install-metadata.json.lock when nesting records.",
    "The release's metadata lock (hermes_cli/auth.py:678-691) leaves an empty lock file behind; locks are "
    "runtime artifacts the tool leaves alone and no reader depends on the file.",
    "home-layout.md section 6 ('leave - derived/runtime': locks); plugins-nest-catalog-record",
)
_NO_LINK = Deviation(
    "plugin-receipts-link",
    "Leave a symlinked or special sidecar alone and report it instead of writing through the link.",
    "atomic_replace preserves the symlink and writes the link target, possibly outside the home.",
    "home-layout.md section 8 ('broken/cyclic symlinks ...: preserve originals and report')",
)

VARIANTS = tuple(
    Variant(v.ROUTINE, v.SINCE, v.pending, run=v.run, deviations=(_NO_LOCK, _NO_LINK))
    for v in (since_0_21_6, since_0_23_5)
)
