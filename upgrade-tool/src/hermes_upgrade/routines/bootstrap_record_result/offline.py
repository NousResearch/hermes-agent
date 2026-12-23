"""No bootstrap record without a real bootstrap (home-layout.md bootstrap-record-result).

The record `installs/<key>/bootstrap/<profile>.json` attests that the boot bootstrap of one installed
code tree ran for one profile: its `identity` is that tree's revision (git HEAD of the checkout or the
sealed tree's stamp, v0.21.6 hermes_cli/boot_bootstrap.py:30-58,83-118), its key is derived from the code
tree's path (pm/environments.py install_state_dir) and its `results` are what the bootstrap steps
returned (v0.21.6 hermes_cli/boot_bootstrap.py:121-131). None of these is stored in the installation,
and the tool runs no bootstrap step: the catalogue forbids impersonating one. Nothing is written.

Long jump (DESIGN.md rule 6): every later start through 1.0.2 calls maybe_run_boot_bootstrap
(v0.21.6 gateway/run.py:5992-5995, hermes_cli/main.py:3558-3560; v1.0.2 gateway/run.py:4832,
hermes_cli/main.py:3197), and needs_bootstrap returns the new identity whenever the record is absent
or names another identity (v0.21.6 hermes_cli/boot_bootstrap.py:134-143, v1.0.2 :157-166), so the
bootstrap and its record are made by Hermes itself at its first start, on data the migration already
converted.
"""

from hermes_upgrade.passes.api import PassState

ROUTINE = "bootstrap-record-result"
SINCE = "0.21.6"


# Original: there is never a genuine, unpublished bootstrap result offline.
def pending(work: None, state: PassState[None]) -> bool:
    return False


# Original: never synthesize a bootstrap record.
def run(work: None, state: PassState[None]) -> None:
    return None
