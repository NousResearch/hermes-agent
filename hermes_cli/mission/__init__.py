"""Persistent missions: an executor/evaluator session pair supervised until put to sleep.

A mission is a directory under the plans root (``~/plans`` by default,
``YYYY-MM/YYYY-MM-DD_HHMM_<slug>``) holding a file-based protocol:

* ``goal.md``      — the charter the human writes once (goal, constraints,
  acceptance criteria, done-means)
* ``plan.md``      — checkpoints; owned by the evaluator
* ``status.md``    — executor journal with in-cycle heartbeats
* ``log.md``       — append-only history, both roles
* ``directives/``  — evaluator verdicts + instructions (numbered, append-only)
* ``INBOX.md``     — human steering, acknowledged every cycle
* ``run/``         — supervisor state: ``state.json``, ``SLEEP``/``PAUSE``
  flags, ``ESCALATION.md``, locks, ``supervisor.log``, ``pid``

The supervisor drives the loop: executor cycle (``hermes chat --resume …
--oneshot``) → evaluator run (fresh one-shot session on a separate profile)
→ act on the verdict. No scheduler is involved: the state machine reacts to
process exits, file changes and stalls only.
"""

from hermes_cli.mission.store import MissionStore
from hermes_cli.mission.supervisor import Supervisor

__all__ = ["MissionStore", "Supervisor"]
