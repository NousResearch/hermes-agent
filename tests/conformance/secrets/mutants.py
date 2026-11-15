"""Broken secret store backends the conformance suite must reject (``test_mutants.py``).

Each passed an earlier version of the suite. The table is split by the backend each mutant
breaks: ``local_mutants.py`` holds the local backend's (today's ``.env`` and ``auth.json``),
``reference_mutants.py`` the leveled reference backend's, ``view_mutants.py`` the reference view
provider's (the process-wide store a routed process reads through). Each mutant declares, next to how it is
applied, the suite test that must kill it; the harness (``test_mutants.py``) asserts that test is
among the failures. Each mutant is applied by the ``backend`` fixtures when
``HERMES_SECRETS_MUTANT`` names it.
"""

from tests.conformance.secrets.local_mutants import LOCAL_MUTANTS
from tests.conformance.secrets.reference_mutants import REFERENCE_MUTANTS
from tests.conformance.secrets.view_mutants import VIEW_MUTANTS


#: Each entry: how to apply the broken backend, and the suite test that must kill it (its node
#: id). The harness asserts that declared test is among the failures with the mutant applied —
#: a mutant the suite rejects for some other reason alone has not been shown killed for the
#: reason it exists.
MUTANTS = {**LOCAL_MUTANTS, **REFERENCE_MUTANTS, **VIEW_MUTANTS}


def apply_mutant(monkeypatch):
    import os
    name = os.environ.get("HERMES_SECRETS_MUTANT")
    if name:
        MUTANTS[name][0](monkeypatch)
