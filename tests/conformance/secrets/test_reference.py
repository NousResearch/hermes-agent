"""The secret store conformance suite against a backend that holds every ownership level.

The reference backend (``reference.py``) is an in-memory store keyed on what the bound scope
names, serving one tenant: the fixture's agents ``a``/``b`` share one principal owner, ``c``/``d``
share a group owner. The local backend holds the agent level only, so these resolution invariants
cannot run against it (``test_local.py`` runs the pinning part there).
"""

import contextlib
import dataclasses

import pytest

from hermes_conformance.secrets import LeveledSecretConformance, SecretPinningConformance
from tests.conformance.secrets.reference import reference_backend


@pytest.fixture
def backend(monkeypatch):
    from tests.conformance.secrets.mutants import apply_mutant
    apply_mutant(monkeypatch)  # only under test_mutants.py, which names a broken backend
    return reference_backend()


class TestReferencePinning(SecretPinningConformance):
    pass


class TestReferenceLeveled(LeveledSecretConformance):
    pass


class TestReferenceLockInsideTheBoundary(SecretPinningConformance):
    """A backend whose managed-key write lock refuses inside its writer boundary — the port's fixed
    error, as ``Backend.managed_key`` allows — conforms as well as one that refuses before it."""

    @pytest.fixture
    def backend(self):
        return reference_backend(lock_inside_boundary=True)


class TestReferenceWithoutManagedKeys(SecretPinningConformance):
    """A backend with no managed-key write lock yields no key from the hook, and conforms."""

    @pytest.fixture
    def backend(self):
        return dataclasses.replace(reference_backend(), managed_key=contextlib.nullcontext)
