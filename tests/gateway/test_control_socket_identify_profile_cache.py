"""identify must not canonicalise HERMES_HOME several times on every request.

The desktop polls ``identify`` with a 2 s client deadline. Computing the profile label resolved the
home up to five times per request, and on Windows each realpath can stall for seconds, so a busy
gateway was reported as gone. The label of a home string is fixed for the process.
"""

from pathlib import Path

import pytest

from gateway import status
from gateway import control_socket


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    monkeypatch.setattr(control_socket, "_IDENTIFY_PROFILE_LABELS", {}, raising=False)


@pytest.fixture()
def profile_home(tmp_path: Path, monkeypatch) -> Path:
    home = tmp_path / ".hermes" / "profiles" / "work"
    home.mkdir(parents=True)
    monkeypatch.setattr(status, "_get_process_hermes_home", lambda: home)
    return home


def _count_canonicalisations(monkeypatch) -> list[str]:
    calls: list[str] = []
    real = status._canonical_hermes_home

    def counting(path):
        calls.append(str(path))
        return real(path)

    monkeypatch.setattr(status, "_canonical_hermes_home", counting)
    return calls


def test_repeated_identify_does_not_recompute_the_profile_label(profile_home: Path, monkeypatch):
    calls = _count_canonicalisations(monkeypatch)

    first = control_socket.build_identify_payload()
    after_first = len(calls)
    second = control_socket.build_identify_payload()

    assert first["profile"] == second["profile"] == "work"
    # Only the pid record's own canonical home is left on a repeat request.
    assert len(calls) - after_first <= 1 < after_first


def test_an_unlabelled_answer_is_not_pinned(profile_home: Path, monkeypatch):
    answers = iter([None, "work"])  # e.g. a transient resolve failure, then the real answer
    monkeypatch.setattr(status, "_profile_label_for_home", lambda home: next(answers))

    assert control_socket.build_identify_payload()["profile"] is None
    assert control_socket.build_identify_payload()["profile"] == "work"
