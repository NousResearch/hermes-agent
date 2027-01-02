"""Translated bash startup warnings leaking into background output (#179355).

The English substrings strip the two non-tty ``bash -lic`` warnings only there; on
non-English locales bash translates them, so these tests exercise the translation-stable
shapes through the real pipe and log readers.
"""

import pytest

from terminal_backends.process_registry import ProcessRegistry
from tests.tools.test_process_registry import _make_session, _run_reader


@pytest.fixture()
def registry(monkeypatch):
    """The same registry fixture the upstream process-registry tests use."""
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    return ProcessRegistry()

# Translated forms of the two warnings (Polish pl_PL.utf8): bash keeps the program name
# and the parenthesized pgrp of the first warning untranslated and translates the text.
_PL_PGFAIL_WARN = (
    # 'bash: nie można ustawić grupy procesów terminala (-1): Niewłaściwy ioctl dla urządzenia'
    b"bash: nie mo\xc5\xbcna ustawi\xc4\x87 grupy proces\xc3\xb3w terminala (-1): "
    b"Niew\xc5\x82a\xc5\x9bciwy ioctl dla urz\xc4\x85dzenia\n"
)
_PL_NOJOBS_WARN = (
    # 'bash: w tej powłoce nie ma kontroli zadań' — the translated twin: bash: with no second colon
    b"bash: w tej pow\xc5\x82oce nie ma kontroli zada\xc5\x84\n"
)


def test_reader_loop_strips_translated_shell_noise(registry, monkeypatch):
    """bash translates the pair, so the English-only substring filter leaks it in any
    non-English locale; the translation-stable shapes strip it like the English forms."""
    session = _run_reader(registry, monkeypatch, [_PL_PGFAIL_WARN + _PL_NOJOBS_WARN + b"mkdir done\n"])
    assert session.output_buffer == "mkdir done\n"


def test_reader_loop_strips_translated_shell_noise_split_across_reads(registry, monkeypatch):
    """The two warnings arrive in separate write()s (1393403d): a reader that wakes between
    them must carry the pgrp/companion pairing across chunks, or the companion leaks."""
    session = _run_reader(registry, monkeypatch, [_PL_PGFAIL_WARN, _PL_NOJOBS_WARN, b"mkdir done\n"])
    assert session.output_buffer == "mkdir done\n"


def test_reader_loop_keeps_bash_error_after_translated_pgrp_warning(registry, monkeypatch):
    """Pairing strips only the companion: a real ``bash: cmd: error`` line keeps its second
    colon, so it survives even right after the pgrp warning armed the pairing rule."""
    session = _run_reader(registry, monkeypatch, [
        _PL_PGFAIL_WARN,
        b"bash: ./deploy.sh: No such file or directory\n",
        b"mkdir done\n",
    ])
    assert session.output_buffer == "bash: ./deploy.sh: No such file or directory\nmkdir done\n"


def test_reader_loop_keeps_colonless_bash_line_without_pgrp_warning(registry, monkeypatch):
    """Without the preceding pgrp warning the pairing rule never arms, so a colon-less
    ``bash:`` head line is kept: only the pgrp warning's companion is stripped."""
    session = _run_reader(registry, monkeypatch, [_PL_NOJOBS_WARN, b"mkdir done\n"])
    assert session.output_buffer == (
        "bash: w tej pow\u0142oce nie ma kontroli zada\u0144\nmkdir done\n"
    )


def test_log_reader_strips_translated_shell_noise(registry, monkeypatch, tmp_path):
    """The worker log reader tails the same cleaner: the translated pair is stripped there
    too, so previews and completion notices collected from the buffer stay clean."""
    log = tmp_path / "proc.log"
    log.write_bytes(_PL_PGFAIL_WARN + _PL_NOJOBS_WARN + b"mkdir done\n")
    session = _make_session(sid="proc_log_locale")
    session.process = None
    session.output_log = str(log)
    monkeypatch.setattr(registry, "_check_watch_patterns", lambda _s, _c: None)
    monkeypatch.setattr(registry, "_emit_output", lambda _s, _c: None)
    monkeypatch.setattr(registry, "_move_to_finished", lambda _s: None)
    monkeypatch.setattr(registry, "_detached_host_fate", lambda _s, _t: "finished")
    registry._log_reader_loop(session)
    assert session.output_buffer == "mkdir done\n"
