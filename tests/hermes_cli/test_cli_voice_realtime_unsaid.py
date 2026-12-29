"""A CLI Grok Voice call that ends while listening is paused (Ctrl+B) still delivers the answer
that finished during the pause: printed, not lost."""

from __future__ import annotations

import threading

from hermes_cli.cli_voice_realtime_mixin import CLIVoiceRealtimeMixin


class _Session:
    def __init__(self, unsaid):
        self._unsaid = list(unsaid)
        self.stopped = threading.Event()

    def take_unsaid(self):
        unsaid, self._unsaid = self._unsaid, []
        return unsaid

    def stop(self):
        self.stopped.set()


class _Host(CLIVoiceRealtimeMixin):
    def __init__(self, session):
        self._voice_rt_lock = threading.Lock()
        self._voice_rt_session = session
        self._voice_rt_ctrl = None
        self._voice_rt_failed = False
        self._voice_lock = threading.Lock()
        self._voice_recorder = None
        self._voice_recording = False


def test_voice_off_while_paused_prints_the_answer_the_voice_never_said(capsys):
    session = _Session(["There are 2 files in the current folder."])
    _Host(session)._voice_realtime_stop()
    assert session.stopped.wait(5)
    out = capsys.readouterr().out
    assert "Not spoken" in out and "There are 2 files in the current folder." in out


def test_voice_off_with_nothing_waiting_prints_nothing(capsys):
    session = _Session([])
    _Host(session)._voice_realtime_stop()
    assert session.stopped.wait(5)
    assert "Not spoken" not in capsys.readouterr().out
