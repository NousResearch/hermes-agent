from pathlib import Path

import pytest

from hermes_cli import _old_updater


@pytest.mark.parametrize("payload", [b'{"ok":', b'{"ok":"\xff"}', b"[]"])
def test_invalid_takeover_acknowledgement(monkeypatch, payload):
    def run_child(argv, root, **kwargs):
        Path(argv[-1]).write_bytes(payload)
        return 0

    monkeypatch.setattr(_old_updater, "_run_in_custody", run_child)

    with pytest.raises(ValueError, match="^invalid update takeover acknowledgement$"):
        _old_updater._run_child({})
