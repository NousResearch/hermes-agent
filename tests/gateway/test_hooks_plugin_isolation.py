"""A gateway HOOK.yaml handler loads registered in ``sys.modules`` and its events reach it."""

import sys
from unittest.mock import patch

import pytest

from gateway.hooks import HookRegistry

MODULE = "hermes_hook_isoprobe"
# Module body records whether it ran registered in sys.modules (forward references need that).
HANDLER = (
    "import sys\n"
    "from pathlib import Path\n"
    "Path(__file__).with_name('imported').write_text(str(sys.modules.get(__name__) is not None))\n"
    "def handle(event_type, context):\n"
    "    return 'user-hook'\n"
)


@pytest.mark.asyncio
async def test_user_hook_handler_loads_and_receives_its_event(tmp_path):
    hook_dir = tmp_path / "hooks" / "isoprobe"
    hook_dir.mkdir(parents=True)
    (hook_dir / "HOOK.yaml").write_text("name: isoprobe\nevents: [\"agent:start\"]\n", encoding="utf-8")
    (hook_dir / "handler.py").write_text(HANDLER, encoding="utf-8")
    sys.modules.pop(MODULE, None)
    try:
        reg = HookRegistry()
        with patch("gateway.hooks.HOOKS_DIR", tmp_path / "hooks"):
            reg.discover_and_load()

        assert (hook_dir / "imported").read_text() == "True"
        assert sys.modules[MODULE].__file__ == str(hook_dir / "handler.py")
        assert [h["name"] for h in reg.loaded_hooks] == ["isoprobe"]
        assert await reg.emit_collect("agent:start", {}) == ["user-hook"]
    finally:
        sys.modules.pop(MODULE, None)


def test_a_handler_that_raises_is_reported_and_not_left_in_sys_modules(tmp_path, capsys):
    hook_dir = tmp_path / "hooks" / "isoprobe"
    hook_dir.mkdir(parents=True)
    (hook_dir / "HOOK.yaml").write_text("name: isoprobe\nevents: [\"agent:start\"]\n", encoding="utf-8")
    (hook_dir / "handler.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    sys.modules.pop(MODULE, None)
    reg = HookRegistry()
    with patch("gateway.hooks.HOOKS_DIR", tmp_path / "hooks"):
        reg.discover_and_load()

    assert "[hooks] Error loading hook isoprobe: boom" in capsys.readouterr().out
    assert MODULE not in sys.modules
    assert reg.loaded_hooks == []
