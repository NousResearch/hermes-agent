"""Every CLI start imports ``hermes_cli.update_cmd`` (the pending-update warning), reads installed state
through ``pm.install`` (the boot's git lookup) and reads config through ``gateway.config`` (the
default-plugin recheck). None of them needs an event loop, an HTTP stack or PM's downloader to load;
those imports cost a start ~30 ms and stay with the code that runs them."""

import subprocess
import sys
from pathlib import Path


def test_startup_modules_load_no_event_loop_http_stack_or_downloader():
    code = (
        "import sys, hermes_cli.main, hermes_cli.update_cmd, pm.install, gateway.config\n"
        "print(sorted(m for m in ('asyncio', 'http.client', 'urllib.request', 'pm.downloader') if m in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            cwd=Path(__file__).resolve().parents[2])
    assert result.stdout.strip() == "[]", result.stdout
