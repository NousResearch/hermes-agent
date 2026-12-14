"""The gateway boot warm-up leaves no OpenAI SDK cold cost for the first chat's first request.

A restarted gateway's first new chat paid ~2 s before its request left: the SDK import on the first
client, its lazily-imported ``chat`` resources, and a ``uname -p`` subprocess behind the platform
headers of the first request. The boot warm-up now pays all three before the inbound gate opens.
Runs in a subprocess so it starts from a clean ``sys.modules`` and an empty platform-header cache.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

SCRIPT = textwrap.dedent("""
    import asyncio, subprocess, sys, types
    import gateway.run as gateway_run
    from gateway.run_startup import GatewayStartupMixin

    gateway_run._warm_turn_machinery_sync = lambda: 0  # the required probes have their own tests

    async def boot():
        runner = GatewayStartupMixin()
        runner.config = types.SimpleNamespace(multiplex_profiles=False)
        await runner._warm_turn_prerequisites()
        await runner._sdk_warmup_task
    asyncio.run(boot())

    spawned = []
    real_init = subprocess.Popen.__init__
    def counting_init(self, args, *a, **kw):
        spawned.append(args)
        return real_init(self, args, *a, **kw)
    subprocess.Popen.__init__ = counting_init
    before = set(sys.modules)

    from agent.process_bootstrap import OpenAI
    from openai._models import FinalRequestOptions
    client = OpenAI(api_key="sk-test", base_url="http://127.0.0.1:9/v1")
    client.chat.completions
    client._build_request(FinalRequestOptions.construct(method="post", url="/chat/completions", json_data={}))
    imported = sorted(m for m in set(sys.modules) - before if m.startswith("openai"))
    print("spawned", spawned)
    print("imported", imported[:10])
    sys.exit(1 if spawned or imported else 0)
""")


def test_first_request_after_boot_warmup_has_no_sdk_cold_cost():
    proc = subprocess.run([sys.executable, "-c", SCRIPT], cwd=REPO, capture_output=True, text=True, check=False,
                          encoding="utf-8", timeout=300, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
