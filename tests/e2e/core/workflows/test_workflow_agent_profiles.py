"""The real gateway serves agent nodes from their authorized profile and keeps their chat."""

import subprocess

import pytest

from hermes_cli.gateway_runtime import discover_gateway_endpoint
from hermes_cli.workflows.runner import advance
from hermes_cli.workflows.store import Store
from tests.e2e.core.chaos._helpers import (
    hermetic_env,
    kill_tagged,
    new_tag,
    python_exe,
    write_chaos_home,
)
from tests.fakes.fake_llm_provider import FakeLLMServer, Text
from tests.hermes_cli.test_workflows import document, edge, step

pytestmark = [pytest.mark.platforms("linux"), pytest.mark.spawns_gateway_lookalike]


@pytest.mark.parametrize(
    "override", [False, True], ids=["profile-default", "step-model"]
)
def test_profile_opt_in_routes_a_real_workflow_turn(tmp_path, monkeypatch, override):
    import time
    from tests.waiting import wait_until

    tag = new_tag()
    with FakeLLMServer(lambda _: Text("workflow route fixture")) as model:
        home, profile_root = write_chaos_home(
            tmp_path,
            model.base_url,
            extra="gateway:\n  multiplex_profiles: true\nauxiliary:\n  title_generation:\n    enabled: false\n",
        )
        named = profile_root / "profiles" / "research"
        named.mkdir(parents=True)
        (named / ".env").write_text(
            "OPENAI_API_KEY=sk-fake-workflow\n", encoding="utf-8"
        )
        config = (profile_root / "config.yaml").read_text(encoding="utf-8")
        config = config.replace("default: fake-model", "default: research-fixture")
        (named / "config.yaml").write_text(config, encoding="utf-8")
        env = hermetic_env(home, profile_root, tag)
        for key in (
            "NOTIFY_SOCKET",
            "INVOCATION_ID",
            "XDG_STATE_HOME",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_CACHE_HOME",
            "XDG_RUNTIME_DIR",
            "DBUS_SESSION_BUS_ADDRESS",
        ):
            env.pop(key, None)
        env.update(
            HERMES_GATEWAY_LOCK_DIR=str(tmp_path / "locks"),
            HERMES_GATEWAY_MAX_STARTS="0",
        )
        for key in ("HOME", "HERMES_HOME", "HERMES_GATEWAY_LOCK_DIR"):
            monkeypatch.setenv(key, env[key])
        store = Store(profile_root)
        route = {"model": "step-fixture", "provider": "custom"} if override else {}
        store.save(
            document(
                [
                    step(
                        "work",
                        "agent",
                        profile="research",
                        prompt="Summarize the fixture payload.",
                        **route,
                    )
                ],
                [edge("trigger", "work")],
            )
        )
        rejected, _ = store.admit("workflow", "fixture", "manual")
        advance(profile_root, rejected["id"])
        assert (
            "has not authorized" in store.read(rejected["id"])["nodes"]["work"]["error"]
        )
        assert not model.requests
        (named / "config.yaml").write_text(
            config + "\nworkflows:\n  allow_from: [default]\n", encoding="utf-8"
        )
        log = tmp_path / "owner.log"
        with log.open("wb") as out:
            proc = subprocess.Popen(
                [python_exe(), "-m", "hermes_cli.main", "gateway", "run", "--quiet"],
                env=env,
                cwd=home,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        try:

            def ready():
                return (
                    proc.poll() is not None
                    or discover_gateway_endpoint(named, timeout=0.3).state == "ready"
                )

            wait_until(ready, timeout=45)
            assert proc.poll() is None, log.read_text(errors="replace")
            accepted, _ = store.admit("workflow", "fixture", "manual")
            advance(profile_root, accepted["id"])
            deadline = time.monotonic() + 5
            while (
                store.read(accepted["id"])["status"] == "running"
                and time.monotonic() < deadline
            ):
                time.sleep(0.05)
            run = store.read(accepted["id"])
            assert run["status"] == "completed", repr(run["nodes"]["work"])
            assert run["nodes"]["work"]["session_id"]
            assert (
                run["nodes"]["work"]["output"]["response"] == "workflow route fixture"
            )
            main = [request for request in model.requests if request["kind"] == "main"]
            expected_model = "step-fixture" if override else "research-fixture"
            assert [request["body"]["model"] for request in main] == [expected_model]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            kill_tagged(tag)
