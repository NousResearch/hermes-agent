"""An external-process (ACP) provider can ship from outside this tree.

The known-provider gate, the binary, the argv and the env var names used to be
spelled out for one vendor, so a profile registered from a plugin died with
"Unknown provider" before any client was built. This registers a provider the
way a home-installed plugin does and walks the real resolution path.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from hermes_constants import get_hermes_home
from providers import refresh_bound_home
from providers.base import ProviderProfile


class _AcmeACPProfile(ProviderProfile):
    def create_client(self, **kwargs):
        return ("acme-client", kwargs)

    def fetch_models(self, **kwargs):
        return None


def _install_acme(home):
    plugin = home / "plugins" / "model-providers" / "acme-acp"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: acme-acp\nkind: model-provider\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        f"from {__name__} import ACME\nfrom providers import register_provider\nregister_provider(ACME)\n",
        encoding="utf-8",
    )


ACME = _AcmeACPProfile(
    name="acme-acp",
    aliases=("acme",),
    display_name="Acme ACP",
    base_url="acp://acme",
    auth_type="external_process",
    process_command="acme-cli",
    process_args=("--acp",),
    process_command_env_vars=("ACME_CLI_PATH",),
    process_args_env_var="ACME_ACP_ARGS",
)


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    _install_acme(get_hermes_home())
    refresh_bound_home()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("acme-cli", "custom-acme"):
        exe = bindir / (name + ".exe" if os.name == "nt" else name)
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    return bindir


def test_an_out_of_tree_external_process_provider_resolves_end_to_end(fake_cli, monkeypatch):
    from hermes_cli.auth import PROVIDER_REGISTRY, resolve_external_process_provider_credentials, resolve_provider
    from hermes_cli.runtime_provider import resolve_runtime_provider

    assert PROVIDER_REGISTRY["acme"] is PROVIDER_REGISTRY["acme-acp"]
    assert PROVIDER_REGISTRY["acme-acp"].auth_type == "external_process"
    assert resolve_provider("acme") == "acme-acp"

    creds = resolve_external_process_provider_credentials("acme-acp")
    assert Path(creds["command"]) == fake_cli / ("acme-cli.exe" if os.name == "nt" else "acme-cli")
    assert (creds["args"], creds["api_key"]) == (["--acp"], "acme-acp")

    monkeypatch.setenv("ACME_CLI_PATH", str(fake_cli / ("custom-acme.exe" if os.name == "nt" else "custom-acme")))
    monkeypatch.setenv("ACME_ACP_ARGS", "--acp=true --verbose")
    creds = resolve_external_process_provider_credentials("acme-acp")
    assert (creds["command"], creds["args"]) == (str(fake_cli / ("custom-acme.exe" if os.name == "nt" else "custom-acme")), ["--acp=true", "--verbose"])

    runtime = resolve_runtime_provider(requested="acme", target_model="acme")
    assert (runtime["provider"], runtime["base_url"], runtime["source"]) == ("acme-acp", "acp://acme", "process")


def test_a_pooled_login_reaches_every_client_of_an_external_process_provider(fake_cli):
    """`hermes auth add <provider>` rows for an agent CLI: the main runtime keeps its launch command and carries the
    pool (so a usage limit rotates), and the auxiliary client (titles, compression) gets the same row, not the
    placeholder that makes the CLI fall back to its default login (another account, or none)."""
    from agent.auxiliary_client import resolve_provider_client
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    load_pool("acme-acp").add_entry(PooledCredential(
        provider="acme-acp", id="work01", label="work", auth_type=AUTH_TYPE_OAUTH, priority=0,
        source="manual:acme_login", access_token="acme-login:/logins/work", base_url="acp://acme"))

    runtime = resolve_runtime_provider(requested="acme", target_model="acme")
    assert Path(runtime["command"]) == fake_cli / ("acme-cli.exe" if os.name == "nt" else "acme-cli")
    assert (runtime["api_key"], runtime["args"]) == ("acme-login:/logins/work", ["--acp"])
    assert runtime["credential_pool"].provider == "acme-acp"

    client, _model = resolve_provider_client("acme-acp", model="acme")
    assert client[1]["api_key"] == "acme-login:/logins/work"


def test_a_pool_whose_every_login_is_out_never_falls_back_to_the_cli_default_login(fake_cli):
    """Every pooled login benched for its usage limit (or signed out) is not "no pool": the placeholder key would start
    the CLI on its own default login, which is another account or none, and the user would be told to sign in. The
    runtime refuses with the soonest reset instead, and a pool of signed-out logins says to sign in again."""
    import time

    from agent.credential_pool import AUTH_TYPE_OAUTH, STATUS_DEAD, STATUS_EXHAUSTED, PooledCredential, load_pool
    from hermes_cli.auth import resolve_external_process_provider_credentials
    from hermes_cli.auth_constants import MODEL_RATE_LIMITED_CODE, AuthError

    pool = load_pool("acme-acp")
    for index, name in enumerate(("work", "home")):
        pool.add_entry(PooledCredential(
            provider="acme-acp", id=f"{name}01", label=name, auth_type=AUTH_TYPE_OAUTH, priority=index,
            source="manual:acme_login", access_token=f"acme-login:/logins/{name}", base_url="acp://acme"))
    soon = time.time() + 1800
    for entry_id, reset in (("work01", time.time() + 3600), ("home01", soon)):
        pool.mark_exhausted_and_rotate(status_code=429, credential_id=entry_id, error_context={"reset_at": reset})
    assert {e.last_status for e in load_pool("acme-acp").entries()} == {STATUS_EXHAUSTED}

    with pytest.raises(AuthError) as limited:
        resolve_external_process_provider_credentials("acme-acp")
    assert limited.value.code == MODEL_RATE_LIMITED_CODE and "cooling down" in str(limited.value)

    for entry in load_pool("acme-acp").entries():
        load_pool("acme-acp").mark_exhausted_and_rotate(
            status_code=401, credential_id=entry.id, error_context={"reason": "invalid_token"})
    assert {e.last_status for e in load_pool("acme-acp").entries()} == {STATUS_DEAD}
    with pytest.raises(AuthError) as signed_out:
        resolve_external_process_provider_credentials("acme-acp")
    assert signed_out.value.relogin_required and "hermes auth list acme-acp" in str(signed_out.value)


def test_a_named_profile_never_borrows_the_root_profiles_agent_cli_logins(fake_cli, tmp_path, monkeypatch):
    """A named profile reads the root's pool for a provider it has no rows for. For an agent CLI that would put the
    root's login ahead of the profile's own (its CLAUDE_CODE_OAUTH_TOKEN or config dir), past the plugin's
    isolate_profile_logins refusal, and `hermes auth add` in the profile would copy the root's logins into it. Agent-CLI
    pools stay per profile; an API-key provider keeps borrowing."""
    import json

    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from hermes_cli.auth import read_credential_pool, resolve_external_process_provider_credentials

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    profile = root / "profiles" / "coder"
    _install_acme(profile)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    row = {"label": "root-login", "auth_type": "oauth", "priority": 0, "source": "manual:acme_login"}
    (root / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {
        "acme-acp": [{**row, "id": "root01", "access_token": "acme-login:/logins/root", "base_url": "acp://acme"}],
        "openrouter": [{**row, "id": "or01", "auth_type": "api_key", "source": "manual", "access_token": "sk-or-root"}],
    }}))

    assert read_credential_pool("openrouter")[0]["id"] == "or01"
    assert read_credential_pool("acme-acp") == []
    assert resolve_external_process_provider_credentials("acme-acp")["api_key"] == "acme-acp"

    load_pool("acme-acp").add_entry(PooledCredential(
        provider="acme-acp", id="own01", label="own", auth_type=AUTH_TYPE_OAUTH, priority=0,
        source="manual:acme_login", access_token="acme-login:/logins/own", base_url="acp://acme"))
    assert [e["id"] for e in json.loads((profile / "auth.json").read_text())["credential_pool"]["acme-acp"]] == ["own01"]
    assert resolve_external_process_provider_credentials("acme-acp")["api_key"] == "acme-login:/logins/own"


def test_an_aux_task_whose_pooled_logins_are_all_out_takes_its_configured_fallback(fake_cli, monkeypatch):
    """Every pooled agent-CLI login benched: the main turn refuses (the CLI must never fall back to its default login),
    but an auxiliary task with a configured ``fallback_chain`` answers from that backup instead of failing outright."""
    import json
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    import hermes_yaml as yaml
    from agent.auxiliary_client import call_llm
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from hermes_constants import get_hermes_home

    seen = []

    class _Backup(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"id": "c1", "object": "chat.completion", "created": 0, "model": "backup-model",
                               "choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": "Backup title"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Backup)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("BACKUP_KEY", "sk-backup")
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "acme-acp", "default": "acme"},
        "providers": {"backup": {"base_url": f"http://127.0.0.1:{server.server_address[1]}/v1", "key_env": "BACKUP_KEY"}},
        "auxiliary": {"title_generation": {"provider": "acme-acp", "model": "acme",
                                           "fallback_chain": [{"provider": "custom:backup", "model": "backup-model"}]}}}))
    pool = load_pool("acme-acp")
    pool.add_entry(PooledCredential(provider="acme-acp", id="work01", label="work", auth_type=AUTH_TYPE_OAUTH,
                                    priority=0, source="manual:acme_login", access_token="acme-login:/logins/work",
                                    base_url="acp://acme"))
    pool.mark_exhausted_and_rotate(status_code=429, credential_id="work01", error_context={"reset_at": time.time() + 600})

    try:
        response = call_llm(task="title_generation", messages=[{"role": "user", "content": "name this chat"}])
    finally:
        server.shutdown()
    assert response.choices[0].message.content == "Backup title"
    assert [r["model"] for r in seen] == ["backup-model"]


@pytest.mark.parametrize("strategy, served", [
    (None, ["work", "work", "work", "work"]),  # fill_first: stays on one login (one account's prompt cache)
    ("round_robin", ["work", "home", "work", "home"]),
])
def test_each_runtime_resolution_picks_the_login_the_configured_strategy_names(fake_cli, strategy, served):
    """``credential_pool_strategies`` applies to agent-CLI logins like any pool: every runtime resolution (a new
    session, a one-shot run) selects through the pool, so ``round_robin`` moves to the next login, and the runtime
    carries the pool already on the login it picked (a 429 benches that row)."""
    import hermes_yaml as yaml
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from hermes_constants import get_hermes_home

    if strategy:
        (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"credential_pool_strategies": {"acme-acp": strategy}}))
    pool = load_pool("acme-acp")
    for index, name in enumerate(("work", "home")):
        pool.add_entry(PooledCredential(
            provider="acme-acp", id=f"{name}01", label=name, auth_type=AUTH_TYPE_OAUTH, priority=index,
            source="manual:acme_login", access_token=f"acme-login:/logins/{name}", base_url="acp://acme"))

    runtimes = [resolve_runtime_provider(requested="acme", target_model="acme") for _ in served]
    assert [rt["api_key"].rsplit("/", 1)[-1] for rt in runtimes] == served
    for rt in runtimes:
        current = rt["credential_pool"].current()
        assert current is not None and current.access_token == rt["api_key"]


def test_side_tasks_run_on_the_login_the_main_agent_is_on(fake_cli):
    """``round_robin`` moves the saved order past the login the runtime picked, so a fresh read of the pool names the
    other login. An auxiliary client built for the same provider (titles, compression, vision) takes the main
    agent's login while that login is in rotation, and the pool's next one once it is benched."""
    import time

    import hermes_yaml as yaml
    from agent.auxiliary_client import resolve_provider_client
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"credential_pool_strategies": {"acme-acp": "round_robin"}}))
    pool = load_pool("acme-acp")
    for index, name in enumerate(("work", "home")):
        pool.add_entry(PooledCredential(
            provider="acme-acp", id=f"{name}01", label=name, auth_type=AUTH_TYPE_OAUTH, priority=index,
            source="manual:acme_login", access_token=f"acme-login:/logins/{name}", base_url="acp://acme"))

    runtime = resolve_runtime_provider(requested="acme", target_model="acme")
    assert runtime["api_key"] == "acme-login:/logins/work"
    main = {key: runtime[key] for key in ("provider", "base_url", "api_key", "api_mode")} | {"model": "acme"}
    client, _model = resolve_provider_client("acme-acp", model="acme", main_runtime=main)
    assert client[1]["api_key"] == "acme-login:/logins/work"

    load_pool("acme-acp").mark_exhausted_and_rotate(status_code=429, credential_id="work01",
                                                    error_context={"reset_at": time.time() + 600})
    client, _model = resolve_provider_client("acme-acp", model="acme", main_runtime=main)
    assert client[1]["api_key"] == "acme-login:/logins/home"


def _two_logins(strategy=None, names=("work", "home")):
    import hermes_yaml as yaml
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from hermes_constants import get_hermes_home

    if strategy:
        (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"credential_pool_strategies": {"acme-acp": strategy}}))
    pool = load_pool("acme-acp")
    for index, name in enumerate(names):
        pool.add_entry(PooledCredential(
            provider="acme-acp", id=f"{name}01", label=name, auth_type=AUTH_TYPE_OAUTH, priority=index,
            source="manual:acme_login", access_token=f"acme-login:/logins/{name}", base_url="acp://acme"))


def test_a_running_session_never_restores_or_picks_a_login_another_process_changed(fake_cli):
    """A chat holds its pool for hours. A login removed meanwhile (`hermes auth remove`) must not be written back to
    auth.json by that chat's next rotation, nor served; a login another session benched must not be the retry."""
    import time

    from agent.credential_pool import load_pool
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    _two_logins()
    chat = resolve_runtime_provider(requested="acme", target_model="acme")
    assert chat["api_key"] == "acme-login:/logins/work"
    load_pool("acme-acp").remove_index(2)  # `hermes auth remove acme-acp 2` from another terminal
    retry = chat["credential_pool"].mark_exhausted_and_rotate(
        status_code=429, api_key_hint=chat["api_key"], error_context={"reset_at": time.time() + 3000})
    assert retry is None
    assert [row["id"] for row in read_credential_pool("acme-acp")] == ["work01"]

    _two_logins(names=("spare", "third"))  # work stays benched
    chat = resolve_runtime_provider(requested="acme", target_model="acme")
    assert chat["api_key"] == "acme-login:/logins/spare"
    load_pool("acme-acp").mark_exhausted_and_rotate(  # another chat hit third's limit
        status_code=429, credential_id="third01", error_context={"reset_at": time.time() + 3000})
    retry = chat["credential_pool"].mark_exhausted_and_rotate(
        status_code=429, api_key_hint=chat["api_key"], error_context={"reset_at": time.time() + 3000})
    assert retry is None


@pytest.mark.parametrize("dead_for_hours", [1, 25])
def test_a_signed_out_pool_keeps_refusing_after_the_dead_row_ages(fake_cli, dead_for_hours):
    """A pool whose only login is signed out refuses (the CLI's default login is another account or none). Manual dead
    rows of API-key pools are pruned after a day; pruning an agent-CLI login there would leave an empty pool, and an
    empty pool means "no pool": the CLI would quietly run on its default login."""
    import time

    from agent.credential_pool import STATUS_DEAD, load_pool
    from hermes_cli.auth import read_credential_pool, resolve_external_process_provider_credentials
    from hermes_cli.auth_constants import AuthError

    _two_logins(names=("work",))
    pool = load_pool("acme-acp")
    pool._adopt(pool.entries()[0], last_status=STATUS_DEAD, last_status_at=time.time() - dead_for_hours * 3600,
                last_error_reason="invalid_token")
    for _ in range(2):
        with pytest.raises(AuthError) as refused:
            resolve_external_process_provider_credentials("acme-acp", login="select")
        assert refused.value.relogin_required
    assert [row["id"] for row in read_credential_pool("acme-acp")] == ["work01"]


def test_two_chats_in_one_process_get_side_tasks_on_their_own_logins(fake_cli):
    """The gateway serves many chats from one process. Under ``round_robin`` chat 1 runs on work and chat 2 on home;
    a side task configured for the same provider (titles) is served from the client cache, which must not hand chat 2
    the client built with chat 1's login."""
    from agent.auxiliary_client import _get_cached_client
    from hermes_cli.runtime_provider import resolve_runtime_provider

    _two_logins("round_robin")
    runtimes = [resolve_runtime_provider(requested="acme", target_model="acme") for _chat in range(2)]
    served = []
    for runtime in runtimes:  # both chats are open before either asks for its title
        main = {key: runtime[key] for key in ("provider", "base_url", "api_key", "api_mode")} | {"model": "acme"}
        client, _model = _get_cached_client("acme-acp", model="acme", main_runtime=main, task="title_generation")
        served.append((runtime["api_key"], client[1]["api_key"]))
    assert served == [("acme-login:/logins/work",) * 2, ("acme-login:/logins/home",) * 2]


def test_least_used_spreads_fresh_runtimes_and_overlapping_picks_both_count(fake_cli, monkeypatch):
    """Each one-shot run or new chat is a fresh runtime. ``least_used`` must see the uses earlier runtimes recorded, a
    chat that loaded the pool earlier must not write its older counts back, and two resolutions that load the pool at
    the same moment must not both take the same login and record one use."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from agent import credential_pool
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    _two_logins("least_used")
    held = credential_pool.load_pool("acme-acp")  # a chat that loaded the pool before these runs
    picks = [resolve_runtime_provider(requested="acme", target_model="acme")["api_key"][-4:] for _ in range(6)]
    assert picks == ["work", "home"] * 3
    held.mark_exhausted_and_rotate(status_code=429, credential_id="home01", error_context={"reset_at": time.time() + 60})
    assert {row["id"]: row["request_count"] for row in read_credential_pool("acme-acp")} == {"work01": 4, "home01": 3}

    _two_logins("round_robin", names=("aa", "bb"))
    real_load, both_loaded = credential_pool.load_pool, threading.Barrier(2)

    def load_together(provider):
        pool = real_load(provider)
        both_loaded.wait(timeout=10)
        return pool

    monkeypatch.setattr(credential_pool, "load_pool", load_together)
    before = {row["id"]: row.get("request_count", 0) for row in read_credential_pool("acme-acp")}
    with ThreadPoolExecutor(2) as pool:
        keys = list(pool.map(lambda _: resolve_runtime_provider(requested="acme", target_model="acme")["api_key"], range(2)))
    after = {row["id"]: row.get("request_count", 0) for row in read_credential_pool("acme-acp")}
    assert len(set(keys)) == 2
    assert sum(after.values()) - sum(before.values()) == 2


def test_a_model_scoped_plan_window_blocks_only_that_model_on_external_process_logins(fake_cli):
    """A model-family 429 (``subscription_window=seven_day_opus``) on an external-process login cools only
    that model: other models keep using the primary login, requests for the cooled model move to a sibling,
    and when every login is cooled on that model the refusal reports a cooldown (not signed-out)."""
    import time

    from agent.credential_pool import load_pool
    from hermes_cli.auth_constants import MODEL_RATE_LIMITED_CODE, AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider

    _two_logins()
    reset = time.time() + 3600
    pool = load_pool("acme-acp")
    rotated = pool.mark_exhausted_and_rotate(
        status_code=429, credential_id="work01", model="model-a", failure_reason="rate_limit",
        error_context={"subscription_window": "seven_day_opus", "reset_at": reset},
    )
    assert rotated is not None and rotated.id == "home01"

    assert resolve_runtime_provider(requested="acme", target_model="model-b")["api_key"] == "acme-login:/logins/work"
    assert resolve_runtime_provider(requested="acme", target_model="model-a")["api_key"] == "acme-login:/logins/home"

    load_pool("acme-acp").mark_exhausted_and_rotate(
        status_code=429, credential_id="home01", model="model-a", failure_reason="rate_limit",
        error_context={"subscription_window": "seven_day_opus", "reset_at": reset},
    )
    assert resolve_runtime_provider(requested="acme", target_model="model-b")["api_key"] == "acme-login:/logins/work"
    with pytest.raises(AuthError) as limited:
        resolve_runtime_provider(requested="acme", target_model="model-a")
    assert limited.value.code == MODEL_RATE_LIMITED_CODE and not limited.value.relogin_required
    assert "cooling down" in str(limited.value) and "model-a" in str(limited.value)

    # Control: an account-wide plan window (five_hour / seven_day) still benches the whole login across models.
    load_pool("acme-acp").mark_exhausted_and_rotate(
        status_code=429, credential_id="work01", model="model-b", failure_reason="rate_limit",
        error_context={"subscription_window": "five_hour", "reset_at": reset},
    )
    assert resolve_runtime_provider(requested="acme", target_model="model-c")["api_key"] == "acme-login:/logins/home"


def test_auxiliary_clients_honor_per_model_cooldowns_on_external_process_logins(fake_cli):
    """When the main login is cooled on one model only, a side task for a healthy sibling model stays on
    the main login, while a side task for the cooled model moves to an uncooled login (or returns None
    for fallback once every login is cooled on that model)."""
    import time

    from agent.auxiliary_client import _get_cached_client, resolve_provider_client
    from agent.credential_pool import load_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    _two_logins("round_robin")
    runtime = resolve_runtime_provider(requested="acme", target_model="model-b")
    assert runtime["api_key"] == "acme-login:/logins/work"
    main = {key: runtime[key] for key in ("provider", "base_url", "api_key", "api_mode")} | {"model": "model-b"}

    reset = time.time() + 3600
    load_pool("acme-acp").mark_exhausted_and_rotate(
        status_code=429, credential_id="work01", model="model-a", failure_reason="rate_limit",
        error_context={"subscription_window": "seven_day_opus", "reset_at": reset},
    )

    healthy_client, _ = _get_cached_client("acme-acp", model="model-b", main_runtime=main, task="title_generation")
    cooled_client, _ = _get_cached_client("acme-acp", model="model-a", main_runtime=main, task="title_generation")
    assert healthy_client is not None and healthy_client[1]["api_key"] == "acme-login:/logins/work"
    assert cooled_client is not None and cooled_client[1]["api_key"] == "acme-login:/logins/home"

    load_pool("acme-acp").mark_exhausted_and_rotate(
        status_code=429, credential_id="home01", model="model-a", failure_reason="rate_limit",
        error_context={"subscription_window": "seven_day_opus", "reset_at": reset},
    )
    assert resolve_provider_client("acme-acp", model="model-a", main_runtime=main) == (None, None)
    still_ok, _ = resolve_provider_client("acme-acp", model="model-b", main_runtime=main)
    assert still_ok is not None and still_ok[1]["api_key"] == "acme-login:/logins/work"


def test_auxiliary_cache_uses_effective_fallback_model_when_model_is_omitted(fake_cli, monkeypatch):
    """When an auxiliary call omits ``model``, cache keying, pool peeking and external-process
    credential resolution must all consult the same effective aux model (provider default aux
    model, else live/configured main model), never a conservative model-less hint."""
    import time

    import hermes_yaml as yaml
    from agent.auxiliary_client import _get_cached_client, shutdown_cached_clients
    from agent.credential_pool import load_pool
    from hermes_constants import get_hermes_home
    from providers import get_provider_profile

    shutdown_cached_clients()
    try:
        (get_hermes_home() / "config.yaml").write_text(
            yaml.safe_dump({"model": {"provider": "acme-acp", "default": "model-b"}})
        )
        _two_logins()
        reset = time.time() + 3600
        # Cooling work for an unrelated model must not cause a model-less cache hint to name home
        # while building work, which would later mask a real cooldown on the effective model-b.
        load_pool("acme-acp").mark_exhausted_and_rotate(
            status_code=429, credential_id="work01", model="model-c", failure_reason="rate_limit",
            error_context={"subscription_window": "seven_day_opus", "reset_at": reset},
        )
        first, first_model = _get_cached_client("acme-acp", task="title_generation")
        assert first is not None and first[1]["api_key"] == "acme-login:/logins/work"
        assert first_model == "model-b"

        load_pool("acme-acp").mark_exhausted_and_rotate(
            status_code=429, credential_id="work01", model="model-b", failure_reason="rate_limit",
            error_context={"subscription_window": "seven_day_opus", "reset_at": reset},
        )
        second, second_model = _get_cached_client("acme-acp", task="title_generation")
        assert second is not None and second[1]["api_key"] == "acme-login:/logins/home"
        assert second_model == "model-b"

        # Provider default_aux_model takes precedence over main_runtime["model"] in resolution, so
        # cache keying must track that default aux model rather than main_runtime["model"].
        profile = get_provider_profile("acme-acp")
        assert profile is not None
        monkeypatch.setattr(profile, "default_aux_model", "aux-default")
        main = {"provider": "acme-acp", "base_url": "acp://acme", "api_key": "acme-login:/logins/work",
                "api_mode": "chat_completions", "model": "model-b"}
        aux_first, aux_first_model = _get_cached_client("acme-acp", main_runtime=main, task="title_generation")
        assert aux_first is not None and aux_first[1]["api_key"] == "acme-login:/logins/work"
        assert aux_first_model == "aux-default"

        load_pool("acme-acp").mark_exhausted_and_rotate(
            status_code=429, credential_id="work01", model="aux-default", failure_reason="rate_limit",
            error_context={"subscription_window": "seven_day_opus", "reset_at": reset},
        )
        aux_second, aux_second_model = _get_cached_client("acme-acp", main_runtime=main, task="title_generation")
        assert aux_second is not None and aux_second[1]["api_key"] == "acme-login:/logins/home"
        assert aux_second_model == "aux-default"
    finally:
        shutdown_cached_clients()


def test_external_process_model_cooldowns_share_provider_normalized_model_id(fake_cli, monkeypatch):
    """Provider-normalized model aliases (``ProviderProfile.normalize_model_id``) must match
    between benching and main runtime selection in both directions."""
    import time

    from agent.credential_pool import load_pool
    from hermes_cli.auth_constants import MODEL_RATE_LIMITED_CODE, AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from providers import get_provider_profile

    profile = get_provider_profile("acme-acp")
    assert profile is not None
    monkeypatch.setattr(
        profile, "normalize_model_id",
        lambda model, *, api_key="": "canonical-model" if model == "alias-model" else None,
    )
    _two_logins()
    reset = time.time() + 3600

    # Bench canonical spelling (as recovery does from normalized agent.model), resolve with alias.
    load_pool("acme-acp").mark_exhausted_and_rotate(
        status_code=429, credential_id="work01", model="canonical-model", failure_reason="rate_limit",
        error_context={"subscription_window": "seven_day_opus", "reset_at": reset},
    )
    assert resolve_runtime_provider(requested="acme", target_model="alias-model")["api_key"] == "acme-login:/logins/home"
    assert resolve_runtime_provider(requested="acme", target_model="other-model")["api_key"] == "acme-login:/logins/work"

    # Bench alias spelling on the remaining login, resolve with either spelling -> rate-limited.
    load_pool("acme-acp").mark_exhausted_and_rotate(
        status_code=429, credential_id="home01", model="alias-model", failure_reason="rate_limit",
        error_context={"subscription_window": "seven_day_opus", "reset_at": reset},
    )
    for spelling in ("canonical-model", "alias-model"):
        with pytest.raises(AuthError) as limited:
            resolve_runtime_provider(requested="acme", target_model=spelling)
        assert limited.value.code == MODEL_RATE_LIMITED_CODE and not limited.value.relogin_required
        assert "canonical-model" in str(limited.value)


def test_legacy_alias_persisted_model_cooldowns_canonicalize_on_read_and_merge(fake_cli, monkeypatch):
    """Pre-fix persisted rows carrying raw alias cooldown keys must block canonical lookups
    and collapse into one canonical key (keeping the later reset and its kind) on merge."""
    import time

    from agent.credential_pool import load_pool
    from agent.credential_pool_errors import COOLDOWN_KIND_ENTITLEMENT, COOLDOWN_KIND_WINDOW
    from agent.credential_pool_model_cooldowns import (
        is_entitlement_bench, merge_row_model_cooldowns, model_cooldown_until,
    )
    from hermes_cli.auth import read_credential_pool, write_credential_pool
    from hermes_cli.auth_constants import MODEL_RATE_LIMITED_CODE, AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from providers import get_provider_profile

    profile = get_provider_profile("acme-acp")
    assert profile is not None
    monkeypatch.setattr(
        profile, "normalize_model_id",
        lambda model, *, api_key="": "canonical-model" if model == "alias-model" else None,
    )
    _two_logins()
    now = time.time()
    window_reset = now + 3600
    later_reset = now + 7200

    # Simulate a pre-fix persisted row carrying an unnormalized alias key directly in auth.json
    # (bypassing write_credential_pool so the read path sees the raw legacy key untouched).
    from hermes_cli.auth import _load_auth_store, _save_auth_store

    def _write_raw_cooldowns(updates: dict[str, tuple[dict[str, float], dict[str, str]]]) -> None:
        store = _load_auth_store()
        for row in store.get("credential_pool", {}).get("acme-acp", []):
            if row.get("id") in updates:
                row["model_cooldowns"], row["model_cooldown_kinds"] = updates[row["id"]]
        _save_auth_store(store)

    _write_raw_cooldowns({"work01": ({"alias-model": window_reset}, {"alias-model": COOLDOWN_KIND_WINDOW})})
    assert next(r for r in read_credential_pool("acme-acp") if r["id"] == "work01")["model_cooldowns"] == {"alias-model": window_reset}

    # Canonical lookup sees the raw alias-keyed cooldown on disk and routes to healthy home01.
    assert resolve_runtime_provider(requested="acme", target_model="canonical-model")["api_key"] == "acme-login:/logins/home"
    assert resolve_runtime_provider(requested="acme", target_model="other-model")["api_key"] == "acme-login:/logins/work"

    # Cross-snapshot merge collapses alias + canonical keys onto one canonical key, keeping the later reset's kind.
    disk_entitlement = {
        "id": "work01", "access_token": "acme-login:/logins/work",
        "model_cooldowns": {"alias-model": later_reset},
        "model_cooldown_kinds": {"alias-model": COOLDOWN_KIND_ENTITLEMENT},
    }
    mem_window = {
        "id": "work01", "access_token": "acme-login:/logins/work",
        "model_cooldowns": {"canonical-model": window_reset},
        "model_cooldown_kinds": {"canonical-model": COOLDOWN_KIND_WINDOW},
    }
    merged_ent, reauthed = merge_row_model_cooldowns(mem_window, disk_entitlement, provider="acme-acp")
    assert not reauthed
    assert merged_ent["model_cooldowns"] == {"canonical-model": later_reset}
    assert merged_ent["model_cooldown_kinds"] == {"canonical-model": COOLDOWN_KIND_ENTITLEMENT}

    disk_older = {
        "id": "work01", "access_token": "acme-login:/logins/work",
        "model_cooldowns": {"alias-model": window_reset},
        "model_cooldown_kinds": {"alias-model": COOLDOWN_KIND_ENTITLEMENT},
    }
    mem_newer = {
        "id": "work01", "access_token": "acme-login:/logins/work",
        "model_cooldowns": {"canonical-model": later_reset},
        "model_cooldown_kinds": {"canonical-model": COOLDOWN_KIND_WINDOW},
    }
    merged_win, _ = merge_row_model_cooldowns(mem_newer, disk_older, provider="acme-acp")
    assert merged_win["model_cooldowns"] == {"canonical-model": later_reset}
    assert merged_win["model_cooldown_kinds"] == {"canonical-model": COOLDOWN_KIND_WINDOW}

    # Both logins cooled via legacy alias-keyed rate-limit windows -> canonical request reports rate-limited.
    _write_raw_cooldowns({
        "work01": ({"alias-model": window_reset}, {"alias-model": COOLDOWN_KIND_WINDOW}),
        "home01": ({"alias-model": window_reset}, {"alias-model": COOLDOWN_KIND_WINDOW}),
    })
    with pytest.raises(AuthError) as limited:
        resolve_runtime_provider(requested="acme", target_model="canonical-model")
    assert limited.value.code == MODEL_RATE_LIMITED_CODE and not limited.value.relogin_required
    assert "canonical-model" in str(limited.value)

    # Legacy alias-keyed entitlement bench on disk is recognized under the canonical name
    # and does not block model-less callers.
    _write_raw_cooldowns({
        "work01": ({"alias-model": later_reset}, {"alias-model": COOLDOWN_KIND_ENTITLEMENT}),
    })
    work_entry = next(e for e in load_pool("acme-acp").entries() if e.id == "work01")
    assert model_cooldown_until(work_entry, "canonical-model") == later_reset
    assert is_entitlement_bench(work_entry, "canonical-model", later_reset, now)
    assert model_cooldown_until(work_entry, None) is None

    # Persisting a canonical write over a legacy alias-keyed disk row collapses the split on disk too.
    rows = read_credential_pool("acme-acp")
    for row in rows:
        if row["id"] == "work01":
            row["model_cooldowns"] = {"canonical-model": window_reset}
            row["model_cooldown_kinds"] = {"canonical-model": COOLDOWN_KIND_WINDOW}
    write_credential_pool("acme-acp", rows)
    persisted_work = next(r for r in read_credential_pool("acme-acp") if r["id"] == "work01")
    assert persisted_work["model_cooldowns"] == {"canonical-model": later_reset}
    assert persisted_work["model_cooldown_kinds"] == {"canonical-model": COOLDOWN_KIND_ENTITLEMENT}
