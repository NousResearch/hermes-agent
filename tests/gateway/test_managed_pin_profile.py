"""A managed worker's ``@app:`` choice resolves under the profile that OWNS the session, not the
gateway's launch profile, and a turn refused or stopped before its worker starts leaves that
profile's pins untouched (one gateway serves every profile; the drain binds none of them)."""
from types import SimpleNamespace

import pytest

from gateway import session_managed_worker as smw
from hermes_constants import get_hermes_home
from tools.connectors import account_pin

SID = "sess-managed-pin"


def _home(path, disabled):
    path.mkdir(parents=True, exist_ok=True)
    off = f"tools:\n  connectors:\n    disabled_connectors: [{', '.join(disabled)}]\n" if disabled else ""
    (path / "config.yaml").write_text(off)
    return path


@pytest.fixture
def homes(monkeypatch, tmp_path):
    launch = _home(tmp_path / "launch", [])
    owner = _home(launch / "profiles" / "work", ["googledrive"])
    monkeypatch.setenv("HERMES_HOME", str(launch))
    seen = []

    def accounts():
        seen.append(get_hermes_home().resolve())
        return [{"connectionId": f"ca_{a}", "connector": "googledrive", "alias": a, "status": "active",
                 "updatedAt": "2026-12-01T00:00:00Z"} for a in ("work", "home")]
    monkeypatch.setattr(account_pin, "_default_accounts", accounts)
    return launch.resolve(), owner.resolve(), seen


def _turn(owner, generation=1, stopped=False):
    authority = SimpleNamespace(profile_id=str(owner), pending_results={}, _managed_spawning={},
                                pending_stops={SID: generation} if stopped else {}, pending_stop_causes={})
    policy = SimpleNamespace(source="oneshot", cwd=str(owner), ignore_user_config=True, base_url="", provider="",
                             config=lambda _a=None: {"model": {"context_length": 100_000}},
                             current_model=lambda _a=None: "test-model")
    row = {"payload": {"text": "use @app:googledrive/home"}, "admission_id": "a1", "generation": generation}
    return authority, SimpleNamespace(session_id=SID), row, policy


def _pins(home):
    return {s: p.alias for s, p in account_pin._decode(account_pin._read(SID, str(home))[1]).items()}


@pytest.mark.asyncio
async def test_managed_app_choice_resolves_under_the_owning_profile(homes, monkeypatch):
    launch, owner, seen = homes
    # The owner turned Google Drive off for its agent; the launch profile did not.
    authority, ref, row, policy = _turn(owner)
    refusal = await smw.execute_managed(authority, ref, row, policy)
    assert refusal and "googledrive" in refusal and "home" in refusal
    assert authority.pending_results["a1"]["result"]["final_response"] == refusal
    assert authority._managed_spawning == {} and seen == [owner]
    assert _pins(owner) == {} and _pins(launch) == {}

    # An owner scope that cannot be read refuses the choice instead of resolving it elsewhere.
    async def unreadable(*_a, **_k):
        raise OSError("owner .env unreadable")
    monkeypatch.setattr("gateway.profile_scope_prefetch.prepare_profile_scope", unreadable)
    authority, ref, row, policy = _turn(owner)
    refusal = await smw.execute_managed(authority, ref, row, policy)
    assert refusal and "@app:" in refusal and seen == [owner]
    assert _pins(owner) == {} and _pins(launch) == {}


@pytest.mark.asyncio
async def test_managed_choice_stopped_before_spawn_never_pins(homes, tmp_path):
    launch, owner, seen = homes
    (owner / "config.yaml").write_text("")  # the owner allows the app: the choice resolves
    account_pin._write(SID, {"pins": {"googledrive": {"alias": "work", "connection_id": "ca_work",
                                                      "updated_at": "2026-12-01T00:00:00Z"}}}, str(owner))
    authority, ref, row, policy = _turn(owner, stopped=True)
    assert await smw.execute_managed(authority, ref, row, policy) == ""
    assert seen == [owner]  # read under the owner's home, the account its token names
    assert authority.pending_results["a1"]["result"]["interrupted"] is True
    assert _pins(owner) == {"googledrive": "work"} and _pins(launch) == {}
