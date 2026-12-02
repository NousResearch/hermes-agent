"""``chat -c <title> --create-if-missing`` on the transport client (stream-json, --safe-mode,
--ignore-user-config) holds an existing title to its frozen policy (#185 review, finding 1 and 2).

The transport client creates through the owner's titled ``session.create``. When the title already
named a session (``created: False``) a divergent flag must be refused before the breadcrumb, the
stream-json bind and the prompt, exactly as ``--resume`` refuses it. A gateway that predates the
``created`` answer cannot tell the client which happened: with typed policy flags the client refuses
before sending anything, without them it proceeds as it always did.

Real: ``run_gateway_chat``, the owner's ``session.create`` (SessionStore/SessionAuthority/
AuthorityConnection). Seams: the socket (``connect_gateway`` calls the owner directly) and the
terminal view (it records whether a prompt would be sent).
"""
import contextlib
import types

import pytest

from hermes_cli import gateway_chat, gateway_chat_view
from hermes_cli.gateway_client import GatewayClientError
from tests.gateway.test_follow_profile_followups import _profile
from tests.gateway.test_session_follow_profile_config import _owner

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes


@pytest.fixture
def home():
    from hermes_constants import get_hermes_home
    profile = get_hermes_home()
    profile.mkdir(parents=True, exist_ok=True)
    _profile(profile, "a-model", 1, "a-key")
    return profile


class Harness:
    def __init__(self, owner, home, monkeypatch, *, describe_hook=None):
        self.owner, self.home = owner, home
        self.rpcs, self.views, self.bound, self.crumbs = [], [], [], []
        self.n = 0
        harness = self

        class Client:
            async def rpc(self, method, **params):
                harness.rpcs.append(method)
                if method == "runtime.describe":
                    result = await harness.call(method, params)
                    return describe_hook(result) if describe_hook else result
                return await harness.call(method, params)

        @contextlib.asynccontextmanager
        async def connect():
            yield Client()

        class View:
            def __init__(self, client, snapshot, **_kw):
                self.snapshot = snapshot
                harness.views.append(self)

            async def run(self, query, oneshot):
                self.query = query
                return 0

        monkeypatch.setattr(gateway_chat, "connect_gateway", connect)
        monkeypatch.setattr(gateway_chat_view, "GatewayChatView", View)
        import hermes_cli.terminal_breadcrumbs as crumbs
        monkeypatch.setattr(crumbs, "write_breadcrumb", lambda sid: harness.crumbs.append(sid))

    async def call(self, method, params):
        self.n += 1
        response = await self.owner.dispatch({"id": f"h{self.n}", "method": method, "params": params})
        if "result" not in response:
            raise GatewayClientError(str(response["error"]))
        return response["result"]

    async def seed(self, title, **policy):
        return await self.call("session.create", dict(
            request_id=f"seed-{title}", source="cli", cwd=str(self.home), title=title, **policy))

    async def chat(self, title="Thin", **flags):
        args = types.SimpleNamespace(continue_last=title, resume=None, create_if_missing=True,
                                     query="hello", quiet=True, **flags)
        return await gateway_chat.run_gateway_chat(args)

    def creates(self):
        return [m for m in self.rpcs if m == "session.create"]


@pytest.mark.asyncio
async def test_identical_flags_on_an_existing_title_reach_the_prompt(home, monkeypatch):
    store, _runner, _authority, owner = _owner(home)
    try:
        h = Harness(owner, home, monkeypatch)
        seeded = await h.seed("Thin", max_turns=5)
        assert await h.chat(max_turns=5) == 0
        assert h.views[0].snapshot["stored_session_id"] == seeded["stored_session_id"]
        assert h.views[0].snapshot["created"] is False and h.views[0].query == "hello"
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("flags", [
    {"max_turns": 9},
    {"safe_mode": True, "ignore_user_config": True, "model": "a-model"},
    {"ignore_user_config": True, "model": "a-model"},
])
async def test_divergent_flags_on_an_existing_title_are_refused_before_any_prompt(home, monkeypatch, flags):
    store, _runner, authority, owner = _owner(home)
    try:
        h = Harness(owner, home, monkeypatch)
        await h.seed("Thin", max_turns=5)
        with pytest.raises(GatewayClientError, match="Resume retains gateway session policy"):
            await h.chat(**flags)
        assert h.views == [] and h.crumbs == []  # no bind, no prompt, no breadcrumb
        from tests.gateway.test_session_titled_create_outcome import titled_ids
        assert len(titled_ids(authority, "Thin")) == 1  # and no second session
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_new_title_with_flags_is_created_and_reaches_the_prompt(home, monkeypatch):
    store, _runner, _authority, owner = _owner(home)
    try:
        h = Harness(owner, home, monkeypatch)
        assert await h.chat(title="Brand new", max_turns=4) == 0
        assert h.views[0].snapshot["created"] is True
        assert h.views[0].snapshot["info"]["launch_request"]["max_turns"] == 4
    finally:
        await owner.close()
        store.close_all_db_handles()


# -- a gateway that predates the ``created`` answer ----------------------------------------------------

def _old_gateway(described):
    described = dict(described)
    described["capabilities"] = [c for c in described["capabilities"] if c != "titled-create-outcome-v1"]
    return described


@pytest.mark.asyncio
async def test_old_gateway_with_typed_flags_is_refused_before_session_create(home, monkeypatch):
    store, _runner, _authority, owner = _owner(home)
    try:
        h = Harness(owner, home, monkeypatch, describe_hook=_old_gateway)
        with pytest.raises(GatewayClientError, match="update the gateway"):
            await h.chat(title="Old", max_turns=4)
        assert h.creates() == [] and h.views == []  # nothing was created, nothing sent
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_old_gateway_without_flags_keeps_the_historic_behaviour(home, monkeypatch):
    store, _runner, _authority, owner = _owner(home)
    try:
        h = Harness(owner, home, monkeypatch, describe_hook=_old_gateway)
        assert await h.chat(title="Old") == 0
        assert len(h.creates()) == 1 and h.views[0].query == "hello"
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_new_gateway_missing_the_answer_is_a_contract_error_not_a_guess(home, monkeypatch):
    store, _runner, _authority, owner = _owner(home)
    try:
        h = Harness(owner, home, monkeypatch)
        real = h.call

        async def strip(method, params):
            result = await real(method, params)
            return {k: v for k, v in result.items() if k != "created"} if method == "session.create" else result
        h.call = strip
        with pytest.raises(GatewayClientError, match="created"):
            await h.chat(title="Silent", max_turns=4)
        assert h.views == []
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_repeating_a_model_alias_on_an_existing_title_is_accepted(home, monkeypatch):
    """The reuse check resolves ``-m <alias>`` against the frozen route: the same command line twice
    (a script re-running itself) must not refuse its own alias."""
    _profile(home, "a-model", 1, "a-key", model_aliases={
        "fast": {"model": "b-model", "provider": "custom", "base_url": "http://127.0.0.1:2/v1"}})
    store, _runner, _authority, owner = _owner(home)
    try:
        h = Harness(owner, home, monkeypatch)
        assert await h.chat(title="Aliased", model="fast") == 0
        assert await h.chat(title="Aliased", model="fast") == 0
        assert [v.snapshot["created"] for v in h.views] == [True, False]
        assert h.views[0].snapshot["stored_session_id"] == h.views[1].snapshot["stored_session_id"]
    finally:
        await owner.close()
        store.close_all_db_handles()
