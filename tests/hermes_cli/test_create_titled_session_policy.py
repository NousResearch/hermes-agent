"""``chat -c <title> --create-if-missing`` keeps the launch flags typed with it (#185).

``create_titled_session`` used to send an empty creation policy, so ``--max-turns`` /
``--pass-session-id`` / ``--run-budget`` never reached the session; the CLI then resumed the id it
got back and refused its own flags against the policy it had just frozen. The owner's titled
``session.create`` resolves-or-creates under one lock and now answers ``created`` explicitly. A
created session carries the full policy; a reused one must match its frozen policy or the launch
is refused (``--resume``'s strict check, exit 2) without writing a message or a session.

Real: GatewaySessionStore, ``create_titled_session``, ``typed_launch``, ``_resolve_continue_arg``.
Seam: the owner RPC (a fake that models its titled resolve-or-create, ``created`` and frozen
``launch_request``); the owner side itself is tests/gateway/test_session_titled_create_outcome.py.
"""
import threading
import types
from contextlib import asynccontextmanager

import pytest

from hermes_cli.gateway_client import GatewayClientError
from hermes_cli.gateway_connection import GatewayConnection
from hermes_cli.gateway_session_store import GatewaySessionStore, create_titled_session

_NOT_POLICY = {"request_id", "title", "source", "cwd", "row_cwd", "client", "client_env", "api_key"}
_LOCAL = "local-" + "ab" * 32


class OwnerFake:
    """The owner's titled ``session.create``: first call per title mints and freezes the policy
    (``created: True``); later calls answer that session, untouched (``created: False``)."""

    def __init__(self):
        self.calls = []
        self.titled = {}
        self.lock = threading.Lock()

    async def rpc(self, method, *, _timeout=None, **params):
        self.calls.append((method, params))
        if method == "runtime.describe":
            return {"session_create": {"parameters": []},
                    "capabilities": ["titled-create-outcome-v1"] if self.reports_outcome else []}
        if self.refuse_create:
            raise GatewayClientError(self.refuse_create)
        assert method == "session.create", method
        with self.lock:
            sid, frozen = self.titled.get(params["title"], (None, None))
            created = sid is None
            if created:
                sid = f"local-{len(self.titled):064x}"
                frozen = {k: v for k, v in params.items() if k not in _NOT_POLICY}
                self.titled[params["title"]] = (sid, frozen)
        snapshot = {"session_id": sid, "stored_session_id": sid, "messages": [], "revision": 1,
                    "execution_generation": 0, "subscription_id": "sub", "info": {"launch_request": frozen}}
        if self.created_field and self.reports_outcome:
            snapshot["created"] = created
        return snapshot

    created_field = True
    reports_outcome = True  # False models a gateway that predates the ``created`` answer
    refuse_create = None

    def creates(self):
        return [p for m, p in self.calls if m == "session.create"]


@pytest.fixture
def owner(monkeypatch):
    fake = OwnerFake()

    @asynccontextmanager
    async def connect():
        yield fake
    connection = GatewayConnection(connect=connect)
    connection.start(5)
    store = GatewaySessionStore(connection)
    import hermes_cli.gateway_session_store as mod
    monkeypatch.setattr(mod, "session_store", lambda: store)
    yield fake
    connection.close()


def _args(**flags):
    return types.SimpleNamespace(**flags)


# -- typed_launch: the flags typed before any CLI object exists ----------------------------------

def test_launch_from_args_maps_only_the_flags_typed():
    from hermes_cli.launch_flags import typed_launch
    assert typed_launch(_args()) == {}
    launch = typed_launch(_args(max_turns=4, pass_session_id=True, run_budget=12.5, model=None, api_key="sk"))
    assert launch == {"max_turns": 4, "pass_session_id": True, "run_budget": 12.5, "api_key": "sk"}


# -- create_titled_session ----------------------------------------------------------------------------

def test_new_title_without_overrides_is_created(owner):
    sid, created = create_titled_session("Fresh")
    assert created is True and sid.startswith("local-")


@pytest.mark.parametrize("launch", [
    {"max_turns": 3}, {"pass_session_id": True}, {"run_budget": 42.0},
    {"max_turns": 3, "pass_session_id": True, "run_budget": 42.0},
])
def test_overrides_ride_session_create_alone_and_combined(owner, launch):
    _sid, created = create_titled_session("Fresh", launch)
    assert created is True
    sent = owner.creates()[-1]
    assert {key: sent[key] for key in launch} == launch
    assert owner.titled["Fresh"][1] == launch  # frozen: the session the CLI resumes next matches its flags


def test_reuse_without_flags_is_accepted(owner):
    first = create_titled_session("Thread", {"max_turns": 5})
    again = create_titled_session("Thread")
    assert (again.session_id, again.created) == (first.session_id, False)


def test_reuse_with_identical_flags_is_accepted(owner):
    first = create_titled_session("Thread", {"max_turns": 5, "run_budget": 2.0})
    again = create_titled_session("Thread", {"max_turns": 5, "run_budget": 2.0})
    assert (again.session_id, again.created) == (first.session_id, False)


@pytest.mark.parametrize("second", [{"max_turns": 9}, {"pass_session_id": True}, {"run_budget": 3.0}])
def test_reuse_with_a_divergent_flag_is_refused_without_writing(owner, second):
    create_titled_session("Thread", {"max_turns": 5, "run_budget": 2.0})
    with pytest.raises(GatewayClientError, match="Resume retains gateway session policy|differ"):
        create_titled_session("Thread", second)
    assert len(owner.titled) == 1  # no second session
    assert all(m != "session.send" for m, _ in owner.calls)  # and no message


def test_created_is_the_owners_field_never_inferred_from_the_transcript(owner):
    create_titled_session("Thread")
    assert create_titled_session("Thread").created is False  # zero messages, still a reuse
    owner.created_field = False  # a gateway that advertises the answer but omits it: a contract error
    with pytest.raises(GatewayClientError, match="created"):
        create_titled_session("Thread")


def test_api_key_rides_the_create_and_never_blocks_a_reuse(owner):
    create_titled_session("Secret", {"api_key": "sk-first", "max_turns": 2})
    assert owner.creates()[0]["api_key"] == "sk-first"  # sent so the owner can use it for this launch
    again = create_titled_session("Secret", {"api_key": "sk-second", "max_turns": 2})
    assert again.created is False  # a different key alone is not a policy change


# -- a gateway that predates the ``created`` answer ----------------------------------------------------

def test_old_gateway_with_typed_flags_is_refused_before_any_create(owner):
    owner.reports_outcome = False
    with pytest.raises(GatewayClientError, match="update the gateway"):
        create_titled_session("Old", {"max_turns": 3})
    assert owner.creates() == []  # no session, no side effect


def test_old_gateway_without_flags_creates_as_it_always_did(owner):
    owner.reports_outcome = False
    titled = create_titled_session("Old")
    assert titled.created is None and titled.session_id.startswith("local-")
    assert len(owner.creates()) == 1


# -- the call site: ``-c <title> --create-if-missing`` before the CLI is built -------------------------

@pytest.fixture
def no_local_match(monkeypatch):
    import hermes_cli.main as main_mod
    monkeypatch.setattr(main_mod, "_resolve_session_by_name_or_id", lambda value: None)


def _continue(**flags):
    return _args(continue_last="Thread", resume=None, create_if_missing=True, **flags)


def test_call_site_sends_the_typed_flags_and_resumes_the_created_id(owner, no_local_match):
    from hermes_cli.main import _resolve_continue_arg
    args = _continue(max_turns=4, pass_session_id=True, run_budget=9.0)
    _resolve_continue_arg(args, use_tui=False)
    assert args.resume == owner.titled["Thread"][0]
    assert owner.titled["Thread"][1] == {"max_turns": 4, "pass_session_id": True, "run_budget": 9.0}


def test_call_site_refuses_a_divergent_reuse_with_exit_2_and_no_new_session(owner, no_local_match, capsys):
    from hermes_cli.main import _resolve_continue_arg
    create_titled_session("Thread", {"max_turns": 5})
    args = _continue(max_turns=9)
    with pytest.raises(SystemExit) as exit_:
        _resolve_continue_arg(args, use_tui=False)
    assert exit_.value.code == 2
    assert "Error:" in capsys.readouterr().err
    assert args.resume is None and len(owner.titled) == 1


def test_call_site_reuse_without_flags_resumes_the_existing_session(owner, no_local_match):
    from hermes_cli.main import _resolve_continue_arg
    first = create_titled_session("Thread", {"max_turns": 5})
    args = _continue()
    _resolve_continue_arg(args, use_tui=False)
    assert args.resume == first.session_id


def test_call_site_reports_the_owners_refusal_reason_without_a_traceback(owner, no_local_match, capsys):
    from hermes_cli.main import _resolve_continue_arg
    owner.refuse_create = "invalid_params: not a known effort level"
    args = _continue(max_turns=4)
    with pytest.raises(SystemExit) as exit_:
        _resolve_continue_arg(args, use_tui=False)
    assert exit_.value.code == 1
    assert "not a known effort level" in capsys.readouterr().err


def test_call_site_old_gateway_with_flags_exits_1_with_a_clear_message_and_no_create(owner, no_local_match, capsys):
    from hermes_cli.main import _resolve_continue_arg
    owner.reports_outcome = False
    with pytest.raises(SystemExit) as exit_:
        _resolve_continue_arg(_continue(max_turns=4), use_tui=False)
    assert exit_.value.code == 1
    assert "update the gateway" in capsys.readouterr().err
    assert owner.creates() == []


# -- ``--tui``: policy flags are refused, not silently dropped ------------------------------------------

def test_tui_refuses_policy_flags_with_create_if_missing_before_creating(owner, no_local_match, capsys):
    from hermes_cli.main import _resolve_continue_arg
    args = _continue(max_turns=4, pass_session_id=True)
    with pytest.raises(SystemExit) as exit_:
        _resolve_continue_arg(args, use_tui=True)
    assert exit_.value.code == 2
    err = capsys.readouterr().err
    assert "--tui" in err and "--max-turns" in err and "--pass-session-id" in err
    assert owner.creates() == [] and args.resume is None


def test_tui_without_policy_flags_still_creates_the_titled_session(owner, no_local_match):
    from hermes_cli.main import _resolve_continue_arg
    args = _continue()
    _resolve_continue_arg(args, use_tui=True)
    assert args.resume == owner.titled["Thread"][0]


# -- ``HERMES_IGNORE_RULES`` is creation policy, never a typed flag; ``-v`` is display, not policy --------

def test_the_environment_opt_in_is_not_a_typed_ignore_rules_flag(monkeypatch):
    from hermes_cli.launch_flags import typed_launch
    monkeypatch.setenv("HERMES_IGNORE_RULES", "1")
    assert typed_launch(_args()) == {}
    assert typed_launch(_args(ignore_rules=True)) == {"ignore_rules": True}


def test_the_environment_opt_in_still_rides_the_create(owner, monkeypatch):
    from hermes_cli.launch_flags import typed_launch
    monkeypatch.setenv("HERMES_IGNORE_RULES", "1")
    create_titled_session("Env", typed_launch(_args()))
    assert owner.creates()[0]["ignore_rules"] is True


def test_rerunning_a_flagless_command_under_the_environment_opt_in_resumes_it(owner, no_local_match, monkeypatch):
    """Created without the opt-in, rerun with it exported: a resume checks only a TYPED --ignore-rules."""
    from hermes_cli.main import _resolve_continue_arg
    first = create_titled_session("Thread")
    monkeypatch.setenv("HERMES_IGNORE_RULES", "1")
    args = _continue()
    _resolve_continue_arg(args, use_tui=False)
    assert args.resume == first.session_id


def test_a_typed_ignore_rules_is_still_held_to_the_frozen_policy(owner, no_local_match, capsys):
    from hermes_cli.main import _resolve_continue_arg
    create_titled_session("Thread")
    with pytest.raises(SystemExit) as exit_:
        _resolve_continue_arg(_continue(ignore_rules=True), use_tui=False)
    assert exit_.value.code == 2


def test_tui_with_only_the_environment_opt_in_creates(owner, no_local_match, monkeypatch):
    from hermes_cli.main import _resolve_continue_arg
    monkeypatch.setenv("HERMES_IGNORE_RULES", "1")
    args = _continue()
    _resolve_continue_arg(args, use_tui=True)
    assert args.resume == owner.titled["Thread"][0]


def test_tui_accepts_verbose_which_is_a_display_setting(owner, no_local_match):
    from hermes_cli.main import _resolve_continue_arg
    args = _continue(verbose=True)
    _resolve_continue_arg(args, use_tui=True)
    assert args.resume == owner.titled["Thread"][0]


def test_tui_still_refuses_a_typed_ignore_rules(owner, no_local_match, capsys):
    from hermes_cli.main import _resolve_continue_arg
    with pytest.raises(SystemExit) as exit_:
        _resolve_continue_arg(_continue(ignore_rules=True, verbose=True), use_tui=True)
    assert exit_.value.code == 2
    err = capsys.readouterr().err
    assert "--ignore-rules" in err and "--verbose" not in err
    assert owner.creates() == []


# -- a URL-bearing ``model.default`` alias is creation policy, never a typed flag ------------------------

@pytest.fixture
def default_alias(monkeypatch):
    """``model.default`` names an alias carrying its own endpoint; the command line types nothing."""
    import cli as cli_mod
    from hermes_cli import model_switch
    monkeypatch.setitem(cli_mod.CLI_CONFIG, "model", {"default": "fast", "provider": "custom"})
    monkeypatch.setattr(model_switch, "_ensure_direct_aliases", lambda: None)
    monkeypatch.setitem(model_switch.DIRECT_ALIASES, "fast", model_switch.DirectAlias(
        model="b-model", provider="custom", base_url="http://127.0.0.1:2/v1"))
    monkeypatch.delenv("HERMES_IGNORE_RULES", raising=False)


def test_a_default_alias_is_not_a_typed_flag(default_alias):
    from hermes_cli.launch_flags import typed_launch
    assert typed_launch(_args()) == {}


def test_tui_without_flags_is_accepted_under_a_default_alias(owner, no_local_match, default_alias):
    from hermes_cli.main import _resolve_continue_arg
    args = _continue()
    _resolve_continue_arg(args, use_tui=True)
    assert args.resume == owner.titled["Thread"][0]


def test_a_flagless_reuse_of_a_session_frozen_on_another_route_is_accepted(owner, no_local_match, default_alias):
    from hermes_cli.main import _resolve_continue_arg
    first = create_titled_session("Thread", {"model": "other-model", "provider": "custom"})
    args = _continue()
    _resolve_continue_arg(args, use_tui=False)
    assert args.resume == first.session_id
    assert len(owner.titled) == 1


def test_the_creation_sends_the_default_aliases_model_provider_and_endpoint(owner, no_local_match, default_alias):
    from hermes_cli.main import _resolve_continue_arg
    _resolve_continue_arg(_continue(), use_tui=False)
    sent = owner.creates()[0]
    assert (sent["model"], sent["provider"], sent["base_url"]) == ("b-model", "custom", "http://127.0.0.1:2/v1")


def test_a_typed_model_overrides_the_default_alias_on_creation(owner, no_local_match, default_alias):
    from hermes_cli.main import _resolve_continue_arg
    _resolve_continue_arg(_continue(model="a-model"), use_tui=False)
    sent = owner.creates()[0]
    assert sent["model"] == "a-model" and "base_url" not in sent
