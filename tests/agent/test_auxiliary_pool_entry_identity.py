"""A background call's refusal benches the pooled login it ran on, also when the client hides that login (#1113).

An agent-CLI plugin keeps a placeholder as ``client.api_key``, so core has to remember which pool row it built the
client with. Real ``call_llm`` / ``async_call_llm`` over a provider plugin installed in the profile's home.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

PROVIDER = "acme-hidden"
PLUGIN = '''
import sys
from types import SimpleNamespace as NS
from providers import register_provider
from providers.base import ProviderProfile

LIMITED = {{}}  # login -> HTTP status it is refused with


class Refused(Exception):
    def __init__(self, status):
        super().__init__("refused")
        self.status_code = status
        self.response = NS(status_code=status, headers={{"retry-after": "3600"}})


class Client:
    HERMES_SKIP_TRANSPORT_WRAP = True

    def __init__(self, login, base_url):
        self.api_key, self.base_url = "placeholder", base_url
        def create(**_):
            if login in LIMITED:
                raise Refused(LIMITED[login])
            return NS(model="m", usage=None, choices=[NS(finish_reason="stop", message=NS(role="assistant", content=login))])
        self.chat = NS(completions=NS(create=create))

    def close(self):
        pass

    class HERMES_ASYNC_CLIENT:
        def __init__(self, sync):
            self.api_key, self.base_url = sync.api_key, sync.base_url
            async def create(**kwargs):
                return sync.chat.completions.create(**kwargs)
            self.chat = NS(completions=NS(create=create))


class Profile(ProviderProfile):
    limited = LIMITED

    def create_client(self, *, api_key, base_url, **_):
        return Client(api_key, base_url)


register_provider(Profile(name="acme-hidden", base_url="{base_url}", auth_type="{auth_type}",
                          process_command=sys.executable, default_aux_model="m"))
'''


def _install(home: Path, auth_type: str, logins: tuple[str, ...]) -> tuple[dict, dict]:
    """Install the plugin and its pooled *logins* in the active *home*; ``(its LIMITED switch, the main runtime)``."""
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from providers import get_provider_profile, refresh_bound_home

    base_url = "acp://acme" if auth_type == "external_process" else "https://acme.invalid/v1"
    plugin = home / "plugins" / "model-providers" / PROVIDER
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(f"name: {PROVIDER}\nkind: model-provider\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(PLUGIN.format(base_url=base_url, auth_type=auth_type), encoding="utf-8")
    refresh_bound_home()
    pool = load_pool(PROVIDER)
    for index, login in enumerate(logins):  # the same row ids in every home, as in a cloned profile
        pool.add_entry(PooledCredential(
            provider=PROVIDER, id=f"row{index}", label=login, auth_type=AUTH_TYPE_OAUTH, priority=index,
            source="manual:acme", access_token=login, base_url=base_url))
    profile = get_provider_profile(PROVIDER)
    assert profile is not None
    return profile.limited, {"provider": PROVIDER, "model": "m", "base_url": base_url, "api_key": logins[0]}


def _answer(runtime: dict, *, route: str, use_async: bool = False) -> str:
    from agent.auxiliary_client import async_call_llm, call_llm

    request = {"main_runtime": runtime, "messages": [{"role": "user", "content": "name this chat"}],
               **({"provider": PROVIDER, "model": "m"} if route == "explicit" else {"task": "title_generation"})}
    if not use_async:
        return call_llm(**request).choices[0].message.content
    return asyncio.run(async_call_llm(**request)).choices[0].message.content


def _benched() -> dict[str, object]:
    from agent.credential_pool import load_pool

    return {row.label: row.last_error_code for row in load_pool(PROVIDER).entries() if row.last_status}


@pytest.mark.parametrize("status", [429, 402, 401])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("auth_type, route", [
    ("external_process", "explicit"), ("external_process", "auto"), ("api_key", "explicit"), ("oauth_external", "explicit"),
])
def test_a_refused_background_call_benches_the_login_it_ran_on(auth_type, route, use_async, status):
    limited, runtime = _install(get_hermes_home(), auth_type, ("login-one", "login-two"))
    limited["login-one"] = status

    assert _answer(runtime, route=route, use_async=use_async) == "login-two"
    assert _benched() == {"login-one": status}


def test_a_cached_client_benches_the_row_of_its_own_profile(tmp_path):
    """One process serves two profiles whose pools use the same row ids; each has its cached client."""
    homes = {name: tmp_path / name for name in ("a", "b")}
    served = {}

    def _in(name, act):
        token = set_hermes_home_override(homes[name])
        try:
            return act()
        finally:
            reset_hermes_home_override(token)

    for name, home in homes.items():
        served[name] = _in(name, lambda: _install(home, "external_process", (f"{name}-one", f"{name}-two")))
        assert _in(name, lambda: _answer(served[name][1], route="auto")) == f"{name}-one"  # the client is cached now
    served["a"][0]["a-one"] = 429

    assert _in("a", lambda: _answer(served["a"][1], route="auto")) == "a-two"
    assert _in("b", lambda: _answer(served["b"][1], route="auto")) == "b-one"
    assert (_in("a", _benched), _in("b", _benched)) == ({"a-one": 429}, {})
