"""A pooled provider reached as a background call's fallback rests the refused login and tries its next one (#1113).

Real ``call_llm`` / ``async_call_llm`` over provider plugins installed in the profile's home.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from hermes_constants import get_hermes_home

PLUGIN = '''
from types import SimpleNamespace as NS
from providers import register_provider
from providers.base import ProviderProfile

LIMITED, SENT = {}, []  # login -> HTTP status it is refused with; every login sent, in order


class Refused(Exception):
    def __init__(self, status):
        super().__init__("refused")
        self.status_code = status
        self.response = NS(status_code=status, headers={"retry-after": "3600"})


class Client:
    HERMES_SKIP_TRANSPORT_WRAP = True

    def __init__(self, login, base_url):
        self.api_key, self.base_url = "placeholder" if "hidden" in login else login, base_url
        def create(**_):
            SENT.append(login)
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
    limited, sent, renewable = LIMITED, SENT, set()  # renewable: a refresh makes this refused login good again

    def refresh_runtime_credentials(self, **_):
        if not SENT or SENT[-1] not in self.renewable:
            return False
        return LIMITED.pop(SENT[-1], None) is not None

    def create_client(self, *, api_key, base_url, **_):
        return Client(api_key, base_url)


for name in ("acme-first", "acme-pooled", "acme-last"):
    register_provider(Profile(name=name, base_url=f"https://{name}.invalid/v1", auth_type="api_key",
                              env_vars=(name.replace("-", "_").upper() + "_API_KEY",), default_aux_model="m"))
'''


def _install(logins: dict[str, tuple[str, ...]], *, chain: str = "task", pinned: str = ""):
    """Install the providers, their pooled *logins* and a fallback chain first -> pooled -> last; the plugin's profile."""
    from agent.auxiliary_client import _reset_aux_unhealthy_cache
    from agent.credential_pool import AUTH_TYPE_API_KEY, PooledCredential, load_pool
    from providers import get_provider_profile, refresh_bound_home

    home = get_hermes_home()
    plugin = home / "plugins" / "model-providers" / "acme"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: acme\nkind: model-provider\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(PLUGIN, encoding="utf-8")
    fallbacks = [{"provider": "acme-pooled", "model": "m", **({"api_key": pinned} if pinned else {})},
                 {"provider": "acme-last", "model": "m"}]
    config = ({"auxiliary": {"title_generation": {"provider": "acme-first", "model": "m", "fallback_chain": fallbacks}}}
              if chain == "task" else {"model": {"provider": "acme-first", "default": "m"}, "fallback_providers": fallbacks})
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    refresh_bound_home()
    _reset_aux_unhealthy_cache()
    for provider, keys in logins.items():
        pool = load_pool(provider)
        for index, key in enumerate(keys):
            pool.add_entry(PooledCredential(
                provider=provider, id=f"row{index}", label=key, auth_type=AUTH_TYPE_API_KEY, priority=index,
                source="manual", access_token=key, base_url=f"https://{provider}.invalid/v1"))
    return get_provider_profile("acme-pooled")


def _answer(use_async: bool) -> str:
    from agent.auxiliary_client import async_call_llm, call_llm

    request = {"task": "title_generation", "messages": [{"role": "user", "content": "name this chat"}]}
    response = asyncio.run(async_call_llm(**request)) if use_async else call_llm(**request)
    return response.choices[0].message.content


def _benched(provider: str = "acme-pooled") -> dict[str, object]:
    from agent.credential_pool import load_pool

    return {row.label: row.last_error_code for row in load_pool(provider).entries() if row.last_status}


@pytest.mark.parametrize("status", [429, 402, 401])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("chain, first_login", [("task", "login-first"), ("task", None), ("global", "login-first"), ("global", None)])
@pytest.mark.parametrize("one, two", [("login-one", "login-two"), ("hidden-login-one", "hidden-login-two")])
def test_a_refused_fallback_login_rests_and_the_next_one_answers(one, two, chain, first_login, use_async, status):
    """``first_login=None``: the first provider is signed out, so the fallback carries the call from the start."""
    plugin = _install({"acme-first": (first_login,) if first_login else (), "acme-pooled": (one, two),
                       "acme-last": ("login-last",)}, chain=chain)
    plugin.limited.update({"login-first": 402, one: status})

    assert _answer(use_async) == two
    assert _benched() == {one: status}
    assert [login for login in plugin.sent if login != "login-first"] == [one, two]  # each login once
    assert _answer(use_async) == two and plugin.sent.count(one) == 1  # it stays at rest for the next call


ONE, TWO, THREE, LAST = "login-one", "login-two", "login-three", "login-last"


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("first_login", ["login-first", None])
@pytest.mark.parametrize("logins, refused, extra, sent, rested", [
    ((ONE, TWO, THREE), {ONE: 429, TWO: 402, THREE: 429}, {}, [ONE, TWO, THREE, LAST], {ONE: 429, TWO: 402, THREE: 429}),
    ((ONE, TWO), {ONE: 402, TWO: 401}, {"renewable": TWO}, [ONE, TWO, TWO], {ONE: 402}),  # refreshed, not given up
    ((ONE, TWO), {ONE: 402}, {"pinned": ONE}, [ONE, LAST], {}),  # the entry names its key: no other account is used
    ((ONE,), {ONE: 402}, {}, [ONE, LAST], {}),  # a single login is not benched
], ids=["exhausted", "refreshed", "pinned", "single"])
def test_each_login_gets_one_turn_before_the_next_fallback(logins, refused, extra, sent, rested, first_login, use_async):
    plugin = _install({"acme-first": (first_login,) if first_login else (), "acme-pooled": logins, "acme-last": (LAST,)},
                      pinned=extra.get("pinned", ""))
    plugin.limited.update({"login-first": 402, **refused})
    plugin.renewable.add(extra.get("renewable"))

    assert _answer(use_async) == sent[-1]
    assert _benched() == rested
    assert list(dict.fromkeys(plugin.sent)) == [*(["login-first"] if first_login else []), *dict.fromkeys(sent)]
    if first_login:
        assert plugin.sent == ["login-first", *sent]
