"""The Slack once-per-thread rehydration key is shaped like the thread's session key.

Both follow the adapter's own ``thread_sessions_per_user``, which the runner seeds with the serving
profile's value. The session store's config is the launch profile's on a multi-profile gateway, so
reading it there keyed a secondary profile's rehydration check differently from its sessions.
"""

from types import SimpleNamespace

from gateway.config import GatewayConfig
from tests.gateway.test_slack_ignore_other_user_mentions import _redirect_cache, adapter

__all__ = ['_redirect_cache', 'adapter']  # imported pytest fixtures (``_redirect_cache`` is autouse)


def test_rehydration_key_follows_the_adapters_isolation_flag(adapter):  # health: allow F811 -- pytest injects the imported adapter fixture by parameter name
    adapter._session_store = SimpleNamespace(config=GatewayConfig(thread_sessions_per_user=False))
    adapter.config.extra["thread_sessions_per_user"] = True
    assert adapter._thread_rehydration_key("C1", "1.0", "U1", "T1") == "T1:C1:1.0:U1"


def test_without_a_seeded_flag_the_store_decides_as_before(adapter):  # health: allow F811 -- pytest injects the imported adapter fixture by parameter name
    adapter._session_store = SimpleNamespace(config=GatewayConfig(thread_sessions_per_user=True))
    adapter.config.extra.pop("thread_sessions_per_user", None)
    assert adapter._thread_rehydration_key("C1", "1.0", "U1", "T1") == "T1:C1:1.0:U1"
