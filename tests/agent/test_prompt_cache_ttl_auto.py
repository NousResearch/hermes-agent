"""``prompt_caching.cache_ttl: auto`` picks the Anthropic cache tier by who paces the session.

The 1h tier writes at 2x base (5m: 1.25x) and only pays off across >5-minute pauses, i.e.
for a person; machine-paced sessions (subagent, cron, oneshot, webhook, ...) never collect the
retention. ``auto`` resolves once per session in ``_init_prompt_cache_config``.
"""

from agent.prompt_caching import auto_cache_ttl_for_source


def test_auto_tier_follows_session_pace():
    assert auto_cache_ttl_for_source("cli") == "1h"
    assert auto_cache_ttl_for_source("telegram") == "1h"
    assert auto_cache_ttl_for_source(None) == "1h", "an unknown/blank source is a person until proven otherwise"
