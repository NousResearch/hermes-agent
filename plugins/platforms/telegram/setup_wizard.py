"""``hermes setup`` / ``hermes gateway setup`` for Telegram: asks Telegram whether the pasted token works
before core's wizard saves it. Kept apart from adapter.py, which is over its size cap."""

import httpx

from agent.ssl_verify import platform_ssl_context
from gateway.config import Platform, load_gateway_config
from gateway.platforms.base import resolve_proxy_url
from hermes_cli import setup_platforms
from plugins.platforms.telegram.telegram_network import bot_api_urls, classic_proxy, proxy_target_hosts, telegram_verify

_TIMEOUT = httpx.Timeout(5.0)
_REJECTED = {401, 404}


def check_bot_token(token: str) -> setup_platforms.BotTokenCheck:
    """``getMe`` over the route the gateway will use (custom Bot API server, proxy, TLS setting).

    Sent through a bare transport: an httpx client logs every request URL, and this one holds the token.
    For the same reason a failure is reported by its type only."""
    try:
        platform = load_gateway_config().platforms.get(Platform.TELEGRAM)
        extra = platform.extra if platform else {}
        base_url = bot_api_urls(extra).get("base_url", "https://api.telegram.org/bot")
        url = base_url.replace("{token}", token) if "{token}" in base_url else base_url + token
        verify = telegram_verify(extra, platform_ssl_context())
        proxy = resolve_proxy_url("TELEGRAM_PROXY", target_hosts=proxy_target_hosts(extra.get("base_url")),
                                  configured=extra.get("proxy_url"))
        request = httpx.Request("GET", f"{url}/getMe", extensions={"timeout": _TIMEOUT.as_dict()})
        with httpx.HTTPTransport(verify=verify, proxy=classic_proxy(proxy, verify)) as transport:
            response = transport.handle_request(request)
            response.read()
        if response.status_code in _REJECTED:
            return setup_platforms.BotTokenCheck("rejected", detail=f"HTTP {response.status_code}")
        if response.status_code != 200:
            return setup_platforms.BotTokenCheck("unchecked", detail=f"HTTP {response.status_code}")
        bot = response.json()["result"]
        return setup_platforms.BotTokenCheck("ok", name=f"{bot['first_name']} (@{bot['username']})",
                                             reads_all_group_messages=bot.get("can_read_all_group_messages") is not False)
    except Exception as exc:  # health: allow BLE001 -- setup goes on whatever broke the check, and a traceback could quote the token URL
        return setup_platforms.BotTokenCheck("unchecked", detail=type(exc).__name__)


def interactive_setup() -> None:
    """Configure Telegram credentials and allowlist via the CLI setup wizard."""
    setup_platforms._setup_telegram(check_bot_token)
