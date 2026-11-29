"""Qwen Plus subscription provider profile (current Qwen CLI login, #156945)."""
from hermes_cli.auth_constants import QWEN_SUBSCRIPTION_BASE_URL
from providers import register_provider
from providers.base import ProviderProfile

qwen_subscription = ProviderProfile(
    name="qwen-subscription",
    aliases=("qwen-plus", "qwen-sub", "qwen-cli-subscription"),
    display_name="Qwen Plus (Qwen CLI login)",
    description="Qwen Plus subscription via the Qwen Code CLI login (auth.qwen.ai)",
    signup_url="https://chat.qwen.ai",
    base_url=QWEN_SUBSCRIPTION_BASE_URL,
    auth_type="oauth_external",
)

register_provider(qwen_subscription)
