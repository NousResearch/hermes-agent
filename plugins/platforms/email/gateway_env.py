"""Email env -> gateway config bridge (``PlatformEntry.env_overrides``)."""

from gateway.config import Platform
from gateway.platform_env import EnvCred, getenv, home_step

# Default (two-way) enable set. Send-only is an explicit opt-in; see ``_email_credentials``.
ENV_ENABLE_CREDENTIALS = ("EMAIL_ADDRESS", "EMAIL_PASSWORD", "EMAIL_IMAP_HOST", "EMAIL_SMTP_HOST")
_SMTP_CREDENTIALS = ("EMAIL_ADDRESS", "EMAIL_PASSWORD", "EMAIL_SMTP_HOST")


def is_email_send_only(extra: dict | None = None) -> bool:
    """True when Email is explicitly opted into outbound-only mode.

    ``EMAIL_MODE`` wins over ``platforms.email.mode``. Unset (or any value other
    than ``send_only`` / ``send-only``) keeps the default two-way IMAP+SMTP mode.
    A blank IMAP host is never treated as send-only.
    """
    extra = extra or {}
    raw = getenv("EMAIL_MODE") or extra.get("mode") or ""
    return str(raw).strip().lower().replace("-", "_") == "send_only"


def _email_credentials(config) -> None:
    """Enable Email from env, requiring IMAP unless send-only is explicit.

    ``imap_host`` is written only when ``EMAIL_IMAP_HOST`` is non-blank so a
    YAML-configured IMAP host is not overwritten with an empty env value.
    """
    existing = config.platforms.get(Platform.EMAIL)
    extra = existing.extra if existing is not None else {}
    send_only = is_email_send_only(extra)
    creds = _SMTP_CREDENTIALS if send_only else ENV_ENABLE_CREDENTIALS
    fixed = [("address", "EMAIL_ADDRESS"), ("smtp_host", "EMAIL_SMTP_HOST")]
    if getenv("EMAIL_IMAP_HOST").strip():
        fixed.append(("imap_host", "EMAIL_IMAP_HOST"))
    EnvCred(Platform.EMAIL, creds, fixed=tuple(fixed))(config)
    mode = getenv("EMAIL_MODE").strip()
    if mode and Platform.EMAIL in config.platforms:
        config.platforms[Platform.EMAIL].extra["mode"] = mode
    elif send_only and Platform.EMAIL in config.platforms:
        config.platforms[Platform.EMAIL].extra.setdefault("mode", extra.get("mode") or "send_only")


ENV_OVERRIDES = (
    _email_credentials,
    home_step(Platform.EMAIL, "EMAIL_HOME_ADDRESS"),
)

# Authorization env names (``PlatformEntry`` fields). Core reads them from this file when the
# live entry lacks them: a user plugin overriding this platform, safe mode, the plugin disabled.
AUTHZ = {
    "allowed_users_env": "EMAIL_ALLOWED_USERS",
    "allow_all_env": "EMAIL_ALLOW_ALL_USERS",
    "allowlist_suppresses_pairing": True,
}
