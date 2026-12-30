"""Qwen Plus/Pro subscription provider profile (current Qwen CLI login, #156945)."""
import errno
import os
import stat
import threading
from contextlib import contextmanager

from hermes_cli.auth_constants import QWEN_SUBSCRIPTION_BASE_URL
from providers import register_provider
from providers.base import ProviderProfile

# Single-flight guard for the error-path refresh, mirroring the CLI's locked getAccessToken:
# concurrent 401s in one process serialize, so the second adopts the first's re-minted token
# instead of redeeming the rotating grant again and revoking the token its siblings hold.
_REFRESH_LOCK = threading.Lock()


@contextmanager
def _subscription_file_lock():
    """Inter-process lock beside the shared credentials file, mirroring the CLI's
    proper-lockfile ``getAccessToken``. Held in addition to ``_REFRESH_LOCK`` so separate
    Hermes processes sharing the rotating grant serialize their redemptions instead of
    double-redeeming and revoking each other's tokens. Acquired inside ``_REFRESH_LOCK``
    (a consistent lock order) and released on every path. POSIX uses ``fcntl.flock``;
    Windows uses ``msvcrt.locking`` so the footguns lane stays clean.
    """
    from hermes_cli.auth import _qwen_subscription_auth_path
    from hermes_cli.auth_constants import AuthError
    from hermes_dir_acl import make_user_dir
    lock_path = _qwen_subscription_auth_path().with_suffix(".lock")
    # 0700 dir / 0600 lock inode, like the credential writers: a signed-out refresh must not
    # leave ~/.qwen or the lock umask-readable. make_user_dir creates the dir 0700; the chmod
    # tightens one an older run left loose; the lock inode is created 0600 (no umask window).
    # A planted symlink at the lock path must not redirect the creation or its chmod.
    make_user_dir(lock_path.parent, mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt":  # windows-footgun: ok — POSIX branch
        os.chmod(lock_path.parent, 0o700)  # windows-footgun: ok — POSIX branch
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    try:
        fd = os.open(lock_path, flags, 0o600)
        if stat.S_ISLNK(os.lstat(lock_path).st_mode) or not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.ELOOP, "symlink", str(lock_path))
    except OSError as exc:
        if fd >= 0:
            os.close(fd)
        if exc.errno == errno.ELOOP:
            raise AuthError(
                f"Refusing symlinked Qwen Plus/Pro subscription lock file at {lock_path}. "
                "Remove the link and sign in again.",
                provider="qwen-subscription", code="qwen_subscription_lock_symlink") from exc
        raise
    with os.fdopen(fd, "a+b") as handle:
        if os.name != "nt":  # windows-footgun: ok — POSIX branch
            os.fchmod(handle.fileno(), 0o600)  # windows-footgun: ok — POSIX branch
        if os.name == "nt":  # pragma: no cover - Windows CI
            import msvcrt
            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":  # pragma: no cover - Windows CI
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# Verified against the live subscription endpoint (/compatible-mode/v1/models).
_SUBSCRIPTION_MODELS = ("qwen4-max", "qwen3.8-max", "qwen3.8-flash")


def _picker_catalog(force_refresh: bool):
    """The account's live ``/models`` catalog; the CLI's cached ids when the probe fails.

    None when signed out or nothing is cached: the generic profile path then serves
    ``fallback_models``. Credential lookup and token refresh stay with the auth module.

    The credential layer always resolves READ-ONLY — ``force_refresh=False`` and
    ``refresh_if_expiring=False``: a catalog open must not redeem the rotating grant, and the
    near-expiry refresh is a redemption like any other. Passing only the first flag left the
    skew window open, so a token inside the CLI's 30 s skew was re-minted by the most passive
    caller there is — ``hermes status`` lists authenticated providers through this hook, and
    the disk cache's SWR warmer calls it with ``force_refresh=True`` from a daemon thread.
    Either one rewrote ``~/.qwen/subscription_credentials.json`` and rotated the single-use
    grant out from under the Qwen Code CLI's own login (#68004).

    A near-expiry token is now used as-is: the probe either succeeds or degrades to the
    CLI-cached ids below. Refreshing stays where a live token is actually needed — the
    explicit picker gate (``get_qwen_subscription_auth_status``), the turn path
    (``runtime_provider``'s OAuth spec) and the 401 self-heal (``refresh_runtime_credentials``).
    Catalog freshness is handled upstream — ``cached_provider_model_ids`` bypasses the disk
    cache when ``force_refresh`` is set — so the flag never reaches the credential layer. With
    no refresh write on catalog fetches the credential fingerprint stays stable and the disk
    row serves.
    """
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth_qwen_subscription import (
        qwen_subscription_cached_models,
        resolve_qwen_subscription_runtime_credentials,
    )
    try:
        creds = resolve_qwen_subscription_runtime_credentials(
            force_refresh=False, refresh_if_expiring=False)
    except AuthError:
        return qwen_subscription_cached_models() or None
    import httpx
    try:
        resp = httpx.get(
            str(creds["base_url"]).rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {creds['api_key']}", "User-Agent": "HermesAgent/1.0"},
            timeout=8.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        entries = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(entries, list):
            # A 200 body of unexpected shape (error envelope, top-level list, null) is not a
            # catalog: honor the fallback contract instead of raising on iteration/.get.
            return qwen_subscription_cached_models() or None
        from hermes_cli.auth_qwen_subscription import _JS_TRIM_CHARS
        ids = [m["id"].strip(_JS_TRIM_CHARS) for m in entries
               if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"].strip(_JS_TRIM_CHARS)]
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        return qwen_subscription_cached_models() or None
    return ids or qwen_subscription_cached_models() or None


class QwenSubscriptionProfile(ProviderProfile):
    """Qwen Plus/Pro subscription — runtime credential self-heal on the error path."""

    def refresh_runtime_credentials(self, *, reason: str, rejected_token: str | None = None):
        """Renew the CLI subscription token on ``unauthorized`` (401), ``stale`` (a non-auth
        error read as a stale credential) or ``auxiliary_unauthorized``, the way the CLI's
        ``getAccessToken(signal, rejectedToken)`` does: under a single-flight lock, re-read the
        shared file and ADOPT a fresher token another request already minted; re-mint only when
        the file still holds the rejected token (or none). An unconditional force-refresh on every
        401 redeems the rotating grant each time and revokes the token concurrent requests hold —
        the rotation storm this guard avoids. None = the refresh failed; the caller surfaces the
        sign-in card.
        """
        from hermes_cli.auth_constants import AuthError
        from hermes_cli.auth_qwen_subscription import resolve_qwen_subscription_runtime_credentials
        rejected = str(rejected_token or "")
        try:
            with _REFRESH_LOCK, _subscription_file_lock():
                # Re-read the shared file; the resolver refreshes only when the token is near
                # expiry (the CLI's 30s skew), so a fresh file token is returned untouched.
                creds = resolve_qwen_subscription_runtime_credentials(force_refresh=False)
                token = str(creds.get("api_key") or "")
                if token and token != rejected:
                    # A fresher token already exists — another request/process refreshed, or the
                    # near-expiry refresh above minted one. Adopt it; do not re-mint.
                    return token, str(creds.get("base_url") or "") or None
                # The file still holds the rejected token: re-mint once.
                creds = resolve_qwen_subscription_runtime_credentials(force_refresh=True)
        except AuthError:
            return None
        token = str(creds.get("api_key") or "")
        if not token:
            return None
        return token, str(creds.get("base_url") or "") or None

    def is_stale_credential_error(self, *, status_code: int | None, message: str) -> bool:
        """The subscription endpoint can surface an expired bearer as the body code
        ``PROXY_TOKEN_EXPIRED`` wrapped in a non-401 status. Recognize that signature so
        the stale-credential self-heal engages (pure, no I/O). The literal-401 path stays
        with ``refresh_runtime_credentials``.
        """
        if status_code == 401:
            return False
        return "PROXY_TOKEN_EXPIRED" in str(message or "")

    def credential_refresh_notice(self, *, reason: str) -> str:
        return "Qwen Plus/Pro sign-in renewed from the Qwen CLI login. Retrying request..."

    def credential_refresh_retry_after(self, *, reason: str) -> float | None:
        """The recorded CLI-parity refresh cooldown: a 429 bars redemption until it passes. A pure
        read; the recovery path waits it out and retries rather than surfacing a sign-in failure."""
        from hermes_cli.auth_qwen_subscription import qwen_subscription_refresh_cooldown_seconds

        return qwen_subscription_refresh_cooldown_seconds()


qwen_subscription = QwenSubscriptionProfile(
    name="qwen-subscription",
    aliases=("qwen-plus", "qwen-pro", "qwen-sub", "qwen-cli-subscription"),
    display_name="Qwen Plus/Pro (Qwen CLI login)",
    description="Qwen Plus/Pro subscription via the Qwen Code CLI login (auth.qwen.ai)",
    signup_url="https://chat.qwen.ai",
    base_url=QWEN_SUBSCRIPTION_BASE_URL,
    auth_type="oauth_external",
    fallback_models=_SUBSCRIPTION_MODELS,
    static_models=_SUBSCRIPTION_MODELS,
    picker_catalog=_picker_catalog,
    catalog_credential_files=("~/.qwen/subscription_credentials.json",),
)

register_provider(qwen_subscription)
