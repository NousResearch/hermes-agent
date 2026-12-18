"""Run a vault fill, or an automatic one-time-code entry, inside the selected backend's ``fill_context``
(a plugin backend's lock/snapshot/manager session).

Order, for every backend: the item's metadata is read and the page origin checked against it
(``_bound_page_origin``) BEFORE the context is entered, so a page on the wrong origin never opens a
backend's manager session or lock. Inside the context a backend with its own ``fill_context`` has the
item re-read, so the origins checked and the secret resolved come from one snapshot.

A plugin backend's failure arrives as ``PluginBackendError`` (fixed text, see
``agent/vault_backends/plugin.py``) and becomes a typed refusal; built-in backends behave as before.
"""
from urllib.parse import urlsplit
import json
from functools import wraps


def plugin_errors_as_refusal(fn):
    """A ``PluginBackendError`` raised anywhere in ``fn`` (metadata read, context enter/exit, resolve)
    becomes the ``backend_unavailable`` refusal."""
    @wraps(fn)
    def wrapped(*args, **kwargs):
        from agent.vault_backends.plugin import PluginBackendError

        try:
            return fn(*args, **kwargs)
        except PluginBackendError as exc:
            return json.dumps({"success": False, "error_type": "backend_unavailable", "error": str(exc)})
    return wrapped


def saved_origins(meta) -> list[str]:
    """The exact origins a vault item may be filled on (several for manager items)."""
    return list(meta.allowed_origins) or ([str(meta.origin)] if meta.origin else [])


# Shared suffixes a credential must never be widened across (a saved ``https://co.kr`` would otherwise
# cover every ``*.co.kr`` site). Not a full public-suffix list: saved origins are chosen by the user at
# save time, so this only guards obvious mistakes. Anything here stays exact-match only.
_SHARED_SUFFIXES = frozenset({
    "co.kr", "or.kr", "go.kr", "ne.kr", "re.kr", "ac.kr", "pe.kr",
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au", "co.jp", "ne.jp", "or.jp",
    "com.br", "com.cn", "com.tw", "com.hk", "com.sg", "co.in", "co.nz", "co.za", "com.mx",
    "github.io", "gitlab.io", "pages.dev", "vercel.app", "netlify.app", "herokuapp.com",
    "appspot.com", "web.app", "firebaseapp.com", "azurewebsites.net", "cloudfront.net",
    "blogspot.com", "workers.dev", "fly.dev", "onrender.com",
})


def _split_origin(origin: str):
    parts = urlsplit(origin)
    try:
        port = parts.port
    except ValueError:
        return None
    return (parts.scheme or "").lower(), (parts.hostname or "").lower(), port


def origin_allowed(page_origin: str, allowed: list[str], kind: str, *, subdomains: bool = True) -> bool:
    """Whether a secret saved for ``allowed`` may be filled on ``page_origin``.

    Exact origin match always qualifies. A login (password / one-time code) saved for a domain also
    fills on its subdomains -- a credential saved for ``https://hyundai.com`` fills on
    ``https://account.hyundai.com`` -- because sites routinely move sign-in to an ``account.``/``login.``
    host. The widening is deliberately narrow: https only, same port, the page host must end in
    ``"." + saved host`` (so ``evilhyundai.com`` and ``hyundai.com.evil.com`` never match), the saved host
    must be a multi-label DNS name (not an IP, not a bare TLD, not a shared hosting/public suffix), and
    only the parent->child direction is allowed. Cards and addresses stay exact-origin only, and so do
    password-manager items that carry their own website list (``subdomains=False``): the manager already
    says exactly where they belong.
    """
    if page_origin in allowed:
        return True
    if not subdomains or kind not in ("login", "otp"):
        return False
    page = _split_origin(page_origin)
    if page is None or page[0] != "https":
        return False
    for saved_origin in allowed:
        saved = _split_origin(saved_origin)
        if saved is None or saved[0] != "https" or saved[2] != page[2]:
            continue
        host = saved[1]
        if not host or host.startswith("[") or "." not in host or host.replace(".", "").isdigit():
            continue
        if host in _SHARED_SUFFIXES:
            continue
        if page[1].endswith("." + host):
            return True
    return False


def snapshot_refusal(backend, handle, meta, page_origin):
    """Inside ``fill_context``: ``None`` when the item still binds ``page_origin``, else the refusal.
    Only a backend with its own context is re-read (the built-in managers' metadata read is a full
    listing, and their default context freezes nothing)."""
    from agent.vault_backends.base import LoginBackend

    if type(backend).fill_context is LoginBackend.fill_context:
        return None
    fresh = backend.get_meta(handle)
    if fresh is not None and fresh.kind == meta.kind and origin_allowed(page_origin, saved_origins(fresh), fresh.kind,
                          subdomains=not fresh.allowed_origins):
        return None
    return {"success": False, "error_type": "origin_mismatch",
            "error": (f"Refused: the saved item changed before the fill and no longer binds {page_origin}. "
                      "Nothing was resolved or written.")}


def write_backend_code(backend, handle, meta, origin, write):
    """Mint the backend's one-time code for ``handle`` and ``write`` it, both inside ``fill_context``, as a
    password fill is. The caller has already checked ``origin`` against ``meta``. ``None`` when the backend
    has no code (or failed to give one): the caller asks the user."""
    from agent.vault_backends.plugin import PluginBackendError

    written = None
    try:
        with backend.fill_context():
            refusal = snapshot_refusal(backend, handle, meta, origin)
            if refusal is not None:
                return json.dumps(refusal)
            try:
                code = backend.resolve_otp(handle)
            except Exception:  # health: allow BLE001 -- no automatic code; the user is asked instead
                code = None
            if code:
                written = write(code)
    except PluginBackendError:  # the plugin's context failed to open or close; a code already written stands
        pass
    return written
