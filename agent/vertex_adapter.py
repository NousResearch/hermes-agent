"""Vertex AI (Google Cloud) auth + base-URL resolution for its OpenAI-compatible endpoint.

Requires ``google-auth`` (lazy-installed). Secrets: GOOGLE_APPLICATION_CREDENTIALS /
VERTEX_CREDENTIALS_PATH (SA JSON path; the latter wins), VERTEX_PROJECT_ID,
VERTEX_REGION. project_id/region may also live in config.yaml ``vertex:``;
env wins over config.
"""

import hashlib
import json
import logging
import os
import threading
import time
from concurrent.futures import Future
from datetime import UTC
from typing import Any, Optional, Tuple

from agent.credential_source import VERTEX_OAUTH, tag_credential_source
from agent.secret_scope import get_secret as _get_secret, is_multiplex_active

try:
    import google.auth
    import google.auth.transport.requests
    from google.oauth2 import service_account
except ImportError:
    google = None  # type: ignore[assignment]


def _ensure_google_auth() -> bool:
    """Bind ``google.auth`` on first use, installing the [vertex] extra through PM if needed.

    The extra left [all] under the lazy-install policy (2026-05-12) so a plain ``hermes-agent``
    install still reaches Vertex after selecting a Gemini model. This runs at the first
    credential request, never at import: an import-time sync would rebuild the dependency
    environment of whatever process happens to import this module.
    """
    global google, service_account
    if google is not None:
        return True
    try:
        from pm import ensure_import
        ensure_import("vertex")
        import google.auth as _auth
        import google.auth.transport.requests
        from google.oauth2 import service_account as _service_account
    except Exception as exc:
        logger.warning("google-auth package not installed (%s). Cannot use Vertex AI.", exc)
        return False
    import google as _google
    google, service_account = _google, _service_account
    return True

logger = logging.getLogger(__name__)

DEFAULT_REGION = "global"
_CLOUD_PLATFORM_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

_creds_cache: dict = {}
# Cache key -> the exchange now running for it. Callers that arrive meanwhile share its result, good or bad.
_exchanges: dict[tuple[Any, ...], Future] = {}
_exchanges_lock = threading.Lock()


def _vertex_config() -> dict:
    """Return the ``vertex:`` section of config.yaml, or {} on any failure."""
    try:
        from hermes_cli.config import load_config

        section = load_config().get("vertex")
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


def _env_or_config(env_var: str, config_key: str) -> str:
    """Setting precedence: env/secret > config.yaml; "" when neither is set."""
    return (_get_secret(env_var) or "").strip() or str(_vertex_config().get(config_key) or "").strip()


def _resolve_region(explicit: Optional[str] = None) -> str:
    """Region precedence: explicit arg > VERTEX_REGION env > config.yaml > default."""
    return explicit or _env_or_config("VERTEX_REGION", "region") or DEFAULT_REGION


def _resolve_project_override() -> Optional[str]:
    """Project-ID override (VERTEX_PROJECT_ID env > config.yaml), or None to use the creds' embedded project_id."""
    return _env_or_config("VERTEX_PROJECT_ID", "project_id") or None


def _resolve_credentials_path(explicit: Optional[str]) -> Optional[str]:
    if explicit and os.path.exists(explicit):
        return explicit
    # get_secret, not os.environ: under a multiplex gateway os.environ reflects whichever
    # .env loaded at boot, and a raw read could mint (and bill) another profile's SA tokens.
    for env_var in ("VERTEX_CREDENTIALS_PATH", "GOOGLE_APPLICATION_CREDENTIALS"):
        path = _get_secret(env_var)
        if path and os.path.exists(path):
            return path
    return None


def _sa_snapshot(resolved_path: Optional[str]) -> tuple[Optional[bytes], tuple[Any, ...]]:
    """Resolve (bytes-or-None, cache key) for one credential attempt.

    - No path (ADC): (None, ("__adc__",)) sentinel key.
    - Readable file: (bytes, (path, sha256)).
    - Unreadable file: (None, (path,)) — the caller falls back to the SDK's own file read.

    The key fingerprints file CONTENT, not stat metadata (a metadata-preserving
    atomic replacement can swap the private key under an identical stat signature,
    and this cache guards an identity). Returning the bytes lets the caller build
    credentials from the SAME snapshot the key was computed from (no stat->read TOCTOU).
    """
    if not resolved_path:
        return None, ("__adc__",)
    try:
        with open(resolved_path, "rb") as fh:
            raw = fh.read()
    except OSError:
        return None, (resolved_path,)
    return raw, (resolved_path, hashlib.sha256(raw).hexdigest())


def _load_credentials(resolved_path: Optional[str], sa_raw: Optional[bytes]) -> Optional[tuple[Any, Optional[str]]]:
    """Build (credentials, project_id) for a cache miss; None when ADC must be refused."""
    if resolved_path:
        if sa_raw is not None:
            creds = service_account.Credentials.from_service_account_info(json.loads(sa_raw), scopes=_CLOUD_PLATFORM_SCOPES)
        else:
            # Unreadable at key time: let the SDK try the file directly.
            creds = service_account.Credentials.from_service_account_file(resolved_path, scopes=_CLOUD_PLATFORM_SCOPES)
        return creds, creds.project_id
    # google.auth.default() reads GOOGLE_APPLICATION_CREDENTIALS from os.environ (set by whichever
    # profile loaded first); this profile doesn't define it, so refuse a stranger's identity.
    if is_multiplex_active() and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        logger.warning(
            "Vertex ADC skipped for this profile: GOOGLE_APPLICATION_CREDENTIALS is set in the process environment "
            "(from another profile's .env) but not in this profile's own config. Set VERTEX_CREDENTIALS_PATH in this "
            "profile's .env instead of relying on ADC."
        )
        return None
    return google.auth.default(scopes=_CLOUD_PLATFORM_SCOPES)


def _needs_refresh(creds) -> bool:
    """No token, expired, or within 5 minutes of expiry (google-auth's expiry is UTC without a tzinfo)."""
    expiry = getattr(creds, "expiry", None)
    if expiry is not None and expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=UTC)
    return (
        not getattr(creds, "token", None)
        or getattr(creds, "expired", False)
        or (expiry is not None and (expiry.timestamp() - time.time()) < 300)
    )


def _cached_credentials(resolved_path: Optional[str], sa_raw: Optional[bytes], cache_key: tuple[Any, ...]):
    """(credentials, project_id) from the per-content cache, loading on a miss; None when refused."""
    cached = _creds_cache.get(cache_key)
    if cached is None:
        cached = _load_credentials(resolved_path, sa_raw)
        if cached is None:
            return None
        cached = _creds_cache.setdefault(cache_key, cached)
        # A rotation leaves the old signature's entry behind; keep at most
        # one Credentials per file so stale identities can't be reused.
        for k in [k for k in list(_creds_cache) if k != cache_key and k[0] == cache_key[0]]:
            _creds_cache.pop(k, None)
    return cached


def _exchange_token(
    resolved_path: Optional[str], sa_raw: Optional[bytes], cache_key: tuple[Any, ...]
) -> Optional[tuple[str, Optional[str]]]:
    """(token, project_id), refreshed when due; None when ADC is refused. Raises when Google can't be reached."""
    cached = _cached_credentials(resolved_path, sa_raw, cache_key)
    if cached is None:
        return None
    creds, project_id = cached
    try:
        if _needs_refresh(creds):
            creds.refresh(google.auth.transport.requests.Request())
    except Exception:
        _creds_cache.pop(cache_key, None)  # load them again next time: the login may be repaired by then
        raise
    return creds.token, project_id


def _share_exchange(
    resolved_path: Optional[str], sa_raw: Optional[bytes], cache_key: tuple[Any, ...]
) -> Optional[tuple[str, Optional[str]]]:
    """``_exchange_token``, run once for callers that overlap; a failure is raised in each of them."""
    with _exchanges_lock:
        exchange = _exchanges.get(cache_key)
        ours = exchange is None
        if exchange is None:
            exchange = _exchanges[cache_key] = Future()
    if ours:
        try:
            try:
                exchanged = _exchange_token(resolved_path, sa_raw, cache_key)
            finally:  # before the result is out: whoever comes after it starts their own
                with _exchanges_lock:
                    del _exchanges[cache_key]
            exchange.set_result(exchanged)
        except Exception as exc:  # health: allow BLE001 -- not swallowed: result() below raises it in every caller
            exchange.set_exception(exc)
        except BaseException:  # an interrupt is meant for this thread; the others see a failed exchange
            exchange.cancel()
            raise
    return exchange.result()


def get_vertex_credentials(credentials_path: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
    """Return (fresh access_token, project_id) or (None, None); Credentials cached per file content."""
    if not _ensure_google_auth():
        return None, None

    resolved_path = _resolve_credentials_path(credentials_path)
    # One read serves both the cache key and credential construction (creds always match the fingerprint).
    sa_raw, cache_key = _sa_snapshot(resolved_path)
    try:
        exchanged = _share_exchange(resolved_path, sa_raw, cache_key)
        if exchanged is None:
            return None, None
        token, project_id = exchanged
        return token, _resolve_project_override() or project_id
    except Exception as e:
        logger.error(f"Failed to resolve Vertex AI credentials: {e}")

    # If ADC failed (e.g. expired refresh token), try the SA file before giving
    # up — it may have been added after startup. Keyed on this attempt being ADC.
    sa_path = None if resolved_path else _resolve_credentials_path(credentials_path)
    if sa_path:
        logger.info("ADC failed, retrying with service account: %s", sa_path)
        return get_vertex_credentials(sa_path)
    return None, None


def build_vertex_base_url(project_id: str, region: str = DEFAULT_REGION) -> str:
    """OpenAI-compatible Vertex base URL; ``global`` uses the bare host (Gemini 3.x preview is global-only)."""
    host = "aiplatform.googleapis.com" if region == "global" else f"{region}-aiplatform.googleapis.com"
    return f"https://{host}/v1beta1/projects/{project_id}/locations/{region}/endpoints/openapi"


def get_vertex_config(
    credentials_path: Optional[str] = None, region: Optional[str] = None
) -> tuple[Optional[str], Optional[str]]:
    """Resolve (access_token, base_url) for Vertex AI, or (None, None) on failure."""
    token, project_id = get_vertex_credentials(credentials_path)
    if not token or not project_id:
        return None, None
    return token, build_vertex_base_url(project_id, _resolve_region(region))


def get_vertex_base_url(credentials_path: Optional[str] = None, region: Optional[str] = None) -> Optional[str]:
    """The Vertex base_url WITHOUT minting a token (no OAuth exchange), or None when the credentials
    cannot be loaded or no project resolves. For processes that route but never send — the
    gateway-backed CLI, whose gateway session mints its own token for the turn."""
    if not _ensure_google_auth():
        return None
    resolved_path = _resolve_credentials_path(credentials_path)
    sa_raw, cache_key = _sa_snapshot(resolved_path)
    try:
        cached = _cached_credentials(resolved_path, sa_raw, cache_key)
    except Exception:  # health: allow BLE001 -- same boundary as get_vertex_credentials: unloadable credentials are main's AuthError copy
        logger.debug("Vertex AI credentials could not be loaded", exc_info=True)
        _creds_cache.pop(cache_key, None)
        return None
    project_id = _resolve_project_override() or (cached[1] if cached else None)
    return build_vertex_base_url(project_id, _resolve_region(region)) if cached and project_id else None


def vertex_access_token() -> str:
    """Callable API key: a fresh Vertex token, minted on first use and reused until near expiry.
    One stable object, so a credential re-resolution never reads as a key change."""
    token, _project_id = get_vertex_credentials()
    if not token:
        raise RuntimeError("Vertex AI OAuth token could not be minted (see the Vertex credential settings)")
    return token


tag_credential_source(vertex_access_token, VERTEX_OAUTH)


def _adc_well_known_path() -> str:
    """Path gcloud writes for `auth application-default login`.

    Mirrors ``google.auth._cloud_sdk.get_config_path()`` deliberately, branch
    for branch, rather than approximating it. The whole purpose of this
    function is to predict whether ``google.auth.default()`` will find a
    credential, so any divergence in the path is a wrong answer:

    * ``CLOUDSDK_CONFIG`` relocates gcloud's entire config directory and wins
      over everything on every platform. CI images and managed devcontainers
      set it routinely, so ignoring it means missing the file that is actually
      there.
    * POSIX: ``~/.config/gcloud``.
    * Windows: ``%APPDATA%\\gcloud``, falling back to ``%SystemDrive%\\gcloud``
      (default ``C:``) when APPDATA is unset — google-auth covers that case,
      and building a bare relative ``gcloud\\…`` instead would silently probe
      the wrong place.

    Not imported from google-auth on purpose: this module's callers require no
    google-auth import (see :func:`has_vertex_credentials`).
    """
    filename = "application_default_credentials.json"

    explicit = os.environ.get("CLOUDSDK_CONFIG")
    if explicit:
        return os.path.join(explicit, filename)

    if os.name != "nt":
        return os.path.join(os.path.expanduser("~"), ".config", "gcloud", filename)

    appdata = os.environ.get("APPDATA")
    if appdata:
        return os.path.join(appdata, "gcloud", filename)
    drive = os.environ.get("SystemDrive", "C:")
    return os.path.join(drive, "\\", "gcloud", filename)


def _on_gce() -> bool:
    """True when this host looks like GCE/GKE, without touching the network.

    On GCE the DMI product name is "Google Compute Engine". Reading it is a
    single small file read, so this keeps the no-network promise that
    :func:`has_vertex_credentials` makes to startup paths — a metadata-server
    ping would not.

    Substring rather than exact match, deliberately. The two failure directions
    are not symmetric: too strict silently restores the very bug this function
    exists to fix (credentials reported absent on a host that has them), while
    too loose merely lets `google.auth.default()` fail later with a clear
    message. Given that asymmetry, tolerating an unexpected suffix is the safer
    default.
    """
    try:
        with open("/sys/class/dmi/id/product_name", "r", encoding="utf-8") as fh:
            return "Google Compute Engine" in fh.read()
    except Exception:
        return False


def has_adc_available() -> bool:
    """True when Application Default Credentials are plausibly resolvable.

    Deliberately a cheap heuristic rather than a real ADC resolution: the
    caller is a startup/display path, and `google.auth.default()` both imports
    google-auth and can hit the metadata server.

    Two signals, either sufficient:

    * the well-known ADC file that `gcloud auth application-default login`
      writes, and
    * running on GCE/GKE, where the metadata server *is* the credential and no
      file exists at all.

    Known and intended behaviour change: a workstation carrying a leftover
    `gcloud auth application-default login` file now reports Vertex credentials
    as present even with no project configured, so provider auto-detection can
    surface Vertex where it previously stayed hidden. That is accepted rather
    than special-cased. Bare ADC on a workstation is a supported google-auth
    setup, and the consequence is bounded: this gate makes Vertex *offerable*,
    it does not select it or spend anything, and a stale ADC file surfaces as a
    normal auth error on first use rather than as silent misbehaviour. The
    reverse bias — accepting ADC only on GCE — would keep the picker tidy at
    the cost of ignoring a real credential, which is the class of bug this
    function is being fixed for.
    """
    if os.path.exists(_adc_well_known_path()):
        return True
    return _on_gce()


def has_vertex_credentials() -> bool:
    """Fast check (no network): a resolvable SA JSON path, an explicit project ID (implies ADC), or
    plausibly-available ADC itself.

    The ADC branch is what makes GCE/GKE work: there the credential is the metadata server, so there is
    no JSON file to find and no reason to restate a project ID. Without it ``resolve_provider_client(
    "vertex")`` returns ``(None, None)`` and every auxiliary task is silently disabled while the main
    conversation path, which resolves credentials properly, keeps working."""
    return bool(_resolve_credentials_path(None) or _resolve_project_override() or has_adc_available())


def has_explicit_vertex_config() -> bool:
    """True only when the user deliberately pointed Hermes at Vertex.

    Stricter than :func:`has_vertex_credentials`: an ambient ``GOOGLE_APPLICATION_CREDENTIALS``
    must NOT gate the model picker open (unknowing spend). Only Hermes-scoped signals count.
    """
    if _resolve_project_override():
        return True
    sa_path = _get_secret("VERTEX_CREDENTIALS_PATH")
    return bool(sa_path and os.path.isfile(sa_path) and os.access(sa_path, os.R_OK))
