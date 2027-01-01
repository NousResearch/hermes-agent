"""Tests for the Vertex AI adapter (agent/vertex_adapter.py).

Vertex uses OAuth2 (short-lived access tokens from a service-account JSON or
ADC), NOT a static API key. These tests mock google-auth entirely — no network
calls — and cover token minting, the config.yaml→env precedence bridge, the
global vs regional base-URL shapes, and the ADC→service-account fallback.
"""

from __future__ import annotations

import importlib
import sys
import threading
import time
import types
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest


def _google_expiry(seconds):
    return datetime.now(UTC).replace(tzinfo=None) + timedelta(seconds=seconds)


def _install_fake_google_auth(monkeypatch, *, adc_ok=True, adc_project="adc-project",
                              sa_project="sa-project", token="ya29.FAKE"):
    """Register a fake google-auth tree in sys.modules and return the module set."""
    ga = types.ModuleType("google.auth")
    gt = types.ModuleType("google.auth.transport")
    gtr = types.ModuleType("google.auth.transport.requests")
    go = types.ModuleType("google.oauth2")
    gsa = types.ModuleType("google.oauth2.service_account")
    gp = types.ModuleType("google")

    gtr.Request = type("Request", (), {})

    class _Creds:
        def __init__(self):
            self.token = None
            self.expiry = None
            self.expired = False

        def refresh(self, req):
            self.token = token

    def _default(scopes=None):
        if not adc_ok:
            raise RuntimeError("Could not automatically determine credentials")
        return _Creds(), adc_project

    ga.default = _default
    ga.transport = gt
    gt.requests = gtr

    class _SA:
        @staticmethod
        def from_service_account_file(path, scopes=None):
            c = _Creds()
            c.project_id = sa_project
            return c

        @staticmethod
        def from_service_account_info(info, scopes=None):
            c = _Creds()
            c.project_id = sa_project
            return c

    gsa.Credentials = _SA
    go.service_account = gsa
    gp.auth = ga
    gp.oauth2 = go

    for name, mod in [
        ("google", gp), ("google.auth", ga), ("google.auth.transport", gt),
        ("google.auth.transport.requests", gtr), ("google.oauth2", go),
        ("google.oauth2.service_account", gsa),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    return gp


@pytest.fixture
def vertex_adapter(monkeypatch):
    """Fresh vertex_adapter with a fake google-auth and clean caches/env."""
    for var in ("VERTEX_CREDENTIALS_PATH", "GOOGLE_APPLICATION_CREDENTIALS",
                "VERTEX_PROJECT_ID", "VERTEX_REGION", "GOOGLE_CLOUD_PROJECT"):
        monkeypatch.delenv(var, raising=False)
    _install_fake_google_auth(monkeypatch)
    import agent.vertex_adapter as va
    va = importlib.reload(va)
    va._creds_cache.clear()
    # Neutralize config.yaml by default; individual tests re-patch _vertex_config.
    monkeypatch.setattr(va, "_vertex_config", dict)
    return va












def test_has_vertex_credentials_via_config_project(vertex_adapter, monkeypatch):
    monkeypatch.setattr(vertex_adapter, "_vertex_config", lambda: {"project_id": "p"})
    assert vertex_adapter.has_vertex_credentials() is True


def test_has_vertex_credentials_false_when_nothing_set(vertex_adapter, monkeypatch):
    # ADC is stubbed out explicitly rather than left to the host: the ADC
    # branch below is exactly what makes this environment-sensitive, so the
    # "nothing set" case has to state that ADC is absent to mean anything.
    monkeypatch.setattr(vertex_adapter, "has_adc_available", lambda: False)
    assert vertex_adapter.has_vertex_credentials() is False


def test_has_vertex_credentials_via_adc_without_project(vertex_adapter, monkeypatch):
    """ADC alone is sufficient — no SA file, no project override.

    This is the GCE/GKE shape: the metadata server is the credential, so there
    is no JSON path to discover and the project comes from
    ``google.auth.default()``. Before this branch existed, such a host reported
    no credentials and silently lost every auxiliary task.
    """
    monkeypatch.setattr(vertex_adapter, "_vertex_config", lambda: {})
    monkeypatch.setattr(vertex_adapter, "has_adc_available", lambda: True)
    assert vertex_adapter.has_vertex_credentials() is True


def test_has_adc_available_via_gce_signal(vertex_adapter, monkeypatch):
    # Named for what it actually asserts: `_on_gce` is stubbed here, so this
    # covers the GCE *branch*, not the no-network property. That property is
    # covered by test_on_gce_reads_dmi_product_name below.
    monkeypatch.setattr(vertex_adapter.os.path, "exists", lambda _p: False)
    monkeypatch.setattr(vertex_adapter, "_on_gce", lambda: True)
    assert vertex_adapter.has_adc_available() is True


def test_adc_path_honours_cloudsdk_config(vertex_adapter, monkeypatch):
    """CLOUDSDK_CONFIG relocates gcloud's config dir and must win.

    Mirrors google.auth._cloud_sdk.get_config_path(), which checks this first
    on every platform. CI images and devcontainers set it routinely, so missing
    it means probing a path where the credential is not.
    """
    monkeypatch.setenv("CLOUDSDK_CONFIG", "/custom/gcloud/root")
    assert vertex_adapter._adc_well_known_path() == (
        "/custom/gcloud/root/application_default_credentials.json"
    )


def test_adc_path_posix_default(vertex_adapter, monkeypatch):
    monkeypatch.delenv("CLOUDSDK_CONFIG", raising=False)
    monkeypatch.setattr(vertex_adapter.os, "name", "posix")
    monkeypatch.setattr(vertex_adapter.os.path, "expanduser", lambda _p: "/home/u")
    assert vertex_adapter._adc_well_known_path() == (
        "/home/u/.config/gcloud/application_default_credentials.json"
    )


def test_adc_path_windows_uses_appdata(vertex_adapter, monkeypatch):
    monkeypatch.delenv("CLOUDSDK_CONFIG", raising=False)
    monkeypatch.setattr(vertex_adapter.os, "name", "nt")
    monkeypatch.setenv("APPDATA", "C:\\Users\\u\\AppData\\Roaming")
    assert vertex_adapter._adc_well_known_path().endswith(
        "application_default_credentials.json"
    )
    assert "gcloud" in vertex_adapter._adc_well_known_path()


def test_adc_path_windows_falls_back_to_system_drive(vertex_adapter, monkeypatch):
    """google-auth covers APPDATA being unset; so must we.

    Without this branch the path would be built from an empty base, silently
    probing a bare relative `gcloud/...` instead of the real location.
    """
    monkeypatch.delenv("CLOUDSDK_CONFIG", raising=False)
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setattr(vertex_adapter.os, "name", "nt")
    monkeypatch.setenv("SystemDrive", "D:")
    path = vertex_adapter._adc_well_known_path()
    assert path.startswith("D:")
    assert "gcloud" in path


def test_has_adc_available_detects_well_known_file(vertex_adapter, monkeypatch):
    target = vertex_adapter._adc_well_known_path()
    monkeypatch.setattr(vertex_adapter.os.path, "exists", lambda p: p == target)
    monkeypatch.setattr(vertex_adapter, "_on_gce", lambda: False)
    assert vertex_adapter.has_adc_available() is True


def test_has_adc_available_false_when_neither(vertex_adapter, monkeypatch):
    monkeypatch.setattr(vertex_adapter.os.path, "exists", lambda _p: False)
    monkeypatch.setattr(vertex_adapter, "_on_gce", lambda: False)
    assert vertex_adapter.has_adc_available() is False


def test_on_gce_reads_dmi_product_name(vertex_adapter, monkeypatch, tmp_path):
    """`_on_gce` must not make a network call — it reads DMI."""
    import builtins

    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if path == "/sys/class/dmi/id/product_name":
            dmi = tmp_path / "product_name"
            dmi.write_text("Google Compute Engine\n", encoding="utf-8")
            return real_open(dmi, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    assert vertex_adapter._on_gce() is True


def test_on_gce_false_when_dmi_missing(vertex_adapter, monkeypatch):
    import builtins

    def boom(path, *args, **kwargs):
        raise FileNotFoundError(path)

    monkeypatch.setattr(builtins, "open", boom)
    assert vertex_adapter._on_gce() is False




def test_multiplex_scope_takes_precedence_over_raw_environ(vertex_adapter, monkeypatch):
    """In a multiplex gateway, a profile's own secret scope must win over a
    stale value in process os.environ left behind by another profile's
    dotenv load at boot — otherwise Profile B's turn could resolve Profile
    A's Vertex project (or worse, its credentials file path)."""
    from agent import secret_scope

    monkeypatch.setenv("VERTEX_PROJECT_ID", "other-profile-project")

    secret_scope.set_multiplex_active(True)
    token = secret_scope.set_secret_scope({"VERTEX_PROJECT_ID": "this-profile-project"})
    try:
        assert vertex_adapter._resolve_project_override() == "this-profile-project"
    finally:
        secret_scope.reset_secret_scope(token)
        secret_scope.set_multiplex_active(False)


def test_multiplex_unscoped_read_fails_closed(vertex_adapter, monkeypatch):
    """A credential read with no profile scope installed while multiplexing
    is active must raise rather than silently fall back to (possibly another
    profile's) raw os.environ value."""
    from agent import secret_scope

    monkeypatch.setenv("VERTEX_PROJECT_ID", "leaked-project")
    secret_scope.set_multiplex_active(True)
    try:
        with pytest.raises(secret_scope.UnscopedSecretError):
            vertex_adapter._resolve_project_override()
    finally:
        secret_scope.set_multiplex_active(False)


def test_adc_refuses_foreign_profile_google_application_credentials(
    vertex_adapter, monkeypatch, tmp_path
):
    """When this profile's scope defines no Vertex credentials, but os.environ
    still carries a *different* profile's GOOGLE_APPLICATION_CREDENTIALS (left
    there by python-dotenv at gateway boot), ADC must not silently mint a
    token under that foreign service account."""
    from agent import secret_scope

    sa_file = tmp_path / "other_profile_sa.json"
    sa_file.write_text('{"project_id": "other-profile"}')
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(sa_file))

    secret_scope.set_multiplex_active(True)
    token = secret_scope.set_secret_scope({})  # this profile defines nothing
    try:
        assert vertex_adapter.get_vertex_credentials() == (None, None)
    finally:
        secret_scope.reset_secret_scope(token)
        secret_scope.set_multiplex_active(False)






# --- Pattern D: credential-file rotation invalidates the cache ---


def test_sa_file_rotation_invalidates_creds_cache(vertex_adapter, monkeypatch, tmp_path):
    """Rotating the service-account file on disk must be picked up on the
    next call — the pre-signature cache served tokens minted from the OLD
    identity for the life of the process (Pattern D: stale cache after an
    out-of-band change)."""
    import os as _os

    sa_file = tmp_path / "sa.json"
    sa_file.write_text('{"project_id": "first-identity"}')
    monkeypatch.setattr(
        vertex_adapter, "_resolve_credentials_path", lambda explicit=None: str(sa_file)
    )

    token1, _project1 = vertex_adapter.get_vertex_credentials()
    assert token1 == "ya29.FAKE"
    assert len(vertex_adapter._creds_cache) == 1

    # Same file untouched: cache hit (same Credentials object).
    (key1,) = vertex_adapter._creds_cache
    creds_obj_1 = vertex_adapter._creds_cache[key1][0]
    vertex_adapter.get_vertex_credentials()
    (key1b,) = vertex_adapter._creds_cache
    assert key1b == key1
    assert vertex_adapter._creds_cache[key1b][0] is creds_obj_1

    # Rotate: rewrite the file with different content and a bumped mtime.
    sa_file.write_text('{"project_id": "second-identity", "rotated": true}')
    st = _os.stat(sa_file)
    _os.utime(sa_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    vertex_adapter.get_vertex_credentials()
    # New signature key replaced the old entry — not appended beside it.
    (key2,) = vertex_adapter._creds_cache
    assert key2 != key1
    assert vertex_adapter._creds_cache[key2][0] is not creds_obj_1






def test_adc_failure_retries_with_late_added_sa_file(vertex_adapter, monkeypatch, tmp_path):
    """ADC failure must fall back to a service-account file that appeared
    after startup. The signature-keyed cache turned keys into tuples and the
    old `cache_key == "__adc__"` string comparison silently disabled this
    retry (caught in review); the guard is now `not resolved_path`."""
    sa_file = tmp_path / "late_sa.json"
    sa_file.write_text('{"project_id": "late-identity"}')

    calls = {"n": 0}

    def _resolve(explicit=None):
        # First resolution (entry): nothing configured -> ADC attempt.
        # Second resolution (retry after ADC failure): the file has appeared.
        calls["n"] += 1
        return None if calls["n"] == 1 else str(sa_file)

    monkeypatch.setattr(vertex_adapter, "_resolve_credentials_path", _resolve)
    # Make the ADC attempt itself raise.
    monkeypatch.setattr(
        vertex_adapter.google.auth, "default",
        lambda scopes=None: (_ for _ in ()).throw(RuntimeError("ADC expired")),
    )

    token, project = vertex_adapter.get_vertex_credentials()
    assert token == "ya29.FAKE"
    assert project == "sa-project"
    assert calls["n"] >= 2


def test_metadata_preserving_rotation_invalidates_creds_cache(vertex_adapter, monkeypatch, tmp_path):
    """Atomic replacement that keeps SIZE and MTIME identical (deployment
    tools that restore metadata; equal-length JSON) must still be picked up.
    Review finding on #97701: a (path, mtime_ns, size) stat signature keyed
    the cache, so this replacement served the old private key; the key is
    now a content digest."""
    import os as _os

    sa_file = tmp_path / "sa.json"
    sa_file.write_text('{"project_id": "AAAA-identity"}')
    monkeypatch.setattr(
        vertex_adapter, "_resolve_credentials_path", lambda explicit=None: str(sa_file)
    )

    vertex_adapter.get_vertex_credentials()
    (key1,) = vertex_adapter._creds_cache
    creds_obj_1 = vertex_adapter._creds_cache[key1][0]

    # Same-length content, mtime restored, atomic replace.
    st = _os.stat(sa_file)
    new = tmp_path / "sa.json.new"
    new.write_text('{"project_id": "BBBB-identity"}')  # equal length
    _os.utime(new, ns=(st.st_atime_ns, st.st_mtime_ns))
    _os.replace(new, sa_file)
    st2 = _os.stat(sa_file)
    assert st2.st_size == st.st_size and st2.st_mtime_ns == st.st_mtime_ns

    vertex_adapter.get_vertex_credentials()
    (key2,) = vertex_adapter._creds_cache
    assert key2 != key1, "content change must produce a new cache key"
    assert vertex_adapter._creds_cache[key2][0] is not creds_obj_1


@pytest.fixture
def joined(vertex_adapter, monkeypatch):
    """Released once for each caller that waits for another caller's exchange."""
    waiting = threading.Semaphore(0)

    class Exchange(Future):
        def result(self, timeout=None):
            if not self.done():
                waiting.release()
            return super().result(timeout or 30)  # an exchange nobody ends must fail the test, not hang it

    monkeypatch.setattr(vertex_adapter, "Future", Exchange, raising=False)
    return waiting


def _resolve_at_once(vertex_adapter, callers):
    with ThreadPoolExecutor(max_workers=callers) as pool:
        return [f.result()[0] for f in [pool.submit(vertex_adapter.get_vertex_credentials) for _ in range(callers)]]


@pytest.mark.parametrize("lifetime, same_bearer", [(3600, False), (120, False), (270, True)],
                         ids=["one-hour", "inside-the-refresh-window", "google-returns-the-same-token"])
def test_concurrent_callers_share_one_token_exchange(
    vertex_adapter, joined, monkeypatch, tmp_path, lifetime, same_bearer
):
    """The turn and its auxiliary calls resolve Vertex at the same moment in one gateway process."""
    sa = tmp_path / "sa.json"
    sa.write_text('{"project_id": "sa-project"}', encoding="utf-8")
    monkeypatch.setenv("VERTEX_CREDENTIALS_PATH", str(sa))
    creds_type = type(sys.modules["google.auth"].default()[0])
    minted = []

    def refresh(self, _request):
        minted.append("ya29.0" if same_bearer else f"ya29.{len(minted)}")
        token = minted[-1]
        if overlap:
            assert joined.acquire(timeout=5), "the second caller never joined"
        self.token, self.expiry = token, _google_expiry(lifetime)

    monkeypatch.setattr(creds_type, "refresh", refresh)
    if same_bearer:
        overlap = False
        vertex_adapter.get_vertex_credentials()
        minted.clear()
    overlap = True

    assert _resolve_at_once(vertex_adapter, 2) == ["ya29.0", "ya29.0"] and minted == ["ya29.0"]


@pytest.mark.parametrize("late_sa", [False, True], ids=["no-fallback", "a-service-account-file-appeared"])
@pytest.mark.parametrize("while_loading", [False, True], ids=["refresh", "federated-login-while-loading"])
def test_callers_waiting_for_a_failed_exchange_do_not_repeat_it(
    vertex_adapter, joined, monkeypatch, tmp_path, late_sa, while_loading
):
    """Otherwise each waits for its own timeout after the ones before it. The next call tries again."""
    sa = tmp_path / "sa.json"
    sa.write_text('{"project_id": "sa-project"}', encoding="utf-8")
    callers, attempts = 4, []
    working_adc = sys.modules["google.auth"].default
    creds_type = type(working_adc()[0])

    def time_out(*_args, **_kwargs):
        attempts.append("adc")
        assert all(joined.acquire(timeout=5) for _ in range(callers - 1)), "the other callers never joined"
        if late_sa:
            monkeypatch.setenv("VERTEX_CREDENTIALS_PATH", str(sa))
        raise TimeoutError("token endpoint timed out")

    def refresh(self, request):
        if not hasattr(self, "project_id"):
            time_out()
        self.token, self.expiry = "ya29.SA", _google_expiry(3600)

    monkeypatch.setattr(creds_type, "refresh", refresh)
    if while_loading:
        monkeypatch.setattr(sys.modules["google.auth"], "default", time_out)

    assert _resolve_at_once(vertex_adapter, callers) == ["ya29.SA" if late_sa else None] * callers
    assert attempts == ["adc"]
    monkeypatch.setattr(sys.modules["google.auth"], "default", working_adc)
    monkeypatch.setattr(creds_type, "refresh", lambda self, _request: setattr(self, "token", "ya29.LATER"))
    assert vertex_adapter.get_vertex_credentials()[0] == ("ya29.SA" if late_sa else "ya29.LATER")


def test_an_interrupted_exchange_fails_for_the_callers_that_joined_it(vertex_adapter, joined, monkeypatch):
    """The interrupt belongs to the thread that got it; the others must neither hang nor be interrupted."""
    creds_type = type(sys.modules["google.auth"].default()[0])

    def refresh(self, _request):
        assert joined.acquire(timeout=5), "the second caller never joined"
        raise KeyboardInterrupt

    monkeypatch.setattr(creds_type, "refresh", refresh)
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(vertex_adapter.get_vertex_credentials) for _ in range(2)]
        outcomes = [call.exception(timeout=10) or call.result() for call in calls]

    assert sorted(type(o).__name__ for o in outcomes) == ["KeyboardInterrupt", "tuple"]
    assert (None, None) in outcomes


def test_a_repaired_login_is_loaded_again_after_its_expiry_could_not_be_read(vertex_adapter, monkeypatch):
    """google-auth's own expiry arithmetic can overflow on a damaged saved login."""
    class Damaged:
        token = "ya29.OLD"
        expiry = None

        @property
        def expired(self):
            raise OverflowError("date value out of range")

    working_adc = sys.modules["google.auth"].default
    monkeypatch.setattr(sys.modules["google.auth"], "default", lambda scopes=None: (Damaged(), "adc-project"))
    assert vertex_adapter.get_vertex_credentials() == (None, None)

    monkeypatch.setattr(sys.modules["google.auth"], "default", working_adc)
    assert vertex_adapter.get_vertex_credentials() == ("ya29.FAKE", "adc-project")


def test_an_expired_token_google_auth_loaded_is_refreshed_on_first_use(vertex_adapter, monkeypatch):
    """A saved ``gcloud`` login can bring its last token along; it is not one this process just exchanged."""
    creds = sys.modules["google.auth"].default()[0]
    creds.token, creds.expiry, creds.expired = "ya29.OLD", _google_expiry(-60), True
    monkeypatch.setattr(sys.modules["google.auth"], "default", lambda scopes=None: (creds, "adc-project"))
    assert vertex_adapter.get_vertex_credentials() == ("ya29.FAKE", "adc-project")


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("zone", ["Europe/Paris", "America/Los_Angeles"])
def test_a_token_lives_its_full_hour_whatever_the_machines_time_zone(vertex_adapter, monkeypatch, zone):
    """google-auth reports expiry in UTC without a tzinfo; read as local time, a fresh token looked expired
    east of UTC and was exchanged again on every call."""
    creds_type = type(sys.modules["google.auth"].default()[0])
    minted = []

    def refresh(self, _request):
        minted.append(1)
        self.token, self.expiry = f"ya29.{len(minted)}", _google_expiry(3600)

    monkeypatch.setattr(creds_type, "refresh", refresh)
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        assert [vertex_adapter.get_vertex_credentials()[0] for _ in range(2)] == ["ya29.1", "ya29.1"]
        (creds, _project), = vertex_adapter._creds_cache.values()
        creds.expiry = _google_expiry(200)  # five minutes before the end it is renewed
        assert vertex_adapter.get_vertex_credentials()[0] == "ya29.2"
    finally:
        monkeypatch.undo()
        time.tzset()
