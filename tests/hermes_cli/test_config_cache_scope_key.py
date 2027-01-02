"""#141857: the in-process config caches hold EXPANDED configs, so they are keyed by secret scope.

Scoped and unscoped callers expand ``${VAR}`` against different sources (profile ``.env`` vs
``os.environ``). Before the fix a path-only key made them evict each other on every crossing —
re-parsing ``config.yaml`` each time — and a path-only expanded cache could serve one scope's
resolved secret to another. These tests use REAL secret scopes (``set_secret_scope``) against a
temporary file with distinct process and scoped values, and assert expansions, bounded reads and
invalidation for every expanded cache: ``load_config()``, ``load_user_config_effective()`` and
the last-known-good fallback.
"""
from contextlib import contextmanager
import json
from unittest.mock import patch

import agent.secret_scope as ss
from hermes_cli import config as config_mod
from hermes_cli import config_backend, config_effective, config_read_errors, config_strict_read


def _write_config(home, doc):
    home.mkdir(parents=True, exist_ok=True)
    cfg = home / "config.yaml"
    cfg.write_text(json.dumps(doc), encoding="utf-8")
    return cfg


def _scoped_doc(value="${SHARED_KEY}"):
    return {"mcp_servers": {"demo": {"auth": {"token": value}}}}


def _token(cfg):
    return cfg["mcp_servers"]["demo"]["auth"]["token"]


def _home(monkeypatch, tmp_path):
    """Active home with a config referencing ${SHARED_KEY}; the process env has its own value."""
    home = tmp_path / "home"
    _write_config(home, _scoped_doc())
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "no-managed"))
    monkeypatch.setenv("SHARED_KEY", "process-value")
    for cache in (config_mod._LOAD_CONFIG_CACHE, config_mod._RAW_CONFIG_CACHE,
                  config_mod._LAST_EXPANDED_CONFIG_BY_PATH,
                  config_effective._EFFECTIVE_CACHE, config_effective._LAST_GOOD_USER_RAW,
                  config_strict_read._STRICT_READ_CACHE, config_read_errors._CONFIG_PARSE_FAILURES):
        cache.clear()
    return home


@contextmanager
def _scope(profile_home, value):
    """A real active secret scope: SHARED_KEY resolves to *value* for the caller."""
    token = ss.set_secret_scope({"SHARED_KEY": value}, profile_home=str(profile_home))
    try:
        yield
    finally:
        ss.reset_secret_scope(token)


class _ParseCounter:
    """Count every YAML parse the config loaders do (config_store and config_effective aliases)."""

    def __init__(self):
        self.count = 0
        self._real = config_backend.read_config_doc

    def __call__(self, *args, **kwargs):
        self.count += 1
        return self._real(*args, **kwargs)


def test_cache_key_includes_scope(monkeypatch, tmp_path):
    """_load_config_cache_key: bare path unscoped, "\\0scope:<home>" under a secret scope."""
    path_key = "/tmp/hermes/config.yaml"
    assert config_mod._load_config_cache_key(path_key) == path_key

    home_a, home_b = tmp_path / "profiles" / "a", tmp_path / "profiles" / "b"
    with _scope(home_a, "alpha"):
        key_a = config_mod._load_config_cache_key(path_key)
    assert key_a == f"{path_key}\0scope:{home_a}"
    with _scope(home_b, "beta"):
        key_b = config_mod._load_config_cache_key(path_key)
    assert key_b == f"{path_key}\0scope:{home_b}"
    assert key_a != key_b


def test_scoped_and_unscoped_loads_keep_their_own_expansion(monkeypatch, tmp_path):
    """Each scope's load_config() expands ${SHARED_KEY} against its own source and keeps its entry."""
    home = _home(monkeypatch, tmp_path)
    home_a, home_b = tmp_path / "profiles" / "a", tmp_path / "profiles" / "b"

    unscoped = config_mod._load_config_impl(want_deepcopy=False)
    assert _token(unscoped) == "process-value"
    with _scope(home_a, "alpha-secret"):
        scoped_a = config_mod._load_config_impl(want_deepcopy=False)
        assert _token(scoped_a) == "alpha-secret"
    with _scope(home_b, "beta-secret"):
        scoped_b = config_mod._load_config_impl(want_deepcopy=False)
        assert _token(scoped_b) == "beta-secret"

    # Three entries coexist and each scope keeps serving its own expansion.
    path_key = str(home / "config.yaml")
    assert set(config_mod._LOAD_CONFIG_CACHE) == {
        path_key, f"{path_key}\0scope:{home_a}", f"{path_key}\0scope:{home_b}",
    }
    with _scope(home_a, "alpha-secret"):
        assert config_mod._load_config_impl(want_deepcopy=False) is scoped_a
        assert _token(config_mod._load_config_impl(want_deepcopy=False)) == "alpha-secret"
    with _scope(home_b, "beta-secret"):
        assert config_mod._load_config_impl(want_deepcopy=False) is scoped_b
    assert config_mod._load_config_impl(want_deepcopy=False) is unscoped


def test_alternating_scopes_reparse_only_once_per_scope(monkeypatch, tmp_path):
    """The original bug: crossing scopes re-parsed every call (199 parses for 200 calls). Now the
    parse count is bounded by the number of distinct scopes — 3 — no matter how often they alternate."""
    _home(monkeypatch, tmp_path)
    home_a, home_b = tmp_path / "profiles" / "a", tmp_path / "profiles" / "b"
    counter = _ParseCounter()

    with patch.object(config_backend, "read_config_doc", side_effect=counter):
        for _ in range(50):
            assert _token(config_mod._load_config_impl(want_deepcopy=False)) == "process-value"
            with _scope(home_a, "alpha-secret"):
                assert _token(config_mod._load_config_impl(want_deepcopy=False)) == "alpha-secret"
            with _scope(home_b, "beta-secret"):
                assert _token(config_mod._load_config_impl(want_deepcopy=False)) == "beta-secret"

    assert counter.count == 3  # one parse per scope, 150 alternating calls


def test_scoped_invalidation_on_value_change_and_file_edit(monkeypatch, tmp_path):
    """A changed scoped value — or a changed file — invalidates that scope's entry."""
    home = _home(monkeypatch, tmp_path)
    home_a = tmp_path / "profiles" / "a"

    with _scope(home_a, "alpha-v1"):
        assert _token(config_mod._load_config_impl(want_deepcopy=False)) == "alpha-v1"
    # Same profile, new secret value: the env snapshot check must reject the old entry.
    with _scope(home_a, "alpha-v2"):
        assert _token(config_mod._load_config_impl(want_deepcopy=False)) == "alpha-v2"
    # File edit invalidates too.
    _write_config(home, _scoped_doc("${SHARED_KEY}-suffix"))
    with _scope(home_a, "alpha-v2"):
        assert _token(config_mod._load_config_impl(want_deepcopy=False)) == "alpha-v2-suffix"


def test_effective_loader_is_scope_keyed(monkeypatch, tmp_path):
    """load_user_config_effective() caches EXPANDED configs too: correct expansions per scope,
    one raw parse (shared, unexpanded) and one expansion per scope, not per call."""
    home = _home(monkeypatch, tmp_path)
    home_a, home_b = tmp_path / "profiles" / "a", tmp_path / "profiles" / "b"
    counter = _ParseCounter()
    real_effective = config_effective._effective
    expansions = []

    def counting_effective(raw):
        expansions.append(1)
        return real_effective(raw)

    with patch.object(config_backend, "read_config_doc", side_effect=counter), \
         patch.object(config_effective, "read_config_doc", side_effect=counter), \
         patch.object(config_effective, "_effective", side_effect=counting_effective):
        for _ in range(30):
            assert _token(config_effective.load_user_config_effective(want_deepcopy=False)) == "process-value"
            with _scope(home_a, "alpha-secret"):
                assert _token(config_effective.load_user_config_effective(want_deepcopy=False)) == "alpha-secret"
            with _scope(home_b, "beta-secret"):
                assert _token(config_effective.load_user_config_effective(want_deepcopy=False)) == "beta-secret"

    assert counter.count == 1  # raw YAML parsed once, shared across scopes
    assert len(expansions) == 3  # expanded once per scope
    path_key = str(home / "config.yaml")
    assert set(config_effective._EFFECTIVE_CACHE) == {
        path_key, f"{path_key}\0scope:{home_a}", f"{path_key}\0scope:{home_b}",
    }
    # The deepcopy contract holds per scope: mutating one result never leaks.
    with _scope(home_a, "alpha-secret"):
        mut = config_effective.load_user_config_effective()
        _token(mut)  # warm hit
        mut["mcp_servers"]["demo"]["auth"]["token"] = "LEAK"
        assert _token(config_effective.load_user_config_effective()) == "alpha-secret"


def test_last_known_good_fallback_never_serves_another_scopes_expansion(monkeypatch, tmp_path):
    """After a parse failure the in-process last-good config is served ONLY to the scope that
    loaded it; another scope recovers from the byte-exact backup, re-expanded under its own scope."""
    home = _home(monkeypatch, tmp_path)
    home_a, home_b = tmp_path / "profiles" / "a", tmp_path / "profiles" / "b"

    with _scope(home_a, "alpha-secret"):
        assert _token(config_mod._load_config_impl(want_deepcopy=False)) == "alpha-secret"

    cfg = home / "config.yaml"
    cfg.write_text("mcp_servers: [broken\n", encoding="utf-8")

    # The scope that has a last-good load keeps serving its own expansion.
    with _scope(home_a, "alpha-secret"):
        kept = config_mod._load_config_impl(want_deepcopy=False)
        assert _token(kept) == "alpha-secret"

    # A scope that never loaded this file must not see alpha's resolved secret: it recovers from
    # the backup with its OWN ${SHARED_KEY}.
    with _scope(home_b, "beta-secret"):
        recovered_b = config_mod._load_config_impl(want_deepcopy=False)
        assert _token(recovered_b) == "beta-secret"

    # Unscoped was likewise never loaded: recovers with the process value.
    recovered_unscoped = config_mod._load_config_impl(want_deepcopy=False)
    assert _token(recovered_unscoped) == "process-value"

    path_key = str(home / "config.yaml")
    # Scope A's in-process last-good entry holds alpha's expansion; B got its own from the backup,
    # and neither B nor the unscoped view ever got a last-good entry carrying alpha's secret.
    lkg_by_key = config_mod._LAST_EXPANDED_CONFIG_BY_PATH
    assert _token(lkg_by_key[f"{path_key}\0scope:{home_a}"]) == "alpha-secret"
    assert f"{path_key}\0scope:{home_b}" not in lkg_by_key
    assert path_key not in lkg_by_key


def test_no_file_defaults_stay_cached_and_private_per_scope(monkeypatch, tmp_path):
    """Main's contract (#133709), kept under the scope key: a home with no config file caches its
    defaults (one build per scope), yet every read still returns a private copy."""
    home = tmp_path / "empty-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "no-managed"))
    for cache in (config_mod._LOAD_CONFIG_CACHE, config_mod._RAW_CONFIG_CACHE,
                  config_mod._LAST_EXPANDED_CONFIG_BY_PATH):
        cache.clear()
    home_a, home_b = tmp_path / "profiles" / "a", tmp_path / "profiles" / "b"
    builds = []
    real = config_mod._canonicalize_config
    with patch.object(config_mod, "_canonicalize_config", lambda c: builds.append(1) or real(c)):
        with _scope(home_a, "alpha-secret"):
            ro = config_mod.load_config_readonly()
            ro["e94_leak"] = 1
            ro["display"]["skin"] = "LEAK"
            for read in (config_mod.load_config_readonly, config_mod.load_config):
                fresh = read()
                assert "e94_leak" not in fresh and fresh["display"]["skin"] != "LEAK"
                assert type(fresh) is config_mod.EmptyConfigRead and fresh._empty
            assert len(builds) == 1  # served from that scope's cache after the first build

        with _scope(home_b, "beta-secret"):
            assert type(config_mod.load_config_readonly()) is config_mod.EmptyConfigRead
            assert len(builds) == 2  # a second scope builds its own (private) defaults entry

    (home / "config.yaml").write_text("model:\n  default: created-later\n", encoding="utf-8")
    with _scope(home_a, "alpha-secret"):
        assert config_mod.load_config_readonly()["model"]["default"] == "created-later"
