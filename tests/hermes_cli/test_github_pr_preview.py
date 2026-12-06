"""GitHub PR previews for chat links: validation, credential ladder, state, cache, route."""

import threading

import pytest

from agent.secret_scope import reset_secret_scope, set_secret_scope
from hermes_cli import github_pr_preview as g
from hermes_cli import web_server
from hermes_cli.web_routers import git as git_router
from hermes_platform.resolver import Candidate, Resolution

_REAL_GH_PATH = g._gh_path

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient


def _raw(**over):
    raw = {
        "title": "fix(serve): ensure profile gateway",
        "state": "open",
        "draft": False,
        "merged": False,
        "merged_at": None,
        "head": {"ref": "fix/branch"},
        "base": {"ref": "main", "repo": {"full_name": "NousResearch/hermes-agent", "private": False}},
        "user": {"login": "octocat"},
        "body": "## ELI5\n\n<!-- hidden -->When **Run now** is clicked, see [the docs](https://x.y).",
        "html_url": "https://github.com/NousResearch/hermes-agent/pull/7",
        "additions": 10,
        "deletions": 2,
        "changed_files": 3,
        "updated_at": "2026-12-05T08:00:44Z",
    }
    raw.update(over)
    return raw


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    g.clear_cache()
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(g, "_gh_path", lambda: None)
    yield
    g.clear_cache()


class _Rest:
    """Records REST calls; answers per token from ``answers`` (a dict or an exception status)."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, owner, repo, number, token):
        self.calls.append((owner, repo, number, token))
        answer = self.answers.get(token, self.answers.get("*"))
        if isinstance(answer, int):
            raise g._UpstreamError(answer)
        return answer


# ── validation ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "owner,repo,number",
    [
        ("", "r", "1"),
        ("-bad", "r", "1"),
        ("a" * 40, "r", "1"),
        ("o/x", "r", "1"),
        ("o", "..", "1"),
        ("o", "r/../x", "1"),
        ("o", "r", "0"),
        ("o", "r", "-1"),
        ("o", "r", "01"),
        ("o", "r", "1e3"),
        ("o", "r", str(2**31)),
        ("o", "r", ""),
    ],
)
def test_validate_rejects_malformed(owner, repo, number):
    with pytest.raises(g.PrPreviewError) as info:
        g.validate_pr_ref(owner, repo, number)
    assert info.value.status == 400


@pytest.mark.parametrize("number", ["²", "١٢", "７", "1²"])
def test_validate_rejects_non_ascii_digits_with_400(number):
    # str.isdigit() accepts these but int() raises ValueError on some: must be a 400, never a 500.
    with pytest.raises(g.PrPreviewError) as info:
        g.validate_pr_ref("o", "r", number)
    assert info.value.status == 400


def test_validate_accepts_real_refs():
    assert g.validate_pr_ref("NousResearch", "hermes-agent", "164443") == ("NousResearch", "hermes-agent", 164443)
    assert g.validate_pr_ref("a-b", "x.y_z", 1) == ("a-b", "x.y_z", 1)


# ── state normalization ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "over,state",
    [
        ({}, "open"),
        ({"draft": True}, "draft"),
        ({"state": "closed"}, "closed"),
        ({"state": "closed", "merged": True}, "merged"),
        ({"state": "closed", "merged_at": "2026-01-01T00:00:00Z"}, "merged"),
        ({"state": "closed", "draft": True}, "closed"),
    ],
)
def test_state_normalization(over, state):
    payload = g.normalize_pr("o", "r", 7, _raw(**over))
    assert payload["state"] == state
    assert payload["merged"] is (state == "merged")


def test_payload_shape_and_excerpt():
    payload = g.normalize_pr("nousresearch", "hermes-agent", 7, _raw())
    assert payload["owner"] == "NousResearch"  # canonical casing from GitHub
    assert payload["headRef"] == "fix/branch" and payload["baseRef"] == "main"
    assert payload["author"] == "octocat"
    assert payload["bodyExcerpt"] == "When Run now is clicked, see the docs."
    assert (payload["additions"], payload["deletions"], payload["changedFiles"]) == (10, 2, 3)
    assert payload["isPrivate"] is False


def test_excerpt_truncates_on_a_word():
    text = g.body_excerpt("word " * 200, limit=40)
    assert text.endswith("…") and len(text) <= 41 and "wor…" not in text


# ── credential ladder ─────────────────────────────────────────────────────────


def test_env_token_is_used_first(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "env-secret")
    rest = _Rest({"env-secret": _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    monkeypatch.setattr(g, "_read_gh_token", lambda: pytest.fail("gh must not run when an env token exists"))
    assert g.get_pr_preview("o", "r", "7")["state"] == "open"
    assert [c[3] for c in rest.calls] == ["env-secret"]


def test_gh_token_is_cached_between_lookups(monkeypatch):
    reads = []
    monkeypatch.setattr(g, "_read_gh_token", lambda: reads.append(1) or "gh-secret")
    rest = _Rest({"gh-secret": _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    g.get_pr_preview("o", "r", "1")
    g.get_pr_preview("o", "r", "2")
    assert len(reads) == 1
    assert [c[3] for c in rest.calls] == ["gh-secret", "gh-secret"]


def test_private_repo_resolves_with_token(monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: "gh-secret")
    private = _raw(base={"ref": "main", "repo": {"full_name": "me/secret", "private": True}})
    monkeypatch.setattr(g, "_rest_fetch", _Rest({"gh-secret": private, None: 404}))
    assert g.get_pr_preview("me", "secret", "3")["isPrivate"] is True


def test_public_repo_falls_back_to_unauthenticated(monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    rest = _Rest({None: _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    assert g.get_pr_preview("o", "r", "7")["title"]
    assert [c[3] for c in rest.calls] == [None]


def test_bad_token_falls_back_to_unauthenticated_and_is_forgotten(monkeypatch):
    reads = []
    monkeypatch.setattr(g, "_read_gh_token", lambda: reads.append(1) or "stale")
    rest = _Rest({"stale": 401, None: _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    g.get_pr_preview("o", "r", "1")
    g.get_pr_preview("o", "r", "2")
    assert [c[3] for c in rest.calls] == ["stale", None, "stale", None]
    assert len(reads) == 2  # the 401 dropped the cached token


def test_gh_api_fallback_when_no_token_could_be_read(monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    monkeypatch.setattr(g, "_gh_path", lambda: "/usr/bin/gh")
    monkeypatch.setattr(g, "_rest_fetch", _Rest({None: 404}))
    monkeypatch.setattr(g, "_gh_fetch", lambda o, r, n: _raw(draft=True))
    assert g.get_pr_preview("o", "r", "7")["state"] == "draft"


def test_token_404_is_authoritative(monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: "gh-secret")
    rest = _Rest({"gh-secret": 404, None: _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    with pytest.raises(g.PrPreviewError) as info:
        g.get_pr_preview("o", "r", "7")
    assert info.value.status == 404
    assert len(rest.calls) == 1


def test_errors_never_carry_the_token(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_supersecret")
    monkeypatch.setattr(g, "_rest_fetch", _Rest({"*": 500}))
    with pytest.raises(g.PrPreviewError) as info:
        g.get_pr_preview("o", "r", "7")
    assert info.value.status == 502
    assert "supersecret" not in info.value.detail and "supersecret" not in str(info.value)


def test_rate_limit_maps_to_503(monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    monkeypatch.setattr(g, "_rest_fetch", _Rest({None: 429}))
    with pytest.raises(g.PrPreviewError) as info:
        g.get_pr_preview("o", "r", "7")
    assert info.value.status == 503


# ── profile scope ─────────────────────────────────────────────────────────────


def _in_scope(secrets, home, fn):
    token = set_secret_scope(secrets, profile_home=home)
    try:
        return fn()
    finally:
        reset_secret_scope(token)


def test_env_token_is_read_from_the_requesting_profile_scope(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "launch-secret")
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    rest = _Rest({"profile-b-secret": _raw(), "launch-secret": 404, None: 404})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    payload = _in_scope({"GH_TOKEN": "profile-b-secret"}, "/profiles/b", lambda: g.get_pr_preview("o", "r", "7"))
    assert payload["state"] == "open"
    assert [c[3] for c in rest.calls] == ["profile-b-secret"]


def test_one_profiles_cached_failure_never_masks_another(monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    rest = _Rest({"profile-b-secret": _raw(), None: 404})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    with pytest.raises(g.PrPreviewError) as info:
        _in_scope({}, "/profiles/a", lambda: g.get_pr_preview("o", "r", "7"))
    assert info.value.status == 404
    payload = _in_scope({"GH_TOKEN": "profile-b-secret"}, "/profiles/b", lambda: g.get_pr_preview("o", "r", "7"))
    assert payload["state"] == "open"
    assert [c[3] for c in rest.calls] == [None, "profile-b-secret"]


def test_gh_token_cache_is_per_profile(monkeypatch):
    reads = []
    monkeypatch.setattr(g, "_read_gh_token", lambda: reads.append(1) or None)
    monkeypatch.setattr(g, "_rest_fetch", _Rest({None: _raw()}))
    _in_scope({}, "/profiles/a", lambda: g.get_pr_preview("o", "r", "1"))
    _in_scope({}, "/profiles/b", lambda: g.get_pr_preview("o", "r", "1"))
    assert len(reads) == 2


_LAUNCH_GH_ENV = {
    "GH_TOKEN": "launch-gh-token",
    "GITHUB_TOKEN": "launch-github-token",
    "GH_ENTERPRISE_TOKEN": "launch-ghe-token",
    "GITHUB_ENTERPRISE_TOKEN": "launch-github-ghe-token",
    "GH_CONFIG_DIR": "/launch/gh",
}


def test_gh_child_env_drops_the_launch_profiles_credentials_for_a_routed_profile(monkeypatch):
    for name, value in _LAUNCH_GH_ENV.items():
        monkeypatch.setenv(name, value)
    env = _in_scope({}, "/profiles/work", g._gh_env)
    assert not set(_LAUNCH_GH_ENV) & set(env)
    assert env.get("PATH") == __import__("os").environ.get("PATH")


def test_gh_child_env_uses_the_profiles_own_config_dir_without_launch_tokens(monkeypatch):
    for name, value in _LAUNCH_GH_ENV.items():
        monkeypatch.setenv(name, value)
    env = _in_scope({"GH_CONFIG_DIR": "/profiles/work/gh"}, "/profiles/work", g._gh_env)
    assert env["GH_CONFIG_DIR"] == "/profiles/work/gh"
    assert not {"GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"} & set(env)


def test_gh_auth_token_and_gh_api_run_with_the_scrubbed_env(monkeypatch):
    for name, value in _LAUNCH_GH_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(g, "_gh_path", lambda: "/usr/bin/gh")
    seen = []

    def fake_run(argv, *, timeout, env=None, **kwargs):
        seen.append((argv[1], env))  # None result: the probe "failed", which every caller handles

    monkeypatch.setattr(g, "bounded_probe_run", fake_run)
    _in_scope({}, "/profiles/work", g._read_gh_token)
    with pytest.raises(g._UpstreamError):
        _in_scope({}, "/profiles/work", lambda: g._gh_fetch("o", "r", 7))
    assert [cmd for cmd, _ in seen] == ["auth", "api"]
    for _, env in seen:
        assert env is not None and not set(_LAUNCH_GH_ENV) & set(env)


def test_gh_is_located_through_the_platform_resolver(monkeypatch):
    asked = []

    def fake_locate(name, *args, **kwargs):
        asked.append(name)
        return Resolution("path_executable", (Candidate("/opt/gh/bin/gh", "PATH", True),))

    monkeypatch.setattr(g, "locate_command", fake_locate)
    assert _REAL_GH_PATH() == "/opt/gh/bin/gh"
    monkeypatch.setattr(g, "locate_command", lambda name, *a, **k: Resolution("missing", (Candidate(name, "PATH", False),)))
    assert _REAL_GH_PATH() is None
    assert asked == ["gh"]


# ── cache + coalescing ────────────────────────────────────────────────────────


def test_cache_ttl_by_state(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(g, "_clock", lambda: now[0])
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    answers = {None: _raw()}
    rest = _Rest(answers)
    monkeypatch.setattr(g, "_rest_fetch", rest)

    g.get_pr_preview("o", "r", "7")
    now[0] += g.TTL_ACTIVE_S - 1
    g.get_pr_preview("O", "R", "7")  # case-insensitive key, still fresh
    assert len(rest.calls) == 1
    now[0] += 2
    answers[None] = _raw(state="closed", merged=True)
    assert g.get_pr_preview("o", "r", "7")["state"] == "merged"
    assert len(rest.calls) == 2
    now[0] += g.TTL_ACTIVE_S + 1  # merged answers outlive the active TTL
    g.get_pr_preview("o", "r", "7")
    assert len(rest.calls) == 2
    now[0] += g.TTL_SETTLED_S
    g.get_pr_preview("o", "r", "7")
    assert len(rest.calls) == 3


def test_errors_are_cached_briefly(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(g, "_clock", lambda: now[0])
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    rest = _Rest({None: 404})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    for _ in range(3):
        with pytest.raises(g.PrPreviewError):
            g.get_pr_preview("o", "r", "7")
    assert len(rest.calls) == 1
    now[0] += g.TTL_ERROR_S + 1
    rest.answers[None] = _raw()
    assert g.get_pr_preview("o", "r", "7")["state"] == "open"


def test_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    monkeypatch.setattr(g, "_rest_fetch", _Rest({None: _raw()}))
    for n in range(1, g.CACHE_MAX_ENTRIES + 20):
        g.get_pr_preview("o", "r", str(n))
    assert len(g._cache) == g.CACHE_MAX_ENTRIES


def test_concurrent_lookups_share_one_request(monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    started, release = threading.Event(), threading.Event()
    calls = []

    def slow(owner, repo, number, token):
        calls.append(1)
        started.set()
        assert release.wait(timeout=5)
        return _raw()

    monkeypatch.setattr(g, "_rest_fetch", slow)
    results = []
    threads = [threading.Thread(target=lambda: results.append(g.get_pr_preview("o", "r", "7"))) for _ in range(6)]
    for t in threads:
        t.start()
    assert started.wait(timeout=5)
    release.set()
    for t in threads:
        t.join(timeout=5)
    assert len(calls) == 1
    assert len(results) == 6 and all(r["state"] == "open" for r in results)


# ── route ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def client():
    previous = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        if previous is None:
            try:
                delattr(web_server.app.state, "auth_required")
            except AttributeError:
                pass
        else:
            web_server.app.state.auth_required = previous


def test_route_returns_payload(client, monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    monkeypatch.setattr(g, "_rest_fetch", _Rest({None: _raw(state="closed", merged=True)}))
    res = client.get("/api/git/github-pr", params={"owner": "o", "repo": "r", "number": "7"})
    assert res.status_code == 200
    assert res.json()["state"] == "merged"


def test_route_rejects_invalid_input_with_400(client, monkeypatch):
    monkeypatch.setattr(g, "_rest_fetch", lambda *a: pytest.fail("invalid input must not reach GitHub"))
    for params in ({"owner": "o", "repo": "r", "number": "x"}, {"owner": "../o", "repo": "r", "number": "1"}, {}):
        assert client.get("/api/git/github-pr", params=params).status_code == 400


def test_route_rejects_non_ascii_digit_number_with_400(client, monkeypatch):
    monkeypatch.setattr(g, "_rest_fetch", lambda *a: pytest.fail("invalid input must not reach GitHub"))
    res = client.get("/api/git/github-pr", params={"owner": "o", "repo": "r", "number": "²"})
    assert res.status_code == 400


def test_route_runs_the_lookup_in_the_requested_profile_scope(client, monkeypatch):
    scopes = []

    async def fake_scoped(profile, fn):
        scopes.append(profile)
        return fn()

    monkeypatch.setattr(git_router, "config_scoped_to_thread", fake_scoped)
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    monkeypatch.setattr(g, "_rest_fetch", _Rest({None: _raw()}))
    res = client.get("/api/git/github-pr", params={"owner": "o", "repo": "r", "number": "7", "profile": "worker"})
    assert res.status_code == 200
    assert scopes == ["worker"]


def test_route_maps_not_found(client, monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    monkeypatch.setattr(g, "_rest_fetch", _Rest({None: 404}))
    assert client.get("/api/git/github-pr", params={"owner": "o", "repo": "r", "number": "7"}).status_code == 404


def test_route_requires_auth():
    unauth = TestClient(web_server.app)
    assert unauth.get("/api/git/github-pr", params={"owner": "o", "repo": "r", "number": "7"}).status_code == 401
