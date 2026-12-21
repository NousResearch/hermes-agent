"""GitHub PR previews for chat links: validation, credential ladder, state, cache, route."""

import asyncio
import email.message
import io
import threading
import time
import urllib.error
from concurrent.futures import Future

import pytest

from agent.secret_scope import reset_secret_scope, set_secret_scope
from hermes_cli import github_pr_preview as g
from hermes_cli import web_server
from hermes_cli.web_routers import git as git_router
from hermes_platform.resolver import Candidate, Resolution

_REAL_GH_PATH = g._gh_path

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient
from tests.waiting import wait_until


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


@pytest.mark.parametrize("token", ["<!--", "![", "[", "<a"])
def test_excerpt_handles_large_unclosed_markup_in_linear_time(token):
    payload = token * (65536 // len(token))
    started = time.perf_counter()
    excerpt = g.body_excerpt(payload)
    elapsed = time.perf_counter() - started
    assert len(excerpt) <= g.EXCERPT_MAX_CHARS + 1
    assert elapsed < 2.0


def test_excerpt_omits_hidden_comment_truncated_at_raw_cutoff():
    hidden = "<!-- " + ("template guidance " * 600) + "-->\nVisible after cutoff"
    assert g.body_excerpt("Intro line.\n" + hidden) == "Intro line."
    assert g.body_excerpt(hidden) == ""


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


def test_rate_limit_maps_to_429_and_is_not_cached(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(g, "_clock", lambda: now[0])
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    rest = _Rest({None: 429})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    with pytest.raises(g.PrPreviewError) as info:
        g.get_pr_preview("o", "r", "7")
    assert (info.value.status, info.value.detail) == (429, "GitHub rate limit reached")
    assert not g._cache
    now[0] += g.COOLDOWN_MIN_S + 1
    rest.answers[None] = _raw()
    assert g.get_pr_preview("o", "r", "7")["state"] == "open"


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


def _resolve_in_thread(home, results):
    def run():
        results[home] = _in_scope({}, home, g.resolve_token)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def test_slow_gh_token_probe_never_blocks_another_profile(monkeypatch):
    started, release = threading.Event(), threading.Event()

    def read():
        if g._scope_id()[0] == "/profiles/a":
            started.set()
            assert release.wait(5)
            return "token-a"
        return "token-b"

    monkeypatch.setattr(g, "_read_gh_token", read)
    results = {}
    slow = _resolve_in_thread("/profiles/a", results)
    try:
        assert started.wait(2)
        fast = _resolve_in_thread("/profiles/b", results)
        fast.join(2)
        assert not fast.is_alive(), "profile b waited on profile a's gh auth token probe"
        assert results["/profiles/b"] == "token-b"
    finally:
        release.set()
        slow.join(5)
    assert results["/profiles/a"] == "token-a"


def test_concurrent_token_lookups_of_one_profile_share_one_probe(monkeypatch):
    release = threading.Event()
    reads = []

    def read():
        reads.append(1)
        assert release.wait(5)
        return "token-a"

    waiting = []

    class _Probe(Future):
        def result(self, timeout=None):
            waiting.append(1)
            return super().result(timeout)

    monkeypatch.setattr(g, "_read_gh_token", read)
    monkeypatch.setattr(g, "Future", _Probe)
    results = [{} for _ in range(4)]
    threads = [_resolve_in_thread("/profiles/a", out) for out in results]
    # One thread runs the probe; the other three wait on it rather than on a lock.
    wait_until(lambda: len(reads) == 1 and len(waiting) == 3, timeout=5)
    release.set()
    for thread in threads:
        thread.join(5)
    assert reads == [1]
    assert [out["/profiles/a"] for out in results] == ["token-a"] * 4
    assert _in_scope({}, "/profiles/a", g.resolve_token) == "token-a"  # cached afterwards
    assert reads == [1]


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


def test_gh_api_targets_github_com_whatever_gh_host_says(monkeypatch):
    monkeypatch.setenv("GH_HOST", "ghe.example.com")
    monkeypatch.setattr(g, "_gh_path", lambda: "/usr/bin/gh")
    seen = []

    def fake_run(argv, *, timeout, env=None, **kwargs):
        seen.append((argv, env))

    monkeypatch.setattr(g, "bounded_probe_run", fake_run)
    assert "GH_HOST" not in _in_scope({}, "/profiles/work", g._gh_env)
    with pytest.raises(g._UpstreamError):
        _in_scope({}, "/profiles/work", lambda: g._gh_fetch("o", "r", 7))
    argv, env = seen[0]
    assert argv[1:4] == ["api", "--hostname", "github.com"]
    assert argv[-1] == "repos/o/r/pulls/7"
    assert "GH_HOST" not in env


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
    rest = _Rest({None: 502})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    for _ in range(3):
        with pytest.raises(g.PrPreviewError):
            g.get_pr_preview("o", "r", "7")
    assert len(rest.calls) == 1
    now[0] += g.TTL_ERROR_S + 1
    rest.answers[None] = _raw()
    assert g.get_pr_preview("o", "r", "7")["state"] == "open"


def test_not_found_is_cached_for_ten_minutes(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(g, "_clock", lambda: now[0])
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    rest = _Rest({None: 404})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    for step in (0, g.TTL_ERROR_S + 1, g.TTL_NOT_FOUND_S - g.TTL_ERROR_S - 2):
        now[0] += step
        with pytest.raises(g.PrPreviewError) as info:
            g.get_pr_preview("o", "r", "7")
        assert info.value.status == 404
    assert len(rest.calls) == 1
    assert g.TTL_NOT_FOUND_S == 600.0
    now[0] += 2
    rest.answers[None] = _raw()
    assert g.get_pr_preview("o", "r", "7")["state"] == "open"
    assert len(rest.calls) == 2


def test_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(g, "BUDGET_ANON", (1000.0, 0.0))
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


# ── upstream budget ───────────────────────────────────────────────────────────


def _over_budget(fn):
    with pytest.raises(g.PrPreviewError) as info:
        fn()
    assert (info.value.status, info.value.detail) == (429, "GitHub rate limit reached")


def test_unauthenticated_budget_is_global_and_charged_only_upstream(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(g, "_clock", lambda: now[0])
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    rest = _Rest({None: _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    for n in range(1, 11):
        for _ in range(2):  # the second lookup is a cache hit, which is free
            _in_scope({}, f"/profiles/{n % 2}", lambda: g.get_pr_preview("o", "r", str(n)))
    assert len(rest.calls) == 10
    # Burst 10 spent, across profiles: unauthenticated GitHub limits the address, not the profile.
    _over_budget(lambda: _in_scope({}, "/profiles/other", lambda: g.get_pr_preview("o", "r", "11")))
    _over_budget(lambda: g.get_pr_preview("o", "r", "11"))  # the 429 was not cached …
    assert len(rest.calls) == 10
    now[0] += 120  # … and one lookup refills every two minutes
    assert g.get_pr_preview("o", "r", "11")["state"] == "open"
    _over_budget(lambda: g.get_pr_preview("o", "r", "12"))
    assert len(rest.calls) == 11


def test_authenticated_budget_is_per_profile_scope(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(g, "_clock", lambda: now[0])
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    rest = _Rest({"a-secret": _raw(), "b-secret": _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)

    def in_a(n):
        return _in_scope({"GH_TOKEN": "a-secret"}, "/profiles/a", lambda: g.get_pr_preview("o", "r", str(n)))

    for n in range(1, 31):
        in_a(n)
    _over_budget(lambda: in_a(31))
    # Another profile's token has its own budget.
    _in_scope({"GH_TOKEN": "b-secret"}, "/profiles/b", lambda: g.get_pr_preview("o", "r", "31"))
    now[0] += 6  # ten a minute
    assert in_a(31)["state"] == "open"
    _over_budget(lambda: in_a(32))
    assert len(rest.calls) == 32


def test_over_budget_answers_with_the_expired_preview(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(g, "_clock", lambda: now[0])
    monkeypatch.setattr(g, "BUDGET_ANON", (1.0, 0.0))
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    rest = _Rest({None: _raw(title="first answer")})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    g.get_pr_preview("o", "r", "7")
    now[0] += g.TTL_ACTIVE_S + 1
    rest.answers[None] = _raw(title="never asked")
    assert g.get_pr_preview("o", "r", "7")["title"] == "first answer"
    assert len(rest.calls) == 1


def test_coalesced_lookups_are_charged_once(monkeypatch):
    monkeypatch.setattr(g, "BUDGET_ANON", (1.0, 0.0))
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    started, release = threading.Event(), threading.Event()

    def slow(owner, repo, number, token):
        started.set()
        assert release.wait(timeout=5)
        return _raw()

    monkeypatch.setattr(g, "_rest_fetch", slow)
    results, errors = [], []

    def look():
        try:
            results.append(g.get_pr_preview("o", "r", "7"))
        except g.PrPreviewError as exc:
            errors.append(exc.status)

    threads = [threading.Thread(target=look) for _ in range(4)]
    threads[0].start()
    assert started.wait(timeout=5)
    for t in threads[1:]:
        t.start()
    release.set()
    for t in threads:
        t.join(timeout=5)
    assert (len(results), errors) == (4, [])


def test_clear_cache_resets_budgets_and_cooldowns(monkeypatch):
    monkeypatch.setattr(g, "BUDGET_ANON", (1.0, 0.0))
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    monkeypatch.setattr(g, "_rest_fetch", _Rest({None: _raw()}))
    g.get_pr_preview("o", "r", "1")
    _over_budget(lambda: g.get_pr_preview("o", "r", "2"))
    g._start_cooldown(("anon",), 600)
    g.clear_cache()
    assert g.get_pr_preview("o", "r", "2")["state"] == "open"


# ── GitHub rate-limit answers ─────────────────────────────────────────────────


def _headers(**values):
    message = email.message.Message()
    for name, value in values.items():
        message[name.replace("_", "-")] = str(value)
    return message


class _Urlopen:
    """Answers ``urlopen`` with queued (status, headers, body) tuples and records each request."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        status, headers, body = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if status >= 400:
            raise urllib.error.HTTPError(request.full_url, status, "error", headers, io.BytesIO(b"{}"))
        return _Response(headers, body)


class _Response:
    def __init__(self, headers, body):
        self.headers = headers
        self._body = body

    def read(self):
        return __import__("json").dumps(self._body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize(
    "status,headers",
    [
        (403, {"X_RateLimit_Remaining": 0, "X_RateLimit_Reset": 1_000_900}),
        (403, {"Retry_After": 900}),
        (429, {"Retry_After": 900}),
    ],
)
def test_rate_limit_answer_cools_down_until_reset_with_zero_upstream_calls(monkeypatch, status, headers):
    now = [0.0]
    monkeypatch.setattr(g, "_clock", lambda: now[0])
    monkeypatch.setattr(g, "_wall", lambda: 1_000_000.0)
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    monkeypatch.setattr(g, "_gh_path", lambda: "/usr/bin/gh")
    monkeypatch.setattr(g, "_gh_fetch", lambda *a: pytest.fail("a rate limit must not fan out to gh api"))
    upstream = _Urlopen((status, _headers(**headers), None), (200, _headers(), _raw()))
    monkeypatch.setattr(g.urllib.request, "urlopen", upstream)

    for n in ("7", "8", "7"):
        _over_budget(lambda: g.get_pr_preview("o", "r", n))  # 429, never 404
    assert len(upstream.requests) == 1
    now[0] += 899
    _over_budget(lambda: g.get_pr_preview("o", "r", "9"))
    assert len(upstream.requests) == 1
    now[0] += 2
    assert g.get_pr_preview("o", "r", "7")["state"] == "open"
    assert len(upstream.requests) == 2


@pytest.mark.parametrize("seconds,expected", [(5, 60.0), (90_000, 3600.0), (300, 300.0)])
def test_rate_limit_cooldown_is_clamped(monkeypatch, seconds, expected):
    monkeypatch.setattr(g, "_wall", lambda: 1_000_000.0)
    assert g._rate_limit_cooldown(429, _headers(Retry_After=seconds)) == expected
    reset = _headers(X_RateLimit_Remaining=0, X_RateLimit_Reset=1_000_000 + seconds)
    assert g._rate_limit_cooldown(403, reset) == expected


def test_permission_403_is_not_a_rate_limit():
    assert g._rate_limit_cooldown(403, _headers(X_RateLimit_Remaining=4000)) is None
    assert g._rate_limit_cooldown(403, None) is None
    assert g._rate_limit_cooldown(404, _headers(Retry_After=60)) is None


def test_cooldown_serves_the_expired_preview(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(g, "_clock", lambda: now[0])
    monkeypatch.setattr(g, "_wall", lambda: 1_000_000.0)
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    upstream = _Urlopen((200, _headers(), _raw(title="cached")), (429, _headers(Retry_After=600), None))
    monkeypatch.setattr(g.urllib.request, "urlopen", upstream)
    g.get_pr_preview("o", "r", "7")
    now[0] += g.TTL_ACTIVE_S + 1
    assert g.get_pr_preview("o", "r", "7")["title"] == "cached"  # the 429 itself
    assert g.get_pr_preview("o", "r", "7")["title"] == "cached"  # cooling down
    assert len(upstream.requests) == 2


def test_low_remaining_quota_stops_previews_until_reset(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(g, "_clock", lambda: now[0])
    monkeypatch.setattr(g, "_wall", lambda: 1_000_000.0)
    low = _headers(X_RateLimit_Limit=5000, X_RateLimit_Remaining=499, X_RateLimit_Reset=1_001_200)
    upstream = _Urlopen((200, low, _raw()))
    monkeypatch.setattr(g.urllib.request, "urlopen", upstream)

    def in_profile(n):
        return _in_scope({"GH_TOKEN": "a-secret"}, "/profiles/a", lambda: g.get_pr_preview("o", "r", str(n)))

    assert in_profile(1)["state"] == "open"  # the answer itself is kept
    assert upstream.requests[0].get_header("Authorization") == "Bearer a-secret"
    _over_budget(lambda: in_profile(2))
    now[0] += g.TTL_ACTIVE_S + 1
    assert in_profile(1)["state"] == "open"  # expired, served from cache
    assert len(upstream.requests) == 1
    now[0] = 1200 + 1
    assert in_profile(2)["state"] == "open"
    assert len(upstream.requests) == 2


def test_healthy_remaining_quota_keeps_going_upstream(monkeypatch):
    healthy = _headers(X_RateLimit_Limit=5000, X_RateLimit_Remaining=500, X_RateLimit_Reset=1)
    upstream = _Urlopen((200, healthy, _raw()))
    monkeypatch.setattr(g.urllib.request, "urlopen", upstream)
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    for n in (1, 2, 3):
        g.get_pr_preview("o", "r", str(n))
    assert len(upstream.requests) == 3


# ── one lookup, one upstream call ─────────────────────────────────────────────


@pytest.mark.parametrize("status", [429, 500, 502, 0])
def test_token_failure_that_is_not_about_credentials_does_not_retry_unauthenticated(monkeypatch, status):
    monkeypatch.setenv("GH_TOKEN", "env-secret")
    rest = _Rest({"env-secret": status, None: _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    with pytest.raises(g.PrPreviewError) as info:
        g.get_pr_preview("o", "r", "7")
    assert info.value.status == (429 if status == 429 else 502)
    assert [c[3] for c in rest.calls] == ["env-secret"]


def test_token_rate_limit_403_does_not_retry_unauthenticated(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "env-secret")
    rest = _Rest({None: _raw()})

    def fetch(owner, repo, number, token):
        rest.calls.append((owner, repo, number, token))
        if token:
            raise g._UpstreamError(403, 600.0)
        return _raw()

    monkeypatch.setattr(g, "_rest_fetch", fetch)
    _over_budget(lambda: g.get_pr_preview("o", "r", "7"))
    assert [c[3] for c in rest.calls] == ["env-secret"]


def test_denied_token_retries_unauthenticated(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "env-secret")
    rest = _Rest({"env-secret": 403, None: _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    assert g.get_pr_preview("o", "r", "7")["state"] == "open"
    assert [c[3] for c in rest.calls] == ["env-secret", None]


@pytest.mark.parametrize("status", [429, 500, 0])
def test_gh_api_never_runs_after_a_rate_limit_or_outage(monkeypatch, status):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    monkeypatch.setattr(g, "_gh_path", lambda: "/usr/bin/gh")
    monkeypatch.setattr(g, "_gh_fetch", lambda *a: pytest.fail("gh api must not run"))
    monkeypatch.setattr(g, "_rest_fetch", _Rest({None: status}))
    with pytest.raises(g.PrPreviewError) as info:
        g.get_pr_preview("o", "r", "7")
    assert info.value.status == (429 if status == 429 else 502)


def test_gh_api_runs_for_a_permission_403(monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)
    monkeypatch.setattr(g, "_gh_path", lambda: "/usr/bin/gh")
    monkeypatch.setattr(g, "_rest_fetch", _Rest({None: 403}))
    monkeypatch.setattr(g, "_gh_fetch", lambda o, r, n: _raw(state="closed"))
    assert g.get_pr_preview("o", "r", "7")["state"] == "closed"


def test_unauthenticated_cooldown_blocks_the_token_fallback(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "env-secret")
    rest = _Rest({"env-secret": 401, None: _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    g._start_cooldown(("anon",), 600)
    _over_budget(lambda: g.get_pr_preview("o", "r", "7"))
    assert [c[3] for c in rest.calls] == ["env-secret"]


@pytest.mark.parametrize("denied_status", [401, 403])
def test_token_fallback_is_bounded_by_the_unauthenticated_budget(monkeypatch, denied_status):
    monkeypatch.setenv("GH_TOKEN", "env-secret")
    monkeypatch.setattr(g, "BUDGET_ANON", (3, 1.0 / 120.0))
    rest = _Rest({"env-secret": denied_status, None: _raw()})
    monkeypatch.setattr(g, "_rest_fetch", rest)
    for n in range(1, 4):
        assert g.get_pr_preview("o", "r", str(n))["state"] == "open"
    _over_budget(lambda: g.get_pr_preview("o", "r", "4"))
    assert sum(1 for c in rest.calls if c[3] is None) == 3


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


def test_route_maps_a_rate_limit_to_429(client, monkeypatch):
    monkeypatch.setattr(g, "_read_gh_token", lambda: None)

    def fetch(owner, repo, number, token):
        raise g._UpstreamError(403, 600.0)

    monkeypatch.setattr(g, "_rest_fetch", fetch)
    res = client.get("/api/git/github-pr", params={"owner": "o", "repo": "r", "number": "7"})
    assert res.status_code == 429
    assert res.json()["detail"] == "GitHub rate limit reached"


def test_route_runs_at_most_four_lookups_at_once(monkeypatch):
    lock = threading.Lock()
    running = [0]
    peak = [0]
    # Lookups finish in groups of four: with the cap, exactly four run at once; without it, more
    # threads pile in before a group completes.
    group = threading.Barrier(4, timeout=5)

    def lookup(owner, repo, number):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        group.wait()
        with lock:
            running[0] -= 1
        return {"number": int(number)}

    monkeypatch.setattr(g, "get_pr_preview", lookup)

    async def burst():
        return await asyncio.gather(
            *(git_router.github_pr_preview_route("o", "r", str(n)) for n in range(1, 21))
        )

    # Two event loops: the cap is per loop, never bound to the first loop that used it.
    for _ in range(2):
        peak[0] = 0
        answers = asyncio.run(burst())
        assert [a["number"] for a in answers] == list(range(1, 21))
        assert peak[0] == 4  # capped, and the cap is actually used


def test_route_requires_auth():
    unauth = TestClient(web_server.app)
    assert unauth.get("/api/git/github-pr", params={"owner": "o", "repo": "r", "number": "7"}).status_code == 401
