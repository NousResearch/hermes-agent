"""A stored Kimi Code / Z.AI key keeps the endpoint its key works on (#5908, #91846).

Z.AI detection runs in the background (``hermes_cli.auth_zai_kimi``): a request never waits on it.
"""

from __future__ import annotations

import json
import random
import threading
import time

import pytest

_KEY_ENV = ("KIMI_API_KEY", "KIMI_CODING_API_KEY", "KIMI_CN_API_KEY", "KIMI_BASE_URL",
            "GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY", "GLM_BASE_URL")
_GENERIC, _CODING = "https://api.z.ai/api/paas/v4", "https://api.z.ai/api/coding/paas/v4"


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in _KEY_ENV:
        monkeypatch.delenv(name, raising=False)
    import hermes_cli.auth_zai_kimi as zai_kimi
    monkeypatch.setattr(zai_kimi, "_zai_jobs", {})
    monkeypatch.setattr(zai_kimi, "_zai_next_job_at", {})
    return home


def _settle_detections():
    """Wait for the background detections started so far (a test may wait; a request never does)."""
    import hermes_cli.auth_zai_kimi as zai_kimi
    for job in list(zai_kimi._zai_jobs.values()):
        job.join(10)


class _Resp:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = {} if body is None else body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def _coding_plan_post(url, **_kw):
    """A Global Coding Plan key: 200 on its Coding Plan endpoint, 429/1113 everywhere else."""
    return _Resp(200) if url.startswith(_CODING + "/") else _Resp(429, {"error": {"code": "1113"}})


@pytest.mark.parametrize(("provider", "api_key", "model_base_url", "expected"), [
    ("kimi-coding", "sk-kimi-test", "", "https://api.kimi.com/coding"),
    ("kimi-coding-cn", "sk-kimi-test", "", "https://api.kimi.com/coding"),
    ("kimi-coding", "legacy-moonshot-key", "", "https://api.moonshot.ai/v1"),
    ("zai", "id.codingplan", "", _CODING),
    # model.base_url proxies rows left at the registry default, so the default is kept.
    ("kimi-coding", "sk-kimi-test", "https://kimi-proxy.example/v1", "https://api.moonshot.ai/v1"),
    ("kimi-coding", "sk-kimi-test", "https://api.moonshot.ai/v1", "https://api.kimi.com/coding"),
])
def test_auth_add_stores_the_endpoint_the_key_works_on(hermes_home, monkeypatch, provider, api_key, model_base_url, expected):
    if model_base_url:
        model = {"provider": provider, "default": "kimi-for-coding", "base_url": model_base_url}
        (hermes_home / "config.yaml").write_text(json.dumps({"model": model}), encoding="utf-8")
    import hermes_cli.auth_zai_kimi as zai_kimi
    monkeypatch.setattr(zai_kimi.httpx, "post", _coding_plan_post)
    from hermes_cli.auth_commands import auth_add_command

    args = type("Args", (), {"provider": provider, "auth_type": "api-key", "api_key": api_key, "label": "manual"})()
    auth_add_command(args)

    rows = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"][provider]
    assert [row["base_url"] for row in rows] == [expected]


_PROXY = "https://kimi-proxy.example/v1"


@pytest.mark.parametrize(("provider", "api_key", "stored", "model_base_url", "expected"), [
    ("kimi-coding", "sk-kimi-test", "https://api.moonshot.ai/v1", "", "https://api.kimi.com/coding"),
    ("kimi-coding-cn", "sk-kimi-test", "https://api.moonshot.cn/v1", "", "https://api.kimi.com/coding"),
    ("kimi-coding", "sk-kimi-test", _PROXY, "", _PROXY),
    ("kimi-coding", "sk-kimi-test", "https://api.moonshot.ai/v1", _PROXY, _PROXY),
    # The model picker saves the registry default; that is no proxy.
    ("kimi-coding", "sk-kimi-test", "https://api.moonshot.ai/v1", "https://api.moonshot.ai/v1", "https://api.kimi.com/coding"),
    ("kimi-coding", "legacy-moonshot-key", "https://api.moonshot.ai/v1", "", "https://api.moonshot.ai/v1"),
    # A Z.AI row stored at a generic endpoint (e.g. added during a Coding Plan outage) is no verdict.
    ("zai", "id.codingplan", _GENERIC, "", _CODING),
    ("zai", "id.codingplan", "https://open.bigmodel.cn/api/paas/v4", "", _CODING),
    ("zai", "id.codingplan", _PROXY, "", _PROXY),
])
def test_runtime_routes_pool_rows_stamped_with_the_registry_default(
        hermes_home, monkeypatch, provider, api_key, stored, model_base_url, expected):
    import hermes_cli.auth_zai_kimi as zai_kimi
    monkeypatch.setattr(zai_kimi.httpx, "post", _coding_plan_post)
    row = {"id": "row1", "label": "old", "auth_type": "api_key", "priority": 0, "source": "manual",
           "access_token": api_key, "base_url": stored}
    store = json.dumps({"version": 1, "credential_pool": {provider: [row]}})
    (hermes_home / "auth.json").write_text(store, encoding="utf-8")
    model = {"provider": provider, "default": "kimi-for-coding", "base_url": model_base_url}
    (hermes_home / "config.yaml").write_text(json.dumps({"model": model}), encoding="utf-8")
    from hermes_cli.runtime_provider import resolve_runtime_provider

    resolve_runtime_provider(requested=provider)  # a Z.AI row's first request starts its detection
    _settle_detections()
    runtime = resolve_runtime_provider(requested=provider)
    assert (runtime["api_key"], runtime["base_url"].rstrip("/")) == (api_key, expected)


@pytest.mark.parametrize(("provider", "env_var", "model_base_url", "expected"), [
    ("kimi-coding-cn", "KIMI_CN_API_KEY", _PROXY, _PROXY),
    ("kimi-coding-cn", "KIMI_CN_API_KEY", "", "https://api.kimi.com/coding"),
    ("kimi-coding", "KIMI_API_KEY", _PROXY, _PROXY),
    ("kimi-coding", "KIMI_API_KEY", "", "https://api.kimi.com/coding"),
])
def test_env_seeded_kimi_key_keeps_the_configured_model_proxy(
        hermes_home, monkeypatch, provider, env_var, model_base_url, expected):
    """A Kimi env key under an explicit model.base_url stays proxied, as before key routing;
    without one the key goes to the endpoint it works on."""
    monkeypatch.setenv(env_var, "sk-kimi-test")
    model = {"provider": provider, "default": "kimi-for-coding", "base_url": model_base_url}
    (hermes_home / "config.yaml").write_text(json.dumps({"model": model}), encoding="utf-8")
    from hermes_cli.runtime_provider import resolve_runtime_provider

    runtime = resolve_runtime_provider(requested=provider)
    assert (runtime["api_key"], runtime["base_url"].rstrip("/")) == ("sk-kimi-test", expected)


def test_zai_pool_load_never_probes_and_each_used_row_is_detected_once(hermes_home, monkeypatch):
    """Pool load and the surfaces that only report (gateway readiness, doctor's aux check) send no
    request. Whichever row a request uses (the pick, a rotation target, the auxiliary client's pick,
    an env-seeded key) starts its key's detection in the background, once per key, without waiting;
    the saved verdict then moves every row, and a final Coding Plan verdict is not probed again. A
    hand-edited legacy slot whose key hash is no string is read as absent."""
    import hermes_cli.auth_zai_kimi as zai_kimi
    from agent.auxiliary_client import _pool_runtime_base_url, _select_pool_entry
    from agent.credential_pool import load_pool
    from hermes_cli.doctor_config import _validate_auxiliary_config
    from hermes_cli.runtime_readiness import check_runtime_readiness
    posts = []  # (endpoint, key) per probe
    monkeypatch.setattr(zai_kimi.httpx, "post", lambda url, **kw: posts.append(
        (url.rsplit("/chat/", 1)[0], kw["headers"]["Authorization"][len("Bearer "):])) or _coding_plan_post(url))
    rows = [{"id": f"row{i}", "label": f"k{i}", "auth_type": "api_key", "priority": i, "source": "manual",
             "access_token": key, "base_url": _GENERIC} for i, key in enumerate(("id.keyA", "id.keyB"))]
    corrupt = {"zai": {"detected_endpoint": {"key_hash": ["x"], "base_url": _CODING}}}
    store = {"version": 1, "credential_pool": {"zai": rows}, "providers": corrupt}
    (hermes_home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    config = {"model": {"provider": "zai"}, "auxiliary": {"compression": {"provider": "zai", "model": "glm-5"}}}
    (hermes_home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("GLM_API_KEY", "id.envC")

    for _ in range(2):
        assert {e.base_url for e in load_pool("zai").entries()} == {_GENERIC}
    assert check_runtime_readiness("zai")["ok"] is True
    _validate_auxiliary_config(str(hermes_home / "config.yaml"), [])
    _settle_detections()
    assert posts == []

    _present, aux_entry = _select_pool_entry("zai", "glm-5")
    assert _pool_runtime_base_url(aux_entry).rstrip("/") == _GENERIC  # it did not wait for the detection
    pool = load_pool("zai")
    used = [pool.select()]
    while (rotated := pool.mark_exhausted_and_rotate(status_code=429, api_key_hint=used[-1].access_token)) is not None:
        used.append(rotated)
    _settle_detections()
    keys = ["id.envC", "id.keyA", "id.keyB"]
    assert sorted({e.access_token for e in used}) == keys
    assert sorted(key for endpoint, key in posts if endpoint == _CODING) == keys  # one detection per key
    assert {e.base_url for e in load_pool("zai").entries()} == {_CODING}  # pool load applies the saved verdicts
    for key in keys:
        assert zai_kimi.detect_cached_zai_base_url(key, _GENERIC) == _CODING
    _settle_detections()
    assert sorted(key for endpoint, key in posts if endpoint == _CODING) == keys


# ---- property: one day of requests over a matrix of endpoint behaviours ------------------------

_PROBE_TIMEOUT = 8.0
_SLOW = 4.5  # longer than the old 4 s request budget
_BEHAVIOURS = ("fast", "slow", "hang", "401", "1113", "malformed")


class _SimClock:
    """The wall clock of ``hermes_cli.auth_zai_kimi``. A stubbed endpoint answers once the clock
    passes the answer's due time, so a day of 5-minute requests runs in seconds."""

    def __init__(self):
        self.now = 1_900_000_000.0
        self.cond = threading.Condition()
        self.events = 0  # bumped by every stub entry, answer and exit
        self.inflight = 0
        self.dues: list[float] = []  # due time of each probe waiting on the clock
        self._settled = None

    def time(self):
        return self.now

    def __getattr__(self, name):  # monotonic, sleep, perf_counter stay real
        return getattr(time, name)

    def _advance_to(self, when):
        with self.cond:
            self.now = max(self.now, when)
            self.cond.notify_all()

    def run_for(self, seconds, jobs):
        """Advance *seconds*, stopping at every probe's due time so each answers when it is due."""
        target = self.now + seconds
        while True:
            with self.cond:
                due = min((d for d in self.dues if d <= target), default=None)
            if due is None:
                break
            self._advance_to(due)
            self.quiesce(jobs())
        self._advance_to(target)
        self.quiesce(jobs())

    def wait_until(self, due):
        with self.cond:
            self.dues.append(due)
            self.cond.wait_for(lambda: self.now >= due)
            self.dues.remove(due)
            self.events += 1

    def quiesce(self, jobs):
        """Return once every background thread is done or waiting on the clock."""
        ids = frozenset(id(job) for job in jobs)
        with self.cond:
            if not any(due <= self.now for due in self.dues) and (self.events, ids) == self._settled:
                return  # nothing woke and nothing started since the last quiet point
        stable, last = 0, None
        for _poll in range(5000):  # 10 s at most
            time.sleep(0.002)
            with self.cond:
                key = (self.events, self.inflight == len(self.dues))
            stable = stable + 1 if key == last and key[1] else 0
            last = key
            if stable == 3:  # three polls with every probe waiting on the clock and nothing moving
                break
        self._settled = (self.events, ids)


def _answer(behaviour, serves_model):
    """``(delay_s, response or None for no answer)`` of one probe."""
    if behaviour in ("fast", "slow"):
        if not serves_model:
            return 0.2, _Resp(400, {"error": {"code": "1211"}})  # unknown model: a definite no
        return (0.2 if behaviour == "fast" else _SLOW), _Resp(200)
    return {
        "hang": (float("inf"), None),
        "401": (0.2, _Resp(401, {"error": {"code": "1000"}})),
        "1113": (0.2, _Resp(429, {"error": {"code": "1113"}})),
        "malformed": (0.2, _Resp(429, RecursionError("deeply nested body"))),
    }[behaviour]


def _serves(ep_id, model, plan):
    """Generic endpoints take any model; Coding Plan endpoints take the plan's (an older plan: glm-4.7)."""
    return not ep_id.startswith("coding-") or plan == "current" or model == "glm-4.7"


def _main_pick(endpoints, behaviours, plan):
    """main's detection: the first endpoint, in priority order, where a model answers 200 in time."""
    serving = [url for (ep_id, url, models, _label), b in zip(endpoints, behaviours)
               if b in ("fast", "slow") and any(_serves(ep_id, m, plan) for m in models)]
    return serving[0] if serving else None, len(serving)  # each serving endpoint bills one 200


def _simulate_day(hermes_home, monkeypatch, behaviours, kind, plan):
    """One request every 5 minutes for 24 h; a request that hits a plan error fails like the real one."""
    import httpx
    import hermes_cli.auth_zai_kimi as zai_kimi
    from agent.credential_pool import load_pool
    from agent import credential_pool
    clock = _SimClock()
    monkeypatch.setattr(zai_kimi, "time", clock)
    monkeypatch.setattr(credential_pool, "time", clock)  # cooldowns run on the same day
    monkeypatch.setattr("os.fsync", lambda _fd: None)  # 288 pool writes; durability is not under test
    by_url = {ep[1]: (ep[0], b) for ep, b in zip(zai_kimi.ZAI_ENDPOINTS, behaviours)}
    probes, jobs = [], []
    run = zai_kimi._run_zai_detection
    monkeypatch.setattr(zai_kimi, "_run_zai_detection", lambda *a: jobs.append(clock.now) or run(*a))

    def post(url, json=None, timeout=None, **_kw):
        ep_id, behaviour = by_url[url.rsplit("/chat/completions", 1)[0]]
        delay, resp = _answer(behaviour, _serves(ep_id, json["model"], plan))
        with clock.cond:
            clock.inflight += 1
            clock.events += 1
        try:
            clock.wait_until(clock.now + min(delay, timeout))
            probes.append((ep_id, "timeout" if resp is None else resp.status_code))
            if resp is None:
                raise httpx.ReadTimeout("stub: no answer")
            return resp
        finally:
            with clock.cond:
                clock.inflight -= 1
                clock.events += 1

    monkeypatch.setattr(zai_kimi.httpx, "post", post)
    key = "id.matrix"
    store = {"version": 1}
    if kind == "env":
        monkeypatch.setenv("GLM_API_KEY", key)
    else:
        store["credential_pool"] = {"zai": [{"id": "r0", "label": "k", "auth_type": "api_key", "priority": 0,
                                             "source": "manual", "access_token": key, "base_url": _GENERIC}]}
    (hermes_home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    (hermes_home / "config.yaml").write_text(json.dumps({"model": {"provider": "zai", "default": "glm-4.7"}}), encoding="utf-8")

    requests, verdicts = [], []
    try:
        for _step in range(24 * 12):
            clock.run_for(300, jobs=lambda: list(zai_kimi._zai_jobs.values()))
            verdicts.append(zai_kimi._zai_entry(zai_kimi._zai_key_hash(key)).get("base_url"))
            started = time.perf_counter()
            pool = load_pool("zai")
            entry = pool.select()
            took = time.perf_counter() - started
            if entry is None:  # cooling down after a failed request
                continue
            requests.append((entry.base_url.rstrip("/"), took))
            behaviour = by_url.get(entry.base_url.rstrip("/"), ("", "fast"))[1]
            if behaviour in ("401", "1113"):
                status, code = (401, "1000") if behaviour == "401" else (429, "1113")
                pool.mark_exhausted_and_rotate(status_code=status, error_context={"reason": code}, api_key_hint=key)
    finally:
        for _ in range(50):  # let every job finish, so none writes into the next test's home
            clock.run_for(len(zai_kimi.ZAI_ENDPOINTS[0][2]) * _PROBE_TIMEOUT, jobs=lambda: list(zai_kimi._zai_jobs.values()))
            if not any(job.is_alive() for job in zai_kimi._zai_jobs.values()):
                break
    return requests, verdicts, probes, jobs


def _matrix_cases():
    named = [  # the review's scenarios, then the edges
        (("slow", "fast", "slow", "401"), "env", "current"),        # slow200: a Coding Plan 200 takes 4.5 s
        (("slow", "401", "slow", "401"), "manual", "older"),        # slow_old: a glm-4.7-only plan
        (("slow", "401", "1113", "401"), "env", "older"),           # slow_old_nobal: no wallet balance
        (("hang", "fast", "hang", "1113"), "manual", "current"),    # cn_hang: api.z.ai blackholed
        (("malformed", "fast", "fast", "fast"), "env", "current"),  # an unreadable reply is no verdict
        (("1113", "1113", "fast", "fast"), "manual", "current"),    # no Coding Plan: generic is right
        (("hang", "hang", "hang", "hang"), "env", "current"),       # nothing ever answers
    ]
    rng = random.Random(20261201)
    sampled = [(tuple(rng.choice(_BEHAVIOURS) for _ in range(4)), rng.choice(("env", "manual")),
                rng.choice(("current", "older"))) for _ in range(5)]
    return named + sampled


@pytest.mark.parametrize(("behaviours", "kind", "plan"), _matrix_cases())
def test_zai_detection_never_blocks_a_request_and_ends_at_mains_pick(hermes_home, monkeypatch, behaviours, kind, plan):
    """For each behaviour of (coding-global, coding-cn, global, cn) x key kind x plan, over 24 h of
    requests: no request waits on detection; the key ends at main's eventual pick; the billed probes
    (200s) are at most main's one detection; detections are bounded by the recheck backoff; and once a
    Coding Plan endpoint has answered 200, no verdict and no later request is a generic endpoint."""
    import hermes_cli.auth_zai_kimi as zai_kimi
    requests, verdicts, probes, jobs = _simulate_day(hermes_home, monkeypatch, behaviours, kind, plan)
    main_pick, main_billed = _main_pick(zai_kimi.ZAI_ENDPOINTS, behaviours, plan)
    generic = {ep[1] for ep in zai_kimi.ZAI_ENDPOINTS if not ep[0].startswith("coding-")}

    assert max(took for _url, took in requests) < 0.5
    assert requests[-1][0] == (main_pick or _GENERIC)
    assert sum(1 for _ep, status in probes if status == 200) <= main_billed
    assert len(jobs) <= 30  # one detection, then rechecks at 300 s doubling to 1 h
    if any(ep.startswith("coding-") and status == 200 for ep, status in probes):
        assert not set(verdicts) & generic
        first_coding = next(i for i, (url, _took) in enumerate(requests) if url not in generic)
        assert not [url for url, _took in requests[first_coding:] if url in generic]
