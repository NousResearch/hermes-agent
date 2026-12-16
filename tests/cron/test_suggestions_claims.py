"""Cross-process claims on the suggestions store: real store files, real cron jobs, real processes.

Each decision on one record has exactly one winner across processes (one opened draft, one durable
job); a dismiss never undoes an accepted job; an accept that dies mid-flight is reconciled against
jobs.json instead of duplicated; a wedged lock holder fails the decision closed.
"""

import importlib
import multiprocessing
import os

import pytest

pytestmark = pytest.mark.platforms("posix")  # races real forked processes

_CTX = multiprocessing.get_context("fork") if hasattr(os, "fork") else None


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("model: test-model\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    import cron.suggestions as s
    importlib.reload(s)
    return s


def _job(store, key="race"):
    return store.add_suggestion(
        title="Race", description="d", source="catalog", dedup_key=key,
        job_spec={"prompt": "summarize the day", "schedule": "every 1d", "name": "Race", "deliver": "local"},
    )


def _race(target, args, n=6):
    """Run ``target(*args)`` in ``n`` processes released together; return their results."""
    barrier, out = _CTX.Barrier(n), _CTX.Queue()

    def child():
        barrier.wait(timeout=20)
        try:
            out.put(("ok", target(*args)))
        except Exception as exc:  # report, never hang the parent
            out.put(("err", repr(exc)))

    procs = [_CTX.Process(target=child) for _ in range(n)]
    for p in procs:
        p.start()
    results = [out.get(timeout=60) for _ in procs]
    for p in procs:
        p.join(10)
    assert [r for r in results if r[0] == "err"] == []
    return [r[1] for r in results]


def test_concurrent_processes_get_one_draft_and_one_job(store):
    from cron.jobs import load_jobs

    step = store.add_step_suggestion(title="Step", description="", source="catalog", draft="send it", dedup_key="s")
    opened = _race(lambda ref: store.open_step_draft(ref)["opened"], (step["id"],))
    assert sorted(opened) == [False] * 5 + [True]
    assert load_jobs() == []  # a step never schedules anything

    rec = _job(store)
    jobs = _race(lambda ref: (store.accept_suggestion(ref) or {}).get("id"), (rec["id"],))
    winners = [j for j in jobs if j]
    assert len(winners) == 1
    assert [j["id"] for j in load_jobs()] == winners
    assert store.get_suggestion(rec["id"])["job_id"] == winners[0]


def test_dismiss_racing_accept_never_changes_an_accepted_job(store):
    from cron.jobs import load_jobs

    for round_no in range(4):
        rec = _job(store, key=f"k{round_no}")

        def decide(ref, idx):
            return store.dismiss_suggestion(ref) if idx % 2 else bool(store.accept_suggestion(ref))

        barrier, out = _CTX.Barrier(4), _CTX.Queue()

        def child(i, ref=rec["id"]):
            barrier.wait(timeout=20)
            out.put(decide(ref, i))

        procs = [_CTX.Process(target=child, args=(i,)) for i in range(4)]
        for p in procs:
            p.start()
        results = [out.get(timeout=60) for _ in procs]
        for p in procs:
            p.join(10)
        final = store.get_suggestion(rec["id"])
        assert results.count(True) == 1  # exactly one decision won
        mine = [j for j in load_jobs() if j["id"] == final.get("job_id")]
        if final["status"] == "accepted":
            assert len(mine) == 1
            assert store.dismiss_suggestion(rec["id"]) is False  # late dismiss: still accepted
            assert store.get_suggestion(rec["id"])["status"] == "accepted"
        else:
            assert final["status"] == "dismissed" and "job_id" not in final
    assert len(load_jobs()) == len({j["id"] for j in load_jobs()})


@pytest.mark.parametrize("die_after_create", [True, False])
def test_accept_that_died_mid_flight_is_reconciled_not_duplicated(store, die_after_create):
    from cron.jobs import load_jobs
    from cron import scheduler

    rec = _job(store)

    def dying_accept():
        real = scheduler.create_job_with_scheduler_registration

        def create_then_die(**spec):
            if die_after_create:
                real(**spec)
            os._exit(0)  # holder dies inside the lock; the OS drops its flock

        scheduler.create_job_with_scheduler_registration = create_then_die
        store.accept_suggestion(rec["id"])

    proc = _CTX.Process(target=dying_accept)
    proc.start()
    proc.join(30)
    claimed = next(r for r in store._load_raw()["suggestions"] if r["id"] == rec["id"])
    assert claimed["status"] == "pending" and claimed.get("accepting_at")
    assert len(load_jobs()) == (1 if die_after_create else 0)

    job = store.accept_suggestion(rec["id"])
    assert (job is None) is die_after_create  # an adopted job is reported as already accepted
    assert len(load_jobs()) == 1
    final = store.get_suggestion(rec["id"])
    assert final["status"] == "accepted" and final["job_id"] == load_jobs()[0]["id"]
    assert "accepting_at" not in final


def _die_mid_accept(store, ref, *, origin, after_create):
    """A real process accepts ``ref`` from ``origin`` and dies inside the lock, before (or after)
    create_job persists the job, never recording the outcome."""
    from cron import scheduler

    def dying_accept():
        real = scheduler.create_job_with_scheduler_registration

        def create_then_die(**spec):
            if after_create:
                real(**spec)
            os._exit(0)

        scheduler.create_job_with_scheduler_registration = create_then_die
        store.accept_suggestion(ref, origin=origin)

    proc = _CTX.Process(target=dying_accept)
    proc.start()
    proc.join(30)


def test_interrupted_accept_is_settled_before_preview_dismiss_or_retry_elsewhere(store):
    """Telegram's accept created the job and died. From Slack the suggestion must read as accepted
    (no preview promising Slack), a dismiss must not report success over the live job, and a retry
    must neither adopt it as if it went to Slack nor create a second one."""
    from cron.jobs import load_jobs
    from hermes_cli.suggestions_cmd import handle_suggestions_command

    rec = store.add_suggestion(
        title="Brief", description="", source="catalog", dedup_key="brief",
        job_spec={"prompt": "daily brief", "schedule": "every 1d", "name": "Brief"})
    telegram = {"platform": "telegram", "chat_id": "111"}
    slack = {"platform": "slack", "chat_id": "C222"}
    _die_mid_accept(store, rec["id"], origin=telegram, after_create=True)
    [job] = load_jobs()

    shown = handle_suggestions_command(f"accept {rec['id']}", origin=slack, surface="gateway")
    assert "already accepted" in shown and "slack" not in shown.lower()
    assert handle_suggestions_command("", origin=slack, surface="gateway").startswith("No suggestions")
    assert store.dismiss_suggestion(rec["id"]) is False

    def guard(_record):
        raise AssertionError("a Slack review must never be checked against Telegram's job")

    assert store.accept_suggestion(rec["id"], origin=slack, guard=guard) is None
    final = store.get_suggestion(rec["id"])
    assert final["status"] == "accepted" and final["job_id"] == job["id"]
    assert [(j["id"], j["origin"]["platform"]) for j in load_jobs()] == [(job["id"], "telegram")]


def test_dead_claim_adopts_only_the_job_it_created(store):
    """Reconciliation matches the claim's own id, never a look-alike job; a legacy claim (no id)
    with a plausible candidate fails closed instead of guessing."""
    from cron.jobs import create_job, load_jobs
    from cron import scheduler

    rec = _job(store)

    def die_before_create():
        scheduler.create_job_with_scheduler_registration = lambda **spec: os._exit(0)
        store.accept_suggestion(rec["id"])

    proc = _CTX.Process(target=die_before_create)
    proc.start()
    proc.join(30)
    assert next(r for r in store._load_raw()["suggestions"] if r["id"] == rec["id"]).get("accepting_at")
    # The user schedules an identical job by hand after the dead claim: it is not the suggestion's.
    mine = create_job(prompt="summarize the day", schedule="every 1d", name="Race", deliver="local")
    job = store.accept_suggestion(rec["id"])
    assert job["id"] != mine["id"]
    assert sorted(j["id"] for j in load_jobs()) == sorted([mine["id"], job["id"]])

    legacy = _job(store, key="legacy")
    with store._store_lock():
        raw = store._load_raw()["suggestions"]
        next(r for r in raw if r["id"] == legacy["id"])["accepting_at"] = "2000-01-01T00:00:00+00:00"
        store._save_raw(raw)
    with pytest.raises(store.SuggestionClaimAmbiguous):
        store.accept_suggestion(legacy["id"])
    assert len(load_jobs()) == 2 and store.get_suggestion(legacy["id"])["status"] == "pending"
    assert store.dismiss_suggestion(legacy["id"]) is True


@pytest.mark.parametrize("claimed_at,job_created_at,job_prompt", [
    ("2026-12-15T09:00:00+00:00", "2026-12-15T09:00:01", "summarize the day"),  # naive vs aware
    ("2026-12-15T09:00:00", "2026-12-15T09:00:01", "summarize the week instead"),  # edited since
    ("not a time", "2026-12-15T08:00:00", "unrelated"),  # claim time unreadable
])
def test_legacy_claim_fails_closed_on_any_job_it_could_have_created(store, claimed_at, job_created_at, job_prompt):
    """A claim from before claim ids has no identity: any unstamped job not provably older than the
    claim (timestamps that cannot be ordered, or a job edited after creation) refuses the accept."""
    import json

    from cron.jobs import create_job, load_jobs

    legacy = _job(store, key="legacy")
    with store._store_lock():
        raw = store._load_raw()["suggestions"]
        next(r for r in raw if r["id"] == legacy["id"])["accepting_at"] = claimed_at
        store._save_raw(raw)
    create_job(prompt=job_prompt, schedule="every 1d", name="Mine", deliver="local")
    jobs_file = store._current_suggestions_file().parent / "jobs.json"
    data = json.loads(jobs_file.read_text(encoding="utf-8"))
    data["jobs"][0]["created_at"] = job_created_at
    jobs_file.write_text(json.dumps(data), encoding="utf-8")
    before = jobs_file.read_bytes()

    with pytest.raises(store.SuggestionClaimAmbiguous):
        store.accept_suggestion(legacy["id"])
    assert jobs_file.read_bytes() == before and len(load_jobs()) == 1
    assert store.get_suggestion(legacy["id"])["status"] == "pending"


def test_failed_create_releases_claim_and_wedged_holder_fails_closed(store, monkeypatch):
    from cron.jobs import load_jobs

    bad = store.add_suggestion(
        title="Bad", description="", source="catalog", dedup_key="bad",
        job_spec={"prompt": "x", "schedule": "not a schedule"},
    )
    with pytest.raises(ValueError):
        store.accept_suggestion(bad["id"])
    assert "accepting_at" not in store.get_suggestion(bad["id"])
    assert store.get_suggestion(bad["id"])["status"] == "pending"

    rec = _job(store)
    held, release = _CTX.Event(), _CTX.Event()

    def holder():
        with store._store_lock():
            held.set()
            release.wait(30)

    proc = _CTX.Process(target=holder)
    proc.start()
    try:
        assert held.wait(20)
        monkeypatch.setattr(store, "_STORE_LOCK_TIMEOUT_SECONDS", 0.3)
        with pytest.raises(store.SuggestionStoreBusy):
            store.accept_suggestion(rec["id"])
        with pytest.raises(store.SuggestionStoreBusy):
            store.dismiss_suggestion(rec["id"])
    finally:
        release.set()
        proc.join(10)
    assert store.get_suggestion(rec["id"])["status"] == "pending" and load_jobs() == []
    assert store.accept_suggestion(rec["id"]) is not None  # holder gone: the lock is free again
