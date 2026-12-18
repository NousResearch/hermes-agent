"""The green run leaves an uncommitted Immediate Store draft; publication commits it."""
import json

import pytest


class _Cli:
    """Stands in for the msstore CLI. Records every argv it is handed."""

    def __init__(self, status="Published", *, mode="Immediate", claim_tag=None):
        self.events = []
        self.status = status
        self.mode = mode
        self.claim_tag = claim_tag

    def __call__(self, argv):
        name = " ".join(argv)
        if argv[:3] == ["msstore", "submission", "status"]:
            # The real CLI prints Spectre markup for an MSIX app, never JSON, and nothing
            # when no submission is pending (rc.12-v0.21.7: "unreadable submission status: ''").
            self.events.append(("status", name))
            return f"Submission Status = {self.status}\n"
        if argv[:3] == ["msstore", "submission", "get"]:
            self.events.append(("get", name))
            uploaded = any(kind == "submit" for kind, _ in self.events)
            status = "PendingCommit" if uploaded else self.status
            # The CLI serializes .NET property names (rc.13-v0.21.7: '{"Id": ..., "ApplicationCategory": ...').
            return json.dumps({
                "Status": status, "TargetPublishMode": "Immediate" if uploaded else self.mode,
                "NotesForCertification": json.dumps({"claimTag": self.claim_tag})
                if self.claim_tag and not uploaded else "",
                "FriendlyName": "Submission 2", "Listings": {}})
        if argv[:3] == ["msstore", "submission", "delete"]:
            self.events.append(("delete-pending", name))
            return ""
        if argv[:3] == ["msstore", "submission", "update"]:
            self.events.append(("update", name))
            self.updated = json.loads(argv[4])
            return ""
        if argv[:3] == ["msstore", "submission", "publish"]:
            self.events.append(("commit", name))
            return ""
        if argv[:2] == ["msstore", "publish"]:
            self.events.append(("submit", name))
            return ""
        raise AssertionError(argv)

    def names(self):
        return [name for _kind, name in self.events]


def _names(cli):
    return cli.names()


def test_submit_leaves_an_uncommitted_immediate_draft_for_the_publication_pass():
    from scripts.releases.store import submit

    cli = _Cli()
    result = submit("verified/Store-1.2.3.msixbundle", product_id="9NTEST", run=cli)
    names = cli.names()
    upload = names.index("msstore publish verified/Store-1.2.3.msixbundle --appId 9NTEST --noCommit")
    update = next(i for i, n in enumerate(names) if n.startswith("msstore submission update 9NTEST "))
    assert upload < update == len(names) - 1
    # Committing held would need Publish now by hand: the API refuses to change a committed
    # submission (409 InvalidState), so only the publication pass commits.
    assert "msstore submission publish 9NTEST" not in names
    assert result["committed"] is False
    # The CLI's own spelling is kept, so update does not get two publish-mode keys.
    assert cli.updated["TargetPublishMode"] == "Immediate" and "targetPublishMode" not in cli.updated


@pytest.mark.parametrize("status", ["PendingCommit", "CommitFailed", "CertificationFailed",
                                    "PreProcessingFailed", "ReleaseFailed", "Canceled"])
def test_submit_replaces_a_draft_or_failed_submission(status):
    from scripts.releases.store import submit

    cli = _Cli(status)
    submit("verified/Store-1.2.3.msixbundle", product_id="9NTEST", run=cli)
    names = cli.names()
    delete = names.index("msstore submission delete 9NTEST --no-confirm")
    assert delete < next(i for i, n in enumerate(names) if n.startswith("msstore publish "))


@pytest.mark.parametrize("status", ["Published", "None"])
def test_submit_leaves_a_settled_submission_alone(status):
    from scripts.releases.store import submit

    cli = _Cli(status)
    submit("verified/Store-1.2.3.msixbundle", product_id="9NTEST", run=cli)
    assert not any(name.startswith("msstore submission delete") for name in cli.names())


@pytest.mark.parametrize("status", ["CommitStarted", "Certification", "Release", "Publishing"])
def test_submit_refuses_to_clobber_an_earlier_release_on_its_way_live(status):
    from scripts.releases.store import StoreError, submit

    cli = _Cli(status)
    with pytest.raises(StoreError, match="rerun stable-store"):
        submit("verified/Store-1.2.3.msixbundle", product_id="9NTEST", run=cli)
    assert cli.names() == ["msstore submission get 9NTEST"]


@pytest.mark.parametrize("status", ["Certification", "Release"])
def test_submit_replaces_an_abandoned_claims_held_submission(status):
    from scripts.releases.store import submit

    prior_claim = "rc.1-v0.21.5"
    next_claim = "rc.2-v0.21.5"
    cli = _Cli(status, mode="Manual", claim_tag=prior_claim)
    checked = []

    def is_abandoned(claim_tag):
        checked.append(claim_tag)
        return claim_tag == prior_claim

    submit("verified/Store-next.msixbundle", product_id="9NTEST", claim_tag=next_claim,
           is_abandoned=is_abandoned, run=cli)

    names = cli.names()
    assert checked == [prior_claim]
    assert names.index("msstore submission delete 9NTEST --no-confirm") < names.index(
        "msstore publish verified/Store-next.msixbundle --appId 9NTEST --noCommit")
    assert names[-1].startswith("msstore submission update 9NTEST ")
    assert cli.updated["TargetPublishMode"] == "Immediate"
    # Bind the new upload before the publication pass commits it.
    assert json.loads(cli.updated["NotesForCertification"])["claimTag"] == next_claim
    assert "notesForCertification" not in cli.updated


def test_submit_keeps_a_draft_another_outstanding_claim_still_owns():
    # The draft is uploaded before the tests finish: an outstanding claim's draft may still
    # publish, so a later attempt's upload must not replace it.
    from scripts.releases.store import StoreError, submit

    cli = _Cli("PendingCommit", claim_tag="rc.1-v1.2.3")
    with pytest.raises(StoreError, match="rc.1-v1.2.3, which is still outstanding"):
        submit("verified/Store-next.msixbundle", product_id="9NTEST", claim_tag="rc.1-v1.2.4",
               is_outstanding=lambda claim_tag: claim_tag == "rc.1-v1.2.3", run=cli)
    assert cli.names() == ["msstore submission get 9NTEST"]
    # Once that claim is published or abandoned, its draft is replaced as before.
    cli = _Cli("PendingCommit", claim_tag="rc.1-v1.2.3")
    submit("verified/Store-next.msixbundle", product_id="9NTEST", claim_tag="rc.1-v1.2.4",
           is_outstanding=lambda claim_tag: False, run=cli)
    assert "msstore submission delete 9NTEST --no-confirm" in cli.names()


def test_is_outstanding_reads_the_claim_marker_and_final_tag(monkeypatch):
    from scripts.releases import store

    remote = {"refs/tags/rc.1-v1.2.3": "a" * 40}
    monkeypatch.setattr(store, "_cli_run", lambda argv: "".join(
        f"{remote[ref]}\t{ref}\n" for ref in argv[4:] if ref in remote))
    assert store._is_outstanding("rc.1-v1.2.3")
    remote["refs/tags/v1.2.3"] = "b" * 40
    assert not store._is_outstanding("rc.1-v1.2.3")


@pytest.mark.parametrize("status,mode,owner,marked_claim", [
    ("Release", "Manual", "rc.1-v0.21.5", None),
    ("Release", "Manual", "rc.1-v0.21.5", "rc.9-v0.21.5"),
    ("Release", "Manual", None, "rc.1-v0.21.5"),
    ("Release", "Manual", "v0.21.5", "v0.21.5"),
    ("Certification", "Immediate", "rc.1-v0.21.5", "rc.1-v0.21.5"),
    ("Release", "SpecificDate", "rc.1-v0.21.5", "rc.1-v0.21.5"),
    ("PendingPublication", "Manual", "rc.1-v0.21.5", "rc.1-v0.21.5"),
    ("Publishing", "Manual", "rc.1-v0.21.5", "rc.1-v0.21.5"),
])
def test_abandoned_cleanup_does_not_clobber_an_unproven_or_live_owner(status, mode, owner, marked_claim):
    from scripts.releases.store import StoreError, submit

    cli = _Cli(status, mode=mode, claim_tag=owner)
    with pytest.raises(StoreError):
        submit("verified/Store-next.msixbundle", product_id="9NTEST", claim_tag="rc.2-v0.21.5",
               is_abandoned=lambda claim_tag: claim_tag == marked_claim, run=cli)
    assert cli.names() == ["msstore submission get 9NTEST"]


STORE_FILE = "Store-HermesBundled-2026.6864.2132.0-win.msixbundle"


class _Api:
    """Stands in for the Partner Center submission REST API, with state."""

    def __init__(self, status="Release", files=(STORE_FILE,), pending="1152921504621243540",
                 commit_status=200, refuse_committed=False, claim_tag=None):
        self.requests = []
        self.status = status
        self.files = list(files)
        self.pending = pending
        self.commit_status = commit_status
        # Microsoft does not document whether update accepts a committed submission;
        # both answers are modelled.
        self.refuse_committed = refuse_committed
        self.claim_tag = claim_tag
        self.mode = "Manual"
        self.commits = 0

    def __call__(self, request):
        self.requests.append(request)
        url, method = request["url"], request["method"]
        if url.endswith("/token"):
            return {"status": 200, "body": {"access_token": "tok"}}
        if request.get("headers", {}).get("Authorization") != "Bearer tok":
            return {"status": 401, "body": {"code": "Unauthorized"}}
        submission = f"/applications/9NTEST/submissions/{self.pending}"
        if method == "GET" and url.endswith("/applications/9NTEST"):
            app = {"id": "9NTEST"}
            if self.pending:
                app["pendingApplicationSubmission"] = {"id": self.pending}
            return {"status": 200, "body": app}
        if method == "GET" and url.endswith(submission):
            body = {
                "id": self.pending, "status": self.status, "targetPublishMode": self.mode,
                "applicationPackages": [{"fileName": f, "fileStatus": "Uploaded"} for f in self.files],
            }
            if self.claim_tag is not None:
                body["notesForCertification"] = json.dumps({"claimTag": self.claim_tag})
            return {"status": 200, "body": body}
        if method == "GET" and url.endswith(f"{submission}/status"):
            return {"status": 200, "body": {"status": self.status}}
        if method == "PUT" and url.endswith(submission):
            if self.status != "PendingCommit" and self.refuse_committed:
                return {"status": 409, "body": {"code": "InvalidState"}}
            self.mode = request["body"]["targetPublishMode"]
            return {"status": 200, "body": request["body"]}
        if method == "POST" and url.endswith(f"{submission}/commit"):
            if self.commit_status != 200:
                return {"status": self.commit_status, "body": {}}
            self.commits += 1
            self.status = "CommitStarted"
            # The live API answers a started commit with 202 Accepted (v0.23.0 publication).
            return {"status": 202, "body": {"status": "CommitStarted"}}
        raise AssertionError(request)

    def writes(self):
        return [r for r in self.requests[1:] if r["method"] != "GET"]


def _release(api, store_file=STORE_FILE):
    from scripts.releases.store import release

    return release(product_id="9NTEST", store_file=store_file, tenant_id="T", client_id="C",
                   client_secret="S", run=api)


@pytest.mark.parametrize("status", ["Certification", "Release"])
def test_release_switches_this_releases_held_submission_to_immediate(status):
    api = _Api(status)
    assert _release(api) == "immediate"
    assert api.mode == "Immediate" and api.commits == 1
    put, commit = api.writes()
    assert put["method"] == "PUT" and commit["url"].endswith("/commit")


def test_release_commits_this_releases_draft_so_it_goes_live_once_certified():
    # A committed submission refuses update (v0.22.7: 409 InvalidState); the draft does not.
    api = _Api("PendingCommit", refuse_committed=True)
    assert _release(api) == "immediate"
    assert api.mode == "Immediate" and api.commits == 1
    put, commit = api.writes()
    assert put["method"] == "PUT" and commit["url"].endswith("/commit")


def test_hold_commits_the_draft_manual_and_says_publish_now(capsys):
    from scripts.releases.store import release_from_env

    api = _Api("PendingCommit")
    env = {"MS_STORE_PRODUCT_ID": "9NTEST", "MS_STORE_TENANT_ID": "T", "MS_STORE_CLIENT_ID": "C",
           "MS_STORE_CLIENT_SECRET": "S", "MS_STORE_HOLD": "true"}
    manifest = {"files": [{"path": STORE_FILE}]}
    assert release_from_env(env, manifest, run=api) == "held"
    assert api.mode == "Manual" and api.commits == 1
    assert "Publish now" in capsys.readouterr().out
    # A rerun neither commits again nor flips the held build to Immediate.
    assert release_from_env(env, manifest, run=api) == "held"
    assert api.mode == "Manual" and api.commits == 1


def test_hold_on_a_committed_auto_publish_build_does_not_say_publish_now(capsys):
    from scripts.releases.store import release

    # MS_STORE_HOLD set after the build was committed Immediate: the API refuses the switch,
    # and the build still goes live by itself, so Publish now would be wrong advice.
    api = _Api("Certification", refuse_committed=True)
    api.mode = "Immediate"
    assert release(product_id="9NTEST", store_file=STORE_FILE, tenant_id="T", client_id="C",
                   client_secret="S", hold=True, run=api) == "already-immediate"
    out = capsys.readouterr().out
    assert "goes live by itself" in out and "Publish now" not in out
    assert api.mode == "Immediate" and api.commits == 0


@pytest.mark.parametrize("refusal", ["update", "commit"])
def test_a_refused_switch_leaves_it_held_and_says_publish_now(capsys, refusal):
    api = _Api(refuse_committed=refusal == "update", commit_status=409 if refusal == "commit" else 200)
    assert _release(api) == "held"
    assert "Publish now" in capsys.readouterr().out


def test_release_is_safe_to_rerun():
    api = _Api()
    _release(api)
    assert _release(api) == "already-immediate"
    assert api.commits == 1


def test_release_leaves_a_submission_from_another_green_run_alone(capsys):
    api = _Api(files=["Store-HermesBundled-2026.7000.1.0-win.msixbundle"])
    assert _release(api) == "superseded"
    assert api.writes() == [] and "::warning" in capsys.readouterr().out


@pytest.mark.parametrize("status", ["PendingPublication", "Publishing", "Published"])
def test_a_live_submission_is_a_noop(status):
    api = _Api(status)
    assert _release(api) == "already-live" and api.writes() == []


@pytest.mark.parametrize("status", ["CertificationFailed", "CommitFailed", "PublishFailed", "Canceled"])
def test_a_failed_submission_raises_and_says_to_resubmit(status):
    from scripts.releases.store import StoreError

    with pytest.raises(StoreError, match="resubmit from a green run"):
        _release(_Api(status))


def test_any_other_api_failure_raises(monkeypatch):
    import time

    from scripts.releases.store import StoreError

    monkeypatch.setattr(time, "sleep", lambda _: None)
    with pytest.raises(StoreError, match="commit failed: 500"):
        _release(_Api(commit_status=500))


def test_no_pending_submission_is_reported_not_invented(capsys):
    api = _Api(pending=None)
    assert _release(api) == "no-submission"
    assert api.writes() == [] and "::warning" in capsys.readouterr().out


def test_an_unknown_submission_status_raises():
    from scripts.releases.store import StoreError

    with pytest.raises(StoreError, match="unexpected status"):
        _release(_Api("SomethingNew"))


def test_http_run_sends_the_request_headers(monkeypatch):
    import urllib.request

    from scripts.releases.store import _http_run

    sent = {}

    class _Response:
        status = 200

        def read(self):
            return b"{}"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        sent.update({key.lower(): value for key, value in request.header_items()})
        sent["_timeout"] = timeout
        return _Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    _http_run({"method": "GET", "url": "https://example.test/x",
               "headers": {"Authorization": "Bearer tok"}})
    assert sent["authorization"] == "Bearer tok"
    assert sent["_timeout"] is not None and sent["_timeout"] > 0


def test_release_from_env_skips_when_the_store_is_not_configured():
    from scripts.releases.store import release_from_env

    assert release_from_env({}, {"files": []}) == "not-configured"


def test_release_from_env_releases_the_manifests_store_bundle_with_the_configured_credentials():
    from scripts.releases.store import release_from_env

    api = _Api()
    env = {
        "MS_STORE_PRODUCT_ID": "9NTEST",
        "MS_STORE_TENANT_ID": "TENANT",
        "MS_STORE_CLIENT_ID": "CLIENT",
        "MS_STORE_CLIENT_SECRET": "SECRET",
    }
    manifest = {"files": [{"path": "HermesBundled-0.22.0-win.msixbundle"}, {"path": STORE_FILE}]}
    assert release_from_env(env, manifest, run=api) == "immediate"
    token = next(r for r in api.requests if r["url"].endswith("/token"))
    assert token["form"]["client_id"] == "CLIENT"
    assert token["form"]["client_secret"] == "SECRET"


def test_submit_reads_the_status_as_the_submission_spells_it():
    """The CLI emits PascalCase; a camelCase (REST-shaped) submission works the same."""
    from scripts.releases.store import submit

    class _CamelCli(_Cli):
        def __call__(self, argv):
            out = super().__call__(argv)
            if argv[:3] == ["msstore", "submission", "get"]:
                data = json.loads(out)
                return json.dumps({k[0].lower() + k[1:]: v for k, v in data.items()})
            return out

    cli = _CamelCli("PendingCommit")
    submit("verified/Store-1.2.3.msixbundle", product_id="9NTEST", run=cli)
    assert "msstore submission delete 9NTEST --no-confirm" in cli.names()


class _FlakyApi(_Api):
    """Wraps _Api with scripted per-step failures (status dicts or raised exceptions)."""

    def __init__(self, failures, **kwargs):
        super().__init__(**kwargs)
        self._failures = {key: list(seq) for key, seq in failures.items()}

    def _step_key(self, request):
        url, method = request["url"], request["method"]
        if url.endswith("/token"):
            return "token"
        if method == "GET" and url.endswith("/applications/9NTEST"):
            return "app"
        if method == "GET" and url.endswith("/status"):
            return "status"
        if method == "GET":
            return "submission"
        if method == "PUT":
            return "put"
        if method == "POST" and url.endswith("/commit"):
            return "commit"
        raise AssertionError(request)

    def __call__(self, request):
        key = self._step_key(request)
        queue = self._failures.get(key)
        if queue:
            outcome = queue.pop(0)
            self.requests.append(request)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        return super().__call__(request)


@pytest.mark.parametrize("step,status_code", [
    ("token", 503),
    ("app", 500),
    ("submission", 502),
    ("put", 504),
    ("status", 500),
])
def test_release_retries_transient_http_errors_across_every_step(monkeypatch, step, status_code):
    import time

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    api = _FlakyApi(
        {step: [{"status": status_code, "body": {"code": "InternalServerError"}}]},
        status="PendingCommit",
    )
    assert _release(api) == "immediate"
    assert api.mode == "Immediate" and api.commits == 1
    assert sleeps == [1.0]


@pytest.mark.parametrize("exc_factory", [
    lambda: TimeoutError("timed out"),
    lambda: __import__("urllib.error").error.URLError("connection reset"),
    lambda: __import__("http.client").client.RemoteDisconnected("closed"),
])
def test_release_retries_transient_transport_errors(monkeypatch, exc_factory):
    import time

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    api = _FlakyApi({"app": [exc_factory(), exc_factory()]}, status="PendingCommit")
    assert _release(api) == "immediate"
    assert api.commits == 1
    assert sleeps == [1.0, 2.0]


def test_release_retries_commit_when_draft_remains_uncommitted(monkeypatch):
    import time

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    api = _FlakyApi(
        {"commit": [{"status": 500, "body": {"code": "InternalServerError"}}]},
        status="PendingCommit",
        refuse_committed=True,
    )
    assert _release(api) == "immediate"
    assert api.commits == 1
    assert sleeps == [1.0]
    assert sum(1 for r in api.requests if r["method"] == "POST" and r["url"].endswith("/commit")) == 2


@pytest.mark.parametrize("landed", ["CommitStarted", "PendingPublication"])
@pytest.mark.parametrize("failure", [
    {"status": 502, "body": {"message": "bad gateway"}},
    TimeoutError("timed out waiting for commit response"),
])
def test_release_recovers_after_ambiguous_draft_commit_without_reposting(monkeypatch, failure, landed):
    import time

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    class _CommitAppliedThenFailed(_Api):
        def __call__(self, request):
            if request["method"] == "POST" and request["url"].endswith("/commit"):
                self.requests.append(request)
                if self.status != "PendingCommit":
                    return {"status": 409, "body": {"code": "InvalidState"}}
                self.commits += 1
                self.status = landed
                if isinstance(failure, BaseException):
                    raise failure
                return failure
            return super().__call__(request)

    api = _CommitAppliedThenFailed(status="PendingCommit", refuse_committed=True)
    assert _release(api) == "immediate"
    assert api.commits == 1
    assert sum(1 for r in api.requests if r["method"] == "POST" and r["url"].endswith("/commit")) == 1
    assert sleeps == [1.0]
    # Only an ambiguous attempt is probed: a status endpoint outage must not block the first POST.
    commit_and_status = [r["url"].rsplit("/", 1)[1] for r in api.requests if r["url"].endswith(("/commit", "/status"))]
    assert commit_and_status[0] == "commit"


def test_release_keeps_the_recovered_commit_status_when_status_reads_then_fail(monkeypatch):
    import time

    monkeypatch.setattr(time, "sleep", lambda _delay: None)

    class _StatusDownAfterProbe(_Api):
        status_reads = 0

        def __call__(self, request):
            if request["method"] == "POST" and request["url"].endswith("/commit"):
                self.requests.append(request)
                self.commits += 1
                self.status = "CommitStarted"
                raise TimeoutError("timed out waiting for commit response")
            if request["url"].endswith("/status"):
                self.status_reads += 1
                if self.status_reads > 1:
                    self.requests.append(request)
                    return {"status": 503, "body": {"code": "ServiceUnavailable"}}
            return super().__call__(request)

    api = _StatusDownAfterProbe(status="PendingCommit")
    assert _release(api) == "immediate"
    assert api.commits == 1 and api.status_reads == 1


def test_release_rechecks_a_draft_whose_retried_commit_is_refused(monkeypatch):
    import time

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    class _CommitLandsAfterProbe(_Api):
        landing = False

        def __call__(self, request):
            if request["method"] == "POST" and request["url"].endswith("/commit"):
                self.requests.append(request)
                if self.status != "PendingCommit":
                    return {"status": 409, "body": {"code": "InvalidState"}}
                self.landing = True
                raise TimeoutError("timed out waiting for commit response")
            answer = super().__call__(request)
            if self.landing and request["url"].endswith("/status"):
                # The timed-out commit lands just after the probe read PendingCommit.
                self.landing = False
                self.commits += 1
                self.status = "CommitStarted"
            return answer

    api = _CommitLandsAfterProbe(status="PendingCommit")
    assert _release(api) == "immediate"
    assert api.commits == 1 and api.mode == "Immediate"
    assert sum(1 for r in api.requests if r["method"] == "POST" and r["url"].endswith("/commit")) == 2
    assert sleeps == [1.0]


def test_release_stops_retrying_commit_when_probed_status_already_failed(monkeypatch):
    import time

    from scripts.releases.store import StoreError

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    class _CommitFailedOnServer(_Api):
        def __call__(self, request):
            if request["method"] == "POST" and request["url"].endswith("/commit"):
                self.requests.append(request)
                self.status = "CommitFailed"
                return {"status": 500, "body": {"code": "InternalServerError"}}
            return super().__call__(request)

    api = _CommitFailedOnServer(status="PendingCommit")
    with pytest.raises(StoreError, match="CommitFailed after commit"):
        _release(api)
    assert sum(1 for r in api.requests if r["method"] == "POST" and r["url"].endswith("/commit")) == 1
    assert sleeps == [1.0]


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_release_does_not_retry_non_retryable_client_errors(monkeypatch, status_code):
    import time

    from scripts.releases.store import StoreError

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    api = _FlakyApi({"app": [{"status": status_code, "body": {"code": "ClientError"}}]}, status="PendingCommit")
    with pytest.raises(StoreError, match=f"failed: {status_code}"):
        _release(api)
    assert sleeps == []
    assert sum(1 for r in api.requests if r["url"].endswith("/applications/9NTEST")) == 1


def test_release_exhausts_transient_retries_with_exponential_backoff(monkeypatch):
    import time

    from scripts.releases.store import StoreError

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    err = {"status": 500, "body": {"code": "InternalServerError"}}
    api = _FlakyApi({"app": [err, err, err, err]}, status="PendingCommit")
    with pytest.raises(StoreError, match="GET /applications/9NTEST failed: 500"):
        _release(api)
    assert sleeps == [1.0, 2.0, 4.0]
    assert sum(1 for r in api.requests if r["url"].endswith("/applications/9NTEST")) == 4


def test_release_honors_and_caps_retry_after_on_429(monkeypatch):
    import io
    import time
    import urllib.error
    import urllib.request
    from email.message import Message

    from scripts.releases.store import _http_run

    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    def _http_error(code, body, retry_after=None):
        hdrs = Message()
        if retry_after is not None:
            hdrs["Retry-After"] = retry_after
        return urllib.error.HTTPError(
            "https://manage.devcenter.microsoft.com/v1.0/my/applications/9NTEST",
            code, "Too Many Requests", hdrs, io.BytesIO(body),
        )

    errors = [
        _http_error(429, b'{"code":"TooManyRequests"}', retry_after="5"),
        _http_error(429, b"\xffnot-utf8", retry_after="120"),
        _http_error(503, b'{"code":"Unavailable"}', retry_after="not-a-date"),
    ]
    delegate = _Api(status="PendingCommit")

    class _OkResponse:
        def __init__(self, status, body):
            self.status = status
            self._raw = json.dumps(body).encode()

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout=None):
        if req.full_url.endswith("/applications/9NTEST") and errors:
            raise errors.pop(0)
        raw_body = json.loads(req.data.decode()) if req.data and req.get_header("Content-type") == "application/json" else None
        headers = {k: v for k, v in req.header_items()}
        ans = delegate({"method": req.get_method(), "url": req.full_url, "headers": headers, "body": raw_body})
        return _OkResponse(ans["status"], ans["body"])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert _release(_http_run) == "immediate"
    assert sleeps == [5.0, 30.0, 4.0]
    assert delegate.commits == 1


def test_http_run_parses_http_date_retry_after_and_clamps_past_dates(monkeypatch):
    import io
    import urllib.error
    import urllib.request
    from datetime import UTC, datetime, timedelta
    from email.message import Message
    from email.utils import format_datetime

    from scripts.releases.store import _http_run

    now = datetime.now(UTC)
    past = format_datetime(now - timedelta(seconds=60), usegmt=True)
    future = format_datetime(now + timedelta(seconds=120), usegmt=True)

    def _run_with_header(header_value):
        hdrs = Message()
        hdrs["Retry-After"] = header_value

        def fake_urlopen(_req, timeout=None):
            raise urllib.error.HTTPError(
                "https://example.test/x", 503, "Unavailable", hdrs, io.BytesIO(b"{}"),
            )

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        return _http_run({"method": "GET", "url": "https://example.test/x"})

    assert _run_with_header(past)["retry_after"] == 0.0
    assert _run_with_header(future)["retry_after"] == 30.0


def test_reconcile_session_reuses_reads_invalidates_after_write_and_isolates_runners():
    from scripts.releases.store import reconcile_session

    api_a = _Api(status="PendingCommit", files=[STORE_FILE], claim_tag="rc.1-v0.21.5")
    api_b = _Api(status="PendingCommit", files=["Store-HermesBundled-2026.7000.1.0-win.msixbundle"],
                 claim_tag="rc.1-v0.21.6")

    with reconcile_session() as session:
        assert _release(api_a, store_file="Store-HermesBundled-2026.7000.1.0-win.msixbundle") == "superseded"
        assert session.pending_claim_tag() == "rc.1-v0.21.5"
        assert _release(api_a, store_file="Store-HermesBundled-2026.6999.1.0-win.msixbundle") == "superseded"
        assert sum(1 for r in api_a.requests if r["url"].endswith("/token")) == 1
        assert sum(1 for r in api_a.requests if r["method"] == "GET" and r["url"].endswith("/applications/9NTEST")) == 1

        assert _release(api_a, store_file=STORE_FILE) == "immediate"
        assert api_a.commits == 1
        assert session.pending_claim_tag() is None
        assert _release(api_a, store_file=STORE_FILE) == "already-immediate"
        assert api_a.commits == 1
        assert sum(1 for r in api_a.requests if r["method"] == "GET" and r["url"].endswith("/applications/9NTEST")) == 2

        assert _release(api_b, store_file="Store-HermesBundled-2026.6999.1.0-win.msixbundle") == "superseded"
        assert session.pending_claim_tag() == "rc.1-v0.21.6"
        assert sum(1 for r in api_b.requests if r["url"].endswith("/token")) == 1
        assert sum(1 for r in api_b.requests if r["method"] == "GET" and r["url"].endswith("/applications/9NTEST")) == 1
