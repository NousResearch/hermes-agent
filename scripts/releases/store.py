"""Store submission control for the release pipeline.

The green run uploads the verified ``.msixbundle`` and leaves the submission an
uncommitted draft set to ``targetPublishMode: "Immediate"``, so nothing a
customer sees changes and nothing reaches certification before the release
gate. The publication pass, which runs only when the release really goes out,
commits that draft; it goes live by itself as soon as it passes certification.
The draft cannot be committed held and released later: Microsoft documents no
call that releases a held submission, and update refuses a committed one
(409 ``InvalidState``, "Cannot update the submission because it is in the
state 'PreProcessing'", v0.22.7), so a held submission needed Publish now by
hand. Setting the repository variable ``MS_STORE_HOLD`` to ``true`` opts back
into that: the publication pass commits the draft ``Manual``, so it is
certified and then waits for Publish now in Partner Center. A committed held
submission from before this change still gets that Publish now instruction.
Both entry points are safe to rerun.

Green run — ``python -m scripts.releases.store submit <package>`` (Windows
runner, ``msstore`` CLI configured beforehand by
``microsoft/microsoft-store-apppublisher`` + ``msstore reconfigure``):

1. ``msstore submission get <productId>`` — the current submission as JSON.
2. ``msstore submission delete <productId> --no-confirm`` — for a draft,
   a failed submission, or a committed Manual submission whose recorded claim
   has a matching remote abandon marker. Other committed submissions stay
   protected; old submissions without an owner record need manual cleanup.
3. ``msstore publish <package> --appId <productId> --noCommit`` — uploads the
   package and leaves the submission as a draft (``--noCommit`` / ``-nc``,
   "Disables committing the submission, keeping it in draft state").
4. ``msstore submission get <productId>`` — the complete draft JSON.
5. ``msstore submission update <productId> <json>`` — the same JSON with
   ``targetPublishMode: "Immediate"`` and the claim tag in ``notesForCertification``.
   Existing certification instructions are preserved. For MSIX apps the CLI
   sends the complete submission JSON, setting packages and publish mode at once.
   The draft is not committed here; the publication pass commits it.

Publication pass — ``scripts.releases.store.release(...)`` (Ubuntu runner,
Partner Center submission REST API, stdlib ``urllib`` only):

1. ``POST https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token`` with
   ``grant_type=client_credentials`` and scope
   ``https://manage.devcenter.microsoft.com/.default`` (the same MS_STORE_*
   credentials the CLI uses).
2. ``GET https://manage.devcenter.microsoft.com/v1.0/my/applications/{id}`` —
   ``pendingApplicationSubmission.id`` names the pending submission.
3. ``GET .../submissions/{id}`` — it must carry this release's Store bundle
   (``applicationPackages[].fileName``); a submission from a newer green run
   is left alone.
4. ``PUT .../submissions/{id}`` with ``targetPublishMode: "Immediate"`` (``"Manual"``
   when ``MS_STORE_HOLD`` is ``true``), then ``POST .../submissions/{id}/commit``;
   certification starts and the build goes live once it passes (held builds wait
   for Publish now). A 409 from either (a committed held submission) means the
   API will not change it: publication warns with the Publish now step and stays
   green. A live submission is a no-op.

Sources for the commands and fields above:
- msstore CLI commands and options (``submission get/update/publish/delete
  --no-confirm``, ``publish --noCommit``):
  https://learn.microsoft.com/en-us/windows/apps/publish/msstore-dev-cli/commands
- CLI CI/CD setup (``msstore reconfigure --tenantId --sellerId --clientId
  --clientSecret`` on the runner):
  https://learn.microsoft.com/en-us/windows/apps/publish/msstore-dev-cli/github-actions
- Submission resource fields (``targetPublishMode``:
  ``Immediate``/``Manual``/``SpecificDate``, ``applicationPackages``) and the
  status enum (``PendingCommit, CommitStarted, PreProcessing, Certification,
  CertificationFailed, Release, PendingPublication, Publishing, Published, ...``):
  https://learn.microsoft.com/en-us/windows/uwp/monetize/manage-app-submissions
- REST methods (get an app, get/update/commit a submission, get its status):
  https://learn.microsoft.com/en-us/windows/uwp/monetize/get-an-app
  https://learn.microsoft.com/en-us/windows/uwp/monetize/update-an-app-submission
  https://learn.microsoft.com/en-us/windows/uwp/monetize/commit-an-app-submission
  https://learn.microsoft.com/en-us/windows/uwp/monetize/get-status-for-an-app-submission
  Update documents 409 as "could not be updated because of the current state
  of the app" without naming the states.
- Azure AD client-credentials token:
  https://learn.microsoft.com/en-us/windows/uwp/monetize/create-and-manage-submissions-using-windows-store-services#obtain-an-azure-ad-access-token
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
from contextvars import ContextVar
import copy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import hashlib
import http.client
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API_ROOT = "https://manage.devcenter.microsoft.com/v1.0/my"
TOKEN_URL = "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"
TOKEN_SCOPE = "https://manage.devcenter.microsoft.com/.default"

REQUEST_TIMEOUT = 30.0
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_ATTEMPTS = 4
_BASE_DELAY = 1.0
_MAX_RETRY_AFTER = 30.0

_DRAFT = "PendingCommit"
_FAILED = {"CommitFailed", "PreProcessingFailed", "CertificationFailed", "PublishFailed",
           "ReleaseFailed", "Canceled"}
# Nothing pending a green run could clobber: the last submission is live or gone.
_SETTLED = {"None", "Published"}
# Committed and not live yet: certification, or certified and held.
_COMMITTED = {"CommitStarted", "PreProcessing", "Certification", "Release"}
_ALREADY_LIVE = {"PendingPublication", "Publishing", "Published"}


class StoreError(RuntimeError):
    """A Store CLI or API call failed. The calling run stays red."""


def _cli_run(argv: list[str]) -> str:
    result = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if result.returncode != 0:
        raise StoreError(f"{' '.join(argv)} failed: {result.stderr.strip()}")
    return result.stdout


def _submission(submission_output: str) -> dict:
    """Read the submission ``msstore submission get`` prints.

    ``submission status`` is no use here: for a packaged (MSIX) app it prints a Spectre
    markup line (``Submission Status = ...``) and status tables, never JSON, and prints
    nothing at all when the app has no pending submission (msstore-cli
    Commands/Submission/StatusCommand.cs). ``submission get`` serializes the submission
    as JSON (GetCommand.cs), and it is what ``submit`` already reads below.
    """
    try:
        submission = json.loads(submission_output)
    except json.JSONDecodeError:
        raise StoreError(f"unreadable submission: {submission_output[:200]!r}")
    key = _key(submission, "status") if isinstance(submission, dict) else None
    if key is None:
        raise StoreError(f"unreadable submission: {submission_output[:200]!r}")
    return submission


def _key(submission: dict, name: str) -> str | None:
    """The submission's own spelling of ``name``. The CLI serializes .NET property names
    (``Status``, ``TargetPublishMode``); the REST API documents camelCase."""
    return next((k for k in submission if k.lower() == name.lower()), None)


def _notes(submission: dict) -> dict:
    raw = submission.get(_key(submission, "notesForCertification") or "notesForCertification") or ""
    try:
        notes = json.loads(raw)
    except (TypeError, ValueError):
        notes = None
    # Preserve existing certification instructions when adding our owner record.
    return notes if isinstance(notes, dict) else ({"notes": raw} if raw else {})


def _is_abandoned(claim_tag: str) -> bool:
    from scripts.releases.versioning import marker_ref, parse_attempt_ref

    parsed = parse_attempt_ref(claim_tag)
    if parsed is None:
        return False
    claim = f"refs/tags/{claim_tag}^{{}}"
    marker = f"refs/tags/{marker_ref(*parsed)}^{{}}"
    refs = {ref: sha for sha, ref in (line.split() for line in _cli_run(
        ["git", "ls-remote", "--tags", "origin", claim, marker]).splitlines())}
    # A similarly named or foreign marker must never authorize deleting a submission.
    return bool(refs.get(claim) and refs.get(marker) == refs[claim])


def _is_outstanding(claim_tag: str) -> bool:
    """Whether ``claim_tag`` can still publish: its claim exists, it has no abandon marker and
    its version has no final tag (versioning.outstanding_attempts)."""
    from scripts.releases.versioning import marker_ref, parse_attempt_ref

    parsed = parse_attempt_ref(claim_tag)
    if parsed is None:
        return False
    version, attempt = parsed
    final = f"refs/tags/v{version}"
    refs = {ref.removesuffix("^{}") for _sha, ref in (line.split() for line in _cli_run(
        ["git", "ls-remote", "--tags", "origin", f"refs/tags/{claim_tag}",
         f"refs/tags/{marker_ref(version, attempt)}", final]).splitlines())}
    return f"refs/tags/{claim_tag}" in refs and f"refs/tags/{marker_ref(version, attempt)}" not in refs \
        and final not in refs


def submit(package: str, *, product_id: str, claim_tag: str | None = None,
           is_abandoned: Callable[[str], bool] | None = None,
           is_outstanding: Callable[[str], bool] | None = None, run=_cli_run) -> dict:
    """Upload an uncommitted Immediate draft; replace a committed predecessor only after its
    claim was abandoned. The publication pass commits the draft.

    The draft is uploaded before the run's tests finish, so a draft another claim owns is kept
    while that claim is still outstanding: it may yet publish, and its publication pass commits
    only the draft that carries its own bundle.
    """
    from scripts.releases.versioning import parse_attempt_ref

    if claim_tag is not None and parse_attempt_ref(claim_tag) is None:
        raise StoreError(f"invalid Store release claim: {claim_tag!r}")
    submission = _submission(run(["msstore", "submission", "get", product_id]))
    status = submission[_key(submission, "status")]
    owner = _notes(submission).get("claimTag")
    if (status == _DRAFT and isinstance(owner, str) and owner != claim_tag
            and parse_attempt_ref(owner) is not None and (is_outstanding or _is_outstanding)(owner)):
        raise StoreError(f"the pending Store draft belongs to {owner}, which is still outstanding (not "
                         "published, not abandoned); publish or abandon it, then rerun stable-store")
    abandoned = (status in _COMMITTED
                 and submission.get(_key(submission, "targetPublishMode")) == "Manual"
                 and isinstance(owner, str) and parse_attempt_ref(owner) is not None
                 and (is_abandoned or _is_abandoned)(owner))
    if status == _DRAFT or status in _FAILED or abandoned:
        run(["msstore", "submission", "delete", product_id, "--no-confirm"])
    elif status not in _SETTLED:
        raise StoreError(f"a committed Store submission is {status}; rerun stable-store after "
                         "it is published, or after its owning claim is abandoned; a submission "
                         "without an owner record needs manual cleanup in Partner Center")
    run(["msstore", "publish", package, "--appId", product_id, "--noCommit"])
    submission = _submission(run(["msstore", "submission", "get", product_id]))
    submission[_key(submission, "targetPublishMode") or "TargetPublishMode"] = "Immediate"
    notes = _notes(submission)
    if claim_tag is not None:
        notes["claimTag"] = claim_tag
    else:
        # The CLI may inherit the last submission's notes; that owner does not own this upload.
        notes.pop("claimTag", None)
    submission[_key(submission, "notesForCertification") or "notesForCertification"] = json.dumps(notes)
    run(["msstore", "submission", "update", product_id,
         json.dumps(submission, separators=(",", ":"))])
    return {"productId": product_id, "targetPublishMode": "Immediate", "committed": False}


def _parse_retry_after(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return min(max(float(value), 0.0), _MAX_RETRY_AFTER) if math.isfinite(value) else None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            when = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - datetime.now(UTC)).total_seconds()
    return min(max(seconds, 0.0), _MAX_RETRY_AFTER) if math.isfinite(seconds) else None


def _retry_delay(attempt: int, response: dict | None) -> float:
    if response is not None:
        parsed = _parse_retry_after(response.get("retry_after"))
        if parsed is not None:
            return parsed
    return _BASE_DELAY * (2 ** (attempt - 1))


def _http_run(request: dict) -> dict:
    """Default injected runner: one HTTP request, stdlib only."""
    url = request["url"]
    data = None
    headers = {"Content-Type": "application/json", **request.get("headers", {})}
    body = request.get("body")
    if body is not None:
        data = json.dumps(body).encode()
    if "form" in request:
        data = urllib.parse.urlencode(request["form"]).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method=request["method"])
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as response:
            raw = response.read().decode("utf-8", errors="replace")
            return {"status": response.status,
                    "body": json.loads(raw) if raw else ""}
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"message": raw}
        result: dict = {"status": error.code, "body": parsed}
        retry_after = _parse_retry_after(error.headers.get("Retry-After") if error.headers else None)
        if retry_after is not None:
            result["retry_after"] = retry_after
        return result


def _run_with_retry(request: dict, *, run, label: str,
                    recover: Callable[[], dict | None] | None = None) -> dict:
    """Run ``request``, retrying transport errors and 429/5xx answers with capped backoff.

    ``recover`` checks whether an earlier attempt took effect after all. It runs before each
    retry and on a retry's final error answer, since an attempt can land late and turn the
    retry into a 409. A response it returns answers the request instead.
    """
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if attempt > 1 and recover is not None and (recovered := recover()) is not None:
            return recovered
        try:
            response = run(request)
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(exc, urllib.error.HTTPError) or attempt == _MAX_ATTEMPTS:
                raise
            delay = _retry_delay(attempt, None)
            print(f"Store API {label} failed ({type(exc).__name__}: {exc}); "
                  f"retrying ({attempt}/{_MAX_ATTEMPTS - 1}) in {delay:.1f}s.", file=sys.stderr)
            time.sleep(delay)
            continue
        status = response["status"]
        if status not in _RETRYABLE_STATUSES or attempt == _MAX_ATTEMPTS:
            if attempt > 1 and recover is not None and not 200 <= status < 300:
                return recover() or response
            return response
        delay = _retry_delay(attempt, response)
        print(f"Store API {label} returned {status}; "
              f"retrying ({attempt}/{_MAX_ATTEMPTS - 1}) in {delay:.1f}s.", file=sys.stderr)
        time.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


@dataclass
class _ReconcileSession:
    tokens: dict[tuple[str, str, bytes], tuple[Callable[[dict], dict], str]] = field(default_factory=dict)
    pending: dict[str, tuple[Callable[[dict], dict], str | None, dict | None]] = field(default_factory=dict)
    last_claim_tag: str | None = None

    def pending_claim_tag(self) -> str | None:
        return self.last_claim_tag


_ACTIVE_SESSION: ContextVar[_ReconcileSession | None] = ContextVar("_store_reconcile_session", default=None)


@contextlib.contextmanager
def reconcile_session() -> Iterator[_ReconcileSession]:
    """Share OAuth tokens and pending-submission reads across one reconcile pass."""
    session = _ReconcileSession()
    token = _ACTIVE_SESSION.set(session)
    try:
        yield session
    finally:
        _ACTIVE_SESSION.reset(token)


def _token(tenant_id: str, client_id: str, client_secret: str, run) -> str:
    session = _ACTIVE_SESSION.get()
    token_key = (tenant_id, client_id, hashlib.sha256(client_secret.encode("utf-8")).digest())
    if session is not None:
        cached = session.tokens.get(token_key)
        if cached is not None and cached[0] is run:
            return cached[1]
    response = _run_with_retry(
        {"method": "POST", "url": TOKEN_URL.format(tenant=tenant_id),
         "form": {
             "grant_type": "client_credentials",
             "client_id": client_id,
             "client_secret": client_secret,
             "scope": TOKEN_SCOPE,
         }},
        run=run,
        label="POST /oauth2/v2.0/token",
    )
    if response["status"] != 200 or "access_token" not in response["body"]:
        raise StoreError(f"token request failed: {response['status']}")
    access_token = response["body"]["access_token"]
    if session is not None:
        session.tokens[token_key] = (run, access_token)
    return access_token


class _Refused(StoreError):
    """The submission API answered 409: it will not change this submission now."""


def _read_pending(product_id: str, *, call, run, session: _ReconcileSession | None) -> tuple[str | None, dict | None]:
    cached = session.pending.get(product_id) if session is not None else None
    if cached is not None and cached[0] is run:
        pending, submission = cached[1], copy.deepcopy(cached[2])
    else:
        app = call("GET", f"/applications/{product_id}")
        pending = (app.get("pendingApplicationSubmission") or {}).get("id")
        submission = call("GET", f"/applications/{product_id}/submissions/{pending}") if pending else None
        if session is not None:
            session.pending[product_id] = (run, pending, copy.deepcopy(submission))
    if session is not None:
        owner = _notes(submission).get("claimTag") if isinstance(submission, dict) else None
        session.last_claim_tag = owner if isinstance(owner, str) and owner else None
    return pending, submission


def release(*, product_id: str, store_file: str, tenant_id: str, client_id: str,
            client_secret: str, hold: bool = False, run=_http_run) -> str:
    """Commit this release's Store draft as ``Immediate`` so it goes live once certified.

    ``hold`` commits it ``Manual`` instead: it is certified, then waits for Publish now.

    ``store_file`` is the Store bundle the release's candidate manifest names; a
    submission that does not carry it belongs to another green run and is left alone.
    """
    token = _token(tenant_id, client_id, client_secret, run)
    auth = {"Authorization": f"Bearer {token}"}

    def call(method: str, path: str, body=None, recover=None) -> dict:
        request = {"method": method, "url": API_ROOT + path, "headers": auth}
        if body is not None:
            request["body"] = body
        response = _run_with_retry(request, run=run, label=f"{method} {path}", recover=recover)
        if response["status"] == 409 and method != "GET":
            raise _Refused(f"{method} {path}: {response['body']}")
        if not 200 <= response["status"] < 300:
            raise StoreError(f"{method} {path} failed: {response['status']} {response['body']}")
        return response["body"]

    session = _ACTIVE_SESSION.get()
    pending, submission = _read_pending(product_id, call=call, run=run, session=session)
    if not pending or submission is None:
        _notice(f"No Store submission is pending for {product_id}; check the release's stable-store job.")
        return "no-submission"
    path = f"/applications/{product_id}/submissions/{pending}"
    state = submission.get(_key(submission, "status") or "status")
    packages = submission.get(_key(submission, "applicationPackages") or "applicationPackages") or []
    bound = any(package.get("fileName") == store_file and package.get("fileStatus") != "PendingDelete"
                for package in packages)
    if state in _ALREADY_LIVE:
        return "already-live"
    if state in _FAILED:
        raise StoreError(f"Store submission {pending} is {state}; resubmit from a green run")
    if state != _DRAFT and state not in _COMMITTED:
        raise StoreError(f"Store submission {pending} has an unexpected status: {state!r}")
    if not bound:
        _notice(f"The pending Store submission {pending} does not carry {store_file}; a newer "
                "green run replaced it, and that release's publication releases it.")
        return "superseded"
    mode_key = _key(submission, "targetPublishMode") or "targetPublishMode"
    target = "Manual" if hold else "Immediate"
    publish_now = "Once it is certified, select Publish now in Partner Center."
    current = submission.get(mode_key)
    if current == target and state in _COMMITTED:
        if hold:
            _notice(f"Store submission {pending} is held (MS_STORE_HOLD). {publish_now}")
            return "held"
        return "already-immediate"
    submission[mode_key] = target
    if session is not None:
        session.pending.pop(product_id, None)
        session.last_claim_tag = None

    landed: str | None = None

    def commit_landed() -> dict | None:
        # Re-posting a draft whose commit already landed gets 409 and would misreport it as held,
        # so a draft that has left PendingCommit answers the commit instead of another POST.
        nonlocal landed
        probed = call("GET", f"{path}/status")
        if probed.get("status") in _COMMITTED | _ALREADY_LIVE | _FAILED:
            landed = probed["status"]
            return {"status": 200, "body": probed}
        return None

    try:
        call("PUT", path, submission)
        call("POST", f"{path}/commit", recover=commit_landed if state == _DRAFT else None)
    except _Refused as refused:
        # Nothing new was committed, so the committed mode decides: only Manual needs Publish now.
        if current == "Immediate" and state in _COMMITTED:
            _notice(f"Store submission {pending} stays as it was: the submission API refused to "
                    f"switch it to {target} ({refused}). It was committed with auto-publish on, "
                    "so it goes live by itself once it is certified; MS_STORE_HOLD cannot hold "
                    "a submission that is already committed.")
            return "already-immediate"
        _notice(f"Store submission {pending} stays as it was: the submission API refused to switch "
                f"it to {target} ({refused}). {publish_now}")
        return "held"
    after = landed or call("GET", f"{path}/status").get("status")
    if after in _FAILED:
        raise StoreError(f"Store submission {pending} is {after} after commit")
    if hold:
        _notice(f"Store submission {pending} is committed held (MS_STORE_HOLD). {publish_now}")
        return "held"
    return "immediate"


def _notice(text: str) -> None:
    # A GitHub annotation, so the manual step shows on the run's summary page.
    print(f"::warning title=Microsoft Store::{text}")


def store_bundle(manifest: dict) -> str:
    """The Store bundle a candidate manifest names (the one ``materialize --store-only`` picks)."""
    names = [item["path"] for item in manifest.get("files", [])
             if item["path"].startswith("Store-") and item["path"].endswith(".msixbundle")]
    if len(names) != 1:
        raise StoreError(f"the candidate manifest names {len(names)} Store bundles, not one")
    return names[0]


def release_from_env(env: dict, manifest: dict, run=_http_run) -> str:
    """Commit the Store draft for ``manifest`` when the environment configures the Store."""
    product_id = env.get("MS_STORE_PRODUCT_ID")
    if not product_id:
        print("Store release skipped: MS_STORE_PRODUCT_ID is not configured.",
              file=sys.stderr)
        return "not-configured"
    return release(
        product_id=product_id,
        store_file=store_bundle(manifest),
        tenant_id=env["MS_STORE_TENANT_ID"],
        client_id=env["MS_STORE_CLIENT_ID"],
        client_secret=env["MS_STORE_CLIENT_SECRET"],
        hold=(env.get("MS_STORE_HOLD") or "").strip().lower() == "true",
        run=run,
    )


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "submit":
        product_id = os.environ["MS_STORE_PRODUCT_ID"]
        package = argv[1]
        result = submit(package, product_id=product_id, claim_tag=os.environ.get("HERMES_ARCHIVE_TAG"))
        print(json.dumps(result, sort_keys=True))
        return 0
    print("usage: python -m scripts.releases.store submit <package>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
