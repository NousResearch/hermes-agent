"""Exact-head GitHub acceptance for explicitly declared PR tasks.

Network work happens outside SQLite transactions. The lifecycle owner persists
receipts only after rechecking the captured run/status/contract under its lock.

``gh`` runs as the card's assignee profile (``profile_home``), not the ambient
login: :func:`_gh_env` resolves that profile's own credentials/config for the
subprocess — a multi-profile host's default ``gh`` login cannot read another
org's private repos (#122689).
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

from ruamel.yaml.error import YAMLError

from hermes_yaml import safe_load as load_yaml

_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_PR = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)")
# Private repos on a plan without repository rules answer 403 with an upgrade notice
# instead of a credential error (Free: "Upgrade to GitHub Pro or make this repository
# public to enable this feature.").
_PLAN_LIMITED = re.compile(
    r"Upgrade to GitHub (?:Pro|Team|Enterprise) or make this repository public",
    re.IGNORECASE)
# Events whose runs gate a pull request. ``workflow_dispatch``/``schedule`` runs can
# share a PR head SHA (a nightly dispatched on a branch) and never gate the merge.
_PR_EVENTS = frozenset({"pull_request", "pull_request_target", "merge_group"})


def validate_contract(value: str | None) -> str:
    if value is None or value == "local-only":
        return "local-only"
    if not isinstance(value, str) or not (_REPO.fullmatch(value) or _PR.fullmatch(value)):
        raise ValueError("completion_contract must be local-only, OWNER/REPO, or an exact GitHub PR URL")
    return value


def _api(endpoint: str, *, query: str | None = None, paginate: bool = False,
         profile_home: str | None = None):
    command = ["gh", "api", endpoint, "--hostname", "github.com"]
    if query is not None:
        command += ["-f", "query=" + query]
    if paginate:
        command += ["--paginate", "--slurp"]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=30,
                                check=True, env=_gh_env(profile_home))
    except subprocess.CalledProcessError as exc:
        # 401/403/404 = the login cannot see this repository (wrong profile identity
        # or missing grant), not a transient API failure. Persist only the status
        # code + endpoint, never gh's stderr (credentials/host details).
        stderr = exc.stderr or ""
        target = endpoint.split("?")[0]
        denied = re.search(r"HTTP (40[134])", stderr)
        if denied and _PLAN_LIMITED.search(stderr):
            # The endpoint is not served on this repository's plan (private repo, Free
            # tier): an availability limit, not an identity problem — rotating the
            # profile's token cannot fix it, so classify it apart from ``auth``.
            raise _GatePlanLimitedError(f"HTTP {denied[1]} on {target}") from None
        if denied:
            # A 401 is the token itself; a 403/404 is a valid login that cannot read
            # the repository. Separate wording, because only the first is fixed by
            # re-authenticating.
            raise _GateAuthError(f"HTTP {denied[1]} on {target}",
                                 kind="credentials" if denied[1] == "401" else "access") from None
        if exc.returncode == 4:  # gh's authentication-required exit: this profile has no login
            raise _GateAuthError(f"no login for {target}", kind="credentials") from None
        raise
    value = json.loads(result.stdout)
    if isinstance(value, dict) and value.get("errors"):
        raise ValueError("GitHub returned incomplete GraphQL evidence")
    return value


class _GateAuthError(RuntimeError):
    """gh was refused at HTTP 401/403/404 (or GraphQL returned no repository):
    this profile's login cannot see the repo — an identity problem to fix, not
    an infrastructure blip to retry.

    ``kind`` says which identity problem, because the fix differs: ``credentials``
    (401 / gh's "no login" exit) needs re-authentication, ``access`` (403/404) is a
    valid login missing a grant, and ``profile`` means no login could be resolved
    for the card's assignee at all. A plan-limited 403 never reaches this class.
    """

    def __init__(self, message: str, *, kind: str = "access") -> None:
        super().__init__(message)
        self.kind = kind


class _GatePlanLimitedError(RuntimeError):
    """The GitHub endpoint exists but this repository's plan does not serve it
    (403 + upgrade notice), so it is an availability limit, not an identity
    problem: no credential change can fix it, and acceptance must read its
    required-check evidence from another source."""


# Every key gh can read a login from, github.com and GitHub Enterprise alike. All of them are
# dropped from the launcher's env for a routed child; only _GH_GITHUB_LOGIN_KEYS come back.
_GH_LOGIN_KEYS = (
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GH_ENTERPRISE_TOKEN",
    "GITHUB_ENTERPRISE_TOKEN",
    "GH_HOST",
    "GH_CONFIG_DIR",
)
# Every call here targets github.com (`--hostname github.com`, github.com PR URLs), where gh
# ignores the enterprise token vars and GH_HOST. So only these are re-added from the profile, and
# only these prove a login: an enterprise-only profile must still get the fail-closed pin below,
# or gh falls through to the launcher's ~/.config/gh/hosts.yml for github.com.
_GH_GITHUB_LOGIN_KEYS = ("GH_TOKEN", "GITHUB_TOKEN", "GH_CONFIG_DIR")
# Not a login, but gh cannot reach github.com without them where the profile's .env sets them
# (a proxy in .env is documented; a routed child loses the launcher's .env copy).
_GH_TRANSPORT_KEYS = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY", "https_proxy",
                      "http_proxy", "all_proxy", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR")


def _gh_env(profile_home: str | None) -> dict[str, str] | None:
    """Child env for ``gh``: the card's profile identity when one is resolvable.

    The completion boundary runs in the worker (assignee), the CLI, or a
    reviewer/dispatcher turn, so an ambient ``gh`` login is whichever process
    happened to call it (#122689). gh needs only its own login, so the env keeps
    the provider scrub — ``served_profile_child_env(inherit_credentials=False)``,
    its "caller re-adds the few keys the child needs" contract — and re-adds
    exactly gh's github.com login keys (``_GH_GITHUB_LOGIN_KEYS``) from the target profile's own secret scope
    instead of overlaying the whole scope (#134669: the gh child never needs
    the assignee's provider keys or adapter secrets).
    ``None`` keeps the ambient env — unassigned cards behave exactly as before.
    """
    if not profile_home:
        return None
    from agent.secret_scope import build_profile_secret_scope
    from terminal_backends.local import _is_routed_home, hermes_subprocess_env, served_profile_child_env
    base = hermes_subprocess_env(inherit_credentials=False)
    routed = _is_routed_home(profile_home)
    if routed:
        # The launcher's own gh login must not reach the child: GH_TOKEN/GITHUB_TOKEN are
        # already scrubbed by hermes_subprocess_env, but the enterprise trio (GH_HOST,
        # GH_/GITHUB_ENTERPRISE_TOKEN) is on no strip list, and a surviving ambient token
        # would reach the child (#122689, the GHE case). The target's own github.com login keys
        # are re-added from its secret scope below.
        for key in _GH_LOGIN_KEYS:
            base.pop(key, None)
    env = served_profile_child_env(base=base, target_home=profile_home, inherit_credentials=False)
    scope = build_profile_secret_scope(Path(profile_home))
    env.update((key, scope[key]) for key in _GH_GITHUB_LOGIN_KEYS if scope.get(key))
    env.update((key, scope[key]) for key in _GH_TRANSPORT_KEYS if key in scope)  # NO_PROXY= clears
    if routed and not (env.keys() & set(_GH_GITHUB_LOGIN_KEYS)):
        # HOME/XDG_CONFIG_HOME are still the launch process's: without a login of its own the
        # child would fall through to ~/.config/gh/hosts.yml — the ambient login. Pin gh's config
        # to a profile-owned dir so it fails "not logged in" (exit 4 -> auth) instead.
        env["GH_CONFIG_DIR"] = str(Path(profile_home) / "gh")
    return env


def _assignee_profile_home(assignee: str | None) -> str | None:
    """Home whose ``gh`` login must read the contract repo — the assignee's, resolved
    exactly as the dispatcher resolves the worker's home — or None (unassigned) so the
    ambient login is used. An assigned card whose profile cannot be resolved is an
    identity failure (``auth``), never a silent fall-through to the ambient login."""
    if not assignee:
        return None
    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env
    try:
        return resolve_profile_env(normalize_profile_name(assignee))
    except (FileNotFoundError, ValueError):
        raise _GateAuthError(f"assignee profile {assignee!r} cannot be resolved",
                             kind="profile") from None


# Refusal wording per identity problem. ``access`` keeps the word "credentials"
# because that is what the operator searched for: it must say the credentials are
# valid, so the next worker fixes the grant instead of rotating a working token.
_AUTH_DETAIL = {
    "credentials": (
        "GitHub rejected the acceptance read ({exc}) as {login}: that token is missing, "
        "expired or revoked."),
    "access": (
        "GitHub refused the acceptance read ({exc}) as {login}: those credentials are valid "
        "but this login cannot read the repository (missing grant, SAML/SSO authorization or "
        "the wrong identity)."),
    "profile": (
        "The acceptance read could not run as the card's assignee profile ({exc}), so no gh "
        "login could read the repository."),
}
# Identity refusals need their own next step: "rerun infrastructure checks" is not one
# of them, and a valid login must never be told to rotate its token.
_AUTH_RECOVERY = {
    "credentials": (
        "Re-authenticate that login, then retry completion. Nothing was changed on the card: "
        "the receipt stays on the task event log."),
    "access": (
        "Grant that login read access to the repository, then retry completion. Neither a new "
        "token nor a retry changes a missing grant."),
    "profile": (
        "Assign a profile that exists (or create it), then retry completion; the ambient login "
        "is never used for an assigned card."),
}


def collect_acceptance(contract: str, published_pr: str | None,
                       assignee: str | None = None) -> dict:
    receipt = {"ok": False, "classification": "missing", "head_sha": None,
               "pr_url": published_pr, "checks": [],
               "recovery": "Fix required failures, rerun infrastructure checks or wait, then retry completion. "
                           "Use kanban_block if human input is needed; receipts remain on the task event log."}
    try:
        profile_home = _assignee_profile_home(assignee)
        declared = _PR.fullmatch(contract)
        url = contract if declared else published_pr
        match = _PR.fullmatch(url or "")
        if not match or (not declared and match[1] != contract) or (declared and published_pr and published_pr != contract):
            receipt["detail"] = "Supply metadata.published_pr matching the persisted completion contract."
            return receipt
        repo, number = match[1], int(match[2])
        receipt["pr_url"] = url
        owner, name = repo.split("/")
        query = (f'{{repository(owner:{json.dumps(owner)},name:{json.dumps(name)}){{'
                 f'defaultBranchRef{{name target{{oid}}}}'
                 f'pullRequest(number:{number:d}){{headRefOid baseRefOid baseRefName state createdAt\n            '
                 # ``target{oid}`` is only the fallback for a missing ``baseRefOid``. Its
                 # provenance is never read here: the tip and ``baseRefOid`` are different
                 # commits once the base branch moves, so the receipt's ``base_commit`` is
                 # read from REST at that exact sha instead (_base_commit_provenance).
                 f'baseRef{{target{{oid}} '
                 f'branchProtectionRule{{requiredStatusChecks{{context app{{databaseId}}}}}}}}'
                 f'}}}}}}')
        repository = _api("graphql", query=query, profile_home=profile_home)["data"]["repository"]
        if repository is None:
            # A private repo the login cannot read resolves to null, not an error.
            raise _GateAuthError(f"HTTP 404 on graphql {repo}", kind="access")
        pr = repository["pullRequest"]
        # The default branch is read from the repository, never from the pull request:
        # the author picks the base, so it cannot also define what the gate requires.
        default_branch = (repository.get("defaultBranchRef") or {}).get("name")
        sha, branch = pr["headRefOid"], pr["baseRefName"]
        receipt["head_sha"] = sha
        # Recorded on every receipt (accepted or refused) so an operator can audit which
        # base the required set and the evidence were read against.
        receipt["base_ref"] = branch
        receipt["default_branch"] = default_branch
        if not re.fullmatch(r"[0-9a-f]{40}", sha) or pr["state"] not in {"OPEN", "MERGED"}:
            raise ValueError("PR is closed or current head is unavailable")
        protection = (pr.get("baseRef") or {}).get("branchProtectionRule") or {}
        required = {(r["context"], (r.get("app") or {}).get("databaseId")) for r in protection.get("requiredStatusChecks", [])}
        try:
            required |= _rules_required(repo, branch, profile_home)
            source = "rules"
        except _GatePlanLimitedError as exc:
            # Repository rules are a paid feature for private repos. Rather than refusing
            # the completion as an identity failure, read the required evidence from the
            # Actions runs at this exact head SHA and record which source was used.
            source = "actions_runs"
            receipt["unavailable_endpoint"] = str(exc)
            receipt["evidence_endpoint"] = f"repos/{repo}/actions/runs?head_sha={sha}"
        receipt["required_source"] = source
        receipt["required"] = [{"context": c, "app_id": a} for c, a in sorted(required, key=str)]
        if source == "rules":
            if not required:
                receipt["detail"] = "No repository-required checks are configured; explicitly use a local-only contract for non-CI tasks."
                return receipt
            outcomes = _check_run_outcomes(receipt, repo, sha, required, profile_home)
        else:
            # Branch protection is a separate read (GraphQL) and stays authoritative even
            # when the rules API is unavailable: those contexts must still be satisfied at
            # this head, or the fallback would drop requirements the repo does enforce.
            outcomes = _check_run_outcomes(receipt, repo, sha, required, profile_home) if required else []
            base_sha = pr.get("baseRefOid") or ((pr.get("baseRef") or {}).get("target") or {}).get("oid")
            if not isinstance(base_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", base_sha):
                raise ValueError("PR base commit is unavailable")
            receipt["base_sha"] = base_sha
            # The trust anchor of this path is that one commit, and on a repository whose
            # default branch takes direct pushes anyone with push access can move it —
            # including the assignee whose card is being certified. Record who wrote *it*:
            # the base branch's current tip is a different commit as soon as it moves.
            receipt["base_commit"] = _base_commit_provenance(repo, pr, base_sha, profile_home)
            if branch != default_branch:
                # The required set of this path *is* the base branch's workflow files, and
                # the pull request's author chooses that branch. A gate whose requirement
                # list the gated actor can write is not a gate: the rules path cannot be
                # fed a hand-made set either, so refuse rather than certify a base branch
                # the repository never nominated.
                receipt.update(
                    classification="missing",
                    detail=(
                        f"The rules endpoint returned {receipt['unavailable_endpoint']}, so the "
                        f"required-check set could only come from the workflows of the pull "
                        f"request's own base branch; "
                        + (f"this pull request targets {branch!r}, not the repository default "
                           f"branch {default_branch!r}"
                           if default_branch else
                           f"this pull request targets {branch!r}, and the acceptance read could "
                           f"not resolve the repository's default branch, so that branch cannot "
                           f"be shown to be it")
                        + ". A branch the author chooses cannot define the checks it must pass."),
                    recovery=("Retarget the pull request at "
                              + (f"{default_branch} (the repository default branch)"
                                 if default_branch else
                                 "the repository default branch (the acceptance read could not resolve it)")
                              + ", then retry completion. " + _PLAN_NO_CREDENTIALS))
                return receipt
            action_outcomes = _actions_run_outcomes(receipt, repo, sha, base_sha, profile_home)
            if action_outcomes is None:
                # Nothing gated the head; _actions_run_outcomes already wrote the detail —
                # but keep its own recovery when it refused a workflow file it could not
                # read, since "produce the missing evidence" is not the next step for that.
                if not any(check.get("reason") == "unreadable_at_base"
                           for check in receipt["checks"]):
                    receipt["recovery"] = _FALLBACK_RECOVERY["missing"]
                return receipt
            outcomes += action_outcomes
        # Re-read after all pages: old-head successes are never transferable.
        current = _api(f"repos/{repo}/pulls/{number}", profile_home=profile_home)
        if current["head"]["sha"] != sha or current["base"]["ref"] != branch or (current["state"] == "closed" and not current.get("merged")):
            receipt.update(classification="stale", detail="PR head/base changed while collecting evidence; retry.")
            return receipt
        receipt["classification"] = next((x for x in outcomes if x != "success"), "missing" if not outcomes else "success")
        receipt["ok"] = receipt["classification"] == "success"
        if source == "actions_runs" and not receipt["ok"]:
            # A refusal taken on the fallback must name the endpoint and status behind
            # it, and never sends the worker after a token: no credential change can
            # make a paid endpoint appear on this repository's plan.
            receipt.setdefault("detail", _fallback_refusal_detail(receipt, sha))
            receipt["recovery"] = _FALLBACK_RECOVERY.get(receipt["classification"], receipt["recovery"])
        return receipt
    except _GateAuthError as exc:
        login = f"assignee profile {assignee!r}'s gh login" if assignee else "the ambient gh login"
        receipt.update(classification="auth",
                       detail=_AUTH_DETAIL[exc.kind].format(exc=exc, login=login),
                       recovery=_AUTH_RECOVERY[exc.kind])
        return receipt
    except _GatePlanLimitedError as exc:
        # A plan-limited endpoint we have no fallback evidence source for (or whose
        # fallback is itself plan-limited): still availability, never identity.
        receipt.update(
            classification="infra",
            detail=f"GitHub does not serve this acceptance endpoint on the repository's plan ({exc}); "
                   "no fallback evidence source was available.",
            recovery="Retry completion later, or use kanban_block if the evidence cannot be obtained. "
                     + _PLAN_NO_CREDENTIALS)
        return receipt
    except _WorkflowUnreadable as exc:
        # A call site above did not translate this itself (or a blob read outside the
        # fallback refused one): still a fail-closed refusal with a receipt, never an
        # exception through prepare_acceptance.
        receipt.update(
            classification="missing",
            detail=f"The acceptance read refused a workflow file it could not read ({exc}).",
            recovery=_UNREADABLE_RECOVERY)
        return receipt
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError,
            RecursionError, MemoryError):
        # Never persist gh stderr (credentials/host details); the failed phase is actionable.
        # ``RecursionError``/``MemoryError`` are here so a pathological payload anywhere in
        # the read is a receipt, not a traceback out of the completion.
        receipt.update(classification="infra", detail="GitHub acceptance evidence unavailable or incomplete; check gh authentication/API access and retry.")
        return receipt


_UNKNOWN_ACTOR = {"login": None, "name": None, "date": None}


def _base_commit_provenance(repo: str, pr: dict, base_sha: str,
                            profile_home: str | None) -> dict:
    """Who wrote the base commit the required set was read from — that commit, not the tip.

    The fallback's trust anchor is one commit: ``baseRefOid``, the commit whose workflow
    files define the required set. The base branch's current tip (``baseRef.target``) is a
    *different* commit as soon as anyone pushes to that branch — the norm here, since this
    path exists because rulesets are unavailable — so describing ``base_sha`` with the tip's
    author names one commit and describes another, and the tip's committer date can invert
    ``after_pull_request_created`` for a branch that moved after the pull request opened.
    The named commit is therefore re-read at ``repos/{repo}/commits/{base_sha}``.

    Recording that commit's author/committer and whether its committer date post-dates the
    pull request's creation puts the trust anchor on the receipt instead of leaving it
    implied: the guarantee on this path is evidential, not adversarial (kanban docs).

    ``after_pull_request_created`` is a signal, not a proof: a force-push can carry an older
    commit date, and a field GitHub did not return stays ``None`` rather than being guessed.
    """
    endpoint = f"repos/{repo}/commits/{base_sha}"
    try:
        payload = _api(endpoint, profile_home=profile_home)
        if payload.get("sha") != base_sha:
            # The same defect one layer down: a payload for another commit must not be
            # recorded as this one's provenance.
            raise ValueError("commit payload does not describe the requested sha")
        detail = payload["commit"]
        commit: dict = {"sha": base_sha}
        for role in ("author", "committer"):
            side = detail[role]
            commit[role] = {"login": (payload.get(role) or {}).get("login"),
                            "name": side.get("name"), "date": side.get("date")}
        committed_at, created_at = detail["committer"].get("date"), pr.get("createdAt")
        commit["committed_at"] = committed_at
        commit["after_pull_request_created"] = (
            None if not (committed_at and created_at) else committed_at > created_at)
        return commit
    except Exception as exc:  # health: allow BLE001 -- audit evidence must never fail the gate closed
        # This field is evidence, not the decision. ``_api`` raises ``_GateAuthError`` on
        # 401/403/404 and the generic handler above turns that into ``infra``/``ok: false``,
        # so an unguarded read here would let an API blip on a cosmetic field refuse a head
        # whose checks are green. Record the sanitized cause (status + endpoint, never gh's
        # stderr) and leave the provenance unknown, as for any field GitHub did not return.
        status = re.search(r"HTTP 40[0-9]", str(exc))
        return {"sha": base_sha, "author": dict(_UNKNOWN_ACTOR),
                "committer": dict(_UNKNOWN_ACTOR), "committed_at": None,
                "after_pull_request_created": None,
                "provenance_error": f"{status[0] if status else type(exc).__name__} on {endpoint}"}


def _rules_required(repo: str, branch: str, profile_home: str | None) -> set[tuple[str, int | None]]:
    """Required contexts from repository rules; raises :class:`_GatePlanLimitedError`
    when this repository's plan does not serve the endpoint."""
    required: set[tuple[str, int | None]] = set()
    for page in _api(f"repos/{repo}/rules/branches/{quote(branch, safe='')}?per_page=100",
                     paginate=True, profile_home=profile_home):
        for rule in page:
            if rule["type"] == "required_status_checks":
                required.update((r["context"], r.get("integration_id"))
                                for r in rule["parameters"]["required_status_checks"])
    return required


def _check_run_outcomes(receipt: dict, repo: str, sha: str,
                        required: set[tuple[str, int | None]],
                        profile_home: str | None) -> list[str]:
    """Per-required-context classifications from the check runs/statuses at *sha*."""
    pages = _api(f"repos/{repo}/commits/{sha}/check-runs?per_page=100&filter=latest",
                 paginate=True, profile_home=profile_home)
    runs = [run for page in pages for run in page["check_runs"]]
    if len({r["id"] for r in runs}) != pages[0]["total_count"]:
        raise ValueError("Incomplete check-run pagination")
    statuses = [{**s, "sha": sha} for page in _api(f"repos/{repo}/commits/{sha}/statuses?per_page=100",
                                                   paginate=True, profile_home=profile_home) for s in page]
    outcomes: list[str] = []
    for context, app_id in sorted(required, key=str):
        matching = [r for r in runs if r["name"] == context and
                    (app_id in (None, -1) or r["app"]["id"] == app_id)]
        # Status APIs expose an actor, not the originating integration ID.
        observed = [s for s in statuses if s["context"] == context]
        latest = max(observed, key=lambda s: s["id"]) if observed else None
        selected = matching + ([latest] if latest and app_id in (None, -1) else [])
        if not selected:
            if latest and app_id is not None and app_id != -1:
                outcomes.append(_record_unverifiable_status(receipt, latest, sha, app_id))
            else:
                outcomes.append("missing")
                receipt["checks"].append({"name": context, "classification": "missing", "head_sha": sha})
        for check in selected:
            is_run = "conclusion" in check
            outcome = check.get("conclusion") if is_run else check["state"]
            classification = _classify(check, sha, outcome, is_run)
            outcomes.append(classification)
            receipt["checks"].append({"name": context, "id": check["id"],
                "url": check.get("html_url") or check.get("target_url"),
                "head_sha": check.get("head_sha", check.get("sha")),
                "classification": classification, "conclusion": outcome})
    return outcomes


def _actions_run_outcomes(receipt: dict, repo: str, sha: str, base_sha: str,
                          profile_home: str | None) -> list[str] | None:
    """Required-check evidence from the Actions runs at the exact head SHA.

    Without the rules API nothing names the required contexts, so the requirement comes
    from the **base commit**: every workflow file there that declares a PR-triggering
    event (``pull_request``, ``pull_request_target``, ``merge_group``) is required. The
    caller has already refused a base branch that is not the repository default branch —
    the author picks the base, so it cannot define its own gate. Four rules keep the set
    honest:

    * the set is read from the base tree, never from whatever ran at the head, so a
      workflow the pull request adds cannot certify it — that fails closed as ``missing``;
    * a required path that produced no PR-gating run at the head is ``missing`` too, and
      is named by path. Deleting or renaming it never removes the requirement, and
      neither does rewriting its ``on:`` block to an event that no longer gates a pull
      request (a head version without a PR trigger is a definite disarm, and a head
      version that still declares one but was filtered out by path is refused exactly as
      the rules path refuses a required context that never reported);
    * a PR-triggering workflow whose content the pull request changed, but which still
      runs at the head, is recorded in ``modified_workflows``. Its run still counts: for
      a same-repository branch GitHub runs the head version of the file for the required
      context anyway, which is the evidence the rules path accepts too; only the *set*
      must not shrink;
    * one entry per workflow, not per job, and only PR-triggering events — a head SHA
      also carries runs that never gate a merge (a ``workflow_dispatch`` nightly, a
      preview teardown), and a workflow is green when a run at this SHA succeeded and
      none completed in failure: a cancelled attempt is superseded evidence, not red.

    Returns ``None`` (receipt already explains why) when nothing gates this head.
    """
    base = _workflow_blobs(repo, base_sha, profile_home)
    # Fail closed on the trust anchor itself: a base workflow this read cannot parse may
    # gate pull requests, and a file that cannot be read cannot be shown not to.
    required: set[str] = set()
    for path, blob in sorted(base.items()):
        try:
            gates = _workflow_gates_pull_request(repo, path, blob, profile_home)
        except _WorkflowUnreadable as exc:
            receipt.update(
                classification="missing",
                detail=(f"The required-check set cannot be established: {exc}. It is a "
                        f"workflow on base commit {base_sha[:12]}, so it may gate pull "
                        "requests; a file that cannot be read cannot be shown not to."),
                recovery=_UNREADABLE_RECOVERY)
            receipt["checks"].append({"name": path, "classification": "missing",
                                      "head_sha": sha, "reason": "unreadable_at_base"})
            return None
        if gates:
            required.add(path)
    head = _workflow_blobs(repo, sha, profile_home)
    # ``modified_workflows`` is only for a workflow that changed **and still runs at the
    # head**: a path the head deleted or renamed is not modified, it is missing, and the
    # gaps loop below says so.
    modified = sorted(path for path in required if head.get(path) not in (None, base[path]))
    if modified:
        # Auditable, not a veto: the head version of the file is what GitHub runs, and the
        # rules path grades that same run. The marker states plainly that this receipt
        # leaned on content the pull request wrote (see the kanban docs).
        receipt["modified_workflows"] = modified
        receipt["trusts_head_workflow_content"] = True
    pages = _api(f"repos/{repo}/actions/runs?head_sha={sha}&per_page=100",
                 paginate=True, profile_home=profile_home)
    grouped: dict[int, list[dict]] = {}
    untrusted: set[str] = set()
    for page in pages:
        for run in page.get("workflow_runs", []):
            if run.get("head_sha") != sha or run.get("event") not in _PR_EVENTS:
                continue
            if run.get("path") not in required:
                untrusted.add(run.get("path") or "<unknown>")
                continue
            grouped.setdefault(run["workflow_id"], []).append(run)
    if untrusted:
        # Auditable: these ran for the head but are not evidence for it.
        receipt["ignored_workflows"] = sorted(untrusted)
    # Every required path the head gave no PR-gating run for. A path missing from the
    # head tree was deleted or renamed; a path present without a PR trigger was
    # disarmed; a path that still declares one was filtered out (or has not started).
    # All three are ``missing``: the requirement cannot be satisfied by silence.
    covered = {run.get("path") for runs in grouped.values() for run in runs}
    gaps: dict[str, str] = {}
    for path in sorted(required - covered):
        if path not in head:
            gaps[path] = "deleted_at_head"
            continue
        try:
            gates = _workflow_gates_pull_request(repo, path, head[path], profile_home)
        except _WorkflowUnreadable as exc:
            # Head content this read refuses to parse: still ``missing``, and the refusal
            # carries the reason instead of raising out of the acceptance read.
            gaps[path] = "unreadable_at_head"
            receipt.setdefault("unreadable_workflows", []).append(
                {"path": path, "detail": str(exc)})
        else:
            gaps[path] = "no_run" if gates else "trigger_removed"
    if not grouped:
        receipt["detail"] = (
            f"The rules endpoint returned {receipt['unavailable_endpoint']} "
            f"and {receipt['evidence_endpoint']} returned no PR-gating run at "
            f"head {sha[:12]}: the required-check set cannot be established."
            + (f" Required by base commit {base_sha[:12]} but not evidence at this head — "
               + "; ".join(f"{path}: {_EVIDENCE_GAPS[reason]}" for path, reason in sorted(gaps.items())) + "."
               if gaps else "")
            + (f" Only workflows missing from base commit {base_sha[:12]} ran for this head "
               f"({', '.join(sorted(untrusted))}); they cannot certify this pull request."
               if untrusted else ""))
        return None
    outcomes: list[str] = []
    for workflow_id, runs in sorted(grouped.items()):
        newest = max(runs, key=lambda r: (r.get("created_at") or "",
                                          r.get("run_number") or 0, r["id"]))
        name = newest.get("name") or str(workflow_id)
        classification = _workflow_outcome(runs)
        outcomes.append(classification)
        receipt["required"].append({"context": name, "workflow_id": workflow_id, "app_id": None})
        receipt["checks"].append({"name": name, "id": newest["id"], "url": newest.get("html_url"),
            "head_sha": sha, "classification": classification,
            "conclusion": newest.get("conclusion"), "workflow_id": workflow_id,
            "run_number": newest.get("run_number"),
            "run_ids": sorted(r["id"] for r in runs)})
    for path, reason in sorted(gaps.items()):
        # Named by the workflow *path*: with no rules API there is no context name to
        # quote, and the path is what the worker has to restore.
        outcomes.append("missing")
        receipt["checks"].append({"name": path, "classification": "missing",
                                  "head_sha": sha, "reason": reason})
    return outcomes


_PLAN_NO_CREDENTIALS = ("No GitHub credential change can help: the rules API is not served on this "
                        "repository's plan.")
# Refusal wording for the fallback path, keyed by classification. Every entry says
# what evidence is missing and that a token cannot supply it — the dead end the gate
# used to send workers down.
_FALLBACK_RECOVERY = {
    "failure": ("Fix or re-run the failing workflow at this head SHA, then retry completion. "
                + _PLAN_NO_CREDENTIALS),
    "pending": ("Wait for the PR-gating workflows at this head SHA to finish, then retry completion. "
                + _PLAN_NO_CREDENTIALS),
    "missing": ("Produce the missing evidence at this head SHA — a successful PR-gating workflow run "
                "(restore the workflow's `pull_request` trigger if the pull request removed it), or the "
                "branch-protected context — then retry completion. " + _PLAN_NO_CREDENTIALS),
}
# How each refusing classification reads in the detail sentence.
_FALLBACK_PROBLEMS = (("failure", "failed"), ("pending", "has not finished"), ("missing", "is missing"))
_FALLBACK_PROBLEM_CLASSES = frozenset(key for key, _ in _FALLBACK_PROBLEMS)
# Why a required workflow gave no evidence at the head, as a clause that follows the
# workflow path. Each names what the tree shows, so the worker knows whether to restore a
# deleted file, put a pull_request trigger back, or fix a path filter.
_EVIDENCE_GAPS = {
    "deleted_at_head": ("not present at the head commit (deleted or renamed), and deleting or "
                        "renaming a required workflow cannot remove it from the required set"),
    "trigger_removed": ("present, but its head version no longer declares a pull_request, "
                        "pull_request_target or merge_group event, so it cannot gate this merge"),
    "no_run": ("no pull_request, pull_request_target or merge_group run at this head SHA "
               "(a path filter, a missing trigger at the head, or the run has not started)"),
    "unreadable_at_head": ("present, but its head version could not be read as a workflow file "
                           "(oversized, or not parseable YAML), so it cannot be shown to have "
                           "gated this merge"),
    "unreadable_at_base": ("present on the base commit, but it could not be read as a workflow "
                           "file, so it cannot be shown not to gate this merge"),
}
# Recovery for a workflow file this read refuses to parse. GitHub itself runs only workflow
# files it can parse, so a required path that does not parse is a file to fix or restore —
# and, as everywhere on this path, no credential change helps.
_UNREADABLE_RECOVERY = (
    "Restore a workflow file at that path that GitHub can parse and run (real workflow files "
    "are a few KiB; this read refuses one over 256 KiB or too deeply nested to parse), then "
    "retry completion. " + _PLAN_NO_CREDENTIALS)


def _fallback_refusal_detail(receipt: dict, sha: str) -> str:
    """Facts behind a refusal taken on the Actions-runs fallback.

    Names the endpoint and HTTP status that forced the fallback and the endpoint the
    evidence actually came from, so the worker (and the next session reading
    ``last_failure_error``) sees a plan limitation rather than an unexplained refusal.
    A required workflow that produced no evidence is named by path, with what the head
    tree shows — a workflow that stopped running because its trigger was rewritten is
    otherwise invisible in a message that only lists runs.
    """
    names: dict[str, list[str]] = {}
    for check in receipt["checks"]:
        if check["classification"] in _FALLBACK_PROBLEM_CLASSES:
            names.setdefault(check["classification"], []).append(check["name"])
    problems = "; ".join(f"{', '.join(names[key])} {word}"
                         for key, word in _FALLBACK_PROBLEMS if key in names)
    note = (f"The rules endpoint returned {receipt['unavailable_endpoint']}, so required-check "
            f"evidence came from {receipt['evidence_endpoint']}.")
    gaps = [f"{check['name']}: {_EVIDENCE_GAPS[check['reason']]}"
            for check in receipt["checks"] if check.get("reason") in _EVIDENCE_GAPS]
    if not problems:
        return f"Required evidence at head {sha[:12]} is incomplete. {note}"
    detail = f"Required evidence at head {sha[:12]}: {problems}. {note}"
    return detail + (" " + "; ".join(gaps) + "." if gaps else "")


_WORKFLOW_FILE = re.compile(r"\.github/workflows/[^/]+\.ya?ml")
# Real workflow files are a few KiB (the largest PR-gating file in this repository is
# under 20 KiB) and the blob behind a required path is written by the pull request's
# author, served by GitHub up to 100 MB. The read bounds it before decoding.
_MAX_WORKFLOW_BYTES = 256 * 1024
# The encoded form of a blob under the cap, doubled for base64 wrapping (GitHub inserts a
# line break every 60 characters) and line endings, so the bound holds before the decode.
_MAX_WORKFLOW_BASE64 = 4 * (_MAX_WORKFLOW_BYTES // 3 + 2) * 2


class _WorkflowUnreadable(RuntimeError):
    """A workflow blob at a required path could not be read as a workflow file.

    Raised for a blob over :data:`_MAX_WORKFLOW_BYTES`, an unexpected encoding, invalid
    base64, and any parser failure that is not a plain ``YAMLError``. Workflow content at
    a required path is authored by the pull request and only ever chooses a refusal's
    wording, so every one of these is a fail-closed refusal with a receipt — never an
    exception out of :func:`collect_acceptance`.
    """


def _workflow_blobs(repo: str, ref: str, profile_home: str | None) -> dict[str, str]:
    """Workflow file path → blob SHA for the tree at *ref*.

    GitHub only runs workflow files at the top of ``.github/workflows``, so a deeper
    path is not a requirement and never appears here.
    """
    tree = _api(f"repos/{repo}/git/trees/{ref}?recursive=1", profile_home=profile_home)
    if tree.get("truncated"):
        raise ValueError("Incomplete tree: workflow paths cannot be verified")
    return {entry["path"]: entry["sha"] for entry in tree.get("tree", [])
            if entry.get("type") == "blob" and _WORKFLOW_FILE.fullmatch(entry["path"])}


def _blob_text(repo: str, blob: str, profile_home: str | None) -> str:
    """Decoded text of a workflow blob, bounded to :data:`_MAX_WORKFLOW_BYTES`.

    The blob behind a required workflow path is written by the pull request's author, and
    GitHub serves blobs up to 100 MB through this endpoint. A real workflow file is a few
    KiB, so anything larger is refused before it is decoded or parsed — an oversized or
    undecodable blob is :class:`_WorkflowUnreadable`, never an unbounded read.
    """
    value = _api(f"repos/{repo}/git/blobs/{blob}", profile_home=profile_home)
    if value.get("encoding") != "base64":
        raise _WorkflowUnreadable("unexpected blob encoding")
    size = value.get("size")
    if isinstance(size, int) and size > _MAX_WORKFLOW_BYTES:
        raise _WorkflowUnreadable(
            f"the blob is {size} bytes, over the {_MAX_WORKFLOW_BYTES}-byte limit for a "
            "workflow file")
    content = value.get("content") or ""
    if len(content) > _MAX_WORKFLOW_BASE64:
        raise _WorkflowUnreadable(
            f"the encoded blob is {len(content)} characters, over the limit for a workflow "
            f"file ({_MAX_WORKFLOW_BYTES} bytes)")
    try:
        raw = base64.b64decode(content)
    except ValueError:
        raise _WorkflowUnreadable("the blob content is not valid base64") from None
    if len(raw) > _MAX_WORKFLOW_BYTES:
        raise _WorkflowUnreadable(
            f"the decoded blob is {len(raw)} bytes, over the {_MAX_WORKFLOW_BYTES}-byte "
            "limit for a workflow file")
    return raw.decode("utf-8", "replace")


def _workflow_gates_pull_request(repo: str, path: str, blob: str,
                                profile_home: str | None) -> bool:
    """``_pr_triggering`` over a blob, with the workflow path in every refusal."""
    try:
        return _pr_triggering(_blob_text(repo, blob, profile_home))
    except _WorkflowUnreadable as exc:
        raise _WorkflowUnreadable(f"{path}: {exc}") from None


def _pr_triggering(text: str) -> bool:
    """Whether a workflow file declares an event that gates a pull request.

    A reusable workflow (``workflow_call`` only) runs *inside* another workflow's run,
    so it is never its own requirement; an unparseable file cannot have run either.

    Raises :class:`_WorkflowUnreadable`, never a parser exception: the text comes from a
    tree this process does not control, and ``hermes_yaml.safe_load`` re-parses with the
    pure parser whenever libyaml rejects the document — which recurses per nesting level
    (a 1.4 KB document reaches Python's limit) and can raise ``MemoryError`` on an alias
    bomb. The callers turn that into a fail-closed refusal with a receipt.
    """
    try:
        document = load_yaml(text)
    except YAMLError as exc:
        raise _WorkflowUnreadable(f"not valid YAML ({type(exc).__name__})") from None
    except RecursionError:
        raise _WorkflowUnreadable("too deeply nested to parse") from None
    except MemoryError:
        raise _WorkflowUnreadable("too large to parse (alias expansion)") from None
    except Exception as exc:  # health: allow BLE001 -- untrusted YAML: any parser failure is a refusal, never a crash
        raise _WorkflowUnreadable(f"unparseable ({type(exc).__name__})") from None
    if not isinstance(document, dict):
        return False
    # YAML 1.1 resolves a bare ``on`` key to True; accept either spelling.
    triggers = document.get("on", document.get(True))
    if isinstance(triggers, str):
        triggers = [triggers]
    elif isinstance(triggers, dict):
        triggers = list(triggers)
    elif not isinstance(triggers, list):
        return False
    return any(str(trigger) in _PR_EVENTS for trigger in triggers)


def _workflow_outcome(runs: list[dict]) -> str:
    completed = [r for r in runs if r.get("status") == "completed"]
    if any(r.get("conclusion") in {"failure", "timed_out", "startup_failure", "action_required"}
           for r in completed):
        return "failure"
    if any(r.get("conclusion") == "success" for r in completed):
        return "success"
    return "pending"


def _record_unverifiable_status(receipt: dict, status: dict, sha: str, app_id: int) -> str:
    """Retain observed status evidence without treating an actor as an App."""
    classification = "unverifiable_app"
    receipt["checks"].append({
        "name": status["context"], "id": status["id"], "url": status.get("target_url"),
        "head_sha": sha, "classification": classification,
        "conclusion": status["state"], "required_app_id": app_id,
    })
    receipt["detail"] = (
        "A required context exists as a commit status, but GitHub's status API does not "
        "expose its originating GitHub App ID; the configured app pin cannot be verified."
    )
    receipt["recovery"] = (
        "Obtain authoritative GitHub App attribution before retrying completion; "
        "do not remove the source pin or force completion. Use kanban_block to retain "
        "the task and workspace while this native capability is unavailable."
    )
    return classification


def _classify(check: dict, sha: str, outcome: str | None, is_run: bool) -> str:
    if check.get("head_sha", check.get("sha")) != sha:
        return "stale"
    if is_run and check.get("status") != "completed":
        return "pending"
    if outcome is None:
        return "infra"
    return {"success": "success", "failure": "failure", "error": "infra", "pending": "pending"}.get(outcome, "infra")
