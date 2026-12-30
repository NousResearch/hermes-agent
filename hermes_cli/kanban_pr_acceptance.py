"""Exact-head GitHub acceptance for explicitly declared PR tasks.

Network work happens outside SQLite transactions. The lifecycle owner persists
receipts only after rechecking the captured run/status/contract under its lock.

``gh`` runs as the card's assignee profile (``profile_home``), not the ambient
login: :func:`_gh_env` resolves that profile's own credentials/config for the
subprocess — a multi-profile host's default ``gh`` login cannot read another
org's private repos (#122689).
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_PR = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)")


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
        denied = re.search(r"HTTP (40[134])", exc.stderr or "")
        if denied:
            raise _GateAuthError(f"HTTP {denied[1]} on {endpoint.split('?')[0]}") from None
        if exc.returncode == 4:  # gh's authentication-required exit: this profile has no login
            raise _GateAuthError(f"gh has no login for {endpoint.split('?')[0]}") from None
        raise
    value = json.loads(result.stdout)
    if isinstance(value, dict) and value.get("errors"):
        raise ValueError("GitHub returned incomplete GraphQL evidence")
    return value


class _GateAuthError(RuntimeError):
    """gh was refused at HTTP 401/403/404 (or GraphQL returned no repository):
    this profile's login cannot see the repo — an identity problem to fix, not
    an infrastructure blip to retry."""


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
        raise _GateAuthError(f"assignee profile {assignee!r} cannot be resolved") from None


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
        query = f'{{repository(owner:{json.dumps(owner)},name:{json.dumps(name)}){{pullRequest(number:{number:d}){{headRefOid baseRefName state\n            baseRef{{branchProtectionRule{{requiredStatusChecks{{context app{{databaseId}}}}}}}}}}}}}}'
        repository = _api("graphql", query=query, profile_home=profile_home)["data"]["repository"]
        if repository is None:
            # A private repo the login cannot read resolves to null, not an error.
            raise _GateAuthError(f"HTTP 404 on graphql {repo}")
        pr = repository["pullRequest"]
        sha, branch = pr["headRefOid"], pr["baseRefName"]
        receipt["head_sha"] = sha
        if not re.fullmatch(r"[0-9a-f]{40}", sha) or pr["state"] not in {"OPEN", "MERGED"}:
            raise ValueError("PR is closed or current head is unavailable")
        protection = (pr.get("baseRef") or {}).get("branchProtectionRule") or {}
        required = {(r["context"], (r.get("app") or {}).get("databaseId")) for r in protection.get("requiredStatusChecks", [])}
        rules, rulesets_unavailable = _branch_rules(repo, branch, profile_home)
        for page in rules:
            for rule in page:
                if rule["type"] == "required_status_checks":
                    required.update((r["context"], r.get("integration_id"))
                                    for r in rule["parameters"]["required_status_checks"])
        receipt["required"] = [{"context": c, "app_id": a} for c, a in sorted(required, key=str)]
        if not required:
            return _when_no_required_checks(
                receipt, repo, sha, number, branch, profile_home, rulesets_unavailable)
        pages = _api(f"repos/{repo}/commits/{sha}/check-runs?per_page=100&filter=latest",
                     paginate=True, profile_home=profile_home)
        runs = [run for page in pages for run in page["check_runs"]]
        if len({r["id"] for r in runs}) != pages[0]["total_count"]:
            raise ValueError("Incomplete check-run pagination")
        statuses = [{**s, "sha": sha} for page in _api(f"repos/{repo}/commits/{sha}/statuses?per_page=100",
                                                       paginate=True, profile_home=profile_home) for s in page]
        outcomes = []
        workflows: dict | None = None  # read only when a required check has several runs
        for context, app_id in sorted(required, key=str):
            matching = [r for r in runs if r["name"] == context and
                        (app_id in (None, -1) or r["app"]["id"] == app_id)]
            # Status APIs expose an actor, not the originating integration ID.
            observed = [s for s in statuses if s["context"] == context]
            latest = max(observed, key=lambda s: s["id"]) if observed else None
            if len(matching) > 1 and workflows is None:
                workflows = _suite_workflows(repo, sha, profile_home)
            selected = _newest_per_workflow(matching, workflows or {}) + ([latest] if latest and app_id in (None, -1) else [])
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
                if classification == "failure" and is_run and _suite_cancelled(check, repo, profile_home):
                    classification = "pending"
                outcomes.append(classification)
                receipt["checks"].append({"name": context, "id": check["id"],
                    "url": check.get("html_url") or check.get("target_url"),
                    "head_sha": check.get("head_sha", check.get("sha")),
                    "classification": classification, "conclusion": outcome})
        # Re-read after all pages: old-head successes are never transferable.
        current = _api(f"repos/{repo}/pulls/{number}", profile_home=profile_home)
        if current["head"]["sha"] != sha or current["base"]["ref"] != branch or (current["state"] == "closed" and not current.get("merged")):
            receipt.update(classification="stale", detail="PR head/base changed while collecting evidence; retry.")
            return receipt
        first = next((x for x in outcomes if x != "success"), "missing" if not outcomes else "success")
        # Waiting never clears a real failure, so one is named ahead of a check still pending.
        receipt["classification"] = "failure" if first == "pending" and "failure" in outcomes else first
        receipt["ok"] = receipt["classification"] == "success"
        return receipt
    except _GateAuthError as exc:
        login = f"assignee profile {assignee!r}'s gh login" if assignee else "the ambient gh login"
        receipt.update(classification="auth",
                       detail=f"GitHub refused the acceptance read ({exc}) as {login}; "
                              "fix that profile's GitHub credentials/access to the repository, then retry completion.")
        return receipt
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError):
        # Never persist gh stderr (credentials/host details); the failed phase is actionable.
        receipt.update(classification="infra", detail="GitHub acceptance evidence unavailable or incomplete; check gh authentication/API access and retry.")
        return receipt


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


# A failed optional read (one that only refines evidence already in hand).
_READ_ERRORS = (_GateAuthError, OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError)


def _suite_workflows(repo: str, sha: str, profile_home: str | None) -> dict:
    """Check suite id -> the (workflow, trigger) that owns it, for this head's Actions runs.
    A suite absent here (another app's, or the listing failed) has no known workflow."""
    try:
        pages = _api(f"repos/{repo}/actions/runs?head_sha={sha}&per_page=100",
                     paginate=True, profile_home=profile_home)
        return {r["check_suite_id"]: (r["workflow_id"], r["event"]) for page in pages for r in page["workflow_runs"]}
    except _READ_ERRORS:
        return {}


def _newest_per_workflow(runs: list, workflows: dict) -> list:
    """Keep the newest same-name run of each workflow and trigger (#122688).

    ``filter=latest`` dedupes only within a check suite, so a re-triggered workflow
    leaves the superseded suite's cancelled run on the same head. Two workflows of one
    app can publish the same check name, and a manual run does not replace a pull request's,
    so the app alone never supersedes; a run whose workflow is unknown is always kept.
    Newest is the highest id (creation order, the order concurrency cancels by): a run
    cancelled while queued gets timestamps later than the replacement that cancelled it.
    """
    newest: dict = {}
    for run in sorted(runs, key=lambda r: r["id"]):
        newest[workflows.get((run.get("check_suite") or {}).get("id"), run["id"])] = run
    return list(newest.values())


def _suite_cancelled(run: dict, repo: str, profile_home: str | None) -> bool:
    """A gate job (``needs:`` + ``if: always()``) fails when the run it waits on is cancelled.
    Its suite then concludes ``cancelled``: the replacement run has not reported yet, so the
    card waits (``pending``) instead of telling the worker to fix a failure that never ran.
    Classification only; acceptance still needs a green newest run. A failed lookup keeps the
    failure already observed."""
    suite_id = (run.get("check_suite") or {}).get("id")
    if not suite_id:
        return False
    try:
        return _api(f"repos/{repo}/check-suites/{suite_id}", profile_home=profile_home).get("conclusion") == "cancelled"
    except _READ_ERRORS:
        return False


def _classify(check: dict, sha: str, outcome: str | None, is_run: bool) -> str:
    if check.get("head_sha", check.get("sha")) != sha:
        return "stale"
    if is_run and check.get("status") != "completed":
        return "pending"
    if outcome is None:
        return "infra"
    return {"success": "success", "failure": "failure", "error": "infra", "pending": "pending"}.get(outcome, "infra")


def _branch_rules(repo: str, branch: str, profile_home: str | None):
    """Return ruleset pages and whether rulesets are unavailable.

    GitHub Free private repos answer ``rules/branches`` with HTTP 403
    ("Upgrade to GitHub Pro or make this repository public"). That is "no
    rulesets configured", not a bad login. 401/404, and a 403 on any other
    endpoint, stay auth failures. 5xx and network errors still propagate.
    """
    endpoint = f"repos/{repo}/rules/branches/{quote(branch, safe='')}?per_page=100"
    try:
        return _api(endpoint, paginate=True, profile_home=profile_home), False
    except _GateAuthError as exc:
        if str(exc).startswith("HTTP 403 ") and "/rules/branches/" in str(exc):
            return [], True
        raise


def _when_no_required_checks(
    receipt, repo, sha, number, branch, profile_home, rulesets_unavailable,
):
    if rulesets_unavailable:
        return _accept_from_head_checks(receipt, repo, sha, number, branch, profile_home)
    receipt["detail"] = (
        "No repository-required checks are configured; explicitly use a local-only contract for non-CI tasks."
    )
    return receipt


# Skipped/neutral checks did not vote. On a free-plan repo the deploy jobs are
# often skipped while test and build succeeded; counting them as infra would
# keep a green PR uncompletable, which is the bug this fallback exists to fix.
_IGNORED_OBSERVED = frozenset({"skipped", "neutral"})


def _observed_classification(check: dict, sha: str, *, is_run: bool) -> str:
    outcome = check.get("conclusion") if is_run else check.get("state")
    if outcome in _IGNORED_OBSERVED:
        return "skipped"
    return _classify(check, sha, outcome, is_run)


def _record_observed(receipt: dict, check: dict, name, classification: str) -> None:
    receipt["checks"].append({
        "name": name,
        "id": check.get("id"),
        "url": check.get("html_url") or check.get("target_url"),
        "head_sha": check.get("head_sha", check.get("sha")),
        "classification": classification,
        "conclusion": check.get("conclusion", check.get("state")),
    })


def _accept_from_head_checks(receipt, repo, sha, number, branch, profile_home) -> dict:
    """No rulesets and no classic required checks: use checks that actually ran."""
    pages = _api(
        f"repos/{repo}/commits/{sha}/check-runs?per_page=100&filter=latest",
        paginate=True, profile_home=profile_home)
    runs = [run for page in pages for run in page.get("check_runs", [])]
    if not pages or len({run["id"] for run in runs}) != pages[0]["total_count"]:
        raise ValueError("Incomplete check-run pagination")
    statuses = [
        {**status, "sha": sha}
        for page in _api(
            f"repos/{repo}/commits/{sha}/statuses?per_page=100",
            paginate=True, profile_home=profile_home)
        for status in page
    ]
    current = _api(f"repos/{repo}/pulls/{number}", profile_home=profile_home)
    if (current["head"]["sha"] != sha or current["base"]["ref"] != branch
            or (current["state"] == "closed" and not current.get("merged"))):
        receipt.update(
            classification="stale",
            detail="PR head/base changed while collecting evidence; retry.")
        return receipt
    outcomes = []
    for run in runs:
        classification = _observed_classification(run, sha, is_run=True)
        outcomes.append(classification)
        _record_observed(receipt, run, run.get("name"), classification)
    latest = {}
    for status in statuses:
        context = status.get("context")
        if not isinstance(context, str):
            continue
        previous = latest.get(context)
        if previous is None or (status.get("id") or 0) >= (previous.get("id") or 0):
            latest[context] = status
    for status in latest.values():
        classification = _observed_classification(status, sha, is_run=False)
        outcomes.append(classification)
        _record_observed(receipt, status, status.get("context"), classification)
    evidence = [item for item in outcomes if item != "skipped"]
    receipt["classification"] = next(
        (item for item in evidence if item != "success"),
        "success" if evidence else "missing",
    )
    receipt["ok"] = receipt["classification"] == "success"
    receipt["detail"] = (
        "Rulesets API returned HTTP 403 (GitHub Free has no rulesets); "
        "acceptance resolved from check-runs and statuses on the head SHA."
    )
    return receipt
