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
import os
import re
import subprocess
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import quote

_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_PR = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)")
# The gh env of the collection in progress, boxed because the env may be None: every read of one
# receipt uses one identity. A ContextVar rather than a parameter keeps _api's signature.
_IDENTITY: ContextVar[tuple | None] = ContextVar("_gh_identity", default=None)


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
    identity = _IDENTITY.get()
    env = identity[0] if identity else _gh_env(profile_home)
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=30,
                                check=True, env=env)
    except subprocess.CalledProcessError as exc:
        # Persist only the status code / error type + endpoint, never gh's stderr or
        # stdout (credentials/host details).
        status = re.search(r"HTTP (\d{3})", exc.stderr or "")
        status = status[1] if status else None
        # GitHub also rate-limits with 403: that is a wait, not an identity problem.
        if status in ("403", "429") and "rate limit" in exc.stderr.lower():
            raise _GateInfraError(f"rate limit (HTTP {status})") from None
        errors = [] if status else _graphql_errors(exc.stdout)  # the status, when present, decides
        if any(kind == "RATE_LIMITED" for kind, _ in errors):
            raise _GateInfraError("rate limit") from None
        if ("NOT_FOUND", ["repository", "pullRequest"]) in errors:
            raise _GateInfraError("PR not found") from None
        # 401/403/404 = the login cannot see this repository (wrong profile identity
        # or missing grant), not a transient API failure. GraphQL says the same with
        # no HTTP code in stderr.
        denied = f"HTTP {status}" if status in ("401", "403", "404") else next(
            (f"GraphQL {kind}" for kind, path in errors
             if kind in ("FORBIDDEN", "INSUFFICIENT_SCOPES") or (kind, path) == ("NOT_FOUND", ["repository"])), None)
        if denied:
            denied += f" on {endpoint.split('?')[0]}"
        elif exc.returncode == 4:  # gh's authentication-required exit: this profile has no login
            denied = f"gh has no login for {endpoint.split('?')[0]}"
        if denied:
            raise _GateAuthError(f"{denied}, credential source: {_credential_source(env, profile_home)}") from None
        raise _GateInfraError(f"HTTP {status}" if status else "network or unknown failure") from None
    try:
        value = json.loads(result.stdout)
    except RecursionError:  # not a ValueError: it would escape the receipt
        raise _GateInfraError("unexpected response") from None
    if isinstance(value, dict) and value.get("errors"):
        raise _GateInfraError("incomplete evidence")
    return value


class _GateAuthError(RuntimeError):
    """gh was refused at HTTP 401/403/404 (or GraphQL returned no repository):
    this profile's login cannot see the repo — an identity problem to fix, not
    an infrastructure blip to retry."""


class _GateInfraError(ValueError):
    """Unusable evidence or a retryable gh failure; the message is a short cause, safe to persist."""


def _graphql_errors(stdout: str | None) -> list[tuple]:
    """``(type, path)`` of each error in gh's GraphQL response body, [] when there is none."""
    try:
        return [(e.get("type"), e.get("path")) for e in json.loads(stdout or "")["errors"]]
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return []


def _infra_cause(exc: Exception) -> str:
    if isinstance(exc, _GateInfraError):
        return str(exc)
    if isinstance(exc, subprocess.TimeoutExpired):
        return "timeout"
    if isinstance(exc, FileNotFoundError) and exc.filename == "gh":
        return "gh not found on PATH"
    if isinstance(exc, (ValueError, KeyError, TypeError, IndexError)):
        return "unexpected response"
    return "network or unknown failure"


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
    ``None`` keeps the ambient env (unassigned cards).

    Identity precedence, fixed before any request: ``GH_TOKEN``; else the stored
    login of a gh config the profile owns (its ``GH_CONFIG_DIR``, or the OS
    user's for the root profile acting for itself); else ``GITHUB_TOKEN``, which is
    documented as the Skills Hub token and may not see the repository at all.
    """
    if not profile_home:
        return _ambient_gh_env()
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
    # The OS user's gh login is the root profile's, and only while the task acts for root.
    root_login = not routed and _is_root_home(profile_home) and not _other_acting_home()
    if not root_login and not (env.keys() & set(_GH_GITHUB_LOGIN_KEYS)):
        # HOME/XDG_CONFIG_HOME are still the launch process's: without a login of its own the
        # child would fall through to ~/.config/gh/hosts.yml — the ambient login. Pin gh's config
        # to a profile-owned dir so it fails "not logged in" (exit 4 -> auth) instead.
        env["GH_CONFIG_DIR"] = str(Path(profile_home) / "gh")
    if "GITHUB_TOKEN" in env and "GH_TOKEN" not in env:
        if (scope.get("GH_CONFIG_DIR") or root_login) and _has_gh_login(env):
            del env["GITHUB_TOKEN"]
    return env


def _ambient_gh_env() -> dict[str, str] | None:
    """The same precedence for an unassigned card. Startup overrides an exported
    ``GITHUB_TOKEN`` with the ``.env`` one, so only a token absent from ``.env``
    stays; ``GH_TOKEN`` is the dependable override."""
    if os.environ.get("GH_TOKEN"):
        return None
    token = os.environ.get("GITHUB_TOKEN")
    other = _other_acting_home()
    if other:  # serving another profile: never the OS user's login
        if token or os.environ.get("GH_CONFIG_DIR"):
            return None
        return {**os.environ, "GH_CONFIG_DIR": str(Path(other) / "gh")}
    if not token:
        return None
    from agent.secret_scope import build_profile_secret_scope
    from hermes_constants import get_routing_process_hermes_home
    home = get_routing_process_hermes_home()
    scope = build_profile_secret_scope(home)
    config = scope.get("GH_CONFIG_DIR")
    if scope.get("GITHUB_TOKEN") != token or not (config or _is_root_home(home)):
        return None
    env = {key: value for key, value in os.environ.items() if key != "GITHUB_TOKEN"}
    if config:
        env["GH_CONFIG_DIR"] = config
    return env if _has_gh_login(env) else None


def _is_root_home(home: str | Path) -> bool:
    from hermes_constants import get_default_hermes_root, hermes_home_key
    return hermes_home_key(home) == hermes_home_key(get_default_hermes_root())


def _other_acting_home() -> str | None:
    """The profile home the current task acts for (home override or bound secret scope) when it
    is neither root nor this process's own, else None. Not ``serves_routed_profile()``: that is
    always True on a multiplexing gateway, the root profile's own turn included."""
    from agent.secret_scope import current_secret_scope_home
    from hermes_constants import get_hermes_home_override, get_routing_process_hermes_home, hermes_home_key
    own = hermes_home_key(get_routing_process_hermes_home())
    homes = (get_hermes_home_override(), current_secret_scope_home())
    return next((home for home in homes
                 if home and not _is_root_home(home) and hermes_home_key(home) != own), None)


def _has_gh_login(env) -> bool:
    """Whether gh reports a stored github.com login under *env*. The token it prints goes to
    DEVNULL and stderr is only inspected here. Any unclear answer raises: never guess an identity."""
    bare = {key: value for key, value in env.items() if key not in ("GH_TOKEN", "GITHUB_TOKEN")}
    probe = subprocess.run(["gh", "auth", "token", "--hostname", "github.com"], env=bare,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           text=True, encoding="utf-8", errors="replace", timeout=30, check=False)
    if probe.returncode == 0:
        return True
    if probe.returncode == 1 and "no oauth token" in probe.stderr:
        return False
    raise _GateInfraError("gh login probe failed")


def _credential_source(env: dict[str, str] | None, profile_home: str | None) -> str:
    """Name (never the value) of what gh authenticates with under *env*, noting a skipped
    ``GITHUB_TOKEN``."""
    active = os.environ if env is None else env
    source = next((key for key in _GH_GITHUB_LOGIN_KEYS if active.get(key)), "stored gh login")
    if source not in ("GH_TOKEN", "GITHUB_TOKEN"):
        from agent.secret_scope import build_profile_secret_scope
        held = build_profile_secret_scope(Path(profile_home)) if profile_home else os.environ
        if held.get("GITHUB_TOKEN"):
            source += " (GITHUB_TOKEN skipped for the stored login; GH_TOKEN in the profile's .env overrides it)"
    return source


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
               "pr_url": None, "checks": [],
               "recovery": "Fix required failures, rerun infrastructure checks or wait, then retry completion. "
                           "Use kanban_block if human input is needed; receipts remain on the task event log."}
    identity = None
    try:
        declared = _PR.fullmatch(contract)
        url = contract if declared else published_pr
        match = _PR.fullmatch(url or "")
        if match:  # only a validated URL is ever stored or echoed
            receipt["pr_url"] = url
        if not match or (not declared and match[1] != contract) or (declared and published_pr and published_pr != contract):
            receipt["detail"] = "Supply metadata.published_pr matching the persisted completion contract."
            return receipt
        repo, number = match[1], int(match[2])
        owner, name = repo.split("/")
        profile_home = _assignee_profile_home(assignee)
        env = _gh_env(profile_home)
        identity = _IDENTITY.set((env,))
        query = f'{{repository(owner:{json.dumps(owner)},name:{json.dumps(name)}){{pullRequest(number:{number:d}){{headRefOid baseRefName state\n            baseRef{{branchProtectionRule{{requiredStatusChecks{{context app{{databaseId}}}}}}}}}}}}}}'
        repository = _api("graphql", query=query, profile_home=profile_home)["data"]["repository"]
        if repository is None:
            # A private repo the login cannot read resolves to null, not an error.
            raise _GateAuthError(f"HTTP 404 on graphql {repo}, credential source: "
                                 f"{_credential_source(env, profile_home)}")
        pr = repository["pullRequest"]
        if pr is None:
            raise _GateInfraError("PR not found")
        sha, branch = pr["headRefOid"], pr["baseRefName"]
        receipt["head_sha"] = sha
        if not re.fullmatch(r"[0-9a-f]{40}", sha or "") or pr["state"] not in {"OPEN", "MERGED"}:
            raise _GateInfraError("PR is closed or its head is unavailable")
        protection = (pr.get("baseRef") or {}).get("branchProtectionRule") or {}
        required = {(r["context"], (r.get("app") or {}).get("databaseId")) for r in protection.get("requiredStatusChecks", [])}
        rules = _api(f"repos/{repo}/rules/branches/{quote(branch, safe='')}?per_page=100",
                     paginate=True, profile_home=profile_home)
        for page in rules:
            for rule in page:
                if rule["type"] == "required_status_checks":
                    required.update((r["context"], r.get("integration_id"))
                                    for r in rule["parameters"]["required_status_checks"])
        receipt["required"] = [{"context": c, "app_id": a} for c, a in sorted(required, key=str)]
        if not required:
            receipt["detail"] = "No repository-required checks are configured; explicitly use a local-only contract for non-CI tasks."
            return receipt
        pages = _api(f"repos/{repo}/commits/{sha}/check-runs?per_page=100&filter=latest",
                     paginate=True, profile_home=profile_home)
        runs = [run for page in pages for run in page["check_runs"]]
        if len({r["id"] for r in runs}) != pages[0]["total_count"]:
            raise _GateInfraError("incomplete evidence")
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
                              f"fix that profile's GitHub credentials/access to {receipt['pr_url'] or 'the repository'}, "
                              "then retry completion.")
        return receipt
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError) as exc:
        # Never persist gh stderr (credentials/host details); the failed phase is actionable.
        # The wording must not match the respawn guard's auth/quota pattern.
        receipt.update(classification="infra", detail="GitHub acceptance evidence unavailable or incomplete; "
                       f"check gh and GitHub API access, then retry. Cause: {_infra_cause(exc)}.")
        return receipt
    finally:
        if identity:
            _IDENTITY.reset(identity)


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
