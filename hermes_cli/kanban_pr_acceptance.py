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
import logging
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

_log = logging.getLogger(__name__)

_REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_PR = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)")
_SHA = re.compile(r"[0-9a-f]{40}")
_ACTIONS_APP = 15368
_PRE_RUN_FAILURES = {
    "The job was not started because recent account payments have failed or your spending "
    "limit needs to be increased. Please check the 'Billing & plans' section in your settings":
        ({"failure"}, "billing_or_quota"),
    "The job was not acquired by Runner of type hosted even after multiple attempts":
        ({"failure", "cancelled"}, "no_hosted_runner"),
}
# Free-plan private repos answer GET rules/branches/{branch} with HTTP 403 and
# exactly this plan-gate body. It proves nothing about the login's grants, so
# only this message on only this endpoint is forgiven; every other 401/403/404
# stays fail-closed (#149143).
_PLAN_GATE_MESSAGE = "Upgrade to GitHub Pro or make this repository public"
_FAMILY_POLICY_PATH = ".github/peak-ci-review-families.json"
_UNKNOWN_FAMILIES = {"", "unknown", "unspecified", "none", "null", "n/a", "na"}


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
        denied = re.search(r"HTTP 40([134])", exc.stderr or "")
        if denied:
            raise _GateAuthError(f"HTTP 40{denied[1]} on {endpoint.split('?')[0]}",
                                 status=int(f"40{denied[1]}"), body=exc.stderr or "") from None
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

    def __init__(self, message: str, *, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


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
    from tools.environments.local import _is_routed_home, hermes_subprocess_env, served_profile_child_env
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
                       assignee: str | None = None, *, local_ci_evidence: object = None,
                       conn=None, local_acceptance_task_id=None,
                       local_acceptance_card=None, evidence_task_id=None) -> dict:
    return _collect_acceptance(contract, published_pr, assignee,
                              local_ci_evidence=local_ci_evidence, conn=conn,
                              local_acceptance_task_id=local_acceptance_task_id,
                              local_acceptance_card=local_acceptance_card,
                              evidence_task_id=evidence_task_id)


def _collect_acceptance(contract: str, published_pr: str | None, assignee: str | None,
                        *, local_ci_evidence: object = None, conn=None,
                        local_acceptance_task_id=None, local_acceptance_card=None,
                        evidence_task_id=None) -> dict:
    receipt = {"ok": False, "classification": "missing", "head_sha": None,
               "pr_url": published_pr, "checks": [],
               "recovery": "Fix required failures or verify infrastructure availability, then retry completion. "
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
            raise _GateAuthError(f"HTTP 404 on graphql {repo}", status=404) from None
        pr = repository["pullRequest"]
        sha, branch = pr["headRefOid"], pr["baseRefName"]
        receipt["head_sha"] = sha
        if not _SHA.fullmatch(sha) or pr["state"] not in {"OPEN", "MERGED"}:
            raise ValueError("PR is closed or current head is unavailable")
        protection = (pr.get("baseRef") or {}).get("branchProtectionRule") or {}
        required = {(r["context"], (r.get("app") or {}).get("databaseId")) for r in protection.get("requiredStatusChecks", [])}
        rules_endpoint = f"repos/{repo}/rules/branches/{quote(branch, safe='')}?per_page=100"
        try:
            rules = _api(rules_endpoint, paginate=True, profile_home=profile_home)
        except _GateAuthError as exc:
            if exc.status == 403 and _PLAN_GATE_MESSAGE in (exc.body or ""):
                # Free-plan private repos have no rulesets endpoint; the GraphQL
                # branchProtectionRule above remains the required-checks source.
                _log.debug("rules endpoint plan-gated for %s; continuing with GraphQL-derived required set", repo)
                rules = []
            else:
                raise
        for page in rules:
            for rule in page:
                if rule["type"] == "required_status_checks":
                    required.update((r["context"], r.get("integration_id"))
                                    for r in rule["parameters"]["required_status_checks"])
        receipt["required"] = [{"context": c, "app_id": a} for c, a in sorted(required, key=str)]
        if not required:
            eid = local_acceptance_task_id or local_acceptance_card or evidence_task_id
            return _no_required_receipt(repo, number, receipt, sha, branch,
                                        local_ci_evidence, profile_home,
                                        conn=conn, local_acceptance_task_id=eid)
        runs = _check_runs(repo, sha, "latest", profile_home)
        statuses = [{**s, "sha": sha} for page in _api(f"repos/{repo}/commits/{sha}/statuses?per_page=100",
                                                       paginate=True, profile_home=profile_home) for s in page]
        outcomes = []
        outage_candidates = []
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
                if is_run and _actions_pre_runner_candidate(check, sha):
                    outage_candidates.append(check)
                receipt["checks"].append({"name": context, "id": check["id"],
                    "url": check.get("html_url") or check.get("target_url"),
                    "head_sha": check.get("head_sha", check.get("sha")),
                    "classification": classification, "conclusion": outcome})
        outage = None
        contexts = {name for name, _ in required}
        if (outcomes and len(outage_candidates) == len(outcomes)
                and not contexts.intersection(s["context"] for s in statuses)):
            outage = _unavailable_checks(repo, sha, required, outage_candidates, profile_home)
        # Re-read after all pages: old-head successes are never transferable.
        endpoint = f"repos/{repo}/pulls/{number}"
        current = _api(endpoint, profile_home=profile_home)
        basis = None
        if outage and _current_pr(current, sha, branch):
            basis = _local_acceptance_basis(repo, number, current, sha, profile_home)
            if basis and basis["kind"] == "independent_accept":
                # The review was read against this base revision; recheck before trusting it.
                recheck = _api(endpoint, profile_home=profile_home)
                if (recheck["base"].get("sha") != current["base"].get("sha")
                        or not _default_base(recheck)):
                    receipt.update(classification="stale", detail="PR base changed while collecting review evidence; retry.")
                    return receipt
                current = recheck
        if not _current_pr(current, sha, branch):
            receipt.update(classification="stale", detail="PR head/base changed while collecting evidence; retry.")
            return receipt
        if outage:
            return _local_receipt(receipt, outage, basis, local_ci_evidence)
        receipt["classification"] = next((x for x in outcomes if x != "success"), "missing" if not outcomes else "success")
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


def _current_pr(pr: dict, sha: str, branch: str) -> bool:
    return (pr["head"]["sha"] == sha and pr["base"]["ref"] == branch
            and not (pr["state"] == "closed" and not pr.get("merged")))


def _check_runs(repo: str, sha: str, filter_: str, profile_home: str | None) -> list[dict]:
    pages = _api(f"repos/{repo}/commits/{sha}/check-runs?per_page=100&filter={filter_}",
                 paginate=True, profile_home=profile_home)
    runs = [run for page in pages for run in page["check_runs"]]
    if len(runs) != len({r["id"] for r in runs}) or len(runs) != pages[0]["total_count"]:
        raise ValueError("Incomplete check-run pagination")
    return runs


def _actions_pre_runner_candidate(run: dict, sha: str) -> bool:
    return (run.get("head_sha") == sha and run.get("status") == "completed"
            and run.get("conclusion") in {"failure", "cancelled"}
            and run["app"].get("id") == _ACTIONS_APP and run["app"].get("slug") == "github-actions")


def _unavailable_checks(repo: str, sha: str, required: set, latest: list[dict],
                        profile_home: str | None) -> dict | None:
    # A pre-run billing failure on a later attempt must not conceal an earlier code verdict.
    history = [run for run in _check_runs(repo, sha, "all", profile_home)
               if any(name == run["name"] and app in (None, -1, run["app"]["id"]) for name, app in required)]
    if not {r["id"] for r in latest} <= {r["id"] for r in history}:
        return None
    jobs = {}
    for run in history:
        job = _pre_runner_failure(repo, sha, run, profile_home)
        if job is None:
            return None
        jobs[run["id"]] = job
    return jobs


def _pre_runner_failure(repo: str, sha: str, run: dict, profile_home: str | None) -> dict | None:
    if not _actions_pre_runner_candidate(run, sha):
        return None
    match = re.fullmatch(rf"https://github\.com/{re.escape(repo)}/actions/runs/([1-9][0-9]*)/job/([1-9][0-9]*)",
                         run.get("details_url") or "", re.IGNORECASE)
    if not match:
        return None
    run_id, job_id = int(match[1]), int(match[2])
    job = _api(f"repos/{repo}/actions/jobs/{job_id}", profile_home=profile_home)
    check_url = f"https://api.github.com/repos/{repo}/check-runs/{run['id']}"
    if (job.get("id") != job_id or job.get("run_id") != run_id or job.get("head_sha") != sha or job.get("name") != run["name"]
            or (job.get("check_run_url") or "").casefold() != check_url.casefold()
            or job.get("status") != "completed" or job.get("conclusion") != run["conclusion"]
            or job.get("runner_id") != 0 or job.get("runner_name") != "" or job.get("steps") != []):
        return None
    pages = _api(f"repos/{repo}/check-runs/{run['id']}/annotations?per_page=100",
                 paginate=True, profile_home=profile_home)
    annotations = [annotation for page in pages for annotation in page]
    if len(annotations) != 1 or (run.get("output") or {}).get("annotations_count") != 1:
        return None
    annotation = annotations[0]
    if annotation.get("path") != ".github" or annotation.get("annotation_level") != "failure":
        return None
    classification = _PRE_RUN_FAILURES.get(annotation.get("message"))
    if classification and run["conclusion"] in classification[0]:
        return {"reason": classification[1], "actions_job": {
            "run_id": run_id, "job_id": job_id, "runner_id": job["runner_id"],
            "executed_steps": len(job["steps"]),
        }}
    return None




def _normalize_family(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    family = value.strip().lower()
    if not family or family in _UNKNOWN_FAMILIES or family.startswith("unknown"):
        return None
    return family


def _family_policy_from_contents(contents: object) -> dict[str, str] | None:
    """Parse a trusted-base family policy payload into id/login -> family."""
    if not isinstance(contents, dict):
        return None
    payload = contents
    # GitHub contents API shape: {content, encoding, ...}
    if "content" in contents and "encoding" in contents:
        if contents.get("encoding") != "base64":
            return None
        raw = contents.get("content")
        if not isinstance(raw, str):
            return None
        try:
            decoded = base64.b64decode(raw.encode("utf-8"), validate=False)
            payload = json.loads(decoded.decode("utf-8"))
        except Exception:
            return None
    if not isinstance(payload, dict):
        return None
    # Accept either {"families": {...}} or a direct mapping.
    mapping = payload.get("families") if isinstance(payload.get("families"), dict) else payload
    if not isinstance(mapping, dict) or not mapping:
        return None
    out: dict[str, str] = {}
    for key, value in mapping.items():
        family = _normalize_family(value)
        if family is None:
            return None
        keys: list[str] = []
        if isinstance(key, int) and not isinstance(key, bool):
            keys.append(str(key))
        elif isinstance(key, str):
            k = key.strip()
            if not k:
                return None
            keys.append(k)
            keys.append(k.lower())
            if k.lstrip("-").isdigit():
                keys.append(str(int(k)))
        else:
            return None
        for k in keys:
            existing = out.get(k)
            if existing is not None and existing != family:
                return None
            out[k] = family
    return out or None


def _trusted_family_policy(repo: str, base_sha: str, profile_home: str | None) -> dict[str, str] | None:
    """Read review-family policy from the trusted base only; fail closed."""
    if not (isinstance(repo, str) and repo and isinstance(base_sha, str) and _SHA.fullmatch(base_sha)):
        return None
    endpoint = f"repos/{repo}/contents/{_FAMILY_POLICY_PATH}?ref={quote(base_sha, safe='')}"
    try:
        contents = _api(endpoint, profile_home=profile_home)
    except Exception:
        return None
    return _family_policy_from_contents(contents)


def _identity_family(policy: dict[str, str] | None, *, user_id: object = None, login: object = None) -> str | None:
    if not isinstance(policy, dict) or not policy:
        return None
    candidates: list[str] = []
    if isinstance(user_id, int) and not isinstance(user_id, bool):
        candidates.append(str(user_id))
    elif isinstance(user_id, str) and user_id.strip().lstrip("-").isdigit():
        candidates.append(str(int(user_id.strip())))
    if isinstance(login, str) and login.strip():
        candidates.append(login.strip())
        candidates.append(login.strip().lower())
    for key in candidates:
        family = policy.get(key)
        family = _normalize_family(family)
        if family is not None:
            return family
    return None


def _reviewer_login(review: dict) -> str | None:
    user = review.get("user") if isinstance(review, dict) else None
    login = user.get("login") if isinstance(user, dict) else None
    return login.strip() if isinstance(login, str) and login.strip() else None


def _pr_author_login(pr: dict) -> str | None:
    user = pr.get("user") if isinstance(pr, dict) else None
    login = user.get("login") if isinstance(user, dict) else None
    return login.strip() if isinstance(login, str) and login.strip() else None


def _default_base(pr: dict) -> bool:
    base = pr["base"]
    return base["ref"] == (base.get("repo") or {}).get("default_branch")


def _local_acceptance_basis(repo: str, number: int, pr: dict, sha: str,
                            profile_home: str | None) -> dict | None:
    if pr["state"] == "closed" and pr.get("merged") is True:
        return {"kind": "merged"}
    if pr["state"] != "open":
        return None
    base_sha = pr["base"].get("sha")
    author = (pr.get("user") or {}).get("id")
    if not _default_base(pr) or not _SHA.fullmatch(base_sha or "") or not author:
        return None
    family_policy = _trusted_family_policy(repo, base_sha, profile_home)
    if family_policy is None:
        return None
    author_family = _identity_family(family_policy, user_id=author, login=_pr_author_login(pr))
    if author_family is None:
        return None
    reviews = _api(f"repos/{repo}/pulls/{number}/reviews?per_page=100",
                   paginate=True, profile_home=profile_home)
    latest = {}
    # GitHub returns these in chronological order; comments are not verdicts.
    for page in reviews:
        for review in page:
            if review["state"] in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"} and review.get("user"):
                latest[review["user"]["id"]] = review
    for reviewer, review in latest.items():
        if (reviewer != author and review["state"] == "APPROVED" and review["commit_id"] == sha):
            reviewer_family = _identity_family(family_policy, user_id=reviewer, login=_reviewer_login(review))
            if reviewer_family is None or reviewer_family == author_family:
                return None
            return {"kind": "independent_accept", "review_id": review["id"], "reviewer_id": reviewer,
                    "implementer_id": author, "policy_base_sha": base_sha,
                    "reviewer_family": reviewer_family, "implementer_family": author_family}
    return None


def _no_required_receipt(repo: str, number: int, receipt: dict, sha: str, branch: str,
                         evidence: object, profile_home: str | None, *, conn=None,
                         local_acceptance_task_id=None, local_acceptance_card=None,
                         evidence_task_id=None) -> dict:
    """Empty required set on a PR contract: complete only on an independent
    exact-head ACCEPT basis plus recorded local evidence, under a distinct
    classification — never success, never ci_unavailable. Without both, refuse
    exactly as before (a local-only contract owns non-CI tasks)."""
    eid = local_acceptance_task_id or local_acceptance_card or evidence_task_id
    endpoint = f"repos/{repo}/pulls/{number}"
    current = _api(endpoint, profile_home=profile_home)
    # Source evidence from the recorded receipt when the caller did not pass any.
    if evidence is None and eid and conn is not None:
        try:
            row = conn.execute(
                "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance' "
                "ORDER BY created_at DESC, id DESC LIMIT 1", (eid,)).fetchone()
            if row and row[0]:
                parsed = json.loads(row[0])
                if isinstance(parsed, dict):
                    evidence = parsed.get("local_ci_evidence")
        except (ValueError, TypeError, KeyError):
            pass

    independent_kinds = {"independent_accept", "linked_local_accept_card",
                        "recorded_local_acceptance"}
    if eid and conn is not None:
        basis = _native_acceptance_basis(conn, eid, repo, number, sha)
    else:
        basis = _local_acceptance_basis(repo, number, current, sha, profile_home) \
            if _current_pr(current, sha, branch) else None

    # Base stability recheck for any independent basis.
    if basis is not None and basis.get("kind") in independent_kinds:
        if not _current_pr(current, sha, branch):
            receipt.update(classification="stale", detail="PR head/base changed while collecting evidence; retry.")
            return receipt
        # Recorded base sha must still match the PR's current base.
        recorded_base = basis.get("policy_base_sha")
        if isinstance(recorded_base, str) and recorded_base != current.get("base", {}).get("sha"):
            receipt.update(classification="stale", detail="PR base changed while collecting review evidence; retry.")
            return receipt
        try:
            recheck = _api(endpoint, profile_home=profile_home)
        except _GateAuthError as exc:
            receipt.update(classification="auth", detail=f"GitHub refused the acceptance read ({exc}).")
            return receipt
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, IndexError):
            receipt.update(classification="infra", detail="GitHub acceptance evidence unavailable or incomplete.")
            return receipt
        if (recheck.get("base", {}).get("sha") != current.get("base", {}).get("sha")
                or not _default_base(recheck)):
            receipt.update(classification="stale", detail="PR base changed while collecting review evidence; retry.")
            return receipt
        current = recheck
    if not _current_pr(current, sha, branch):
        receipt.update(classification="stale", detail="PR head/base changed while collecting evidence; retry.")
        return receipt
    if basis is not None and _validated_no_required_evidence(evidence, sha) is not None:
        # Preserve compatibility alias for the basis kind.
        if isinstance(basis, dict) and basis.get("kind") in {"independent_accept"} and eid:
            basis = dict(basis)
            basis["kind"] = "linked_local_accept_card"
        return _local_receipt(receipt, {}, basis, evidence, classification="no_required_checks")
    receipt["detail"] = "No repository-required checks are configured; explicitly use a local-only contract for non-CI tasks."
    return receipt


def _local_receipt(receipt: dict, outage: dict, basis: dict | None, evidence: object,
                   *, classification: str = "ci_unavailable") -> dict:
    if classification == "no_required_checks":
        unbased = ("No repository-required checks are configured; a merge or independent exact-head ACCEPT "
                   "is required, or use a local-only contract for non-CI tasks.")
        unevidenced = ("No repository-required checks are configured; complete local evidence for the exact head "
                       "is required, or use a local-only contract for non-CI tasks.")
        accepted = ("No repository-required checks are configured; accepted on a merge or independent exact-head "
                    "ACCEPT with recorded equivalent local verification, not hosted CI success.")
    else:
        unbased = "Hosted CI did not start; a merge or independent exact-head ACCEPT is required."
        unevidenced = "Hosted CI did not start; complete local evidence for every required check is required."
        accepted = "Hosted CI did not start; accepted with recorded equivalent local verification, not hosted CI success."
    receipt["classification"] = classification
    receipt["recovery"] = "Record equivalent exact-head local evidence and the eligible acceptance basis, then retry completion."
    for check in receipt["checks"]:
        check.update(outage[check["id"]], classification="ci_unavailable")
    if not basis:
        receipt["detail"] = unbased
        return receipt
    receipt["acceptance_basis"] = basis
    if classification == "no_required_checks":
        evidence = _validated_no_required_evidence(evidence, receipt["head_sha"])
    else:
        evidence = _validated_local_evidence(evidence, receipt["head_sha"], {c["name"] for c in receipt["checks"]})
    if evidence is None:
        receipt["detail"] = unevidenced
        return receipt
    receipt.update(ok=True, local_ci_evidence=evidence, detail=accepted)
    return receipt


def _validated_local_evidence(evidence: object, sha: str, contexts: set[str]) -> dict | None:
    if not isinstance(evidence, dict) or evidence.get("head_sha") != sha:
        return None
    checks = evidence.get("checks")
    if not isinstance(checks, dict) or checks.keys() != contexts:
        return None
    recorded = {}
    for context, check in checks.items():
        if not isinstance(check, dict):
            return None
        command, passed, digest = check.get("command"), check.get("passed"), check.get("output_sha256")
        if (not isinstance(command, str) or not command.strip() or type(passed) is not int or passed < 1
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            return None
        recorded[context] = {"command": command, "passed": passed, "output_sha256": digest}
    return {"head_sha": sha, "checks": recorded}


def _validated_no_required_evidence(evidence: object, sha: str) -> dict | None:
    """Non-vacuous local evidence for the empty-required path.

    The shared ``_validated_local_evidence`` keys checks off required check-run
    names, which do not exist on this path; gating on it with an empty context set
    would accept ``checks: {}`` vacuously. This validator requires a non-empty
    mapping and applies the same per-entry rule (non-blank command, integer
    passed >= 1, 64-hex output_sha256).
    """
    if not isinstance(evidence, dict) or evidence.get("head_sha") != sha:
        return None
    checks = evidence.get("checks")
    if not isinstance(checks, dict) or not checks:
        return None
    recorded = {}
    for context, check in checks.items():
        if not isinstance(check, dict):
            return None
        command, passed, digest = check.get("command"), check.get("passed"), check.get("output_sha256")
        if (not isinstance(command, str) or not command.strip() or type(passed) is not int or passed < 1
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            return None
        recorded[context] = {"command": command, "passed": passed, "output_sha256": digest}
    return {"head_sha": sha, "checks": recorded}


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


def _native_acceptance_basis(conn, evidence_task_id, repo, number, sha):
    """Read an explicitly referenced task's latest ``pr_acceptance`` receipt and
    derive an independent acceptance basis from it (no task_links scan)."""
    if not evidence_task_id:
        return None
    row = conn.execute(
        "SELECT id, status, completion_contract FROM tasks WHERE id=?", (evidence_task_id,)
    ).fetchone()
    if row is None or row["status"] != "done":
        return None
    ev = conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND kind='pr_acceptance' "
        "ORDER BY created_at DESC, id DESC LIMIT 1", (evidence_task_id,)
    ).fetchone()
    if not ev or not ev[0]:
        return None
    try:
        payload = json.loads(ev[0])
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("ok") is not True:
        return None
    if payload.get("classification") != "no_required_checks":
        return None
    expected_pr = f"https://github.com/{repo}/pull/{number}"
    if payload.get("pr_url") != expected_pr:
        return None
    if payload.get("head_sha") != sha:
        return None
    basis = payload.get("acceptance_basis")
    if not isinstance(basis, dict):
        return None
    kind = basis.get("kind")
    if kind not in {"independent_accept", "linked_local_accept_card",
                    "recorded_local_acceptance"}:
        return None
    reviewer_id = basis.get("reviewer_id")
    implementer_id = basis.get("implementer_id")
    if type(reviewer_id) is not int or type(implementer_id) is not int:
        return None
    if reviewer_id == implementer_id:
        return None
    base_sha = basis.get("policy_base_sha")
    if not (isinstance(base_sha, str) and _SHA.fullmatch(base_sha)):
        return None
    reviewer_family = _normalize_family(basis.get("reviewer_family"))
    author_family = _normalize_family(basis.get("author_family", basis.get("implementer_family")))
    if reviewer_family is None or author_family is None or reviewer_family == author_family:
        return None
    evidence = payload.get("local_ci_evidence")
    if _validated_no_required_evidence(evidence, sha) is None:
        return None
    result = dict(basis)
    result["kind"] = "linked_local_accept_card"
    result["reviewer_id"] = reviewer_id
    result["implementer_id"] = implementer_id
    result["policy_base_sha"] = base_sha
    result["reviewer_family"] = reviewer_family
    result["implementer_family"] = author_family
    return result
