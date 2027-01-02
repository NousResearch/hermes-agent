"""GitHub and GitLab adapters for the shared publish flow (stdlib only).

Each adapter answers the four questions ``review_core.publish`` asks, from a FRESH API read, and
only ever looks at comments written by the publishing identity: a comment anyone else wrote, even
one carrying the marker, is never read as state.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

from review_core import MARKER

_MAX_PAGES = 20


class ForgeError(RuntimeError):
    """An API call failed; the publisher stops without writing."""


def _request(method: str, url: str, headers: dict, body: dict | None = None) -> tuple[object, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={**headers, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
            return (json.loads(raw) if raw else None), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None, {}
        raise ForgeError(f"{method} {url} -> HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise ForgeError(f"{method} {url} -> {exc.reason}") from exc


class GitHubForge:
    def __init__(self, api: str, repo: str, number: int, token: str, trusted_author: str):
        self.base = f"{api.rstrip('/')}/repos/{repo}"
        self.repo, self.number = repo, number
        self.headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                        "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "hermes-ci-review"}
        self._author = trusted_author

    def _get(self, path: str):
        return _request("GET", f"{self.base}{path}", self.headers)[0]

    def change(self) -> dict:
        pr = self._get(f"/pulls/{self.number}")
        if not isinstance(pr, dict):
            raise ForgeError(f"pull request #{self.number} not found")
        head_repo = ((pr.get("head") or {}).get("repo") or {}).get("full_name")
        return {"open": pr.get("state") == "open", "head_sha": pr["head"]["sha"],
                "fork": head_repo != self.repo}

    def find_comment(self):
        for page in range(1, _MAX_PAGES + 1):
            batch = self._get(f"/issues/{self.number}/comments?per_page=100&page={page}") or []
            for c in batch:
                if (c.get("user") or {}).get("login") == self._author and MARKER in (c.get("body") or ""):
                    return c["id"], c["body"]
            if len(batch) < 100:
                break
        return None, None

    def compare(self, base: str, head: str) -> tuple[str, set[str]]:
        data = self._get(f"/compare/{base}...{head}")
        if not isinstance(data, dict):
            return "unknown", set()
        files = {f.get("filename") for f in data.get("files") or []} | {
            f.get("previous_filename") for f in data.get("files") or [] if f.get("previous_filename")}
        return data.get("status", "unknown"), {f for f in files if f}

    def upsert(self, comment_id, body: str):
        if comment_id:
            _request("PATCH", f"{self.base}/issues/comments/{comment_id}", self.headers, {"body": body})
            return comment_id
        created, _ = _request("POST", f"{self.base}/issues/{self.number}/comments", self.headers, {"body": body})
        return created.get("id") if isinstance(created, dict) else None


class GitLabForge:
    def __init__(self, api: str, project: str, number: int, token: str, trusted_author: str = ""):
        self.base = f"{api.rstrip('/')}/projects/{urllib.parse.quote(project, safe='')}"
        self.api, self.number = api.rstrip("/"), number
        self.headers = {"PRIVATE-TOKEN": token, "User-Agent": "hermes-ci-review"}
        self._author = trusted_author

    def _get(self, path: str):
        return _request("GET", f"{self.base}{path}", self.headers)[0]

    def _author_name(self) -> str:
        # GitLab: the token's own user is the only trusted author unless one is named explicitly.
        if not self._author:
            me = _request("GET", f"{self.api}/user", self.headers)[0]
            if not isinstance(me, dict):
                raise ForgeError("cannot resolve the publishing token's user")
            self._author = me["username"]
        return self._author

    def change(self) -> dict:
        mr = self._get(f"/merge_requests/{self.number}")
        if not isinstance(mr, dict):
            raise ForgeError(f"merge request !{self.number} not found")
        return {"open": mr.get("state") == "opened", "head_sha": mr.get("sha"),
                "fork": mr.get("source_project_id") != mr.get("target_project_id")}

    def find_comment(self):
        for page in range(1, _MAX_PAGES + 1):
            batch = self._get(f"/merge_requests/{self.number}/notes?per_page=100&page={page}&sort=asc") or []
            for n in batch:
                if (n.get("author") or {}).get("username") == self._author_name() and MARKER in (n.get("body") or ""):
                    return n["id"], n["body"]
            if len(batch) < 100:
                break
        return None, None

    def compare(self, base: str, head: str) -> tuple[str, set[str]]:
        q = urllib.parse.urlencode({"refs[]": [base, head]}, doseq=True)
        merge_base = self._get(f"/repository/merge_base?{q}")
        if not isinstance(merge_base, dict):
            return "unknown", set()
        if merge_base.get("id") != base:
            return "diverged", set()
        diff = self._get(f"/repository/compare?{urllib.parse.urlencode({'from': base, 'to': head})}") or {}
        paths = {d.get(k) for d in diff.get("diffs") or [] for k in ("new_path", "old_path")}
        return ("identical" if base == head else "ahead"), {p for p in paths if p}

    def upsert(self, comment_id, body: str):
        if comment_id:
            _request("PUT", f"{self.base}/merge_requests/{self.number}/notes/{comment_id}", self.headers, {"body": body})
            return comment_id
        created, _ = _request("POST", f"{self.base}/merge_requests/{self.number}/notes", self.headers, {"body": body})
        return created.get("id") if isinstance(created, dict) else None


FORGES = {"github": GitHubForge, "gitlab": GitLabForge}
