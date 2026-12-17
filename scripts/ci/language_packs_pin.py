"""Propose a newer public language pack from core. Never run code from the pack."""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

REPO = "NousResearch/hermes-agent"
PACKS = "NousResearch/hermes-language-packs"
ENTRY = "plugin-catalog/hermes-language-packs.yaml"
BRANCH = "i18n/pin-language-packs"
_SHA = re.compile(r"[0-9a-f]{40}")

Gh = Callable[..., Any]


def gh_cli(method: str, path: str, **fields) -> Any:
    cmd = ["gh", "api", "-X", method, path]
    for key, value in fields.items():
        if isinstance(value, bool):
            cmd += ["-F", f"{key}={str(value).lower()}"]
        else:
            cmd += ["-f", f"{key}={value}"]
    out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, encoding="utf-8", timeout=60).stdout
    return json.loads(out) if out.strip() else {}


def repin(text: str, sha: str, version: str) -> str:
    """The catalog entry with its pin and version replaced; nothing else touched."""
    if not re.search(r"(?m)^repo: https://github\.com/NousResearch/hermes-language-packs$", text) or re.search(r"(?m)^subdir:", text):
        raise ValueError("catalog must point to the standalone pack root")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("invalid pack version")
    new, n_sha = re.subn(r"(?m)^sha: [0-9a-fA-F]{40}\s*$", f"sha: {sha}", text)
    new, n_version = re.subn(r'(?m)^version: .*$', f'version: "{version}"', new)
    if n_sha != 1 or n_version != 1:
        raise ValueError(f"expected one sha: and one version: line in {ENTRY}, found {n_sha} and {n_version}")
    return new


def picker_metadata(text: str) -> tuple[str, str]:
    """Only accept the canonical scalar and block list used by the two reviewed files."""
    requirements = re.findall(r'(?m)^requires_hermes: "([^"\n]+)"$', text)
    locales = re.findall(r"(?m)^provides_locales:\n((?:  - [a-z][a-z0-9-]*(?:\n|$))+)(?=^\S|\Z)", text)
    if len(requirements) != 1 or len(locales) != 1:
        raise ValueError("expected requires_hermes and provides_locales in canonical form")
    return requirements[0], locales[0].rstrip()


def open_pin_pr(gh: Gh, sha: str, manifest: str, summary: str, dry_run: bool = False) -> str:
    if not _SHA.fullmatch(sha):
        raise ValueError("sha must be a full 40-character lowercase hex commit")
    if dry_run:
        current = Path(ENTRY).read_text(encoding="utf-8-sig")
    else:
        main = gh("GET", f"repos/{REPO}/git/ref/heads/main")["object"]["sha"]
        entry = gh("GET", f"repos/{REPO}/contents/{ENTRY}", ref=main)
        current = base64.b64decode(entry["content"]).decode()
    version = manifest_version(manifest)
    if picker_metadata(current) != picker_metadata(manifest):
        raise ValueError("pack compatibility or language list changed; update the catalog manually")
    updated = repin(current, sha, version)
    if updated == current:
        return "already pinned to this commit; nothing to do"
    if version_tuple(version) <= version_tuple(manifest_version(current)):
        return "no newer language pack version"
    title = f"chore(catalog): pin hermes-language-packs to {sha[:12]} ({version})"
    old, = re.findall(r"(?m)^sha: ([0-9a-fA-F]{40})\s*$", current)
    body = f"[Review the upstream changes](https://github.com/{PACKS}/compare/{old}...{sha}).\n\n{summary}\n\n" \
           f"Pin: `{sha}` · version `{version}`. Only `sha:` and `version:` change. Opened by the core catalog workflow."
    if dry_run:
        return f"DRY RUN\n{title}\n\n{body}"
    # Reuse a proposal only until its base pin lands. A rebase-merged branch may still exist.
    branch = f"{BRANCH}-{old}"
    refs = gh("GET", f"repos/{REPO}/git/matching-refs/heads/{branch}")
    branch_text = current
    if not any(r["ref"] == f"refs/heads/{branch}" for r in refs):
        gh("POST", f"repos/{REPO}/git/refs", ref=f"refs/heads/{branch}", sha=main)
    else:
        diff = gh("GET", f"repos/{REPO}/compare/{main}...{branch}")
        if any(f["filename"] != ENTRY or f["status"] != "modified" for f in diff["files"]):
            raise ValueError("pin branch has unrelated changes")
        branch_entry = gh("GET", f"repos/{REPO}/contents/{ENTRY}", ref=branch)
        branch_text = base64.b64decode(branch_entry["content"]).decode()
        if repin(branch_text, sha, version) != updated:
            raise ValueError("pin branch has unrelated catalog edits; reconcile manually")
        if version_tuple(manifest_version(branch_text)) > version_tuple(version):
            return "pin branch already proposes a newer version"
        entry = branch_entry
    if branch_text != updated:
        gh("PUT", f"repos/{REPO}/contents/{ENTRY}", message=title, branch=branch, sha=entry["sha"],
           content=base64.b64encode(updated.encode()).decode())
    open_prs = gh("GET", f"repos/{REPO}/pulls", head=f"{REPO.split('/')[0]}:{branch}", state="open", base="main")
    if open_prs:
        pr = open_prs[0]
        if len(open_prs) != 1 or pr["head"]["repo"]["full_name"] != REPO:
            raise ValueError("unexpected pin PR source")
        number = pr["number"]
        if pr["title"] == title and pr["body"] == body:
            return f"PR #{number} already up to date"
        gh("PATCH", f"repos/{REPO}/pulls/{number}", title=title, body=body)
        return f"updated PR #{number}"
    made = gh("POST", f"repos/{REPO}/pulls", title=title, head=branch, base="main", body=body)
    return f"opened PR #{made['number']}"


def manifest_version(text: str) -> str:
    versions = re.findall(r'(?m)^version: "([0-9]+\.[0-9]+\.[0-9]+)"$', text)
    if len(versions) != 1 or text.splitlines().count("name: hermes-language-packs") != 1:
        raise ValueError("expected a single version for hermes-language-packs")
    return versions[0]


def version_tuple(version: str) -> tuple[int, ...]:
    return tuple(map(int, version.split(".")))


def propose(gh: Gh, dry_run: bool) -> str:
    if gh("GET", f"repos/{PACKS}")["visibility"] != "public":
        raise ValueError("refusing to publish an internal pack pin")
    sha = gh("GET", f"repos/{PACKS}/git/ref/heads/main")["object"]["sha"]
    if not _SHA.fullmatch(sha):
        raise ValueError("invalid pack head")
    manifest = gh("GET", f"repos/{PACKS}/contents/plugin.yaml", ref=sha)
    text = base64.b64decode(manifest["content"]).decode()
    return open_pin_pr(gh, sha, text, f"Review the [pack source](https://github.com/{PACKS}/tree/{sha}).", dry_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    print(propose(gh_cli, parser.parse_args().dry_run))
