"""Propose a newer public language pack from core. Never run code from the pack.

A proposal is only opened after core's own native staging helper
(``scripts/bundles/language_packs.py``) accepts the exact pinned tree, so a pin
cannot land that native builds would refuse. Without that helper the script
refuses to propose. Proposals left behind when the pin moves (a manual bump or
a merged proposal) are closed when they provably came from this workflow.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

REPO = "NousResearch/hermes-agent"
PACKS = "NousResearch/hermes-language-packs"
ENTRY = "plugin-catalog/hermes-language-packs.yaml"
BRANCH = "i18n/pin-language-packs"
SOURCE_SHA = "tools/language-packs/.source-sha"
STAGING_HELPER = Path(__file__).resolve().parents[2] / "scripts" / "bundles" / "language_packs.py"
MAX_PIN_BRANCHES = 20
MAX_PROPOSAL_COMMITS = 20
_SHA = re.compile(r"[0-9a-f]{40}")
_TITLE = re.compile(r"chore\(catalog\): pin hermes-language-packs to [0-9a-f]{12} \([0-9]+\.[0-9]+\.[0-9]+\)")

Gh = Callable[..., Any]
Stage = Callable[[str], None]


def gh_cli(method: str, path: str, **fields) -> Any:
    cmd = ["gh", "api", "-X", method, path]
    for key, value in fields.items():
        if isinstance(value, bool):
            cmd += ["-F", f"{key}={str(value).lower()}"]
        else:
            cmd += ["-f", f"{key}={value}"]
    out = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, encoding="utf-8", timeout=60).stdout
    return json.loads(out) if out.strip() else {}


def check_staging(entry: str) -> None:
    """Stage the proposed entry with the native build's own helper, or refuse.

    The helper fetches the pinned commit into a bare repository with hooks off
    and copies only allowlisted data files; nothing from the pack runs.
    """
    if not STAGING_HELPER.is_file():
        raise ValueError(f"native staging helper scripts/bundles/{STAGING_HELPER.name} is missing; "
                         "refusing to propose a pin native builds cannot verify")
    spec = importlib.util.spec_from_file_location("_language_pack_staging", STAGING_HELPER)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {STAGING_HELPER}")
    helper = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = helper  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(helper)
    with tempfile.TemporaryDirectory(prefix="language-pack-stage-") as temp:
        snapshot = Path(temp)
        (snapshot / "plugin-catalog").mkdir()
        (snapshot / "locales").mkdir()
        (snapshot / ENTRY).write_bytes(entry.encode("utf-8"))
        try:
            helper.stage_language_packs(snapshot)
        except (helper.LanguagePackError, OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f"native staging rejects the proposed pin: {exc}") from exc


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


def current_pin(text: str) -> str:
    pins = re.findall(r"(?m)^sha: ([0-9a-f]{40})\s*$", text)
    if len(pins) != 1:
        raise ValueError(f"expected one lowercase sha: line in {ENTRY}")
    return pins[0]


def _is_stale_bot_proposal(gh: Gh, pr: dict, branch: str, base_pin: str) -> bool:
    """True only for an unedited proposal from this workflow against ``base_pin``.

    Anything a person touched (title, extra files, other lines, other commit
    authors) is left open for a maintainer.
    """
    author = pr["user"]
    if (author["type"] != "Bot" or pr["head"]["ref"] != branch or pr["base"]["ref"] != "main"
            or pr["head"]["repo"]["full_name"] != REPO or not _TITLE.fullmatch(pr["title"])):
        return False
    files = gh("GET", f"repos/{REPO}/pulls/{pr['number']}/files", per_page=100)
    if len(files) != 1 or files[0]["filename"] != ENTRY or files[0]["status"] != "modified":
        return False
    changed = [line for line in files[0].get("patch", "").splitlines()
               if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    if (len(changed) != 4 or f"-sha: {base_pin}" not in changed
            or not all(line[1:].startswith(("sha: ", "version: ")) for line in changed)):
        return False
    commits = gh("GET", f"repos/{REPO}/pulls/{pr['number']}/commits", per_page=100)
    return 0 < len(commits) <= MAX_PROPOSAL_COMMITS and all(
        (c.get("author") or {}).get("login") == author["login"] for c in commits)


def close_stale_proposals(gh: Gh, pin: str, dry_run: bool = False) -> list[int]:
    """Close bot proposals whose base pin is no longer the catalog's ``pin``."""
    refs = gh("GET", f"repos/{REPO}/git/matching-refs/heads/{BRANCH}-")
    if len(refs) > MAX_PIN_BRANCHES:
        raise ValueError(f"more than {MAX_PIN_BRANCHES} {BRANCH}-* branches; prune them manually")
    closed = []
    for ref in refs:
        branch = ref["ref"].removeprefix("refs/heads/")
        base_pin = branch.removeprefix(f"{BRANCH}-")
        if not _SHA.fullmatch(base_pin) or base_pin == pin:
            continue
        prs = gh("GET", f"repos/{REPO}/pulls", head=f"{REPO.split('/')[0]}:{branch}", state="open", base="main")
        for pr in prs:
            if not _is_stale_bot_proposal(gh, pr, branch, base_pin):
                continue
            closed.append(pr["number"])
            if not dry_run:
                gh("POST", f"repos/{REPO}/issues/{pr['number']}/comments",
                   body=f"Closing: the catalog pin moved from `{base_pin[:12]}` to `{pin[:12]}`, "
                        "so this proposal no longer applies. The next run proposes from the current pin.")
                gh("PATCH", f"repos/{REPO}/pulls/{pr['number']}", state="closed")
    return closed


def open_pin_pr(gh: Gh, sha: str, manifest: str, summary: str, dry_run: bool = False,
                stage: Stage = check_staging) -> str:
    if not _SHA.fullmatch(sha):
        raise ValueError("sha must be a full 40-character lowercase hex commit")
    main = entry = None
    if dry_run:
        current = Path(ENTRY).read_text(encoding="utf-8-sig")
    else:
        main = gh("GET", f"repos/{REPO}/git/ref/heads/main")["object"]["sha"]
        entry = gh("GET", f"repos/{REPO}/contents/{ENTRY}", ref=main)
        current = base64.b64decode(entry["content"]).decode()
    old = current_pin(current)
    # Before any early return: a manual bump to the pack head leaves nothing to
    # propose but still strands the previous proposal.
    closed = close_stale_proposals(gh, old, dry_run)
    result = _propose_pin(gh, sha, manifest, summary, dry_run, stage, current, old, main, entry)
    if not closed:
        return result
    return f"{result}\n{'would close' if dry_run else 'closed'} stale proposals: " + ", ".join(f"#{n}" for n in closed)


def _propose_pin(gh: Gh, sha: str, manifest: str, summary: str, dry_run: bool, stage: Stage,
                 current: str, old: str, main: str | None, entry: dict | None) -> str:
    version = manifest_version(manifest)
    if picker_metadata(current) != picker_metadata(manifest):
        raise ValueError("pack compatibility or language list changed; update the catalog manually")
    updated = repin(current, sha, version)
    if updated == current:
        return "already pinned to this commit; nothing to do"
    if version_tuple(version) <= version_tuple(manifest_version(current)):
        return "no newer language pack version"
    stage(updated)
    title = f"chore(catalog): pin hermes-language-packs to {sha[:12]} ({version})"
    body = f"[Review the upstream changes](https://github.com/{PACKS}/compare/{old}...{sha}).\n\n{summary}\n\n" \
           f"Pin: `{sha}` · version `{version}`. Only `sha:` and `version:` change. Native staging " \
           f"(`scripts/bundles/language_packs.py`) accepted this pin. Opened by the core catalog workflow."
    if dry_run:
        return f"DRY RUN\n{title}\n\n{body}"
    assert main is not None and entry is not None  # read from the API unless dry_run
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


def sync_summary(gh: Gh, sha: str) -> str:
    """Which core English the pack at ``sha`` was translated from, for the reviewer."""
    source = base64.b64decode(gh("GET", f"repos/{PACKS}/contents/{SOURCE_SHA}", ref=sha)["content"]).decode().strip()
    core = gh("GET", f"repos/{REPO}/git/ref/heads/main")["object"]["sha"]
    if not _SHA.fullmatch(source) or not _SHA.fullmatch(core):
        raise ValueError(f"invalid {SOURCE_SHA} or core head")
    synced = f"Translations were synced from core `{source[:12]}`."
    if source == core:
        return synced
    return f"{synced} Core main is at `{core[:12]}`; [English changes since the last sync]" \
           f"(https://github.com/{REPO}/compare/{source}...{core}) reach the pack only when its " \
           "`language-packs-sync` runs (see `.github/workflows/README.md`, Language pack handoff)."


def propose(gh: Gh, dry_run: bool, stage: Stage = check_staging) -> str:
    if gh("GET", f"repos/{PACKS}")["visibility"] != "public":
        raise ValueError("refusing to publish an internal pack pin")
    sha = gh("GET", f"repos/{PACKS}/git/ref/heads/main")["object"]["sha"]
    if not _SHA.fullmatch(sha):
        raise ValueError("invalid pack head")
    manifest = gh("GET", f"repos/{PACKS}/contents/plugin.yaml", ref=sha)
    text = base64.b64decode(manifest["content"]).decode()
    summary = f"Review the [pack source](https://github.com/{PACKS}/tree/{sha}). {sync_summary(gh, sha)}"
    return open_pin_pr(gh, sha, text, summary, dry_run, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="read the local catalog entry and run every check; write nothing")
    print(propose(gh_cli, parser.parse_args().dry_run))
