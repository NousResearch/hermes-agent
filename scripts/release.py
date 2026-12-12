#!/usr/bin/env -S bash -c 'exec "$BASH" "$(dirname "$0")/run-in-hermes-env" python3 "$0" "$@"'
"""Hermes Agent release entrypoint.

Stable releases use the ``release``, ``publish``, and ``abandon`` subcommands.
Canary, commit, and dynamic-channel operations retain their top-level flags.
See ``apps/docs/content/en/developer-guide/stable-releases.md`` for the operator flow.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path

# Bootstrap the repo root onto sys.path so this script can import the
# canary-tag authority from hermes_cli.update_channel (hermes_cli/__init__.py
# is import-light: only os/sys + version constants).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hermes_cli.update_channel import (
    _CANARY_TAG_RE, STABLE_TAG_RE, canary_tag_for_date, canary_timestamp,
    is_canary_tag, release_version, tag_core,
)
from scripts.releases.authors import resolve_author
from scripts.releases.semver import compare, is_canary_version

REPO_ROOT = Path(__file__).resolve().parent.parent


def git(*args, cwd=None):
    """Run a git command and return stdout."""
    result = subprocess.run(
        ["git"] + list(args),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=cwd or str(REPO_ROOT),
        check=False,
    )
    if result.returncode != 0:
        print(f"git {' '.join(args)} failed: {result.stderr}", file=sys.stderr)
        return ""
    return result.stdout.strip()


def git_result(*args, cwd=None):
    """Run a git command and return the full CompletedProcess."""
    return subprocess.run(
        ["git"] + list(args),
        capture_output=True,
        text=True, encoding="utf-8", errors="replace",
        cwd=cwd or str(REPO_ROOT),
        check=False,
    )


def list_remotes() -> list[str]:
    """The configured git remote names, in git's order."""
    result = git_result("remote")
    if result.returncode != 0:
        return []
    return [name for name in result.stdout.split() if name]


def dispatch_desktop_build(tag: str, gh_repo: str | None) -> bool:
    """Dispatch the release pipeline after its draft exists.

    Both channels run the same default-branch Stable Release workflow with the tag
    as an input, so a canary runs exactly the jobs a stable release does (every
    lane on), caches share one scope and scripts come from main. Admission resolves
    the tag to the commit under test and picks the policy that decides where the
    release publishes. Explicit dispatch also works for tags created by GITHUB_TOKEN.
    """
    canary = _CANARY_TAG_RE.fullmatch(tag) is not None
    if not canary and not STABLE_TAG_RE.fullmatch(tag):
        raise ValueError("Expected an exact stable or canary release tag")
    workflow = "stable-release.yml"
    cmd = ["gh", "workflow", "run", workflow, "--ref", "main", "-f", f"tag={tag}"]
    if gh_repo:
        cmd += ["--repo", gh_repo]

    if not shutil.which("gh"):
        print("  ✗ Cannot start the release pipeline: `gh` CLI not found.")
        print(f"    Start it manually: {' '.join(cmd)}")
        return False

    dispatch_ref = _default_branch(gh_repo) or "main"
    cmd[cmd.index("--ref") + 1] = dispatch_ref

    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8",
        errors="replace", cwd=str(REPO_ROOT),
        check=False,
    )
    if result.returncode != 0:
        print(f"  ✗ Could not start the release pipeline: {result.stderr.strip()}")
        print(f"    Start it manually: {' '.join(cmd)}")
        return False

    print(f"  ✓ {workflow} started for {tag} (workflow from {dispatch_ref})")
    return True


def _default_branch(gh_repo: str | None) -> str | None:
    """The repo's default branch, resolved via gh. None on any failure."""
    cmd = ["gh", "repo", "view", "--json", "defaultBranchRef", "--jq", ".defaultBranchRef.name"]
    if gh_repo:
        cmd += [gh_repo]
    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8",
        errors="replace", cwd=str(REPO_ROOT),
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def resolve_push_remote(requested: str | None) -> str:
    """Pick the remote that receives the release push (and the GitHub
    release). One configured remote: use it. More than one: the release
    lands on whichever repo the tag is pushed to, so an implicit default
    is a foot-gun — require an explicit --remote.
    """
    remotes = list_remotes()
    if not remotes:
        raise SystemExit("release: no git remotes configured — nothing to push to")
    if requested:
        if requested not in remotes:
            raise SystemExit(
                f"release: remote {requested!r} is not configured "
                f"(available: {', '.join(remotes)})"
            )
        return requested
    if len(remotes) == 1:
        return remotes[0]
    raise SystemExit(
        "release: multiple remotes are configured "
        f"({', '.join(remotes)}) — pass --remote <name> to say which one "
        "receives the release push"
    )


def remote_github_repo(remote: str) -> str | None:
    """Read the GitHub repository that receives the remote's pushes."""
    result = git_result("remote", "get-url", "--push", remote)
    if result.returncode != 0:
        return None
    url = result.stdout.strip()
    match = re.fullmatch(
        r"(?:https?://(?:[^/@\s]+@)?github\.com/|"
        r"ssh://(?:[^/@\s]+@)?github\.com(?::\d+)?/|"
        r"git://github\.com/|[^/@:\s]+@github\.com:)"
        r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?", url,
    )
    return match.group(1) if match else None


# Stable tags are matched with STABLE_TAG_RE and canary tags
# with _CANARY_TAG_RE, both imported from hermes_cli.update_channel — the
# single authority for both tag shapes (the stable major is capped at three
# digits so historical CalVer tags like v2026.7.20 never match; a canary tag is
# canary.<full UTC stamp>-v<exact stable core>, the same claim shape as rc.N-vX.Y.Z).
# Second precision allows several canaries per day; the fixed-width UTC stamp
# sorts chronologically.
# The retired vX.Y.Z+canary.<stamp> shape: only --prune-canaries still reads it, to age old
# canaries out.
_LEGACY_CANARY_TAG_RE = re.compile(r"^v\d+\.\d+\.\d+\+canary\.(20\d{6})T\d{6}Z$")


def get_last_canary_tag():
    """The newest canonical canary tag, by embedded build time."""
    raw = git("tag", "--list", "canary.*")
    tags = [tag for tag in (raw.split("\n") if raw else []) if is_canary_tag(tag)]
    return max(tags, key=lambda tag: canary_timestamp(tag) or "", default=None)


def categorize_commit(subject: str) -> str:
    """Categorize a commit by its conventional commit prefix."""
    subject_lower = subject.lower()

    # Match conventional commit patterns
    patterns = {
        "breaking": [r"^breaking[\s:(]", r"^!:", r"BREAKING CHANGE"],
        "features": [r"^feat[\s:(]", r"^feature[\s:(]", r"^add[\s:(]"],
        "fixes": [r"^fix[\s:(]", r"^bugfix[\s:(]", r"^bug[\s:(]", r"^hotfix[\s:(]"],
        "improvements": [r"^improve[\s:(]", r"^perf[\s:(]", r"^enhance[\s:(]",
                         r"^refactor[\s:(]", r"^cleanup[\s:(]", r"^clean[\s:(]",
                         r"^update[\s:(]", r"^optimize[\s:(]"],
        "docs": [r"^doc[\s:(]", r"^docs[\s:(]"],
        "tests": [r"^test[\s:(]", r"^tests[\s:(]"],
        "chore": [r"^chore[\s:(]", r"^ci[\s:(]", r"^build[\s:(]",
                  r"^deps[\s:(]", r"^bump[\s:(]"],
    }

    for category, regexes in patterns.items():
        for regex in regexes:
            if re.match(regex, subject_lower):
                return category

    # Heuristic fallbacks
    if any(w in subject_lower for w in ["add ", "new ", "implement", "support "]):
        return "features"
    if any(w in subject_lower for w in ["fix ", "fixed ", "resolve", "patch "]):
        return "fixes"
    if any(w in subject_lower for w in ["refactor", "cleanup", "improve", "update "]):
        return "improvements"

    return "other"


def clean_subject(subject: str) -> str:
    """Clean up a commit subject for display."""
    # Remove conventional commit prefix
    cleaned = re.sub(r"^(feat|fix|docs|chore|refactor|test|perf|ci|build|improve|add|update|cleanup|hotfix|breaking|enhance|optimize|bugfix|bug|feature|tests|deps|bump)[\s:(!]+\s*", "", subject, flags=re.IGNORECASE)
    # Remove trailing issue refs that are redundant with PR links
    cleaned = cleaned.strip()
    # Capitalize first letter
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def parse_coauthors(body: str) -> list:
    """Extract Co-authored-by trailers from a commit message body.

    Returns a list of {'name': ..., 'email': ...} dicts.
    Filters out AI assistants and bots (Claude, Copilot, Cursor, etc.).
    """
    if not body:
        return []
    # AI/bot emails to ignore in co-author trailers
    _ignored_emails = {"noreply@anthropic.com", "noreply@github.com",
                       "cursoragent@cursor.com", "hermes@nousresearch.com"}
    _ignored_names = re.compile(r"^(Claude|Copilot|Cursor Agent|GitHub Actions?|dependabot|renovate)", re.IGNORECASE)
    pattern = re.compile(r"Co-authored-by:\s*(.+?)\s*<([^>]+)>", re.IGNORECASE)
    results = []
    for m in pattern.finditer(body):
        name, email = m.group(1).strip(), m.group(2).strip()
        if email in _ignored_emails or _ignored_names.match(name):
            continue
        results.append({"name": name, "email": email})
    return results


def get_commits(since_tag=None, until="HEAD", cwd=None):
    """Get commits in ``since_tag..until`` (or all of ``until`` if since_tag is None)."""
    if since_tag:
        range_spec = f"{since_tag}..{until}"
    else:
        range_spec = until

    # Format: hash<US>author_name<US>author_email<US>subject\0body
    # Using %x1f (unit separator) to avoid conflict with | in author names
    log = git(
        "log", range_spec,
        "--format=%H%x1f%an%x1f%ae%x1f%s%x00%b%x00",
        "--no-merges",
        cwd=cwd,
    )

    if not log:
        return []

    commits = []
    # Split on double-null to get each commit entry, since body ends with \0
    # and format ends with \0, each record ends with \0\0 between entries
    for entry in log.split("\0\0"):
        entry = entry.strip()
        if not entry:
            continue
        # Split on first null to separate "hash<US>name<US>email<US>subject" from "body"
        if "\0" in entry:
            header, body = entry.split("\0", 1)
            body = body.strip()
        else:
            header = entry
            body = ""
        parts = header.split("\x1f", 3)
        if len(parts) != 4:
            continue
        sha, name, email, subject = parts
        coauthor_info = parse_coauthors(body)
        coauthors = [resolve_author(ca["name"], ca["email"]) for ca in coauthor_info]
        commits.append({
            "sha": sha,
            "short_sha": sha[:8],
            "author_name": name,
            "author_email": email,
            "subject": subject,
            "category": categorize_commit(subject),
            "github_author": resolve_author(name, email),
            "coauthors": coauthors,
        })

    return commits


def get_pr_number(subject: str) -> str | None:
    """Extract PR number from commit subject if present."""
    match = re.search(r"#(\d+)", subject)
    if match:
        return match.group(1)
    return None


def generate_changelog(commits, tag_name, semver, repo_url="https://github.com/NousResearch/hermes-agent",
                       prev_tag=None, first_release=False, no_changelog=False):
    """Generate markdown changelog from categorized commits."""
    lines = []

    # Header
    now = datetime.now()
    date_str = now.strftime("%B %d, %Y")
    lines.append(f"# Hermes Agent v{semver} ({tag_name})")
    lines.append("")
    lines.append(f"**Release Date:** {date_str}")
    lines.append("")
    # The builds-pending job in desktop-bundled-release.yml replaces this
    # marker with a "builds in progress" link to the run as soon as the
    # workflow starts. The builds-table job then replaces the link with
    # the download tables once every matrix leg has uploaded its
    # artifacts to the R2 bucket (real object names, never predicted
    # ones; the release body links point at the R2 public URL). A release
    # whose matrix never finishes keeps the link — visibly unfinished,
    # and it points at the run that stopped.
    lines.append("<!-- HERMES_BUILDS_TABLE -->")
    lines.append("")

    if first_release:
        lines.append("> 🎉 **First official release!** This marks the beginning of regular weekly releases")
        lines.append("> for Hermes Agent. See below for everything included in this initial release.")
        lines.append("")

    all_authors = set()
    teknium_aliases = {"@teknium1"}
    if not no_changelog:
        # Group commits by category
        categories = defaultdict(list)

        for commit in commits:
            categories[commit["category"]].append(commit)
            author = commit["github_author"]
            if author not in teknium_aliases:
                all_authors.add(author)
            for coauthor in commit.get("coauthors", []):
                if coauthor not in teknium_aliases:
                    all_authors.add(coauthor)

        # Category display order and emoji
        category_order = [
            ("breaking", "⚠️ Breaking Changes"),
            ("features", "✨ Features"),
            ("improvements", "🔧 Improvements"),
            ("fixes", "🐛 Bug Fixes"),
            ("docs", "📚 Documentation"),
            ("tests", "🧪 Tests"),
            ("chore", "🏗️ Infrastructure"),
            ("other", "📦 Other Changes"),
        ]

        for cat_key, cat_title in category_order:
            cat_commits = categories.get(cat_key, [])
            if not cat_commits:
                continue

            lines.append(f"## {cat_title}")
            lines.append("")

            for commit in cat_commits:
                subject = clean_subject(commit["subject"])
                pr_num = get_pr_number(commit["subject"])
                author = commit["github_author"]

                # Build the line
                parts = [f"- {subject}"]
                if pr_num:
                    parts.append(f"([#{pr_num}]({repo_url}/pull/{pr_num}))")
                else:
                    parts.append(f"([`{commit['short_sha']}`]({repo_url}/commit/{commit['sha']}))")

                if author not in teknium_aliases:
                    parts.append(f"— {author}")

                lines.append(" ".join(parts))

            lines.append("")

    # Contributors section
    if all_authors:
        # Sort contributors by commit count
        author_counts = defaultdict(int)
        for commit in commits:
            author = commit["github_author"]
            if author not in teknium_aliases:
                author_counts[author] += 1
            for coauthor in commit.get("coauthors", []):
                if coauthor not in teknium_aliases:
                    author_counts[coauthor] += 1

        sorted_authors = sorted(author_counts.items(), key=lambda x: -x[1])

        lines.append("## 👥 Contributors")
        lines.append("")
        lines.append("Thank you to everyone who contributed to this release!")
        lines.append("")
        for author, count in sorted_authors:
            commit_word = "commit" if count == 1 else "commits"
            lines.append(f"- {author} ({count} {commit_word})")
        lines.append("")

    # Full changelog link
    if prev_tag:
        lines.append(f"**Full Changelog**: [{prev_tag}...{tag_name}]({repo_url}/compare/{prev_tag}...{tag_name})")
    else:
        lines.append(f"**Full Changelog**: [{tag_name}]({repo_url}/commits/{tag_name})")
    lines.append("")

    return "\n".join(lines)


# The builds-table job later splices its downloads into the draft, under the same GitHub limit.
BUILDS_TABLE_ROOM = 10_000


def _canary_notes(commits, tag: str, version: str, *, since: str | None, no_changelog: bool) -> str:
    """The draft body: the changelog, or only its link when the list would not fit GitHub's limit."""
    from scripts.releases.entrypoint import GITHUB_BODY_LIMIT

    notes = generate_changelog(commits, tag, version, prev_tag=since, no_changelog=no_changelog)
    if len(notes) <= GITHUB_BODY_LIMIT - BUILDS_TABLE_ROOM:
        return notes
    print(f"⚠ The changelog is {len(notes):,} characters, over GitHub's {GITHUB_BODY_LIMIT:,} once the builds "
          "table is added. The draft links the full changelog instead of listing it.")
    return generate_changelog(commits, tag, version, prev_tag=since, no_changelog=True)


def _resume_canary(
    tag: str,
    remote: str,
    repository: str,
    *,
    notes_file: Path | None = None,
    lanes: frozenset[str] | None = None,
    require_green: bool | None = None,
) -> None:
    """Converge a tag-pushed canary through draft, dispatch, and protected head."""
    ref = f"refs/tags/{tag}"
    local_object = git("rev-parse", ref)
    commit = git("rev-parse", f"{ref}^{{commit}}")
    if git("cat-file", "-t", local_object) != "tag":
        raise ValueError("Canary receipt must be an annotated tag")
    remote_refs = dict(line.split()[::-1] for line in git(
        "ls-remote", remote, ref, f"{ref}^{{}}",
    ).splitlines())
    if remote_refs.get(ref) != local_object or remote_refs.get(f"{ref}^{{}}") != commit:
        raise ValueError("Canary receipt differs from its exact remote tag object")

    from scripts.releases import lanes as lane_set, stable as stable_release
    from scripts.releases.versioning import published_channel_identity

    published = published_channel_identity(repository, "canary")
    if published is not None and published == (release_version(tag), commit):
        print(f"✓ {tag} is already published.")
        return

    if lanes is not None or require_green is not None:
        existing = stable_release.canary_claim(
            git("tag", "-l", tag, "--format=%(contents)"),
            tag=tag,
            commit=commit,
        )
        if lanes is not None and existing["lanes"] != frozenset(lanes):
            raise ValueError(
                f"Cannot resume {tag}: existing claim lanes ({lane_set.describe(existing['lanes'])}) "
                f"differ from requested ({lane_set.describe(lanes)})"
            )
        if require_green is not None and existing["requireGreen"] != require_green:
            raise ValueError(
                f"Cannot resume {tag}: existing claim has requireGreen={existing['requireGreen']} "
                f"but requested requireGreen={require_green}"
            )

    view = subprocess.run(
        ["gh", "release", "view", tag, "--repo", repository, "--json", "tagName,isDraft,isPrerelease,url"],
        cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8",
        check=False,
    )
    # A draft is served at an untagged-* URL, never releases/tag/<tag>; gh's
    # answer is the only working link to it.
    if view.returncode != 0:
        create = [
            "gh", "release", "create", tag, "--repo", repository,
            "--verify-tag", "--draft", "--prerelease",
            "--title", f"Hermes Agent canary {tag}",
        ]
        # GitHub's generated notes cover every pull request since the last published release, unbounded.
        notes = None if notes_file else generate_changelog(
            [], tag, release_version(tag), repo_url=f"https://github.com/{repository}", no_changelog=True
        )
        create.extend(["--notes-file", str(notes_file) if notes_file else "-"])
        created = subprocess.run(
            create, input=notes, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8",
            check=False,
        )
        if created.returncode != 0:
            raise ValueError(created.stderr.strip() or "Canary draft could not be recovered")
        draft_url = created.stdout.strip()
    else:
        release = json.loads(view.stdout)
        if (release.get("tagName") != tag or not isinstance(release.get("isDraft"), bool)
                or release.get("isPrerelease") is not True):
            raise ValueError("Canary release state differs from its receipt")
        draft_url = release.get("url") or ""

    if not dispatch_desktop_build(tag, repository):
        raise SystemExit(1)
    print(f"Resumed canary publication for {tag}.")
    print(f"Workflow: https://github.com/{repository}/actions/workflows/stable-release.yml")
    print("Wait for that run to finish. Publication waits for the selected suites to finish and "
          "requires a built, smoke-tested candidate. --require-green also requires every suite to pass.")
    print(f"The draft is at {draft_url}.")


def _catch_up_commits(repository: str, remote: str, stable_version: str,
                      stable_commit: str | None) -> tuple[str, str] | None:
    """Return the published Canary and the commit containing both releases, never an unshipped tip."""
    from scripts.releases.stable import CONTROLLER_BRANCH
    from scripts.releases.versioning import published_channel_identity

    live = published_channel_identity(repository, "canary")
    if not live or not stable_commit:
        raise ValueError("Catch-up needs both a published stable release and a live Canary")
    version, canary_commit = live
    if not is_canary_version(version):
        raise ValueError(f"Invalid published Canary version: {version}")
    if compare(stable_version, version) <= 0:
        print(f"Canary {version} already covers stable {stable_version}.")
        return None

    base = git("merge-base", stable_commit, canary_commit)
    if base not in (stable_commit, canary_commit):
        raise ValueError("Published stable and Canary commits have diverged or their ancestry is unavailable")
    target = canary_commit if base == stable_commit else stable_commit
    main = f"refs/remotes/{remote}/{CONTROLLER_BRANCH}"
    if git_result("merge-base", "--is-ancestor", target, main).returncode != 0:
        raise ValueError(f"Cannot verify Canary catch-up commit {target} on {main}")
    return canary_commit, target


def _existing_canary(tag: str, commit: str) -> str | None:
    if git_result("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}").returncode != 0:
        return None
    if git("rev-parse", f"{tag}^{{commit}}") != commit:
        raise ValueError(f"{tag} already receipts a different commit")
    return tag


def cmd_canary(args) -> None:
    """--canary: tag + draft a canary.

    The tag is ``canary.<full UTC timestamp>-v<newest stable>``; the version it publishes is that
    stable plus the stamp as SemVer build metadata, so it compares equal to the stable and only
    the R2 canary head moves subscribers. No version-file bump or commit is created — the tag
    points at HEAD, or the later published commit for --catch-up. Its message is the canary's
    claim: the lanes it runs (--only/--with/--without) and whether a red suite holds its
    publication (--require-green, the default; the scheduled canary passes --no-require-green).

    Created as a DRAFT prerelease, for the same reason the stable path
    drafts: a published release with no installers attached is a release
    users can reach and cannot use. Stable Release runs on this tag with
    every lane on, and its publish-canary job flips the draft to published
    only after the accepted candidate is built and smoked. A failed bundle
    therefore leaves an inspectable draft rather than a broken canary.

    A catch-up can rebuild an unchanged Canary commit under a newer stable core.
    """
    from scripts.releases import lanes as lane_set

    try:
        lanes = lane_set.select(only=lane_set.parse_list(args.only),
                                with_=lane_set.parse_list(args.with_lanes) or (),
                                without=lane_set.parse_list(args.without_lanes) or (), policy="canary")
    except ValueError as error:
        raise SystemExit(f"release: {error}") from error
    date_utc = args.date or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    push_remote = resolve_push_remote(args.remote)
    gh_repo = remote_github_repo(push_remote)
    if not gh_repo:
        raise ValueError("Canary publication requires a GitHub repository remote")
    prev_canary = get_last_canary_tag()
    from scripts.releases.versioning import published_stable_identity
    stable_version, stable_commit = published_stable_identity(gh_repo)
    tag_name = canary_tag_for_date(stable_version, date_utc)
    if args.catch_up:
        commit_range = _catch_up_commits(gh_repo, push_remote, stable_version, stable_commit)
        if commit_range is None:
            return
        since, commit = commit_range
    else:
        since, commit = prev_canary or stable_commit, git("rev-parse", "HEAD")

    # An empty log can also mean the checkout is behind the last claim. Only
    # rebuild for a version change when the claim is on this exact commit.
    previous_core = None
    if prev_canary and git("rev-parse", f"{prev_canary}^{{commit}}") == commit:
        previous_core = tag_core(prev_canary)
    existing = prev_canary if previous_core == stable_version else _existing_canary(tag_name, commit)
    if existing:
        if args.publish:
            _resume_canary(
                existing, push_remote, gh_repo,
                lanes=lanes, require_green=bool(args.require_green),
            )
        else:
            print(f"✓ {existing} already exists — nothing to do.")
        return

    commits = get_commits(since_tag=since, until=commit)
    version_bump = previous_core is not None and compare(stable_version, previous_core) > 0
    if not commits and not args.catch_up and not version_bump:
        print(f"✓ No new commits since {since} — nothing to do.")
        return

    version = release_version(tag_name)
    print(f"Canary: {tag_name} at {commit} ({len(commits)} commits since {since})")
    print(f"Lanes {lane_set.describe(lanes)}")
    print("Publication waits for every suite." if args.require_green
          else "Publication waits only for the built, smoked candidate; suites report.")
    changelog = _canary_notes(commits, tag_name, version, since=since, no_changelog=args.no_changelog)

    if not args.publish:
        print(changelog)
        print("\nDry run complete. To publish, add --publish")
        return

    claim = json.dumps({
        "schema": 1,
        "kind": "canary",
        "version": stable_version.removeprefix("v"),
        "commit": commit,
        "lanes": sorted(lanes),
        "lanesRevision": lane_set.LANES_REVISION,
        "requireGreen": bool(args.require_green),
    }, sort_keys=True, separators=(",", ":"))
    tag_result = git_result("tag", "-a", tag_name, commit, "-m", claim)
    if tag_result.returncode != 0:
        print(f"✗ Failed to create tag {tag_name}: {tag_result.stderr.strip()}")
        sys.exit(1)
    push_result = git_result("push", push_remote, f"refs/tags/{tag_name}")
    if push_result.returncode != 0:
        print(f"✗ Failed to push {tag_name}: {push_result.stderr.strip()}")
        sys.exit(1)
    print(f"✓ Pushed {tag_name} to {push_remote}")

    changelog_file = REPO_ROOT / ".release_notes.md"
    changelog_file.write_text(changelog, encoding="utf-8")
    _resume_canary(
        tag_name, push_remote, gh_repo, notes_file=changelog_file,
        lanes=lanes, require_green=bool(args.require_green),
    )
    changelog_file.unlink(missing_ok=True)
    # Record the tag for any workflow step that wants it. release.py
    # starts the build itself, so nothing consumes this today; it stays
    # because a step output is the cheap, conventional handle for "which
    # tag did this run cut".
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as f:
            f.write(f"tag={tag_name}\n")


def _canary_date(tag: str) -> str | None:
    """The YYYYMMDD build date of a canary tag, current or retired shape."""
    stamp = canary_timestamp(tag)
    if stamp is not None:
        return stamp[:8]
    legacy = _LEGACY_CANARY_TAG_RE.fullmatch(tag)
    return legacy[1] if legacy else None


def prune_old_canaries(args) -> None:
    """--prune-canaries: delete canary releases+tags older than 14 days.

    Keep-on-doubt: any parse failure keeps the release. The keep window is
    dated by the tag's own UTC suffix, not the release timestamp, so a
    re-published old tag never resets its clock.
    """
    push_remote = resolve_push_remote(args.remote)
    gh_repo = remote_github_repo(push_remote)
    cutoff = (datetime.now(UTC) - timedelta(days=14)).strftime("%Y%m%d")

    tags = git("tag", "--list", "canary.*", "v*+canary.*", "--sort=-creatordate")
    doomed = []
    for tag in (tags.split("\n") if tags else []):
        date = _canary_date(tag)
        if date is not None and date < cutoff:
            doomed.append(tag)
    _prune_old_commit_claims(args, push_remote)
    if not doomed:
        print("✓ No canaries older than 14 days.")
        return
    for tag in doomed:
        if not args.publish:
            print(f"Would delete {tag}")
            continue
        gh_cmd = ["gh", "release", "delete", tag, "--yes", "--cleanup-tag"]
        if gh_repo:
            gh_cmd += ["--repo", gh_repo]
        result = subprocess.run(
            gh_cmd, capture_output=True, text=True, encoding="utf-8",
            errors="replace", cwd=str(REPO_ROOT),
            check=False,
        )
        if result.returncode == 0:
            print(f"✓ Deleted {tag}")
        else:
            print(f"⚠ Could not delete {tag}: {result.stderr.strip()}")
    if not args.publish:
        print("Dry run complete. No release was deleted.")
        print("Run the same command with --publish to delete the tags above.")


def _prune_old_commit_claims(args, push_remote: str) -> None:
    """Delete commit build claim tags older than 90 days (r2.COMMIT_KEEP_DAYS, the window their
    claim archives keep). They own no GitHub release, so only the remote tag goes. Dated by the
    tag's own UTC stamp; anything that does not parse is kept."""
    from hermes_cli.update_channel import commit_timestamp
    from scripts.releases.r2 import COMMIT_KEEP_DAYS

    cutoff = (datetime.now(UTC) - timedelta(days=COMMIT_KEEP_DAYS)).strftime("%Y%m%d")
    tags = git("tag", "--list", "commit.*", "--sort=-creatordate")
    doomed = [tag for tag in (tags.split("\n") if tags else [])
              if (stamp := commit_timestamp(tag)) is not None and stamp[:8] < cutoff]
    if not doomed:
        print(f"✓ No commit build claims older than {COMMIT_KEEP_DAYS} days.")
        return
    for tag in doomed:
        if not args.publish:
            print(f"Would delete {tag}")
            continue
        result = git_result("push", push_remote, "--delete", f"refs/tags/{tag}")
        if result.returncode == 0:
            git_result("tag", "-d", tag)
            print(f"✓ Deleted {tag}")
        else:
            print(f"⚠ Could not delete {tag}: {result.stderr.strip()}")


def main():
    parser = argparse.ArgumentParser(description="Hermes Agent Release Tool")
    parser.add_argument("--canary", action="store_true",
                        help="Tag + publish a stable-core canary "
                             "(canary.<YYYYMMDDTHHMMSSZ>-v<stable>); retry an unpublished "
                             "claim or rebuild the same commit for a newer stable. Takes "
                             "--only/--with/--without (starting from every lane but upgrade) "
                             "and --require-green/--no-require-green")
    parser.add_argument("--catch-up", action="store_true",
                        help="With --canary, rebuild the later published commit only if stable is ahead")
    parser.add_argument("--only", action="append", metavar="LANES",
                        help="--canary/--build-commit: start from exactly these lanes (comma-separated, repeatable)")
    parser.add_argument("--with", dest="with_lanes", action="append", metavar="LANES",
                        help="--canary/--build-commit: also build or test these lanes")
    parser.add_argument("--without", dest="without_lanes", action="append", metavar="LANES",
                        help="--canary/--build-commit: do not build or test these lanes")
    parser.add_argument("--require-green", action=argparse.BooleanOptionalAction, default=True,
                        help="Hold publication until every suite passes (default). "
                             "--no-require-green still waits for suites to finish, but permits their failures "
                             "when the candidate is built and smoked; stable releases always require green")
    parser.add_argument("--build-commit", type=str, metavar="REV",
                        help="Build an exact pushed commit through the Stable Release pipeline: "
                             "claims commit.<YYYYMMDDTHHMMSSZ>-v<version> on REV and dispatches it "
                             "(add --publish; otherwise a dry run that creates nothing). It publishes "
                             "nowhere; its builds page is releases/tag/<claim>/index.html. Takes "
                             "--only/--with/--without (bundles + smoke only: starts from windows, "
                             "macos-arm64 and smoke; --with termux adds Termux) and "
                             "--[no-]require-green. Add --channel NAME to publish into an updatable "
                             "R2 channel instead.")
    parser.add_argument("--bundle-env", action="append", default=[], metavar="NAME=VALUE",
                        help="Bake a non-secret environment default into a commit desktop bundle. "
                             "Repeat for multiple variables. Runtime environment values win.")
    parser.add_argument("--bundle-unset", action="append", default=[], metavar="NAME",
                        help="Clear an inherited variable at desktop launch, even when set. "
                             "Uses an explicit empty value; repeat for multiple variables.")
    parser.add_argument("--prune-canaries", action="store_true",
                        help="Delete canary releases+tags older than 14 days and commit build "
                             "claim tags older than 90 days")
    parser.add_argument("--publish", action="store_true",
                        help="Actually create the tag and GitHub release (otherwise dry run)")
    parser.add_argument("--remote", type=str,
                        help="Git remote that receives the release push and the GitHub "
                             "release. Required with --publish when more than one remote "
                             "is configured; the single remote is used when only one exists.")
    parser.add_argument("--date", type=str,
                        help="Override release date metadata (format: YYYY.M.D)")

    parser.add_argument("--no-changelog", action="store_true",
                        help="Skip changelog")
    subcommands = parser.add_subparsers(dest="command")
    release_cmd = subcommands.add_parser(
        "release", help="Claim a version, cut a draft, and dispatch the gate")
    release_cmd.add_argument("--commit", required=True, metavar="SHA",
                             help="The commit to release; it must be on main or a release/* branch")
    release_cmd.add_argument("--bump", choices=["major", "minor", "patch"], default="patch")
    release_cmd.add_argument("--autopublish", action="store_true",
                             help="Publish on green instead of leaving a draft")
    from scripts.releases import lanes as lane_set

    release_cmd.add_argument("--only", action="append", metavar="LANES",
                             help="Start from exactly these lanes instead of the default set "
                                  "(comma-separated, repeatable).")
    release_cmd.add_argument("--with", dest="with_lanes", action="append", metavar="LANES",
                             help="Also build or test these lanes (comma-separated, repeatable).")
    release_cmd.add_argument("--without", dest="without_lanes", action="append", metavar="LANES",
                             help="Do not build or test these lanes (comma-separated, repeatable).")
    release_cmd.epilog = ("Lanes (default on unless noted): "
                          + "; ".join(f"{lane.name}{'' if lane.default else ' (off)'} = {lane.doc}"
                                      for lane in lane_set.LANES))
    release_cmd.formatter_class = argparse.RawDescriptionHelpFormatter
    # SUPPRESS keeps a --no-changelog given before the subcommand from being
    # reset by this parser's default.
    release_cmd.add_argument("--no-changelog", action="store_true", default=argparse.SUPPRESS,
                             help="Leave the commit list out of the draft body")
    release_cmd.add_argument("--remote", type=str)
    changelog_cmd = subcommands.add_parser(
        "changelog", help="Print the changelog the next stable release draft would carry")
    changelog_cmd.add_argument("--commit", required=True, metavar="SHA",
                               help="Commit the release would be cut at")
    changelog_cmd.add_argument("--bump", choices=["major", "minor", "patch"], default="patch")
    changelog_cmd.add_argument("--remote", type=str)
    publish_cmd = subcommands.add_parser(
        "publish", help="Publish a green stable release through the ordered sequencer")
    publish_cmd.add_argument("--version", required=True)
    publish_cmd.add_argument("--remote", type=str)
    publish_cmd.add_argument("--accept-waived", action="store_true",
                             help="Publish an attempt whose run auto-waived failed test legs, after reading "
                                  "the failure report this command prints")
    publish_cmd.add_argument("--accept-pending", action="store_true",
                             help="Publish an attempt whose builds, signatures, staged artifacts, smokes and "
                                  "Docker image passed while its test jobs still run (and any already failed), "
                                  "after reading the report this command prints")
    abandon_cmd = subcommands.add_parser(
        "abandon", help="Clear the outstanding attempt, keeping its attempt ref and writing an abandon marker")
    abandon_cmd.add_argument("--version", required=True)
    abandon_cmd.add_argument("--remote", type=str)
    waive_cmd = subcommands.add_parser(
        "waive", help="Publish past a flaky test: record a waiver for failed test jobs of the finished "
                      "outstanding attempt, then rerun its failed jobs")
    waive_cmd.add_argument("--version", required=True)
    waive_cmd.add_argument("--job", action="append", required=True, metavar="NAME",
                           help="Exact name of a failed test job in the run's latest attempt (repeatable). "
                                "Builds, signing, staging, Docker and publication jobs are never waivable.")
    waive_cmd.add_argument("--reason", required=True, help="Why the red is a flake; published in the notes")
    waive_cmd.add_argument("--remote", type=str)
    from scripts.releases.resume import FAILED, JOB_STAGE, STAGES

    retry_cmd = subcommands.add_parser(
        "retry", aliases=["resume"],
        help="Run the outstanding attempt again at main's CI code, reusing earlier runs' passed "
             "stages and signed artifacts instead of rebuilding")
    retry_target = retry_cmd.add_mutually_exclusive_group(required=True)
    retry_target.add_argument("--version", help="The stable version whose outstanding attempt to retry")
    retry_target.add_argument("--tag", help="A canary claim tag to retry")
    retry_cmd.add_argument("--from", dest="start", required=True, choices=[*STAGES, FAILED],
                           help="First stage to run again; earlier stages are reused and must have passed. "
                                "'failed' reuses every passed job and reruns only the rest")
    retry_cmd.add_argument("--reuse-run", type=int, metavar="RUN_ID",
                           help="Newest earlier run of the claim to reuse (default: the newest completed one)")
    retry_cmd.add_argument("--rerun", action="append", metavar="JOB",
                           help="Also run this job even though it passed (repeatable): " + ", ".join(JOB_STAGE))
    retry_cmd.add_argument("--test-ref", metavar="REF",
                           help="Run the source test callers with tests/ from REF on the same release commit")
    retry_cmd.add_argument("--test-path", action="append", metavar="PATH",
                           help="With --test-ref: replace only this path under tests/ (repeatable)")
    retry_cmd.add_argument("--allow-unmerged-test-ref", action="store_true",
                           help="Maintainers only: take --test-ref even when it is not on the default branch")
    retry_cmd.add_argument("--remote", type=str)
    overlay_cmd = subcommands.add_parser(
        "test-overlay",
        help="Push COMMIT with tests/ from REF as a retest-* tag, for install-e2e.yml's tested-commit input")
    overlay_cmd.add_argument("--commit", required=True, help="The candidate commit the legs test")
    overlay_cmd.add_argument("--test-ref", required=True, metavar="REF", help="Branch, tag or commit with the fixed tests")
    overlay_cmd.add_argument("--test-path", action="append", metavar="PATH",
                             help="Replace only this path under tests/ (repeatable)")
    overlay_cmd.add_argument("--allow-unmerged-test-ref", action="store_true",
                             help="Maintainers only: take --test-ref even when it is not on the default branch")
    overlay_cmd.add_argument("--remote", type=str)
    from scripts.releases.channel_build import add_arguments, validate_arguments, cmd_channel

    add_arguments(parser)
    args = parser.parse_args()
    if args.catch_up and (not args.canary or args.command or args.prune_canaries):
        parser.error("--catch-up requires --canary alone")

    from scripts.releases.entrypoint import (
        cmd_abandon, cmd_changelog, cmd_publish, cmd_release, cmd_retry, cmd_test_overlay, cmd_waive,
    )

    stable_commands = {"release": cmd_release, "publish": cmd_publish, "abandon": cmd_abandon,
                       "changelog": cmd_changelog, "waive": cmd_waive, "retry": cmd_retry,
                       "resume": cmd_retry, "test-overlay": cmd_test_overlay}
    if args.command:
        if not args.require_green:
            parser.error("stable releases always require green; --no-require-green is for --canary")
        stable_commands[args.command](args)
        return
    if not (args.canary or args.build_commit is not None) and (
            args.only or args.with_lanes or args.without_lanes or not args.require_green):
        parser.error("--only/--with/--without/--no-require-green need --canary, --build-commit "
                     "or the release command")
    if validate_arguments(parser, args):
        if args.only or args.with_lanes or args.without_lanes or not args.require_green:
            parser.error("channel builds do not take --only/--with/--without/--no-require-green yet")
        cmd_channel(args)
        return
    if (args.bundle_env or args.bundle_unset) and args.build_commit is None:
        parser.error("--bundle-env and --bundle-unset require --build-commit")
    if args.build_commit is not None:
        conflicting = [name for name, supplied in (
            ("--canary", args.canary), ("--prune-canaries", args.prune_canaries),
            ("--date", args.date), ("--no-changelog", args.no_changelog),
        ) if supplied]
        if conflicting:
            parser.error("--build-commit cannot be combined with " + ", ".join(conflicting))
    from scripts.releases.commit_build import cmd_build_commit

    modes = (
        (args.build_commit is not None, cmd_build_commit),
        (args.canary, cmd_canary),
        (args.prune_canaries, prune_old_canaries),
    )
    for selected, handler in modes:
        if selected:
            handler(args)
            return
    parser.error("select release, publish, abandon, waive, changelog, --canary, --build-commit, or a channel operation")


if __name__ == "__main__":
    main()
