"""Git that runs from any folder on macOS and Linux, for agents that work on a user's computer."""
from __future__ import annotations

import shutil
from pathlib import Path

from pm.package import InstallError
from pm.packages import BinaryPackage, _github_release_digests
from pm.registry import register
from pm.store import ALL_TARGETS, Store
from pm.update import github_release_tags

_REPO = "desktop/dugite-native"
_ASSET = {"darwin-arm64": "macOS-arm64", "darwin-x64": "macOS-x64",
          "linux-arm64": "ubuntu-arm64", "linux-x64": "ubuntu-x64"}
_LICENSE = "COPYING"
# What the archive adds to Git in libexec/git-core, and the parts that need Perl modules, a mail server or translations.
_ADDED = ("git-lfs", "git-credential-manager", "git-imap-send", "git-instaweb", "git-cvsserver")
_UNUSED = ("bin/scalar", "etc", "share/bash-completion", "share/gitweb", "share/locale", "share/perl5")
# The archive's Git looks for its parts under `/`. `/etc/gitconfig` and the user's own settings stay in force, so the
# templates are named only to commands that read them, and only when no setting names others.
_LAUNCHER = """#!/bin/sh
self=$0
[ -L "$self" ] && self=$(readlink -f "$self")
here=${self%/*}
case $here in /*) ;; *) here=$PWD/$here ;; esac
export GIT_EXEC_PATH="$here/../libexec/git-core"
if [ -z "${GIT_TEMPLATE_DIR+set}" ]; then
  for word in "$@"; do
    case $word in
      init|clone|submodule)
        "$GIT_EXEC_PATH/git" config --get init.templateDir >/dev/null 2>&1 ||
          export GIT_TEMPLATE_DIR="$here/../share/git-core/templates"
        break ;;
    esac
  done
fi
exec "$GIT_EXEC_PATH/git" "$@"
"""


@register
class PortableGit(BinaryPackage):
    """The Git that GitHub Desktop embeds. Source installs and the local agent use the system's (`Git.gaps`), so this is
    never on PATH: Desktop puts it outside the app for remote agents (scripts/bundles/light_tools.py)."""

    name = "portable-git"
    optional = True
    on_path = False
    flatten = False
    binary_rel = {"posix": "bin/git"}
    gaps = {target: "Git for Windows is the `git` package" if target.startswith("win32-") else "no upstream build"
            for target in ALL_TARGETS if target not in _ASSET}

    def _tag(self, version: str) -> str:
        base, _, build = version.partition("+")
        return f"v{base}-{build}" if build else f"v{base}"

    def fetch_urls(self, version: str, target: str) -> list[str]:
        # The asset name carries a commit that only the release lists.
        tag, suffix = self._tag(version), f"-{_ASSET[target]}.tar.gz"
        asset = next((name for name in _github_release_digests(_REPO, tag) if name.endswith(suffix)), None)
        if asset is None:
            raise InstallError(self.name, f"no {version} build for {target} at {_REPO}", "keep the existing pin")
        # The archive has no licence text in it.
        return [f"https://github.com/{_REPO}/releases/download/{tag}/{asset}",
                f"https://raw.githubusercontent.com/git/git/v{version.partition('+')[0]}/{_LICENSE}"]

    def fetch_url(self, version: str, target: str) -> str:
        return self.fetch_urls(version, target)[0]

    def known_sha256(self, version: str, url: str) -> str | None:
        return _github_release_digests(_REPO, self._tag(version)).get(url.rsplit("/", 1)[-1])

    def latest_versions(self, target: str, locked=None) -> list[str]:
        return [tag.replace("-", "+") for tag in github_release_tags(_REPO, strip_prefix="v")]

    def unpack(self, archive: Path, staged: Path, target: str) -> None:
        if archive.name.endswith(".tar.gz"):
            super().unpack(archive, staged, target)
        else:
            staged.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archive, staged / _LICENSE)

    def stage(self, store: Store, staged: Path, version: str, target: str) -> None:
        for name in _UNUSED:
            path = staged / name
            shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
        for path in (staged / "libexec/git-core").iterdir():
            # Git Credential Manager is a .NET app: most of its files do not carry its name.
            if path.name.startswith(_ADDED) or not (path.name.startswith("git") or path.name == "mergetools"):
                shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
        (staged / "NOTICE").write_text(
            f"Git {version.partition('+')[0]} is free software under the GNU GPL version 2 (see {_LICENSE}).\n"
            f"Source: https://github.com/git/git/tree/v{version.partition('+')[0]}\n"
            f"Built by: https://github.com/{_REPO}/tree/{self._tag(version)}\n"
            "Hermes left out Git LFS, Git Credential Manager and files Git does not need here, and added bin/git.\n",
            encoding="utf-8")
        launcher = staged / "bin/git"
        launcher.write_text(_LAUNCHER, encoding="utf-8")
        launcher.chmod(0o755)

    def verify(self, entry: Path, target: str) -> str:
        return super().verify(entry, target) or self._binary_reason(entry / "libexec/git-core/git", entry, target)
