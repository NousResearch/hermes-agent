"""One builder for ``raw.githubusercontent.com`` file URLs at a pinned commit.

Callers read a single file of a public GitHub repository at a known SHA (a catalog entry's
``plugin.json``, a community pack's locale files, a release's schema modules) without spending the
anonymous REST quota. Path parts are joined with ``/``, empty parts are skipped, and each part is
percent-quoted with ``/`` kept, so a subdir with a space or ``@`` stays one path.
"""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import quote

_GITHUB_REPO_URL = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")


def github_repository(url: str) -> Optional[str]:
    """``owner/repo`` for an ``https://github.com/<owner>/<repo>[.git][/]`` URL, else ``None``."""
    match = _GITHUB_REPO_URL.match(url.strip())
    return f"{match.group(1)}/{match.group(2)}" if match else None


def raw_file_url(repository: str, sha: str, *path_parts: str) -> str:
    """URL of the file at ``path_parts`` in ``repository`` (``owner/repo``) at commit ``sha``."""
    path = "/".join(part.strip("/") for part in path_parts if part.strip("/"))
    return f"https://raw.githubusercontent.com/{repository}/{sha}/{quote(path, safe='/')}"


__all__ = ["github_repository", "raw_file_url"]
