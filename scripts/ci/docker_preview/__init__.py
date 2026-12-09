"""Preview images of pull requests, built on request and published to the preview registry.

A member of the ``all-of-nous`` team comments ``/preview`` on a pull request; the workflow
``.github/workflows/docker-preview.yml`` runs the subcommands of ``__main__`` from the
default-branch commit of the event. Modules: ``tags`` (the preview tag contract: render,
parse, the publish guard), ``base`` (the base release from the merge-base with main and the
install-stamp version at the head), ``github`` (GitHub API reads and writes behind one
``Fetch`` seam), ``__main__`` (the CLI the workflow calls).
"""
from scripts.ci.docker_preview.base import base_release, dev_version_at
from scripts.ci.docker_preview.tags import (
    PREVIEW_TAG_PATTERN,
    PreviewTag,
    PreviewTagError,
    parse,
    render,
    require_preview,
)

__all__ = [
    "PREVIEW_TAG_PATTERN",
    "PreviewTag",
    "PreviewTagError",
    "base_release",
    "dev_version_at",
    "parse",
    "render",
    "require_preview",
]
