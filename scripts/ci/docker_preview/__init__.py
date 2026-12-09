"""Preview images of pull requests, built on request and published to Docker Hub.

A member of the ``all-of-nous`` team comments ``/preview <full head SHA>`` on a pull request; the
workflow ``.github/workflows/docker-preview.yml`` runs the subcommands of ``__main__`` from the
default-branch commit of the event. Modules, in the order the workflow uses them:

- ``gate`` — is the event a ``/preview`` request by a person, on attempt 1, and which commit it names;
- ``membership`` — is the commenter an active team member (members token);
- ``pr`` — the PR's open head, bound once to the named commit and rechecked before each publish;
- ``base`` — the base release from the merge-base with main and the stamped version;
- ``tags`` — the preview tag contract: render, parse, the publish guard;
- ``plan`` — base, version, tags and the variants still to build, from git metadata;
- ``stamp`` — the trusted install stamp staged into the PR's build context;
- ``oci`` — offline validation of the untrusted build artifacts;
- ``registry`` — anonymous reads of Docker Hub's ``nousresearch/hermes-agent``;
- ``publish`` — write-once copy of validated archives, per-variant outcomes;
- ``report`` — the machine-readable result, job summary and verdict;
- ``github`` — GitHub API transport behind one ``Fetch`` seam; ``actions`` — step I/O.

The admission and PR-comment steps (``admit``, ``ack``, ``notify``, ``finish``) live in their
own modules, imported by ``__main__`` when those subcommands run.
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
