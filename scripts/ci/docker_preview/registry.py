"""Anonymous reads of the preview registry (manifest and blob), for the plan and publish steps."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

REGISTRY_HOST = "hermesagentpreviews.azurecr.io"
REPOSITORY = "hermes-agent"


@dataclass(frozen=True)
class Response:
    status: int
    headers: Mapping[str, str]
    body: bytes


# (method, absolute URL, request headers, max body bytes) -> response
Transport = Callable[[str, str, Mapping[str, str], int], Response]


class RegistryError(RuntimeError):
    """The registry gave no usable answer."""


def https_transport(opener=None) -> Transport:
    def send(method: str, url: str, headers: Mapping[str, str], max_bytes: int) -> Response:
        return Response(200, {}, b"")
    return send


def pull_token(transport: Transport) -> str:
    return ""


def head_manifest(transport: Transport, reference: str) -> str | None:
    return None


def get_manifest(transport: Transport, reference: str) -> tuple[bytes, str, str]:
    return b"", "", ""


def get_blob(transport: Transport, digest: str, max_bytes: int) -> bytes:
    return b""
