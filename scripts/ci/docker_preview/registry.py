"""Anonymous reads of Docker Hub's ``nousresearch/hermes-agent`` repository, for the plan and
publish steps.

Hosts and repository are constants; no environment variable names them. Every request goes over
``https`` to the registry API (``ORIGIN``) with a pull token fetched for that one request from
Docker Hub's token service (no credentials: the repository is public). No request carrying
``Authorization`` follows a redirect. A blob answered with a 307 to another host (Docker Hub's
storage) is fetched once more from there without ``Authorization``, and every blob is checked
against its digest, so whichever host serves the bytes cannot substitute them. Credentials for
writes never pass through here; only skopeo holds them.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from scripts.ci.docker_preview import tags
from scripts.ci.docker_preview.github import no_redirect_opener

REGISTRY = "docker.io"
REPOSITORY = "nousresearch/hermes-agent"
IMAGE = f"{REGISTRY}/{REPOSITORY}"
ORIGIN = "https://registry-1.docker.io"
TOKEN_URL = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPOSITORY}:pull"
MANIFEST_ACCEPT = ", ".join((
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
))
DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
TIMEOUT_SECONDS = 30
MAX_TOKEN_BYTES = 64 * 1024
MAX_MANIFEST_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class Response:
    status: int
    headers: Mapping[str, str]  # lower-case names
    body: bytes


# (method, absolute URL, request headers, max body bytes) -> response
Transport = Callable[[str, str, Mapping[str, str], int], Response]


class RegistryError(RuntimeError):
    """The registry gave no usable answer."""


def https_transport(opener: urllib.request.OpenerDirector | None = None) -> Transport:
    """The real transport: https only, no redirects followed (a 3xx is returned as a response),
    30 seconds per request, bodies over ``max_bytes`` refused. A connection error, a timeout and
    a broken or truncated HTTP answer raise ``RegistryError``."""
    transport = opener or no_redirect_opener()

    def send(method: str, url: str, headers: Mapping[str, str], max_bytes: int) -> Response:
        if urlsplit(url).scheme != "https":
            raise RegistryError(f"refusing a request that is not https: {method} {url}")
        request = urllib.request.Request(url, method=method, headers=dict(headers))
        try:
            with transport.open(request, timeout=TIMEOUT_SECONDS) as answer:
                status, answer_headers = answer.status, answer.headers
                body = answer.read(max_bytes + 1)
        except urllib.error.HTTPError as error:
            status, answer_headers, body = error.code, error.headers, b""
        except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
            raise RegistryError(f"{method} {url}: {type(error).__name__}") from None
        if len(body) > max_bytes:
            raise RegistryError(f"{method} {url}: body over {max_bytes} bytes")
        return Response(status, {key.lower(): value for key, value in (answer_headers or {}).items()}, body)

    return send


def pull_token(transport: Transport) -> str:
    """A fresh anonymous pull token for ``REPOSITORY``."""
    answer = transport("GET", TOKEN_URL, {}, MAX_TOKEN_BYTES)
    if answer.status != 200:
        raise RegistryError(f"pull token: HTTP {answer.status}")
    try:
        data = json.loads(answer.body)
    except ValueError:
        raise RegistryError("pull token: the answer is not JSON") from None
    token = data.get("access_token") if isinstance(data, dict) else None
    if not isinstance(token, str) or not token:
        raise RegistryError("pull token: no access_token in the answer")
    return token


def _reference(reference: str) -> str:
    if DIGEST_PATTERN.fullmatch(reference) is None and tags.parse(reference) is None:
        raise RegistryError(f"not a preview tag or digest: {reference!r}")
    return reference


def _manifest_request(transport: Transport, method: str, reference: str) -> Response:
    url = f"{ORIGIN}/v2/{REPOSITORY}/manifests/{_reference(reference)}"
    headers = {"Accept": MANIFEST_ACCEPT, "Authorization": f"Bearer {pull_token(transport)}"}
    return transport(method, url, headers, MAX_MANIFEST_BYTES)


def _digest_header(answer: Response) -> str:
    digest = answer.headers.get("docker-content-digest", "")
    if DIGEST_PATTERN.fullmatch(digest) is None:
        raise RegistryError("the registry answered without a valid Docker-Content-Digest")
    return digest


def head_manifest(transport: Transport, reference: str) -> str | None:
    """The manifest digest of ``reference``, ``None`` when it is absent (HTTP 404); any other
    answer raises ``RegistryError`` (never read as absent)."""
    answer = _manifest_request(transport, "HEAD", reference)
    if answer.status == 404:
        return None
    if answer.status != 200:
        raise RegistryError(f"manifest {reference}: HTTP {answer.status}")
    return _digest_header(answer)


def get_manifest(transport: Transport, reference: str) -> tuple[bytes, str, str]:
    """``(bytes, Docker-Content-Digest, Content-Type)`` of the manifest ``reference``. The caller
    compares the digest header with the bytes' hash."""
    answer = _manifest_request(transport, "GET", reference)
    if answer.status != 200:
        raise RegistryError(f"manifest {reference}: HTTP {answer.status}")
    return answer.body, _digest_header(answer), answer.headers.get("content-type", "")


def _verified(body: bytes, digest: str) -> bytes:
    if f"sha256:{hashlib.sha256(body).hexdigest()}" != digest:
        raise RegistryError(f"blob {digest}: the bytes do not match the digest")
    return body


def get_blob(transport: Transport, digest: str, max_bytes: int) -> bytes:
    """The bytes of blob ``digest`` (at most ``max_bytes``), verified against the digest."""
    if DIGEST_PATTERN.fullmatch(digest) is None:
        raise RegistryError(f"not a digest: {digest!r}")
    url = f"{ORIGIN}/v2/{REPOSITORY}/blobs/{digest}"
    answer = transport("GET", url, {"Authorization": f"Bearer {pull_token(transport)}"}, max_bytes)
    if answer.status == 200:
        return _verified(answer.body, digest)
    if answer.status != 307:
        raise RegistryError(f"blob {digest}: HTTP {answer.status}")
    location = urlsplit(answer.headers.get("location", ""))
    if location.scheme != "https" or not location.netloc or location.netloc == urlsplit(ORIGIN).netloc:
        raise RegistryError(f"blob {digest}: redirect to an unexpected location")
    answer = transport("GET", location.geturl(), {}, max_bytes)
    if answer.status != 200:
        raise RegistryError(f"blob {digest}: HTTP {answer.status} from the redirect target")
    return _verified(answer.body, digest)
