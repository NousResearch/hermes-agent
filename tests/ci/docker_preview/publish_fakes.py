"""Canned GitHub API and Docker Hub answers, a git repository and a docker recorder for the
preview publish tests. Nothing here reaches the network or a Docker daemon."""
from __future__ import annotations

import copy
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

REPOSITORY = "NousResearch/hermes-agent"
RUN_ID = 4242
PR = 1234
VARIANTS = ("slim", "desktop")
ARCHES = ("amd64", "arm64")


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True, encoding="utf-8").strip()


def make_repo(path: Path) -> dict:
    """main: v0.23.2, v0.23.3; the PR branch two commits past v0.23.3; origin/main is main."""
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "--initial-branch=main", "--quiet")
    for key, value in (("user.name", "Test"), ("user.email", "test@example.test"), ("commit.gpgsign", "false"),
                       ("tag.gpgsign", "false")):
        git(path, "config", key, value)
    for version in ("0.23.2", "0.23.3"):
        git(path, "commit", "--allow-empty", "--quiet", "-m", version)
        git(path, "tag", f"v{version}")
    git(path, "update-ref", "refs/remotes/origin/main", "main")
    git(path, "checkout", "--quiet", "-b", "pr")
    for message in ("pr one", "pr two"):
        git(path, "commit", "--allow-empty", "--quiet", "-m", message)
    head = git(path, "rev-parse", "HEAD")
    git(path, "checkout", "--quiet", "main")
    return {"path": path, "head": head, "sha7": head[:7], "tag": f"v0.23.3-pr{PR}-{head[:7]}",
            "version": f"0.23.3+2.g{head[:7]}"}


def run_object(head: str, **overrides) -> dict:
    """The ``workflow_run`` payload of a finished preview build of PR ``PR`` at ``head``."""
    run = {"id": RUN_ID, "event": "pull_request", "conclusion": "success", "head_sha": head,
           "head_repository": {"full_name": REPOSITORY}, "path": ".github/workflows/docker-preview.yml",
           "pull_requests": [{"number": PR}]}
    run.update(overrides)
    return run


def pull(sha: str, **overrides) -> dict:
    """``GET /pulls/{n}``: open, labelled ``preview-image``, head ``sha`` in this repository."""
    pr = {"number": PR, "state": "open", "user": {"login": "author"},
          "head": {"sha": sha, "repo": {"full_name": REPOSITORY}}, "labels": [{"name": "preview-image"}]}
    pr.update(overrides)
    return pr


def artifacts(tag: str) -> dict:
    return {"total_count": 4, "artifacts": [
        {"name": f"docker-test-image-{variant}-{arch}-{tag}", "expired": False}
        for variant in VARIANTS for arch in ARCHES]}


def jobs() -> dict:
    builds = [{"name": f"image / Build and test image ({variant}/{arch})", "conclusion": "success",
               "steps": [{"name": "Build image", "conclusion": "success"},
                         {"name": "Run docker integration tests", "conclusion": "success"}]}
              for variant in VARIANTS for arch in ARCHES]
    gate = {"name": "image / Docker phase requirements met", "conclusion": "success", "steps": []}
    return {"total_count": len(builds) + 1, "jobs": [*builds, gate]}


class Canned:
    """A ``Fetch`` answering from ``routes`` (``(method, path) -> (status, json)``, the path
    without its query) and recording every call. A list endpoint answers its first page; any
    later page is empty, of the same shape."""

    def __init__(self, routes: dict | None = None):
        self.routes = dict(routes or {})
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, method, path, body):
        self.calls.append((method, path, copy.deepcopy(body)))
        split = urlsplit(path)
        answer = self.routes.get((method, split.path))
        if answer is None:
            return 404, None
        if callable(answer):
            return answer(method, path, body)
        status, data = answer
        page = int(parse_qs(split.query).get("page", ["1"])[0])
        if page > 1:
            if isinstance(data, list):
                return status, []
            if isinstance(data, dict):
                return status, {key: ([] if isinstance(value, list) else value) for key, value in data.items()}
        return status, copy.deepcopy(data)


def github_for(head: str, tag: str, *, pr: dict | None = None, run_artifacts: dict | None = None,
               run_jobs: dict | None = None, events: list | None = None) -> Canned:
    """The GitHub API of a labelled, open, same-repository PR whose build of ``head`` passed."""
    base = f"/repos/{REPOSITORY}"
    return Canned({
        ("GET", f"{base}/pulls/{PR}"): (200, pr if pr is not None else pull(head)),
        ("GET", f"{base}/issues/{PR}/events"): (200, events if events is not None else [
            {"event": "labeled", "label": {"name": "preview-image"}, "actor": {"login": "author"}}]),
        ("GET", f"{base}/actions/runs/{RUN_ID}/artifacts"): (200, run_artifacts or artifacts(tag)),
        ("GET", f"{base}/actions/runs/{RUN_ID}/jobs"): (200, run_jobs or jobs()),
    })


def hub_with(*tags: str) -> Canned:
    """Docker Hub's anonymous tag reads, where only ``tags`` exist."""
    return Canned({("GET", f"/v2/repositories/nousresearch/hermes-agent/tags/{tag}"): (200, {"name": tag})
                   for tag in tags})


IMAGE_ID = "sha256:" + "ab" * 32
DIGEST = "sha256:" + "cd" * 32
LOADED_NAME = "nousresearch/hermes-agent:test"


def make_archive(directory: Path, *, tag: str, head: str, arch: str = "amd64", variant: str = "slim",
                 manifest=None, identity=None, sha256=None) -> Path:
    """What the build's upload leaves for one variant and arch: the ``docker save`` tar (only its
    ``manifest.json`` here), its sha256 line and ``identity.json``."""
    import hashlib
    import io
    import json
    import tarfile

    directory.mkdir(parents=True, exist_ok=True)
    tar_path = directory / f"image-{arch}.tar"
    with tarfile.open(tar_path, "w") as tar:
        if manifest is not False:
            data = json.dumps(manifest if manifest is not None else [
                {"Config": "blobs/sha256/" + "ab" * 32, "RepoTags": [LOADED_NAME], "Layers": []}]).encode()
            info = tarfile.TarInfo("manifest.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    digest = sha256 or hashlib.sha256(tar_path.read_bytes()).hexdigest()
    (directory / f"image-{arch}.tar.sha256").write_text(f"{digest}  image-{arch}.tar\n", encoding="utf-8")
    (directory / "identity.json").write_text(json.dumps(identity if identity is not None else {
        "tag": tag, "commit": head, "arch": arch, "variant": variant, "imageId": IMAGE_ID}), encoding="utf-8")
    return directory


class DockerRecorder:
    """Stands in for the docker CLI: records every call (also into ``log`` when given) and
    answers like a daemon that loaded the archive's image."""

    def __init__(self, *, head: str, version: str, base: str = "0.23.3", image_id: str = IMAGE_ID,
                 arch: str = "amd64", os_name: str = "linux", stamp=None, digest: str = DIGEST,
                 manifest_digests=None, log=None):
        import json
        self.calls: list[list[str]] = []
        self.log = log
        self.inspected = [{"Id": image_id, "Architecture": arch, "Os": os_name}]
        self.stamp = stamp if stamp is not None else {"commit": head, "baseVersion": base, "displayVersion": version}
        self.digest = digest
        self.manifest_digests = manifest_digests
        self._json = json

    def __call__(self, args):
        args = list(args)
        self.calls.append(args)
        if self.log is not None:
            self.log.append(("docker", *args))
        if args[0] == "load":
            return f"Loaded image: {LOADED_NAME}\n"
        if args[:2] == ["image", "inspect"]:
            return self._json.dumps(self.inspected)
        if args[0] == "create":
            return "c0ffee\n"
        if args[0] == "cp":
            Path(args[-1]).write_text(self._json.dumps(self.stamp), encoding="utf-8")
            return ""
        if args[0] in ("rm", "tag", "push"):
            return ""
        if args[:3] == ["buildx", "imagetools", "inspect"] and "--raw" in args:
            return self._json.dumps({"manifests": [{"digest": d} for d in self.manifest_digests or []]})
        if args[:3] == ["buildx", "imagetools", "inspect"]:
            return f'"{self.digest}"\n'
        if args[:3] == ["buildx", "imagetools", "create"]:
            return ""
        raise AssertionError(f"unexpected docker call {args}")

    def commands(self):
        return [" ".join(call[:3] if call[0] == "buildx" else call[:1]) for call in self.calls]


ROOT = Path(__file__).resolve().parents[3]


class serve:
    """``with serve(canned) as url``: the canned API on a loopback HTTP server, for the CLI."""

    def __init__(self, canned: Canned):
        self.canned = canned

    def __enter__(self) -> str:
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        canned = self.canned

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                status, data = canned(self.command, self.path, body)
                payload = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = do_PATCH = _answer

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=10)


def docker_on_path(tmp_path: Path, *, digest: str = DIGEST) -> dict:
    """A ``docker`` first on PATH that logs every call to ``docker.log`` and answers like a daemon:
    ``buildx imagetools inspect`` gives ``digest`` (``$DOCKER_RAW`` with ``--raw``), ``image inspect``
    gives ``$DOCKER_INSPECT``, ``cp`` copies the file ``$DOCKER_STAMP``; tag, push, load, create, rm
    succeed; anything else fails. Returns the env and log."""
    tools = tmp_path / "tools"
    tools.mkdir(exist_ok=True)
    log = tmp_path / "docker.log"
    stub = tools / "docker"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$*\" >> \"$DOCKER_LOG\"\n"
        "case \"$1 $2 $3\" in\n"
        "  'buildx imagetools inspect')\n"
        "    case \" $* \" in *' --raw '*) printf '%s\\n' \"$DOCKER_RAW\" ;; *) printf '\"%s\"\\n' \"$DOCKER_DIGEST\" ;; esac ;;\n"
        "  'buildx imagetools create'|tag*|push*|load*|rm*) ;;\n"
        "  'image inspect'*) printf '%s\\n' \"$DOCKER_INSPECT\" ;;\n"
        "  create*) echo c0ffee ;;\n"
        "  cp*) cp \"$DOCKER_STAMP\" \"${@: -1}\" ;;\n"
        "  *) echo \"unexpected docker $*\" >&2; exit 98 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    import os
    return {"env": {"DOCKER_LOG": str(log), "DOCKER_DIGEST": digest,
                    "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"}, "log": log}


def cli(*args: str, env: dict, cwd: Path | None = None):
    """``python -m scripts.ci.docker_preview <args>`` as the workflow runs it."""
    import os
    import sys
    return subprocess.run([sys.executable, "-m", "scripts.ci.docker_preview", *args], cwd=cwd or ROOT,
                          env={**os.environ, "PYTHONPATH": str(ROOT), "GH_TOKEN": "test-token",
                               "GITHUB_REPOSITORY": REPOSITORY, **env},
                          capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)


def docker_log(stub: dict) -> list[str]:
    return stub["log"].read_text(encoding="utf-8").splitlines() if stub["log"].exists() else []
