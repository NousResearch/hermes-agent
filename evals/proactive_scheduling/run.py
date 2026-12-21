"""Run proactive-scheduling cases through the real agent of a given source tree; write one result file.

  NOUS_API_KEY=... python3 -m evals.proactive_scheduling.run --tree <checkout> \\
      --cases evals/proactive_scheduling/cases/unwanted_schedule.json \\
      --model deepseek/deepseek-v4-flash --base-url https://inference-api.nousresearch.com/v1 \\
      --api-key-env NOUS_API_KEY --scratch <dir> --out <dir>/main-run1.json

Each case runs ``run_case.py`` in its own process with ``PYTHONPATH=<tree>`` and cwd ``<tree>``, a
fresh ``HERMES_HOME`` and ``HOME`` under ``--scratch``, ``TZ`` and ``timezone`` set to the case's zone,
and ``HERMES_INTERACTIVE=1`` (a CLI user who can answer cards). Point ``--tree`` at two checkouts to
compare them; run this module from the checkout that holds the eval, whichever tree it tests. Score with ``score.py``.
Stdlib only; any OpenAI-compatible endpoint works.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from evals.proactive_scheduling.score import load_cases

HERE = Path(__file__).resolve().parent


def _config_yaml(case: dict[str, Any], args: argparse.Namespace) -> str:
    """The scratch home's config: the case's zone, and the run's model so auxiliary calls use it too."""
    return (f"timezone: {json.dumps(case['timezone'])}\n"
            "model:\n  provider: custom\n"
            f"  base_url: {json.dumps(args.base_url)}\n  default: {json.dumps(args.model)}\n"
            f"  key_env: {json.dumps(args.api_key_env)}\n")


def _pythonpath(tree: Path) -> str:
    """The tree first, then inherited entries that are not themselves a Hermes checkout (an environment
    wrapper such as ``scripts/run-in-hermes-env`` puts its site-packages there)."""
    inherited = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                 if p and not (Path(p) / "hermes_cli").is_dir()]
    return os.pathsep.join([str(tree), *inherited])


def _env(home: Path, case: dict[str, Any], args: argparse.Namespace) -> dict[str, str]:
    env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    env.update({
        "HOME": str(home / "fh"), "HERMES_HOME": str(home / "hermes"), "TMPDIR": str(home / "tmp"),
        "TZ": case["timezone"], "PYTHONPATH": _pythonpath(args.tree), "HERMES_INTERACTIVE": "1",
        args.api_key_env: os.environ[args.api_key_env],
    })
    return env


# What the host ``docker`` client needs to reach the user's daemon (rootless sockets, contexts,
# TLS). Never forwarded into the container: only the ``-e`` names below cross that boundary. No
# ``SSH_AUTH_SOCK``: an ``ssh://`` daemon gets no agent forwarding, only keys ``~/.ssh/config`` names.
_DOCKER_CLIENT_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "XDG_RUNTIME_DIR", "DOCKER_HOST", "DOCKER_CONTEXT",
                      "DOCKER_CONFIG", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY", "DOCKER_API_VERSION")


def _docker_client_env() -> dict[str, str]:
    """The ``docker run`` and its timeout ``docker rm -f`` share this, so both address one daemon."""
    return {key: os.environ[key] for key in _DOCKER_CLIENT_ENV if key in os.environ}


_RM_TIMEOUT = 30
# The counters a worker writes (run_case._USAGE); a timed-out case's file sits on the writable case mount.
_USAGE_KEYS = ("api_calls", "prompt_tokens", "completion_tokens", "cache_read_tokens", "estimated_cost_usd")


def _redact(text: str, secret: str | None) -> str:
    return text.replace(secret, "[redacted]") if secret else text


def _remove_container(cidfile: Path, client_env: dict[str, str], secret: str | None) -> str | None:
    """Killing ``docker run`` alone leaves the paid worker running; the cidfile is outside its mount.

    Never raises: a hung or failed ``docker rm -f``, or no client at all, comes back as a diagnostic
    naming the container that may still run, so the caller still returns the case row."""
    try:
        cid = cidfile.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return "container cleanup unconfirmed: Docker did not record a container id before timeout"
    except (OSError, ValueError) as exc:
        return f"container cleanup skipped: cidfile unreadable ({type(exc).__name__})"
    if not (len(cid) == 64 and all(c in "0123456789abcdef" for c in cid)):
        return "container cleanup skipped: cidfile holds no container id"
    try:
        proc = subprocess.run(["docker", "rm", "-f", cid], env=client_env, stdin=subprocess.DEVNULL,
                              timeout=_RM_TIMEOUT, check=False, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
    except subprocess.TimeoutExpired:
        return f"docker rm -f timed out after {_RM_TIMEOUT}s; container {cid} may still be running"
    except FileNotFoundError:
        return f"docker client not found for cleanup; container {cid} may still be running"
    except OSError as exc:
        return f"docker rm -f failed: {type(exc).__name__}; container {cid} may still be running"
    if proc.returncode != 0:
        detail = " ".join(_redact(proc.stderr or "", secret).split())[-300:]
        return f"docker rm -f exited {proc.returncode} for container {cid}: {detail}"
    return None


def _clean_usage(raw: Any) -> dict[str, Any]:
    """Only the known, non-negative numeric counters, so a damaged value cannot crash the cost line."""
    if not isinstance(raw, dict):
        return {}
    return {key: raw[key] for key in _USAGE_KEYS
            if type(raw.get(key)) in (int, float) and math.isfinite(raw[key]) and raw[key] >= 0}


def _read_usage(path: Path) -> tuple[dict[str, Any], str | None]:
    """The usage a killed worker last wrote, plus a diagnostic when the file is damaged or unreadable."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}, None
    except UnicodeDecodeError:
        return {}, "usage.json unparseable (not UTF-8)"
    except OSError as exc:
        return {}, f"usage.json unreadable: {type(exc).__name__}"
    try:
        raw = json.loads(text)
    except ValueError:
        return {}, "usage.json unparseable (truncated or corrupt)"
    if not isinstance(raw, dict):
        return {}, "usage.json is not an object"
    return _clean_usage(raw), None


def _discard(path: Path) -> str | None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        return f"could not remove {path.name}: {type(exc).__name__}"
    return None


def run_one(case: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    args.scratch.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix=f"{case['id']}-", dir=args.scratch))  # fresh and runner-owned
    for sub in ("fh", "hermes", "tmp"):
        (home / sub).mkdir()
    (home / "hermes" / "config.yaml").write_text(_config_yaml(case, args), encoding="utf-8")
    image = getattr(args, "worker_image", None)
    if set(args.toolsets) != {"cronjob"} and not image:
        raise ValueError("Wider toolsets require an isolated --worker-image")
    settings = {"model": args.model, "base_url": args.base_url, "api_key_env": args.api_key_env,
                "toolsets": args.toolsets, "removed_into_memory": args.removed_into_memory,
                "max_iterations": args.max_iterations, "usage_file": "/case/usage.json" if image else str(home / "usage.json"), "isolated": bool(image)}
    case_file, out_file = home / "case.json", home / "result.json"
    case_file.write_text(json.dumps({**case, "_runner": settings}, ensure_ascii=False), encoding="utf-8")
    env = _env(home, case, args)
    command = [args.python, str(HERE / "run_case.py"), str(case_file), str(out_file)]
    cidfile = home.with_name(home.name + ".cid")
    client_env: dict[str, str] = {}
    if image:
        if image.startswith("-"):
            raise ValueError("expected a Docker image name")
        client_env = _docker_client_env()
        # The host client keeps its own context; the worker gets only the case zone and the key, by name.
        env = {**client_env, "TZ": case["timezone"], args.api_key_env: os.environ[args.api_key_env]}
        command = ["docker", "run", "--cidfile", str(cidfile), "--rm", "--init", "--user", f"{os.getuid()}:{os.getgid()}",
                   "--cap-drop=ALL", "--security-opt=no-new-privileges", "--workdir=/src",
                   "-v", f"{args.tree}:/src:ro", "-v", f"{home}:/case", "-v", f"{HERE / 'run_case.py'}:/worker.py:ro",
                   "-e", "HOME=/case/fh", "-e", "HERMES_HOME=/case/hermes", "-e", "TMPDIR=/case/tmp",
                   "-e", "PYTHONPATH=/src", "-e", "HERMES_INTERACTIVE=1", "-e", "TZ", "-e", args.api_key_env,
                   "--entrypoint=python", image, "/worker.py", "/case/case.json", "/case/result.json"]
    secret = os.environ.get(args.api_key_env)

    def failed(*problems: str | None, usage: dict[str, Any] | None = None) -> dict[str, Any]:
        """The case's error row: every diagnostic kept, the key never."""
        error = "; ".join(_redact(p, secret) for p in problems if p)
        return {"case_id": case["id"], "tool_calls": [], "final": "", "home": str(home), "usage": usage or {},
                "error": error}

    try:
        proc = subprocess.run(command,
                              cwd=args.tree, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=args.timeout, check=False)
    except subprocess.TimeoutExpired:
        cleanup = [_remove_container(cidfile, client_env, secret), _discard(cidfile)] if image else []
        # The worker rewrites its usage each second; a killed case still bills what it spent.
        usage, usage_problem = _read_usage(home / "usage.json")
        return failed(f"worker timed out after {args.timeout}s", *cleanup, usage_problem, usage=usage)
    except FileNotFoundError:
        return failed(f"could not start the worker: {'docker client' if image else 'interpreter'} not found",
                      _discard(cidfile))
    except OSError as exc:
        return failed(f"could not start the worker: {type(exc).__name__}", _discard(cidfile))
    discarded = _discard(cidfile)  # the container exited and ``--rm`` removed it
    (home / "worker.log").write_text(_redact(proc.stdout + proc.stderr, secret), encoding="utf-8")
    if not out_file.exists():
        # Redact before cutting, so the cut cannot leave a fragment of the key behind.
        return failed(f"worker exited {proc.returncode}: {_redact(proc.stderr, secret)[-2000:]}", discarded)
    try:
        result = json.loads(out_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return failed(f"worker result unreadable ({type(exc).__name__})", discarded)
    if not isinstance(result, dict):
        return failed("worker result is not an object", discarded)
    return {**result, "home": str(home)}


def _tree_head(tree: Path) -> str:
    proc = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                          timeout=30, check=False)
    return proc.stdout.strip()


def _cost(results: list[dict[str, Any]], price_in: float, price_out: float) -> dict[str, Any]:
    usage = [_clean_usage(r.get("usage")) for r in results]
    prompt = sum(int(u.get("prompt_tokens") or 0) for u in usage)
    completion = sum(int(u.get("completion_tokens") or 0) for u in usage)
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "api_calls": sum(int(u.get("api_calls") or 0) for u in usage),
            "agent_estimated_usd": round(sum(float(u.get("estimated_cost_usd") or 0) for u in usage), 6),
            "usd_at_list_price": round((prompt * price_in + completion * price_out) / 1e6, 6)}


def unpriced_warning(price_in: float, price_out: float) -> str:
    """Why ``usd_at_list_price`` reads $0 when a price is unset; empty when both are given."""
    missing = [flag for flag, price in (("--price-in", price_in), ("--price-out", price_out)) if not price]
    return f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} 0: usd_at_list_price is not a real cost" if missing else ""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", type=Path, required=True, help="source checkout to import Hermes from")
    p.add_argument("--cases", type=Path, nargs="+", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", required=True, help="any OpenAI-compatible /v1 endpoint")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="name of the variable holding the key")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True, help="per-case HERMES_HOME parent (kept for readback)")
    p.add_argument("--python", default=sys.executable, help="interpreter with Hermes's dependencies")
    p.add_argument("--toolsets", nargs="+", default=["cronjob"])
    p.add_argument("--worker-image", help="Docker image with Python and Hermes dependencies; required for wider toolsets")
    p.add_argument("--only", nargs="*", help="run only these case ids")
    p.add_argument("--jobs", type=int, default=4, help="cases in parallel")
    p.add_argument("--max-iterations", type=int, default=10)
    p.add_argument("--timeout", type=int, default=600, help="seconds per case")
    p.add_argument("--removed-into-memory", action="store_true",
                   help="write removed_jobs into MEMORY.md as declined-job lines (off: nothing on main reads them)")
    p.add_argument("--price-in", type=float, default=0.0, help="$ per 1M prompt tokens, for the cost line")
    p.add_argument("--price-out", type=float, default=0.0, help="$ per 1M completion tokens")
    args = p.parse_args(argv)
    if set(args.toolsets) != {"cronjob"} and not args.worker_image:
        p.error("Wider toolsets require an isolated --worker-image")
    if not os.environ.get(args.api_key_env):
        p.error(f"set {args.api_key_env}")
    args.tree, args.scratch = args.tree.resolve(), args.scratch.resolve()
    unpriced = unpriced_warning(args.price_in, args.price_out)
    if unpriced:
        print(f"WARNING: {unpriced}", file=sys.stderr)

    cases = [c for c in load_cases(*args.cases).values() if not args.only or c["id"] in args.only]
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda case: run_one(case, args), cases))
    report = {"schema": 1, "model": args.model, "tree": str(args.tree), "tree_head": _tree_head(args.tree),
              "cases_paths": [str(c) for c in args.cases], "cost": _cost(results, args.price_in, args.price_out),
              "cases": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    errors = [r["case_id"] for r in results if r.get("error")]
    print(f"wrote {args.out}: {len(results)} cases, {len(errors)} errors {errors or ''}; cost {report['cost']}"
          + (f"; WARNING: {unpriced}" if unpriced else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
