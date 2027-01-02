"""Rig lifecycle: ``up`` builds and starts a run, ``down`` stops exactly what it started."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from hermes_constants import get_hermes_home
from pm.environments import install_key, installs_root
from scripts.desktop_rig import paths, procs, seed, trees
from utils.files import atomic_json_write

WINDOW = (1440, 900)
STATE = "state.json"


@dataclass(frozen=True)
class Named:
    """``label=spec`` from the command line."""

    label: str
    spec: str

    @classmethod
    def parse(cls, text: str) -> Named:
        label, sep, spec = text.partition("=")
        if not sep or not label.strip() or not spec.strip():
            raise SystemExit(f"expected LABEL=REF_OR_PATH, got {text!r}")
        return cls(label.strip(), spec.strip())


class Run:
    """One run's state file; saved after every spawn so a failed ``up`` can still be downed."""

    def __init__(self, run_id: str, state: dict):
        self.id = run_id
        self.dir = paths.run_dir(run_id)
        self.state = state

    @classmethod
    def load(cls, run_id: str | None) -> Run:
        run_id = run_id or latest_run_id()
        return cls(run_id, json.loads((paths.run_dir(run_id) / STATE).read_text(encoding="utf-8-sig")))

    def save(self) -> None:
        atomic_json_write(self.dir / STATE, self.state, indent=1)

    def records(self) -> list[procs.ProcRecord]:
        return [procs.ProcRecord(**row) for row in self.state["procs"]]

    def spawn(self, name: str, argv: list[str], *, env: dict, cwd: Path) -> procs.ProcRecord:
        env = {**env, procs.RUN_TAG_VAR: self.id}
        record = procs.spawn(name, argv, env=env, cwd=cwd, log=self.dir / "logs" / f"{name}.log")
        self.state["procs"].append(record.as_dict())
        self.save()
        return record


def all_runs() -> list[Run]:
    """Every run, oldest first by its saved ``created`` (``down`` rewrites state.json, so mtime lies)."""
    runs = [Run(state.parent.name[len(paths.RUN_PREFIX):], json.loads(state.read_text(encoding="utf-8-sig")))
            for state in paths.runs_root().glob(f"{paths.RUN_PREFIX}*/{STATE}")]
    return sorted(runs, key=lambda run: run.state.get("created", 0))


def latest_run_id() -> str:
    runs = [run for run in all_runs() if run.state["legs"]]  # not one whose `up` is still checking out
    if not runs:
        raise SystemExit("no desktop-rig runs found")
    return runs[-1].id


def _owner() -> dict:
    """Who started a run: the ``up`` process (alive while it builds, before any root is
    recorded) and the checkout it ran from, so a shared host can tell lanes apart."""
    pid = os.getpid()
    return {"pid": pid, "start": procs.start_ticks(pid), "cwd": os.getcwd()}


def is_live(run: Run) -> bool:
    """A recorded root is alive, or the run's ``up`` is still building (no roots yet)."""
    if any(procs.is_alive(r) for r in run.records()):
        return True
    owner = run.state.get("owner") or {}
    return ("stopped" not in run.state and bool(owner.get("pid"))
            and procs.start_ticks(owner["pid"]) == owner.get("start"))


def live_runs() -> list[Run]:
    return [run for run in all_runs() if is_live(run)]


def _describe(run: Run) -> str:
    age = round((time.time() - run.state.get("created", 0)) / 60, 1)
    owner = run.state.get("owner") or {}
    legs = ",".join(f"{leg.get('name')}={leg.get('spec')}" for leg in run.state.get("legs", []))
    return f"  {run.id}  age {age}m  owner {owner.get('cwd', '?')} (pid {owner.get('pid', '?')})  legs {legs or '-'}"


def run_to_down(run_id: str | None) -> Run:
    """``down``'s target. Parallel lanes share the host, so a bare ``down`` stops only the single
    live run, and only when this checkout started it; anything else has to be named."""
    if run_id:
        return Run.load(run_id)
    live = live_runs()
    if len(live) == 1 and (live[0].state.get("owner") or {}).get("cwd") == os.getcwd():
        return live[0]
    if not live:
        raise SystemExit("no live desktop-rig runs; pass --run <id> to clean up a stopped one")
    listing = "\n".join(_describe(run) for run in live)
    raise SystemExit(f"which run? Live on this host (other lanes may own them):\n{listing}\npass --run <id>")


def _wait_listening(port: int, record: procs.ProcRecord, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not procs.port_is_free(port):
            return
        if not procs.is_alive(record):
            raise RuntimeError(f"{record.name} exited before binding :{port}; see {record.log}")
        time.sleep(0.25)
    raise RuntimeError(f"{record.name} did not bind :{port} in {timeout:.0f}s; see {record.log}")


def _wait_page(cdp_port: int, dev_server: str, record: procs.ProcRecord, timeout: float = 120) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not procs.is_alive(record):
            raise RuntimeError(f"{record.name} exited; see {record.log}")
        try:
            targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json", timeout=2))
        except OSError:
            targets = []
        for target in targets:
            if target.get("type") == "page" and target.get("url", "").startswith(dev_server):
                return target["webSocketDebuggerUrl"]
        time.sleep(0.5)
    raise RuntimeError(f"no renderer page on CDP :{cdp_port}; see {record.log}")


def _prepare_leg(leg: dict, node_env: dict) -> dict:
    """Activation and build children carry the run tag, so ``down`` (and ``up``'s own
    cancellation) stops them like any other process of the run."""
    tree, tag = Path(leg["tree"]), {procs.RUN_TAG_VAR: leg["run"]}
    log = paths.run_dir(leg["run"]) / "logs" / f"build-{leg['name']}.log"
    started = time.monotonic()
    python = trees.activate(tree, {**trees.clean_env(), **tag})
    timings = {"activate_s": round(time.monotonic() - started, 1), **trees.prepare_desktop(tree, {**node_env, **tag}, log)}
    return {**leg, "python": python, "electron": str(trees.electron_binary(tree)), "timings": timings}


def _leg_slot(leg: Named) -> str:
    return f"leg-{paths.slug(leg.label)}"


def _machine_slot(machine: Named) -> str:
    """Readable ref plus a hash of the exact ref: ``feature/foo`` and ``feature-foo`` slug
    alike, and two refs sharing a tree would run one ref under both machines' records."""
    digest = hashlib.sha256(machine.spec.encode()).hexdigest()[:8]
    return f"machine-{paths.slug(machine.spec)}-{digest}"


def _claim_slots(stack: ExitStack, legs: list[Named], machines: list[Named]) -> None:
    """Claim every cached slot this run checks out BEFORE any checkout touches it: an ``up``
    still preparing holds the slot's lock, a started run is live on it. The claims are held
    until ``up`` returns, by when this run's own recorded processes keep the slot live."""
    slots = {_leg_slot(leg) for leg in legs if not Path(leg.spec).is_dir()}
    slots |= {_machine_slot(m) for m in machines if m.spec != "HEAD" and not Path(m.spec).is_dir()}
    for slot in sorted(slots):
        try:
            stack.enter_context(trees.claim(slot))
        except trees.SlotBusy as busy:
            raise SystemExit(f"{busy}; wait for that `up` to finish") from None
    wanted = {str(paths.trees_root() / slot) for slot in slots}
    for other in live_runs():
        clash = sorted(wanted & {row["tree"] for row in other.state.get("legs", []) + other.state.get("machines", [])})
        if clash:
            raise SystemExit(f"run {other.id} is live on {clash}; `down --run {other.id}` first")


def _checkout_all(run: Run, legs: list[Named], machines: list[Named]) -> None:
    rows = []
    for leg in legs:
        tree, sha = trees.checkout(_leg_slot(leg), leg.spec)
        rows.append({"run": run.id, "name": paths.slug(leg.label), "spec": leg.spec, "tree": str(tree), "sha": sha})
    run.state["legs"] = rows
    for index, machine in enumerate(machines):
        if machine.spec == "HEAD":
            tree, sha = Path(rows[-1]["tree"]), rows[-1]["sha"]
        else:
            tree, sha = trees.checkout(_machine_slot(machine), machine.spec)
        run.state["machines"].append({"id": f"m{index + 1}-{paths.slug(machine.label)}", "label": machine.label,
                                      "spec": machine.spec, "tree": str(tree), "sha": sha})
    run.save()


def _prepare_all(run: Run, node_env: dict) -> None:
    """Prepare legs in parallel; on any failure or interrupt, stop the other legs' tagged
    builds before joining their workers instead of waiting out their timeouts."""
    pool = ThreadPoolExecutor(max_workers=len(run.state["legs"]))
    try:
        run.state["legs"] = list(pool.map(lambda leg: _prepare_leg(leg, node_env), run.state["legs"]))
    except BaseException:
        procs.sweep_tagged(run.id)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _start_provider(run: Run) -> None:
    port = run.state["provider_port"]
    record = run.spawn("provider", [sys.executable, str(Path(__file__).with_name("fake_provider.py")), str(port),
                                    str(run.dir / "requests.jsonl")], env=trees.clean_env(), cwd=run.dir)
    _wait_listening(port, record, 20)


def _spawn_machine(run: Run, leg: dict, machine: dict, python: str) -> procs.ProcRecord:
    """One leg's copy of a machine: a backend trusts a single dev-renderer origin
    (``HERMES_DESKTOP_DEV_SERVER``), so every leg dials machines of its own; that also keeps
    one leg's clicks (update checks, chats) out of the other leg's evidence."""
    dirs = seed.home_dirs(run.dir / "legs" / leg["name"] / "machines" / machine["id"])
    seed.seed_home(dirs, run.state["provider_port"])
    env = {**seed.isolated_env(dirs, get_hermes_home() / "tools"), "PYTHONPATH": machine["tree"],
           "HERMES_DASHBOARD_SESSION_TOKEN": machine["token"], "HERMES_DESKTOP_DEV_SERVER": leg["dev_server"]}
    tree, name = Path(machine["tree"]), f"{leg['name']}-{machine['id']}"
    run.spawn(f"{name}-gateway", [python, "-m", "hermes_cli.main", "gateway", "run", "--force"], env=env, cwd=tree)
    return run.spawn(f"{name}-serve", [python, "-m", "hermes_cli.main", "serve", "--isolated", "--skip-build",
                                       "--host", "127.0.0.1", "--port", str(machine["port"])], env=env, cwd=tree)


def _start_machines(run: Run, python: str) -> None:
    started = [(machine["port"], _spawn_machine(run, leg, machine, python))
               for leg in run.state["legs"] for machine in leg["machines"]]
    for port, serve in started:
        _wait_listening(port, serve, 120)


def _electron_env(run: Run, leg: dict, node_env: dict) -> dict:
    root = run.dir / "legs" / leg["name"]
    dirs = seed.home_dirs(root)
    seed.seed_home(dirs, run.state["provider_port"])
    seed.seed_app_user_data(root / "ud", leg["machines"], WINDOW)
    seed.link_install_record(dirs["hermes_home"], Path(leg["tree"]))
    sock = paths.socket_dir(run.id) / leg["name"]
    sock.mkdir(parents=True, exist_ok=True)
    (root / "tmp").mkdir(exist_ok=True)
    return {**seed.isolated_env(dirs, get_hermes_home() / "tools"), "PATH": node_env["PATH"],
            "TMPDIR": str(sock), "HERMES_DESKTOP_TMPDIR": str(root / "tmp"),
            "HERMES_DESKTOP_USER_DATA_DIR": str(root / "ud"), "HERMES_DESKTOP_IGNORE_EXISTING": "1",
            "HERMES_DESKTOP_APP_NAME": f"HermesRig-{run.id}-{leg['name']}",
            "HERMES_DESKTOP_HERMES_ROOT": leg["tree"], "HERMES_DESKTOP_PYTHON": leg["python"],
            "HERMES_DESKTOP_DEV_SERVER": leg["dev_server"], "HERMES_DESKTOP_CDP_PORT": str(leg["cdp_port"])}


def _start_leg(run: Run, leg: dict, node_env: dict) -> None:
    desktop = Path(leg["tree"]) / "apps" / "desktop"
    vite = run.spawn(f"{leg['name']}-vite", ["node", "node_modules/vite/bin/vite.js", "--host", "127.0.0.1", "--port",
                                             str(leg["vite_port"]), "--strictPort", "--clearScreen", "false"],
                     env={**node_env, "CHOKIDAR_USEPOLLING": "1"}, cwd=desktop)
    _wait_listening(leg["vite_port"], vite, 60)
    width, height = WINDOW
    electron = run.spawn(f"{leg['name']}-electron", [
        leg["electron"], ".", "--no-sandbox", f"--user-data-dir={run.dir / 'legs' / leg['name'] / 'ud'}",
        "--ozone-platform=headless", f"--ozone-override-screen-size={width},{height}", "--disable-gpu",
    ], env=_electron_env(run, leg, node_env), cwd=desktop)
    leg["page_ws"] = _wait_page(leg["cdp_port"], leg["dev_server"], electron)


def _assign_ports(run: Run) -> None:
    taken = {port for other in live_runs() for port in other.state.get("ports", [])}
    machines, legs = run.state["machines"], run.state["legs"]
    ports = procs.allocate_ports(1 + len(legs) * (2 + len(machines)), taken)
    run.state["ports"] = ports
    run.state["provider_port"] = ports[0]
    free = iter(ports[1:])
    for leg in legs:
        leg["vite_port"], leg["cdp_port"] = next(free), next(free)
        leg["dev_server"] = f"http://127.0.0.1:{leg['vite_port']}"
        leg["cdp"] = f"http://127.0.0.1:{leg['cdp_port']}"
        leg["machines"] = [{**machine, "port": next(free), "token": secrets.token_hex(16)} for machine in machines]


def up(legs: list[Named], machines: list[Named], machine_python: str | None) -> Run:
    names = [paths.slug(leg.label) for leg in legs]
    if len(set(names)) != len(names):
        raise SystemExit(f"leg labels must stay distinct once slugged (slot, shots): {names}")
    run_id = secrets.token_hex(3)
    run = Run(run_id, {"run": run_id, "created": time.time(), "procs": [], "legs": [], "machines": [], "ports": [],
                       "timings": {}, "owner": _owner()})
    run.dir.mkdir(parents=True)
    (run.dir / "logs").mkdir()
    paths.socket_dir(run_id).mkdir(mode=0o700)
    started = time.monotonic()
    with ExitStack() as claims:
        try:
            run.save()  # another lane's bare `down` has to see it from the first slow step on
            _claim_slots(claims, legs, machines)
            _checkout_all(run, legs, machines)
            run.state["timings"]["checkout_s"] = round(time.monotonic() - started, 1)
            node_env = trees.node_env()
            _prepare_all(run, node_env)
            run.state["timings"]["prepare_s"] = round(time.monotonic() - started, 1)
            _assign_ports(run)
            run.save()
            _start_provider(run)
            python = machine_python or trees.own_env_python()
            _start_machines(run, python)
            for leg in run.state["legs"]:
                _start_leg(run, leg, node_env)
            run.state["timings"]["up_s"] = round(time.monotonic() - started, 1)
            run.save()
        except BaseException:
            down(run)
            raise
    return run


def down(run: Run) -> dict:
    """Stop this run's recorded roots newest-first (each root-first), sweep its tagged
    stragglers, confirm its ports are free and delete the socket dir."""
    for record in reversed(run.records()):
        procs.stop_root_first(record, run.id)
    swept = procs.sweep_tagged(run.id)
    busy = procs.wait_ports_free(run.state.get("ports", []))
    shutil.rmtree(paths.socket_dir(run.id), ignore_errors=True)
    leftover = [r.pid for r in run.records() if procs.is_alive(r)] + procs.tagged_pids(run.id)
    run.state["stopped"] = time.time()
    run.save()
    return {"run": run.id, "stopped": [r.pid for r in run.records()], "swept_tagged": swept,
            "leftover_pids": leftover, "busy_ports": busy}


def summary(run: Run) -> dict:
    alive = {r.name: r.pid for r in run.records() if procs.is_alive(r)}
    return {"run": run.id, "dir": str(run.dir), "provider_port": run.state.get("provider_port"),
            "timings": run.state.get("timings"), "alive": alive,
            "machines": [{k: m.get(k) for k in ("label", "spec", "sha", "tree")} for m in run.state["machines"]],
            "legs": [{k: leg.get(k) for k in ("name", "spec", "sha", "tree", "dev_server", "cdp", "timings")}
                     | {"machines": {m["label"]: f"http://127.0.0.1:{m['port']}" for m in leg.get("machines", [])}}
                     for leg in run.state["legs"]]}


def gc(days: float) -> dict:
    """Drop cached trees unused for *days* and finished run dirs older than that.

    One collector at a time: a second gc would race the first over the same stamps and run dirs.
    """
    try:
        with trees.claim(".gc"):
            return _gc(days)
    except trees.SlotBusy:
        return {"removed_trees": [], "removed_runs": [], "failed": [], "skipped": "another gc is running"}


def _gc(days: float) -> dict:
    cutoff = time.time() - days * 86400
    in_use = {row["tree"] for run in live_runs() for row in run.state.get("legs", []) + run.state.get("machines", [])}
    removed_trees, removed_runs, failed = [], [], []
    for stamp in paths.trees_root().glob("*.used"):
        tree = stamp.with_suffix("")
        if stamp.stat().st_mtime >= cutoff or str(tree) in in_use:
            continue
        try:
            with trees.claim(tree.name):  # an `up` still preparing this slot holds it
                # The tree's PM install record (its env) is keyed by the tree path: it goes with it.
                shutil.rmtree(installs_root() / install_key(tree), ignore_errors=True)
                if tree.exists():  # a tree deleted by hand leaves only its stamp behind
                    trees.git("worktree", "remove", "--force", str(tree))
                stamp.unlink()
        except trees.SlotBusy:
            continue
        except subprocess.CalledProcessError as exc:  # one bad tree must not strand the rest
            failed.append({"tree": str(tree), "error": (exc.stderr or str(exc)).strip()})
            continue
        removed_trees.append(str(tree))
    trees.git("worktree", "prune")
    live = {run.id for run in live_runs()}
    for run in all_runs():
        if run.id not in live and run.state.get("created", 0) < cutoff:
            shutil.rmtree(run.dir)
            removed_runs.append(run.id)
    return {"removed_trees": removed_trees, "removed_runs": removed_runs, "failed": failed}
