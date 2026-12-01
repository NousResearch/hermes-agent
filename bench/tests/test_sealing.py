"""Held-out sealing audit: nothing the variation side runs may load held-out tasks."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

from bench.tasks.catalog import HELDOUT_ENV

ROOT = Path(__file__).resolve().parents[2]


def _env():
    return {k: v for k, v in os.environ.items() if k != HELDOUT_ENV}


def _bundle(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    (d / "bundle.json").write_text(json.dumps({"candidate_id": "candidate-t", "parent_id": None,
                                               "description": "t", "policy_file": "policy.md"}), encoding="utf-8")
    (d / "policy.md").write_text("# p\n", encoding="utf-8")
    return d


def test_evolve_never_imports_heldout_or_reads_its_manifest():
    evolve = ROOT / "evolve"
    bad = []
    for py in evolve.rglob("*.py") if evolve.is_dir() else []:
        text = py.read_text(encoding="utf-8", errors="replace")
        if "heldout_manifest" in text:
            bad.append(f"{py}: mentions heldout_manifest")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            if any(n.startswith("bench.tasks.heldout") for n in names):
                bad.append(f"{py}: imports bench.tasks.heldout")
    assert not bad, bad


def test_train_run_never_loads_heldout_module(tmp_path):
    code = ("import sys; from bench.__main__ import main; "
            "rc = main(['run','--candidate',sys.argv[1],'--split','train','--repeat','1','--mock',"
            "'--task-id','train-008-semver-sorter','--out',sys.argv[2]]); "
            "print(rc, 'bench.tasks.heldout' in sys.modules)")
    p = subprocess.run([sys.executable, "-c", code, str(_bundle(tmp_path / "c")), str(tmp_path / "o")],
                       cwd=str(ROOT), env=_env(), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert p.stdout.split()[-2:] == ["0", "False"], p.stdout


def test_blocked_heldout_attempt_does_not_load_heldout_module():
    code = ("import sys\n"
            "from bench.tasks.catalog import list_tasks_for_split\n"
            "try:\n    list_tasks_for_split('heldout')\nexcept PermissionError:\n    print('blocked')\n"
            "print('bench.tasks.heldout' in sys.modules)\n")
    p = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=_env(), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert p.stdout.split() == ["blocked", "False"], p.stdout


def test_train_manifest_and_catalog_never_list_heldout_ids():
    train = json.loads((ROOT / "bench" / "config" / "train_manifest.json").read_text(encoding="utf-8"))
    assert all(t.startswith("train-") for t in train["task_ids"])
    cat = (ROOT / "bench" / "tasks" / "catalog.py").read_text(encoding="utf-8")
    assert "import bench.tasks.heldout" not in cat and "\nfrom bench.tasks.heldout" not in cat
