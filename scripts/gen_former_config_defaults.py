#!/usr/bin/env python3
"""Regenerate hermes_cli/data/former_config_defaults.json.

``hermes.config.off_default`` reports the shipped settings a profile's config.yaml holds at a
non-default value. Two kinds of value land in config.yaml without the user choosing them:

* every default of the build that wrote the file: before 98488c4be49e ("prevent save_config from
  materialising schema defaults") ``save_config`` dumped the whole ``DEFAULT_CONFIG``, so a profile
  last saved by such a build carries that build's defaults, including ones that changed since;
* the values ``cli-config.yaml.example`` seeds (installers, ``hermes doctor --fix``,
  ``hermes config edit`` copy it in).

This script reads both from every stable tag released without that fix, from the fix's parent
commit and from the working tree's template, and writes, per current DEFAULT_CONFIG leaf path,
the values (other than today's default) that Hermes itself once wrote there. The metric treats
those values as "not changed by the user".

Usage: scripts/hermes-python scripts/gen_former_config_defaults.py [--check]
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import hermes_yaml as yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "hermes_cli" / "data" / "former_config_defaults.json"
FIX_COMMIT = "98488c4be49e"
TEMPLATE = "cli-config.yaml.example"
# Older trees import PyYAML, which is not a dependency any more: give them a ruamel-backed stand-in
# (DEFAULT_CONFIG is a literal; the module only needs ``import yaml`` to succeed).
_YAML_STUB = (
    "from ruamel.yaml import YAML as _Y\n"
    "import io as _io\n"
    "class YAMLError(Exception):\n    pass\n"
    "def safe_load(s):\n    return _Y(typ='safe', pure=True).load(s)\n"
    "def safe_dump(d, stream=None, **_k):\n"
    "    out = stream or _io.StringIO(); _Y(typ='safe', pure=True).dump(d, out)\n"
    "    return None if stream else out.getvalue()\n"
    "dump = safe_dump\nload = lambda s, Loader=None: safe_load(s)\nSafeLoader = Loader = Dumper = SafeDumper = object\n"
)
_DUMP = (
    "import json, sys\n"
    "from hermes_cli.config import DEFAULT_CONFIG\n"
    "json.dump(DEFAULT_CONFIG, sys.stdout, default=str)\n"
)


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, timeout=120).stdout


def _refs() -> list[str]:
    tags = _git("tag", "--no-contains", FIX_COMMIT, "--sort=creatordate").decode().split()
    stable = [t for t in tags if t.startswith("v") and t[1:].replace(".", "").isdigit() and t.count(".") == 2]
    return [*stable, f"{FIX_COMMIT}^"]


def _defaults_at(ref: str, scratch: Path) -> dict:
    tree = scratch / ref.replace("^", "_parent")
    tree.mkdir()
    stub = scratch / "stub"
    stub.mkdir(exist_ok=True)
    (stub / "yaml.py").write_text(_YAML_STUB, encoding="utf-8")
    with tarfile.open(fileobj=io.BytesIO(_git("archive", ref))) as tar:
        tar.extractall(tree, filter="data")
    result = subprocess.run(
        [sys.executable, "-c", _DUMP], cwd=tree, capture_output=True, text=True, encoding="utf-8", check=False, timeout=120,
        env={"PYTHONPATH": f"{tree}:{stub}", "HERMES_HOME": str(scratch / "home"), "PATH": "/usr/bin:/bin"},
    )
    if result.returncode != 0:
        raise SystemExit(f"{ref}: DEFAULT_CONFIG did not load:\n{result.stderr[-2000:]}")
    return json.loads(result.stdout)


def _template_at(ref: str | None) -> dict:
    text = (ROOT / TEMPLATE).read_text(encoding="utf-8-sig") if ref is None else _git("show", f"{ref}:{TEMPLATE}").decode()
    loaded = yaml.safe_load(text)
    return loaded if isinstance(loaded, dict) else {}


def _get(node, parts):
    for part in parts:
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


_MISSING = object()


def build() -> dict[str, list]:
    from hermes_cli.observability.shared_metrics_config_off_default import _default_leaves

    leaves = _default_leaves()
    sources: list[dict] = [_template_at(None)]
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        (scratch / "home").mkdir()
        for ref in _refs():
            sources.append(_defaults_at(ref, scratch))
            sources.append(_template_at(ref))
    table: dict[str, list] = {}
    for path, (parts, default) in leaves.items():
        if isinstance(default, dict):  # a section: only a scalar replacing it is reported, never matched here
            continue
        seen: list = []
        for source in sources:
            value = _get(source, parts)
            # A mapping over a scalar default counts too (the template's ``model:`` block over ``model: ""``).
            if value is _MISSING or value == default or value in seen:
                continue
            seen.append(value)
        if seen:
            table[path] = sorted(seen, key=lambda v: json.dumps(v, sort_keys=True))
    return dict(sorted(table.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail when the committed file is stale")
    args = parser.parse_args()
    text = json.dumps(build(), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    if args.check:
        current = OUTPUT.read_text(encoding="utf-8-sig") if OUTPUT.exists() else ""
        if current != text:
            print(f"{OUTPUT.relative_to(ROOT)} is stale: rerun scripts/gen_former_config_defaults.py")
            return 1
        return 0
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)} ({len(json.loads(text))} paths)")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
