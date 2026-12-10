"""Live eval: does a wake talk to the user like their own assistant?

Each case runs the real wake (``awareness.wake.run_wake``, the read-only turn on the profile's main
model) on its own copy of a template home, so no case sees another's history:

    python -m evals.awareness_wake_voice.run --template <scratch home> --model <provider model> [--out file]

The template needs a ``config.yaml`` (and ``.env``/``auth.json``) that can reach the model; ``--model``
overrides ``model.default``. Prints each reply and the scorer's checks (``score.py``) as JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import hermes_yaml as yaml
from evals.awareness_wake_voice.score import score
from hermes_cli.config_backend import get_config_backend

CASES = Path(__file__).with_name("cases.json")

_ONE = """
import json, sys
from datetime import datetime, UTC
from awareness.queue import ChangeSource, ChangeState, QueuedChange
from awareness.session import ensure_session, open_store
from awareness.wake import run_wake

case = json.loads(sys.argv[1])
items = [QueuedChange(account="gmail", app="gmail", item_id=i["item_id"], kind="email",
                      summary={"from": i["from"], "subject": i["subject"], "snippet": i["snippet"]},
                      received_at=datetime.now(UTC).isoformat(), source=ChangeSource.pull,
                      state=ChangeState.wake, reason="a person waiting on the user today") for i in case["items"]]
store = open_store()
try:
    result = run_wake(store, ensure_session(store), items)
finally:
    store.close()
print(json.dumps({"reply": result.reply, "silent": result.silent, "cost_usd": result.cost_usd}))
"""


def _home(template: Path, model: str, into: Path) -> Path:
    """A copy of the template home whose main model is ``model``; its config is read through the config
    backend (the reader tests/hermes_cli/test_config_read_guard.py requires), never as raw YAML."""
    for name in (".env", "auth.json"):
        if (template / name).exists():
            shutil.copy(template / name, into / name)
    doc = dict(get_config_backend().read_user_doc(template) or {})
    route = doc.get("model")
    doc["model"] = {**(route if isinstance(route, dict) else {}), "default": model}
    (into / "config.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return into


def run_case(case: dict, template: Path, model: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="wake-voice-") as tmp:
        env = {**os.environ, "HERMES_HOME": str(_home(template, model, Path(tmp)))}
        proc = subprocess.run([sys.executable, "-c", _ONE, json.dumps(case)], env=env, capture_output=True,
                              text=True, timeout=300, check=False)
    if proc.returncode != 0:
        return {"id": case["id"], "error": proc.stderr[-1500:]}
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    return {"id": case["id"], **out, "checks": score(case, out["reply"])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    results = [run_case(case, args.template, args.model) for case in cases]
    passed = sum(1 for r in results if r.get("checks") and all(r["checks"].values()))
    report = {"model": args.model, "passed": passed, "cases": len(cases),
              "cost_usd": round(sum(r.get("cost_usd") or 0 for r in results), 4), "results": results}
    text = json.dumps(report, indent=1, ensure_ascii=False)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
