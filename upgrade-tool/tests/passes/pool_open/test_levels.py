"""A later member is vetoed without blocking its eligible sibling."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from test_pool_open import PASS, SOURCE, TARGET

from hermes_upgrade.detect import detect
from hermes_upgrade.detect.report import Datum
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.pool_open import BINDING, VARIANTS


def test_level_checks_the_provider_member_not_only_the_home(tmp_path: Path):
    auth = tmp_path / "auth.json"
    later = [{"not": "a supported row", "priority": {}}]
    auth.write_text(
        json.dumps(
            {
                "providers": {},
                "credential_pool": {
                    "anthropic": [{"id": "fixture", "priority": 4}],
                    "other": later,
                },
            }
        ),
        encoding="utf-8",
    )
    install = discover(tmp_path)
    observed = detect(install)
    evidence = replace(
        observed, data=(*observed.data, Datum("root", "auth.json#other", "known", "1.0.2", None, ()))
    )
    slots = plan.PLANS[TARGET][PASS]
    keys = {(slot.routine, slot.since) for slot in slots}
    variants = [v for v in VARIANTS if (v.routine, v.since) in keys]
    only = Registry({TARGET: {PASS: slots}}, plan.PASSES, {PASS: BINDING}, variants)
    result = run(
        install,
        [api.Migration(SOURCE, TARGET, only.steps(TARGET))],
        reporter=Mock(spec=api.Reporter),
        evidence=evidence,
    )
    assert not result.owed
    result_rows = json.loads(auth.read_bytes())["credential_pool"]
    assert result_rows["anthropic"][0]["priority"] == 0
    assert result_rows["other"] == later
