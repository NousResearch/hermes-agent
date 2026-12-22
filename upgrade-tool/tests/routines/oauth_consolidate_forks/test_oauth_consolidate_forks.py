"""Run the registered fork slot without the later pool slots."""

import json
from pathlib import Path
from unittest.mock import Mock

from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.pool_open_memory import Memory, Work
from hermes_upgrade.routines.oauth_consolidate_forks import VARIANTS, project


def test_older_profile_clone_is_removed_without_republishing_root(tmp_path: Path):
    root = tmp_path / "auth.json"
    local = tmp_path / "profiles" / "named" / "auth.json"
    local.parent.mkdir(parents=True)
    (local.parent / "config.yaml").write_bytes(b"{}")
    for path, freshness in [(root, 400), (local, 200)]:
        data = {
            "providers": {},
            "credential_pool": {
                "xai-oauth": [
                    {"id": "fixture", "auth_type": "oauth", "expires_at": freshness, "source": "manual"},
                ]
            },
        }
        path.write_text(json.dumps(data), encoding="utf-8")
    ctx = Mock(spec=api.StepContext, held=frozenset())
    installation = discover(tmp_path)
    ctx.evidence = detect(installation)
    with readonly_views(installation) as views:
        ctx.root, home = views
        doc = json.loads(local.read_bytes())
        rows = doc["credential_pool"]["xai-oauth"]
        work = Work("xai-oauth", doc, rows, rows.copy())
        state = PassState("0.21.1", home, "auth.json#xai-oauth", Memory(), ctx)
        state.extra.fork = fork = project(work, state)
        variant = next(variant for variant in VARIANTS if variant.since == "0.21.1")
        assert callable(variant.pending) and variant.pending(work, state)
        assert fork and fork.local_changed and not fork.root_changed
        assert fork.local["credential_pool"] == {}
        assert fork.root["credential_pool"]["xai-oauth"][0]["expires_at"] == 400
