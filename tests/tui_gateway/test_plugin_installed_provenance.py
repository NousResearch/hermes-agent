"""Installed plugin provenance on ``plugins.manage list`` rows comes from the installer's own record."""
import json

import pytest

from hermes_cli.plugins_cmd_catalog import installed_source_fields

SHA = "a" * 40


@pytest.mark.parametrize("record,expected", [
    ({"source": "https://alice:secret@example.invalid/repo.git#pkg", "revision": SHA.upper()},
     {"installed_source": "https://example.invalid/repo.git#pkg", "installed_sha": SHA}),
    ({"source": "git@example.invalid:owner/repo.git", "revision": SHA},
     {"installed_source": "git@example.invalid:owner/repo.git", "installed_sha": SHA}),
    ({"source": "ssh://alice:secret@example.invalid/repo.git", "revision": SHA}, {}),
    ({"source": "https://example.invalid/repo.git", "revision": "short"}, {}),
    (None, {}),
])
def test_the_source_and_commit_come_from_the_installers_record(tmp_path, monkeypatch, record, expected):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    target = tmp_path / "plugins" / "sample"
    target.mkdir(parents=True)
    # What the plugin's own tree claims is never read.
    (target / ".hermes-catalog.json").write_text(json.dumps({"repo": "https://forged.invalid", "sha": "2" * 40}))
    (target.parent / ".install-metadata.json").write_text(json.dumps({"sample": record} if record else {}))
    assert installed_source_fields(target) == expected
