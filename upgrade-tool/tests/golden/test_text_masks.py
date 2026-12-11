"""Exercise only the additional fields measured in the Round 3 replays."""

import json

import pytest
from harness import assert_matches, compare, stage

SEED = "0.20.0"


@pytest.mark.parametrize("name", [SEED, "fresh-0.20.0"])
def test_install_only_on_creation(tmp_path, name):
    for target in ("0.20.4", "0.20.5"):
        home = stage(name, target, tmp_path / target)
        path = home / "install_id"
        path.write_bytes(b"a" * 32 + b"\n")
        data = ["install_id"]
        assert bool(compare(home, name, target, data=data)) == (target == "0.20.5")
        path.write_bytes(b"a" * 32)
        assert compare(home, name, target, data=data)


@pytest.mark.parametrize("folder", ["", "profiles/fixture"])
def test_auth_save(tmp_path, folder):
    for target in ("0.23.2", "0.23.3"):
        home = stage(SEED, target, tmp_path / target)
        path = home / folder / "auth.json"
        raw = path.read_bytes()
        changed = raw.replace(json.loads(raw)["updated_at"].encode(), b"different")
        path.write_bytes(changed)
        data = ["auth.json"]
        assert bool(compare(home, SEED, target, data=data)) == (target == "0.23.3")
        path.write_bytes(changed.replace(b"fixture.invalid", b"other.invalid"))
        diff = "\n".join(compare(home, SEED, target, data=data))
        assert "other.invalid" in diff and "different" not in diff


@pytest.mark.parametrize("folder", ["", "profiles/fixture"])
def test_skill_stat(tmp_path, folder):
    target = "0.21.4"
    home = stage(SEED, target, tmp_path)
    path = home / folder / ".skills_prompt_snapshot.json"
    raw = path.read_bytes()
    signature = json.loads(raw)["manifest"]["fixture/SKILL.md"]
    for i in (2, 3):
        raw = raw.replace(str(signature[i]).encode(), b"12345")
    path.write_bytes(raw)
    data = [path.name]
    assert_matches(home, SEED, target, data=data)
    path.write_bytes(raw.replace(str(signature[0]).encode(), b"98765"))
    diff = "\n".join(compare(home, SEED, target, data=data))
    assert "98765" in diff and "12345" not in diff


@pytest.mark.parametrize(
    "seed,folder,allowed",
    [
        (SEED, "", True),
        (SEED, "profiles/fixture", True),
        ("0.21.2", "", False),
        ("0.21.2", "profiles/fixture", True),
    ],
)
def test_middle_save_collision(tmp_path, seed, folder, allowed):
    target = "0.21.3"
    home = stage(seed, target, tmp_path)
    data = ["backups/config/*"]
    first, middle, _ = sorted((home / folder / "backups/config").glob("config.yaml.good.*"))
    middle.unlink()
    assert bool(compare(home, seed, target, data=data)) != allowed
    first.write_bytes(b"corrupt")
    assert "corrupt" in "\n".join(compare(home, seed, target, data=data))
