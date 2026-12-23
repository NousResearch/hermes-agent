"""stock-persona and dotenv-start on hand-built homes. Expectations come from the tagged code.

SOUL.md: v2026.8.3 hermes_cli/config.py:822-857 and default_soul.py:3-76; v2026.8.31
hermes_cli/default_soul.py:10-112; v2026.9.21 hermes_cli/config.py:565-608; v0.21.6 :531-562.
.env: v2026.8.3 hermes_cli/env_loader.py:355-459; v1.0.2 hermes_cli/env_loader.py:800-867.
"""

import codecs
import stat
from pathlib import Path

import harness
import pytest
from home_common import apply, crash_after_intent, machine

from hermes_upgrade import RELEASES
from hermes_upgrade.lib.writers import WINDOWS

DIRS = ("cron", "sessions", "logs", "logs/curator", "memories", "pairing", "hooks", "image_cache",
        "audio_cache", "skills")
# Independent fixtures, typed from the tagged sources (not read from the tool's literal tables).
SCAFFOLD = (
    "# Hermes Agent Persona\n\n<!--\nThis file defines the agent's personality and tone.\n"
    "The agent will embody whatever you write here.\n"
    "Edit this to customize how Hermes communicates with you.\n\n"
    "This file is loaded fresh each message -- no restart needed.\n"
    "Delete the contents (or this file) to use the default personality.\n-->"
)
OLD_DEFAULT_HEAD = "You are Hermes Agent, an intelligent AI assistant created by Nous Research."
NEW_DEFAULT_HEAD = "You are Hermes Agent, built by Nous Research. Be direct:"


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def home(tmp_path: Path, *, dirs=DIRS) -> Path:
    root = tmp_path / "home"
    root.mkdir(mode=0o700, parents=True)
    for rel in dirs:
        (root / rel).mkdir(parents=True, mode=0o700)
    return root


def soul(root: Path) -> str:
    return (root / "SOUL.md").read_bytes().decode()


@pytest.mark.parametrize("target", RELEASES[1:])
def test_missing_soul_is_seeded_with_the_target_default(tmp_path, target):
    root = home(tmp_path)
    assert apply(root, target, "stock-persona")[0] == [False]
    head = NEW_DEFAULT_HEAD if RELEASES.index(target) >= RELEASES.index("0.21.0") else OLD_DEFAULT_HEAD
    assert soul(root).startswith(head) and not soul(root).endswith("\n")
    assert mode(root / "SOUL.md") == 0o600
    assert apply(root, target, "stock-persona")[0] == [True]


CRLF_BOM = "\ufeff" + SCAFFOLD.replace("\n", "\r\n") + "\r\n\r\n"


@pytest.mark.parametrize("text", [SCAFFOLD, CRLF_BOM, "  " + SCAFFOLD])
@pytest.mark.parametrize("target", ["0.20.1", "0.21.0", "1.0.2"])
def test_comment_scaffold_is_replaced(tmp_path, text, target):
    root = home(tmp_path)
    (root / "SOUL.md").write_bytes(text.encode())
    (root / "SOUL.md").chmod(0o644)
    apply(root, target, "stock-persona")
    assert not soul(root).startswith("# Hermes Agent Persona")
    assert mode(root / "SOUL.md") == 0o600


@pytest.mark.parametrize("target", ["0.20.1", "0.21.0", "1.0.2"])
def test_one_added_character_keeps_the_persona(tmp_path, target):
    root = home(tmp_path)
    (root / "SOUL.md").write_text(SCAFFOLD + "x")
    (root / "SOUL.md").chmod(0o644)
    assert apply(root, target, "stock-persona")[0] == [True]
    assert soul(root) == SCAFFOLD + "x" and mode(root / "SOUL.md") == 0o644


def test_previous_default_is_replaced_from_0_21_0_only(tmp_path):
    root = home(tmp_path)
    apply(root, "0.20.6", "stock-persona")
    seeded = soul(root)
    assert seeded.startswith(OLD_DEFAULT_HEAD)
    assert apply(root, "0.20.6", "stock-persona")[0] == [True]
    apply(root, "0.21.0", "stock-persona")
    assert soul(root).startswith(NEW_DEFAULT_HEAD)


def test_ascii_dash_installer_variant_is_replaced(tmp_path):
    root = home(tmp_path)
    apply(root, "1.0.2", "stock-persona")
    current = soul(root)
    assert "\u2014" in current
    (root / "SOUL.md").write_text(current.replace("\u2014", "--"))
    apply(root, "1.0.2", "stock-persona")
    assert soul(root) == current
    (root / "SOUL.md").write_text(current.replace("\u2014", "--"))
    assert apply(root, "0.20.6", "stock-persona")[0] == [True]  # not a stock text before 0.21.0


def test_undecodable_or_directory_persona_is_left(tmp_path):
    root = home(tmp_path)
    (root / "SOUL.md").write_bytes(b"\xff" + SCAFFOLD.encode())
    assert apply(root, "1.0.2", "stock-persona")[0] == [True]
    (root / "SOUL.md").unlink()
    (root / "SOUL.md").mkdir()
    assert apply(root, "1.0.2", "stock-persona")[0] == [True]


@pytest.mark.parametrize("target", ["0.20.1", "0.21.3", "1.0.2"])
def test_container_or_managed_creation_keeps_the_process_mode(tmp_path, target):
    root = home(tmp_path)
    apply(root, target, "stock-persona", machine(hosts={"docker-marker": b""}))
    assert mode(root / "SOUL.md") == 0o644  # created 0666 & ~022, no _secure_file chmod
    other = home(tmp_path / "managed")
    apply(other, target, "stock-persona", machine(env={"HERMES_MANAGED": "true"}))
    assert mode(other / "SOUL.md") == 0o660  # inside umask(0o007), _secure_file skipped


def test_managed_home_without_provisioned_dirs_is_not_seeded(tmp_path):
    root = home(tmp_path, dirs=("cron", "sessions", "memories"))
    assert apply(root, "1.0.2", "stock-persona", machine(env={"HERMES_MANAGED": "1"}))[0] == [True]
    assert not (root / "SOUL.md").exists()


def test_failed_walk_does_not_seed(tmp_path):
    root = home(tmp_path, dirs=())
    (root / "cron").write_text("x")
    assert apply(root, "1.0.2", "stock-persona")[0] == [True]
    assert not (root / "SOUL.md").exists()


def test_linked_scaffold_is_replaced_through_the_link(tmp_path):
    root = home(tmp_path)
    (root / "personas").mkdir()
    (root / "personas" / "main.md").write_text(SCAFFOLD)
    (root / "SOUL.md").symlink_to("personas/main.md")
    apply(root, "1.0.2", "stock-persona")
    assert (root / "SOUL.md").is_symlink()
    assert (root / "personas" / "main.md").read_text().startswith(NEW_DEFAULT_HEAD)


def test_dangling_link_is_reported_not_replaced(tmp_path):
    root = home(tmp_path)
    (root / "SOUL.md").symlink_to("nowhere/SOUL.md")
    _, owed = apply(root, "1.0.2", "stock-persona", owed_ok=True)
    assert (root / "SOUL.md").is_symlink() and not (root / "nowhere").exists()
    assert [o.kind for o in owed] == ["damaged"]


def test_windows_writes_crlf_free_default_without_mode(tmp_path):
    root = home(tmp_path)
    apply(root, "1.0.2", "stock-persona", machine(platform=WINDOWS, family="win32"))
    assert soul(root).startswith(NEW_DEFAULT_HEAD) and "\r" not in soul(root)  # the text has no newline


def test_soul_crash_after_commit_intent(tmp_path):
    root = home(tmp_path)
    crash_after_intent(root, "0.21.0", "stock-persona")
    assert soul(root).startswith(NEW_DEFAULT_HEAD) and mode(root / "SOUL.md") == 0o600


# ---- dotenv-start --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        (codecs.BOM_UTF16_LE + "A=PLACEHOLDER\r\n".encode("utf-16-le"), b"A=PLACEHOLDER\n"),
        (codecs.BOM_UTF16_BE + "A=1\rB=2".encode("utf-16-be"), b"A=1\nB=2\n"),
        (b"A=\x00X", b"A=X\n"),
        (b"  A=1  \n# keep  \n\n", b"A=1\n# keep  \n\n"),
        (b"\xef\xbb\xbfA=1\r\n  B=2\n", b"A=1\nB=2\n"),
    ],
)
@pytest.mark.parametrize("target", ["0.20.1", "0.22.2", "1.0.2"])
def test_dotenv_is_repaired(tmp_path, raw, expected, target):
    root = home(tmp_path, dirs=())
    (root / ".env").write_bytes(raw)
    (root / ".env").chmod(0o644)
    assert apply(root, target, "dotenv-start")[0] == [False]
    assert (root / ".env").read_bytes() == expected and mode(root / ".env") == 0o600
    assert apply(root, target, "dotenv-start")[0] == [True]


@pytest.mark.parametrize(
    "raw",
    [
        codecs.BOM_UTF32_LE + "A=1\n".encode("utf-32-le"),
        codecs.BOM_UTF16_LE + b"A",  # truncated UTF-16
        b"\xffA=1\n",  # leading replacement character
        b"\xef\xbb\xbfA=1\n",  # a UTF-8 BOM alone is no change
        b"A=1\r\nB=2\r\n",  # universal newlines read the same lines
        b"",
    ],
)
def test_dotenv_left_as_it_is(tmp_path, raw):
    root = home(tmp_path, dirs=())
    (root / ".env").write_bytes(raw)
    (root / ".env").chmod(0o644)
    assert apply(root, "1.0.2", "dotenv-start")[0] == [True]
    assert (root / ".env").read_bytes() == raw and mode(root / ".env") == 0o644


def test_dotenv_windows_newlines(tmp_path):
    root = home(tmp_path, dirs=())
    (root / ".env").write_bytes(b"A=\x00X\n")
    apply(root, "1.0.2", "dotenv-start", machine(platform=WINDOWS, family="win32"))
    assert (root / ".env").read_bytes() == b"A=X\r\n"


def test_linked_profile_dotenv_rewrites_the_real_file_once(tmp_path):
    root = home(tmp_path, dirs=())
    (root / ".env").write_bytes(b" A=1\n")
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("model: x\n")
    (profile / ".env").symlink_to("../../.env")
    apply(root, "1.0.2", "dotenv-start")
    assert (profile / ".env").is_symlink()
    assert (root / ".env").read_bytes() == b"A=1\n"


def test_dotenv_crash_after_commit_intent(tmp_path):
    root = home(tmp_path, dirs=())
    (root / ".env").write_bytes(b"A=\x00X")
    crash_after_intent(root, "1.0.2", "dotenv-start")
    assert (root / ".env").read_bytes() == b"A=X\n"


@pytest.mark.parametrize("pass_id", ["stock-persona", "dotenv-start"])
def test_later_stage_is_left_alone(tmp_path, pass_id):
    root = harness.stage("fresh-1.0.2", "1.0.2", tmp_path)
    def files():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode) for p in root.rglob("*")
                if p.is_file() and ".upgrade" not in p.parts}

    before = files()
    for target in ("0.20.1", "0.21.0", "1.0.2"):
        assert set(apply(root, target, pass_id)[0]) == {True}
    assert files() == before
