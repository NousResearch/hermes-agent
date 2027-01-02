"""prepare-context: the trusted stamp, made outside the PR tree and staged without following links.

The PR tree is played by a directory under tmp_path; a file "outside" it stands for a runner
file a symlink could point at. The stamp script is replaced by a recording runner, except in
the one case that runs the trusted script for real.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from scripts.ci.docker_preview import stamp

HEAD = "1a2b3c4" + "d" * 33
TRUSTED_BYTES = b'{"commit": "trusted"}\n'
REPO_ROOT = Path(__file__).resolve().parents[3]


class Runner:
    def __init__(self):
        self.calls: list[tuple[list[str], Path]] = []

    def __call__(self, argv, cwd):
        self.calls.append((list(argv), Path(cwd)))
        output = Path(argv[argv.index("--output") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(TRUSTED_BYTES)


@pytest.fixture
def ctx(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    (source / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    (source / ".dockerignore").write_text(".git\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("runner file\n", encoding="utf-8")
    temp = tmp_path / "runner-temp"
    temp.mkdir()
    env = {"SOURCE_DIR": str(source), "PR": "1234", "HEAD_SHA": HEAD, "BASE": "0.23.3",
           "VERSION": "0.23.3+12.g1a2b3c4", "DISTANCE": "12", "COMMIT_DATE": "1765000000", "VARIANT": "slim",
           "RUNNER_TEMP": str(temp)}
    return {"source": source, "outside": outside, "temp": temp, "env": env, "runner": Runner()}


def run(ctx, **overrides):
    return stamp.main({**ctx["env"], **overrides}, run=ctx["runner"])


def staged(ctx):
    return ctx["source"] / "install-stamp.json"


def test_the_trusted_script_writes_the_stamp_outside_the_tree(ctx):
    assert run(ctx) == 0

    assert len(ctx["runner"].calls) == 1
    [(argv, cwd)] = ctx["runner"].calls
    output = ctx["temp"] / "stamp" / "install-stamp.json"
    assert argv == [sys.executable, str(REPO_ROOT / "scripts" / "write_install_stamp.py"), "--output", str(output),
                    "--distribution", "docker", "--update-mechanism", "external", "--source", "ci",
                    "--commit", HEAD, "--branch", "pr-1234", "--base-version", "0.23.3",
                    "--display-version", "0.23.3+12.g1a2b3c4", "--distance", "12", "--commit-date", "1765000000"]
    assert cwd == REPO_ROOT
    assert staged(ctx).read_bytes() == output.read_bytes() == TRUSTED_BYTES
    assert not staged(ctx).is_symlink()


def test_the_real_stamp_script_accepts_the_arguments(ctx):
    assert stamp.main(ctx["env"]) == 0

    assert staged(ctx).is_file()
    data = json.loads(staged(ctx).read_text(encoding="utf-8"))
    assert (data["commit"], data["branch"], data["distribution"]) == (HEAD, "pr-1234", "docker")


INVALID = [{"PR": "0"}, {"PR": "1234\n"}, {"HEAD_SHA": HEAD[:39]}, {"BASE": "0.23"}, {"BASE": "v0.23.3"},
           {"VERSION": "0.23.3+x"}, {"VERSION": ""}, {"VERSION": "--dirty"}, {"DISTANCE": "-1"}, {"DISTANCE": "1x"},
           {"COMMIT_DATE": ""}, {"COMMIT_DATE": "--dirty"}, {"VARIANT": "arm64"}, {"VARIANT": ""}, {"RUNNER_TEMP": ""},
           {"SOURCE_DIR": ""}]


# base.dev_version_at() abbreviates with `git rev-parse --short=7`: seven is a minimum, and git
# prints more digits when seven are ambiguous (a real head gave 1.0.0+352.gea0a9e0b).
LONGER_ABBREVIATIONS = ["1.0.0+352.gea0a9e0b", "0.23.3+12.g1a2b3c4d5e6f", "0.23.3+12.g" + HEAD]
NOT_AN_ABBREVIATION = ["0.23.3+12.g1a2b3c", "0.23.3+12.g" + HEAD + "d", "0.23.3+12.g1A2B3C4", "0.23.3+12.g1a2b3c4x"]


@pytest.mark.parametrize("version", LONGER_ABBREVIATIONS)
def test_a_display_version_with_a_longer_unique_abbreviation_is_staged(ctx, version):
    assert run(ctx, VERSION=version) == 0
    [(argv, _)] = ctx["runner"].calls
    assert argv[argv.index("--display-version") + 1] == version


@pytest.mark.parametrize("version", NOT_AN_ABBREVIATION)
def test_a_display_version_abbreviation_outside_7_to_40_lowercase_hex_refuses(ctx, version):
    assert run(ctx, VERSION=version) == 1
    assert ctx["runner"].calls == []


@pytest.mark.parametrize("override", INVALID, ids=[f"{k}={v!r}" for o in INVALID for k, v in o.items()])
def test_invalid_inputs_refuse_before_the_script_runs(ctx, override):
    assert run(ctx, **override) == 1
    assert ctx["runner"].calls == []
    assert not staged(ctx).exists()


def make_link(path, target):
    if path.exists() or path.is_symlink():
        path.unlink()
    os.symlink(target, path)


CONTEXT_REFUSALS = {
    "source-symlink": lambda c: c["env"].update(SOURCE_DIR=str(c["source"].parent / "link"))
    or os.symlink(c["source"], c["source"].parent / "link"),
    "source-missing": lambda c: c["env"].update(SOURCE_DIR=str(c["source"].parent / "missing")),
    "source-file": lambda c: c["env"].update(SOURCE_DIR=str(c["outside"])),
    "dockerfile-symlink": lambda c: make_link(c["source"] / "Dockerfile", c["outside"]),
    "dockerfile-missing": lambda c: (c["source"] / "Dockerfile").unlink(),
    "dockerfile-directory": lambda c: ((c["source"] / "Dockerfile").unlink(), (c["source"] / "Dockerfile").mkdir()),
    "dockerfile-too-big": lambda c: (c["source"] / "Dockerfile").write_bytes(b"#" * (1024 * 1024 + 1)),
    "dockerignore-symlink": lambda c: make_link(c["source"] / ".dockerignore", c["outside"]),
    "dockerignore-directory": lambda c: ((c["source"] / ".dockerignore").unlink(), (c["source"] / ".dockerignore").mkdir()),
    "dockerfile-dockerignore-symlink": lambda c: make_link(c["source"] / "Dockerfile.dockerignore", c["outside"]),
    "stamp-directory": lambda c: (c["source"] / "install-stamp.json").mkdir(),
}


@pytest.mark.parametrize("case", sorted(CONTEXT_REFUSALS))
def test_an_unsafe_context_refuses(ctx, case, capsys):
    CONTEXT_REFUSALS[case](ctx)

    assert run(ctx) == 1
    assert ctx["outside"].read_text(encoding="utf-8") == "runner file\n"
    assert [line for line in capsys.readouterr().out.splitlines() if line.startswith("::error ")]
    if case != "stamp-directory":
        assert not staged(ctx).exists()


def test_a_dockerfile_of_exactly_one_mib_is_accepted(ctx):
    (ctx["source"] / "Dockerfile").write_bytes(b"#" * (1024 * 1024))

    assert run(ctx) == 0


def test_no_ignore_files_is_fine(ctx):
    (ctx["source"] / ".dockerignore").unlink()

    assert run(ctx) == 0


@pytest.mark.parametrize("kind", ["symlink-outside", "dangling-symlink", "regular-file", "hardlink-outside"])
def test_an_existing_stamp_entry_is_replaced_by_a_new_regular_file(ctx, kind):
    entry = staged(ctx)
    if kind == "symlink-outside":
        os.symlink(ctx["outside"], entry)
    elif kind == "dangling-symlink":
        os.symlink(ctx["source"].parent / "nowhere", entry)
    elif kind == "hardlink-outside":
        os.link(ctx["outside"], entry)
    else:
        entry.write_bytes(b"PR bytes")

    assert run(ctx) == 0
    assert ctx["outside"].read_text(encoding="utf-8") == "runner file\n"
    assert not entry.is_symlink()
    assert entry.read_bytes() == TRUSTED_BYTES
    assert os.lstat(entry).st_nlink == 1
    assert not (ctx["source"].parent / "nowhere").exists()


def test_stage_stamp_never_writes_through_a_symlinked_directory(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    os.symlink(real, tmp_path / "link")

    with pytest.raises(stamp.ContextRefused):
        stamp.stage_stamp(tmp_path / "link", TRUSTED_BYTES)
    assert list(real.iterdir()) == []
