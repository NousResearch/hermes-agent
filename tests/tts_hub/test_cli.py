"""CLI contract: generate subcommand (the Hermes command-provider wiring) and mode/set."""

import json
import sys
from pathlib import Path

import pytest

from tts_hub import cli


@pytest.fixture
def input_text(hub_home, sample_text):
    hub_home.mkdir(parents=True, exist_ok=True)
    p = hub_home / "input.txt"
    p.write_text(sample_text, encoding="utf-8")
    return p


def run_cli(*args):
    return cli.main(list(args))


class TestGenerate:
    def test_writes_audio_and_succeeds(self, hub_home, input_text, monkeypatch):
        out = hub_home / "out.mp3"
        called = {}

        def fake_edge(req, cfg):
            called["text"] = req.text
            called["voice"] = req.voice
            Path(req.out_path).write_bytes(b"mp3data")
            return Path(req.out_path)

        monkeypatch.setattr(
            cli, "_engine_map_override", {"edge": fake_edge, "aivis": None}
        )
        rc = run_cli(
            "generate",
            "--profile",
            "default",
            "--input",
            str(input_text),
            "--output",
            str(out),
            "--format",
            "mp3",
        )
        assert rc == 0
        assert out.read_bytes() == b"mp3data"
        assert called["voice"] == "ja-JP-NanamiNeural"

    def test_mode_off_writes_silence_without_engine(
        self, hub_home, input_text, monkeypatch
    ):
        from tts_hub.config import save_profile, load_config

        save_profile(load_config(), "default", mode="OFF")
        out = hub_home / "out.mp3"

        def boom(req, cfg):
            raise AssertionError("no engine may run in OFF mode")

        monkeypatch.setattr(cli, "_engine_map_override", {"edge": boom, "aivis": boom})
        rc = run_cli(
            "generate",
            "--profile",
            "default",
            "--input",
            str(input_text),
            "--output",
            str(out),
            "--format",
            "mp3",
        )
        assert rc == 0
        assert out.read_bytes()[:4] == b"RIFF"

    def test_sensitive_input_uses_local_engine_only(self, hub_home, monkeypatch):
        hub_home.mkdir(parents=True, exist_ok=True)
        inp = hub_home / "in.txt"
        inp.write_text("パスワードは op://Personal/x/y です", encoding="utf-8")
        out = hub_home / "out.mp3"

        def edge_boom(req, cfg):
            raise AssertionError("Edge must not be called for sensitive text")

        def fake_aivis(req, cfg):
            Path(req.out_path).write_bytes(b"wavdata")
            return Path(req.out_path)

        monkeypatch.setattr(
            cli, "_engine_map_override", {"edge": edge_boom, "aivis": fake_aivis}
        )
        rc = run_cli(
            "generate",
            "--profile",
            "default",
            "--input",
            str(inp),
            "--output",
            str(out),
            "--format",
            "mp3",
        )
        assert rc == 0
        assert out.read_bytes() == b"wavdata"

    def test_unregistered_profile_falls_to_default_voice(self, hub_home, monkeypatch):
        hub_home.mkdir(parents=True, exist_ok=True)
        inp = hub_home / "in.txt"
        inp.write_text("こんにちは。", encoding="utf-8")
        out = hub_home / "out.mp3"
        seen = {}

        def fake_edge(req, cfg):
            seen["voice"] = req.voice
            Path(req.out_path).write_bytes(b"m")
            return Path(req.out_path)

        monkeypatch.setattr(
            cli, "_engine_map_override", {"edge": fake_edge, "aivis": None}
        )
        rc = run_cli(
            "generate",
            "--profile",
            "unheard-of-bot",
            "--input",
            str(inp),
            "--output",
            str(out),
            "--format",
            "mp3",
        )
        assert rc == 0
        assert seen["voice"] == "ja-JP-NanamiNeural"


class TestModeSetCommands:
    def test_mode_get_default(self, hub_home, capsys):
        rc = run_cli("mode", "--profile", "default")
        assert rc == 0
        assert "MANUAL" in capsys.readouterr().out

    def test_mode_set_and_persist(self, hub_home, capsys):
        rc = run_cli("mode", "--profile", "manga-name-director", "AUTO")
        assert rc == 0
        rc = run_cli("mode", "--profile", "manga-name-director")
        assert "AUTO" in capsys.readouterr().out
        data = json.loads((hub_home / "config.json").read_text(encoding="utf-8"))
        assert data["profiles"]["manga-name-director"]["mode"] == "AUTO"

    def test_set_voice(self, hub_home, capsys):
        rc = run_cli("set", "profile:manga-name-director:voice", "ja-JP-KeitaNeural")
        assert rc == 0
        capsys.readouterr()  # drop the set confirmation line
        rc = run_cli("status", "--json")
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert (
            payload["profiles"]["manga-name-director"]["voice"] == "ja-JP-KeitaNeural"
        )
