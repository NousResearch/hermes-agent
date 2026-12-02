"""Engine selection, fallback, and the sensitive-text guarantee: Edge is never touched."""

from pathlib import Path

import pytest

from tts_hub.engines import (
    GenerationResult,
    generate_speech,
    resolve_engine_chain,
    silent_wav_bytes,
)
from tts_hub.config import load_config, profile_config


def fake_engine_map(ok="aivis"):
    calls = {"edge": 0, "aivis": 0}

    def make(name):
        def generate(req, cfg):
            calls[name] += 1
            if name != ok:
                raise RuntimeError(f"{name} forced failure")
            out = Path(req.out_path)
            out.write_bytes(b"fake audio")
            return out

        return generate

    return {"edge": make("edge"), "aivis": make("aivis")}, calls


def request(tmp_path, text="テストです。"):
    from tts_hub.engines import SpeechRequest

    return SpeechRequest(
        text=text,
        profile="default",
        engine="edge",
        voice="ja-JP-NanamiNeural",
        style="",
        speed=1.0,
        pitch=0.0,
        volume=1.0,
        out_path=str(tmp_path / "out.mp3"),
        fmt="mp3",
    )


class TestEngineChain:
    def test_normal_chain_is_edge_then_aivis(self, hub_home):
        cfg = load_config()
        assert resolve_engine_chain(
            profile_config(cfg, "default"), cfg.global_, sensitive=False
        ) == ("edge", "aivis")

    def test_sensitive_chain_is_aivis_only(self, hub_home):
        cfg = load_config()
        assert resolve_engine_chain(
            profile_config(cfg, "default"), cfg.global_, sensitive=True
        ) == ("aivis",)

    def test_always_local_profile_chain_is_aivis_only(self, hub_home):
        from tts_hub.config import save_profile

        save_profile(load_config(), "paranoid", always_local=True)
        cfg = load_config()
        chain = resolve_engine_chain(
            profile_config(cfg, "paranoid"), cfg.global_, sensitive=False
        )
        assert chain == ("aivis",)


class TestFallback:
    def test_edge_failure_falls_back_to_aivis(self, hub_home, tmp_path):
        cfg = load_config()
        engine_map, calls = fake_engine_map(ok="aivis")
        result = generate_speech(
            "テストです。",
            profile_config(cfg, "default"),
            cfg.global_,
            out_path=str(tmp_path / "out.mp3"),
            engine_map=engine_map,
        )
        assert result.engine_used == "aivis"
        assert calls["edge"] == 1 and calls["aivis"] == 1
        assert Path(result.path).read_bytes() == b"fake audio"

    def test_sensitive_never_calls_edge_even_when_aivis_fails(self, hub_home, tmp_path):
        cfg = load_config()
        engine_map, calls = fake_engine_map(ok=None)  # both fail
        result = generate_speech(
            "パスワードは op://x/y/z です",
            profile_config(cfg, "default"),
            cfg.global_,
            out_path=str(tmp_path / "out.mp3"),
            sensitive=True,
            engine_map=engine_map,
        )
        assert calls["edge"] == 0, "Edge must see ZERO attempts for sensitive text"
        assert result.engine_used is None
        assert Path(result.path).exists()  # silent wav, no exception

    def test_both_fail_returns_silent_without_raising(self, hub_home, tmp_path):
        cfg = load_config()
        engine_map, _ = fake_engine_map(ok=None)
        result = generate_speech(
            "普通の文です。",
            profile_config(cfg, "default"),
            cfg.global_,
            out_path=str(tmp_path / "out.mp3"),
            engine_map=engine_map,
        )
        assert result.engine_used is None
        wav = Path(result.path).read_bytes()
        assert wav[:4] == b"RIFF"

    def test_no_engines_configured_still_quiet(self, hub_home, tmp_path):
        cfg = load_config()
        result = generate_speech(
            "文です。",
            profile_config(cfg, "default"),
            cfg.global_,
            out_path=str(tmp_path / "out.mp3"),
            engine_map={},
        )
        assert result.engine_used is None


class TestSilentWav:
    def test_header_and_size(self):
        wav = silent_wav_bytes()
        assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
        assert len(wav) > 44
