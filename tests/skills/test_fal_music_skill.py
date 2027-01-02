"""Invariants for optional-skills/creative/fal-music/scripts/fal_music.py."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "optional-skills" / "creative" / "fal-music" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import fal_music

# Keys each endpoint's fal OpenAPI schema declares (captured 2026-09-14). A payload key
# outside this set would be forwarded to an endpoint that never declared it.
DECLARED = {
    "elevenlabs-music": {"prompt", "music_length_ms", "force_instrumental", "output_format", "composition_plan", "seed"},
    "minimax-music-3": {"prompt", "lyrics", "duration", "seed", "num_inference_steps", "guidance_scale"},
    "minimax-music-2.6": {"prompt", "lyrics", "is_instrumental", "audio_setting", "lyrics_optimizer"},
    "lyria3": {"prompt", "negative_prompt", "image_url"},
    "lyria3-pro": {"prompt", "negative_prompt", "image_url"},
    "lyria3.5": {"prompt", "negative_prompt", "image_url"},
    # Mureka entries captured 2026-10-31.
    "mureka-9.6": {"prompt", "lyrics", "duration", "vocal_id", "reference_id", "melody_id", "styles", "gender",
                   "enable_safety_checker", "output_format", "num_outputs"},  # captured 2026-12-31
    "mureka-9.5": {"prompt", "lyrics", "duration", "vocal_id", "reference_id", "melody_id", "styles", "gender",
                   "enable_safety_checker"},
    "mureka-9": {"prompt", "lyrics", "vocal_id", "reference_id", "melody_id", "styles", "gender",
                 "enable_safety_checker"},
    "mureka-9-instrumental": {"prompt", "instrumental_id", "enable_safety_checker"},
    "stable-audio-3": {"prompt", "duration", "seed", "negative_prompt", "output_format", "num_inference_steps",
                       "enable_prompt_expansion", "enable_safety_checker", "guidance_scale", "bitrate", "sync_mode"},
    "ace-step": {"tags", "lyrics", "duration", "seed", "guidance_scale", "minimum_guidance_scale", "scheduler",
                 "number_of_steps", "guidance_type", "lyric_guidance_scale", "guidance_interval", "tag_guidance_scale",
                 "guidance_interval_decay", "granularity_scale"},
    # Seed Audio 1.5 captured 2026-11-30.
    "seed-audio": {"prompt", "audio_urls", "image_url", "output_format", "sample_rate", "speed", "volume", "pitch",
                   "enable_safety_checker"},
    # SFX v3 captured 2026-11-02 (same keys as v2, max 30 s).
    "elevenlabs-sfx": {"text", "duration_seconds", "loop", "prompt_influence", "output_format"},
    "elevenlabs-sfx-v2": {"text", "duration_seconds", "loop", "prompt_influence", "output_format"},
}


@pytest.mark.parametrize("model", sorted(fal_music.MODELS))
def test_dry_run_payload_only_uses_declared_keys(model, capsys):
    # Every generic knob set at once: undeclared ones must be dropped, never forwarded.
    fal_music.main(["--model", model, "--prompt", "lofi, chill", "--lyrics", "[verse]\nhi", "--duration", "999",
                    "--seed", "7", "--negative-prompt", "harsh", "--instrumental", "--loop", "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    assert out["endpoint"] == fal_music.MODELS[model]["endpoint"]
    assert set(out["payload"]) <= DECLARED[model], f"{model} leaks undeclared keys"
    rng = fal_music.MODELS[model]["duration"]
    for key in ("duration", "duration_seconds", "music_length_ms"):
        if key in out["payload"]:
            value = out["payload"][key] / (1000 if key == "music_length_ms" else 1)
            assert rng and rng[0] <= value <= rng[1], f"{model} duration {value} outside {rng}"


def test_lyrics_required_models_default_to_instrumental_marker(capsys):
    fal_music.main(["--model", "minimax-music-3", "--prompt", "synthpop", "--dry-run"])
    assert json.loads(capsys.readouterr().out)["payload"]["lyrics"] == "[inst]"


# Generic CLI knob -> payload keys that carry it. A knob whose key an endpoint declares must be wired.
KNOB_KEYS = {"--seed": {"seed"}, "--negative-prompt": {"negative_prompt"}, "--loop": {"loop"},
             "--instrumental": {"force_instrumental", "is_instrumental"}}
NOT_WIRED = {("lyria3.5", "--negative-prompt")}  # declared but documented as unsupported


@pytest.mark.parametrize("model", sorted(fal_music.MODELS))
def test_declared_generic_knobs_are_wired(model, capsys):
    fal_music.main(["--model", model, "--prompt", "lofi", "--seed", "7", "--negative-prompt", "harsh",
                    "--instrumental", "--loop", "--dry-run"])
    payload = json.loads(capsys.readouterr().out)["payload"]
    for knob, keys in KNOB_KEYS.items():
        if keys & DECLARED[model] and (model, knob) not in NOT_WIRED:
            assert keys & set(payload), f"{model} declares {sorted(keys & DECLARED[model])} but {knob} is not wired"


@pytest.fixture
def fal(monkeypatch, tmp_path):
    """A stand-in fal client whose finished audio is served by a local server that can cut the transfer short."""
    state = SimpleNamespace(keys=[], cut=False)

    class Audio(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000" if state.cut else "5")
            self.end_headers()
            self.wfile.write(b"audio")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Audio)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}/a.mp3"

    def client(key):
        def subscribe(endpoint, *, on_enqueue, **kwargs):
            state.keys.append(key)
            on_enqueue("req-1")
            return {"audio": {"url": state.url}, "seed": 7}
        return SimpleNamespace(subscribe=subscribe)

    monkeypatch.setitem(sys.modules, "fal_client", SimpleNamespace(SyncClient=client))
    monkeypatch.setenv("FAL_MUSIC_KEY", "music-key")
    monkeypatch.chdir(tmp_path)
    yield state
    server.shutdown()
    server.server_close()


def test_every_unnamed_take_is_kept_and_a_paid_job_can_be_found_again(fal, capsys, tmp_path):
    outputs = []
    for _ in range(2):
        fal_music.main(["--prompt", "lofi"])
        out, err = capsys.readouterr()
        outputs.append(json.loads(out)["output"])
        assert "req-1" in err and fal.url in err
    assert len(set(outputs)) == 2 and all(Path(p).read_bytes() == b"audio" for p in outputs)
    assert fal.keys == ["music-key"] * 2


def test_a_cut_off_download_names_the_url_and_keeps_the_old_file(fal, tmp_path):
    fal.cut = True
    target = tmp_path / "takes" / "song.mp3"
    target.parent.mkdir()
    target.write_bytes(b"earlier take")
    with pytest.raises(SystemExit, match=fal.url):
        fal_music.main(["--prompt", "lofi", "-o", str(target)])
    assert [p.name for p in target.parent.iterdir()] == ["song.mp3"] and target.read_bytes() == b"earlier take"


def test_an_unusable_output_path_is_refused_before_billing(fal, tmp_path):
    with pytest.raises(SystemExit, match="directory"):
        fal_music.main(["--prompt", "lofi", "-o", str(tmp_path)])
    assert fal.keys == []


def test_the_declared_key_is_one_hermes_passes_to_the_terminal():
    from agent.skill_utils import parse_frontmatter
    from terminal_backends.env_passthrough import register_env_passthrough
    frontmatter, _ = parse_frontmatter((SCRIPTS_DIR.parent / "SKILL.md").read_text(encoding="utf-8"))
    name = frontmatter["required_environment_variables"][0]["name"]
    assert register_env_passthrough([name]) == []  # the names it refused
