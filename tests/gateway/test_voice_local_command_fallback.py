"""Voice recovery runs the user's ``HERMES_LOCAL_STT_COMMAND`` before faster-whisper.

Installing faster-whisper used to make the gateway ignore that command when the configured
provider failed. The command here is a real subprocess; only Groq and faster-whisper are faked.
"""

import shlex
import sys
import wave

import pytest

from agent.secret_scope import reset_secret_scope, set_multiplex_active, set_secret_scope
from gateway.run_inbound_transcription import transcribe_one_clip
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from speech.transcription import transcriber


@pytest.fixture
def voice(tmp_path, monkeypatch):
    """``configure(provider, body)`` writes config.yaml and returns a command whose script runs *body*."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    clip = tmp_path / "voice.wav"
    with wave.open(str(clip), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(b"\0\0" * 16000)

    cloud_calls = []

    def whisper(*_args, **_kwargs):
        return {"success": True, "transcript": "from whisper", "provider": "local"}

    def cloud(*_args, **_kwargs):
        cloud_calls.append(1)
        return {"success": False, "transcript": "", "error": "provider is down"}

    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(transcriber, "_transcribe_local", whisper)
    monkeypatch.setattr(transcriber, "_HAS_OPENAI", True)
    monkeypatch.setattr(transcriber, "_nous_stt_ready", lambda: False)
    monkeypatch.setattr(transcriber, "_transcribe_groq", cloud)
    monkeypatch.setattr(transcriber, "_transcribe_openai", cloud)

    def configure(provider, body, name="command"):
        config = f"stt:\n  provider: {provider}\n" if provider else "{}\n"
        (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
        script, runs = tmp_path / f"{name}.py", tmp_path / f"{name}.runs"
        script.write_text(
            "import pathlib, sys\n"
            f"open({str(runs)!r}, 'a').write('x')\n"
            "out = pathlib.Path(sys.argv[2]) / 'transcript.txt'\n" + body, encoding="utf-8")
        command = shlex.join([sys.executable, str(script)]) + " {input_path} {output_dir}"
        return command, lambda: len(runs.read_text()) if runs.exists() else 0

    return clip, configure, cloud_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "body", "transcript", "command_runs"),
    [
        ("groq", "out.write_text('from command')", "from command", 1),
        ("groq", "sys.exit(3)", "from whisper", 1),
        ("groq", "out.write_text('  ')", "from whisper", 1),
        ("local_command", "sys.exit(3)", "from whisper", 1),  # the failed pick is not run again
        ("local", "out.write_text('from command')", "from whisper", 0),
        (None, "out.write_text('from command')", "from whisper", 0),  # unset runs Local Whisper
    ],
)
async def test_recovery_order(voice, monkeypatch, provider, body, transcript, command_runs):
    clip, configure, cloud_calls = voice
    command, runs = configure(provider, body)
    monkeypatch.setenv("HERMES_LOCAL_STT_COMMAND", command)
    if provider in ("local", None):  # the pick fails once, then recovery stays on faster-whisper
        whisper, results = transcriber._transcribe_local, [{"success": False, "error": "busy"}]
        monkeypatch.setattr(transcriber, "_transcribe_local",
                            lambda *a, **k: results.pop() if results else whisper(*a, **k))

    assert (await transcribe_one_clip(str(clip)))[0] == transcript
    assert runs() == command_runs
    assert len(cloud_calls) == (provider == "groq")


@pytest.mark.asyncio
async def test_unset_provider_that_ran_nous_recovers_with_the_command(voice, monkeypatch):
    clip, configure, cloud_calls = voice
    command, _runs = configure(None, "out.write_text('from command')")
    monkeypatch.setenv("HERMES_LOCAL_STT_COMMAND", command)
    monkeypatch.setattr(transcriber, "_nous_stt_ready", lambda: True)

    assert (await transcribe_one_clip(str(clip)))[0] == "from command"
    assert len(cloud_calls) == 1


def test_command_read_outside_any_profile_counts_as_unset(voice, monkeypatch):
    clip, configure, _cloud_calls = voice
    command, runs = configure("groq", "out.write_text('from command')")
    monkeypatch.setenv("HERMES_LOCAL_STT_COMMAND", command)
    set_multiplex_active(True)
    try:
        result = transcriber.transcribe_audio_local_fallback(str(clip), prefer_command=True)
    finally:
        set_multiplex_active(False)

    assert result["transcript"] == "from whisper"
    assert runs() == 0


@pytest.mark.asyncio
async def test_discovered_whisper_cli_does_not_outrank_faster_whisper(voice, monkeypatch):
    clip, configure, _cloud_calls = voice
    configure("groq", "")
    monkeypatch.delenv("HERMES_LOCAL_STT_COMMAND", raising=False)
    monkeypatch.setattr("speech.transcription.local._find_whisper_binary", lambda: "/usr/bin/whisper")
    ran = []
    monkeypatch.setattr(transcriber, "_transcribe_local_command", lambda *a, **k: ran.append(a))

    assert (await transcribe_one_clip(str(clip)))[0] == "from whisper"
    assert ran == []


@pytest.mark.asyncio
async def test_a_refused_file_reaches_no_local_backend(voice, monkeypatch):
    clip, configure, _cloud_calls = voice
    command, runs = configure("groq", "out.write_text('from command')")
    monkeypatch.setenv("HERMES_LOCAL_STT_COMMAND", command)
    refusal = {"success": False, "transcript": "", "error": "protected file"}
    monkeypatch.setattr(transcriber, "_read_block_error", lambda _path: refusal)

    assert (await transcribe_one_clip(str(clip)))[0] is None
    assert runs() == 0


def test_other_callers_keep_faster_whisper_first(voice, monkeypatch):
    """Plugins are promised that ``transcribe_local`` never uploads; the command may."""
    clip, configure, _cloud_calls = voice
    command, runs = configure("groq", "out.write_text('from command')")
    monkeypatch.setenv("HERMES_LOCAL_STT_COMMAND", command)

    assert transcriber.transcribe_audio_local_fallback(str(clip))["transcript"] == "from whisper"
    assert runs() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("routed_has_command", [True, False])
async def test_routed_profile_never_runs_the_launch_profiles_command(
    voice, monkeypatch, tmp_path, routed_has_command
):
    clip, configure, _cloud_calls = voice
    launch, launch_runs = configure("groq", "out.write_text('launch')", "launch")
    routed, routed_runs = configure("groq", "out.write_text('routed')", "routed")
    monkeypatch.setenv("HERMES_LOCAL_STT_COMMAND", launch)
    home = tmp_path / "routed_home"
    home.mkdir()
    (home / "config.yaml").write_text("stt:\n  provider: groq\n", encoding="utf-8")
    secrets = {"GROQ_API_KEY": "routed-key"}
    if routed_has_command:
        secrets["HERMES_LOCAL_STT_COMMAND"] = routed

    set_multiplex_active(True)
    home_token = set_hermes_home_override(str(home))
    secret_token = set_secret_scope(secrets, profile_home=str(home))
    try:
        transcript, _note = await transcribe_one_clip(str(clip))
    finally:
        reset_secret_scope(secret_token)
        reset_hermes_home_override(home_token)
        set_multiplex_active(False)

    assert transcript == ("routed" if routed_has_command else "from whisper")
    assert (launch_runs(), routed_runs()) == (0, int(routed_has_command))
