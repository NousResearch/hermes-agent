"""TinyASR as the default speech-to-text engine: who moves to it, who keeps Whisper, and which language it hears."""

import json
import wave

import pytest

from speech.transcription import tinyasr
from speech.transcription.languages import language_code, needs_whisper


@pytest.mark.parametrize(("stt", "model_after", "whisper"), [
    # Seeded by the installers, or never touched: the old default, so TinyASR now.
    ({"local": {"model": "base"}, "language": "en"}, None, False),
    ({"provider": "local", "local": {"model": "base", "language": ""}}, None, False),
    ({}, None, False),
    # The user's own choices: another Whisper size, another provider, a language TinyASR cannot write.
    ({"local": {"model": "small"}}, "small", True),
    ({"provider": "local", "local": {"model": "large-v3"}}, "large-v3", True),
    ({"provider": "groq", "groq": {"model": "whisper-large-v3"}}, None, False),
    ({"language": "ca", "local": {"model": "base"}}, None, True),
])
def test_an_update_moves_only_the_old_default(tmp_path, monkeypatch, stt, model_after, whisper):
    import hermes_yaml as yaml
    from hermes_cli.config import migrate_config, read_raw_config

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    before = {"_config_version": 66, "stt": stt}
    (home / "config.yaml").write_text(yaml.safe_dump(before), encoding="utf-8")
    # PM asks before the config migrates (what the update installs) and after (every later sync).
    assert needs_whisper(before) is whisper

    migrate_config(interactive=False, quiet=True)

    after = read_raw_config()
    assert after["_config_version"] >= 67
    assert (after.get("stt") or {}).get("local", {}).get("model") == model_after
    assert (after.get("stt") or {}).get("provider") == stt.get("provider")
    assert needs_whisper(after) is whisper


@pytest.mark.parametrize("saved_first", [False, True])
def test_a_file_the_installer_never_stamped_moves_too(tmp_path, monkeypatch, saved_first):
    """Installers seeded "base" into files without a version; an unrelated save may stamp one before the update does."""
    from hermes_cli.config import load_config, migrate_config, read_raw_config, save_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("stt:\n  enabled: true\n  local:\n    model: base\n", encoding="utf-8")
    if saved_first:
        config = load_config()
        config["display"]["skin"] = "mono"
        save_config(config)
    migrate_config(interactive=False, quiet=True)
    after = read_raw_config()
    assert after["_config_version"] >= 67
    assert (after["stt"].get("local") or {}).get("model") in (None, "tinyasr")
    assert not needs_whisper(after)


def test_whisper_picked_again_after_the_move_is_a_choice():
    assert needs_whisper({"_config_version": 67, "stt": {"local": {"model": "base"}}})


@pytest.mark.parametrize(("written", "code"), [
    ("en_US.UTF-8", "en"), ("pt-BR", "pt"), ("zh_TW", "zh-Hant"), ("zh-CN", "zh-Hans"), ("nb-NO", "no-Bokmål"),
    ("uz-Cyrl", "uz-Cyrl"), ("no-Nynorsk", "no-Nynorsk"), ("ku_sorani", "ku-Sorani"), ("uz", "uz-Latn"),
    ("zh-Hans-HK", "zh-Hans"), ("zh-HK", "zh-Hant"), ("uz_Cyrl_UZ.UTF-8", "uz-Cyrl"),
    ("ja-Kana-JP", "ja-Kana"), ("uz-Latin-Russian", "uz-Latin-Russian"),
    ("C.UTF-8", None), ("ca", None), ("", None), (None, None),
])
def test_language_tags_map_to_a_model(written, code):
    assert language_code(written) == code


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """A machine with TinyASR ready and an engine that answers from a script, recording each question."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\1\0" * 16000)
    state = {"heard": {"language": "en", "p": 1.0, "speech": 8.0}, "texts": {}, "asked": [], "clip": str(clip)}

    def run(_engine, _pcm, _seconds, command, *args):
        options = dict(zip(args[::2], args[1::2]))
        if command == "detect":
            state["asked"].append(set(options["--candidates"].split(",")))
            return state["heard"]
        state["asked"].append(options["--language"])
        return {"text": state["texts"].get(options["--language"], "")}

    monkeypatch.setattr(tinyasr, "ensure_engine", lambda: tmp_path / "hermes-asr")
    monkeypatch.setattr(tinyasr, "ensure_models", lambda *_names, download=True: True)
    monkeypatch.setattr(tinyasr, "_system_language", lambda: "de_DE")
    monkeypatch.setattr(tinyasr, "_run", run)
    return state


def test_a_short_clip_is_judged_among_the_languages_the_user_speaks(engine):
    engine["heard"], engine["texts"] = {"language": "ru", "p": 0.99, "speech": 8.0}, {"ru": "привет", "en": "hi"}
    assert tinyasr.transcribe(engine["clip"], {"language": "en"})["transcript"] == "привет"

    engine["asked"].clear()
    engine["heard"] = {"language": "en", "p": 0.6, "speech": 1.0}
    assert tinyasr.transcribe(engine["clip"], {"language": "en"})["transcript"] == "hi"
    assert engine["asked"][1:] == [{"en", "de", "ru"}, "en"]
    assert json.loads(tinyasr._learned_path().read_text(encoding="utf-8-sig")) == ["ru"]


def test_a_short_clip_on_an_english_computer_is_not_always_english(engine, monkeypatch):
    monkeypatch.setattr(tinyasr, "_system_language", lambda: "en_US")
    engine["texts"] = {"ko": "좋은 아침", "en": "tunatimeo"}
    for sure, heard in ((0.95, "ko"), (0.4, "en")):
        engine["heard"] = {"language": "ko", "p": sure, "speech": 1.4}
        assert tinyasr.transcribe(engine["clip"], {"language": "en"})["language"] == heard


def test_several_named_languages_are_the_only_candidates(engine):
    """Someone who speaks two writes ``en, ko``: every clip is one of them, however short, and Whisper is not needed."""
    config = {"language": "en, ko-KR"}
    assert tinyasr.covers(config) and not tinyasr.covers({"language": "en, ca"})
    assert not needs_whisper({"_config_version": 67, "stt": config})
    assert needs_whisper({"_config_version": 67, "stt": {"language": "en, ca"}})

    engine["heard"], engine["texts"] = {"language": "ko", "p": 0.7, "speech": 0.8}, {"ko": "네"}
    heard = tinyasr.transcribe(engine["clip"], config)
    assert (heard["transcript"], heard["language"], heard["language_probability"]) == ("네", "ko", 0.7)
    assert engine["asked"] == [{"en", "ko"}, "ko"]

    engine["asked"].clear()
    engine["texts"] = {"en": "yes"}  # nothing came out in Korean: the other named language, never the system's German
    assert tinyasr.transcribe(engine["clip"], config)["transcript"] == "yes"
    assert engine["asked"] == [{"en", "ko"}, "ko", "en"]


def test_a_plugin_asking_for_a_whisper_size_gets_whisper_where_it_is_installed(engine, monkeypatch):
    from speech.transcription import transcriber as tr

    engine["texts"] = {"en": "from tinyasr"}
    monkeypatch.setattr(tinyasr, "engine_path", lambda: "hermes-asr")
    monkeypatch.setattr(tr, "_has_local_command", lambda: False)
    monkeypatch.setattr(tr, "_transcribe_local", lambda _path, model: {"success": True, "transcript": model})
    for installed, model, heard in ((True, "large-v3", "large-v3"), (False, "large-v3", "from tinyasr"),
                                    (True, None, "from tinyasr")):
        monkeypatch.setattr(tr, "_HAS_FASTER_WHISPER", installed)
        assert tr.transcribe_audio_local_fallback(engine["clip"], model)["transcript"] == heard


def test_a_hook_language_tinyasr_lacks_goes_to_whisper(engine, monkeypatch):
    from speech.transcription import transcriber as tr

    engine["texts"] = {"es": "hola"}
    monkeypatch.setattr(tr, "_load_stt_config", lambda: {"language": "en"})
    monkeypatch.setattr(tr, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(tr, "_get_or_load_local_model", lambda name, _cfg: (_ for _ in ()).throw(RuntimeError(name)))
    assert tr._transcribe_local(engine["clip"], "tinyasr", language="es")["transcript"] == "hola"
    assert "base" in tr._transcribe_local(engine["clip"], "tinyasr", language="ca")["error"]


def test_setup_installs_the_engine_and_the_pinned_language(tmp_path, monkeypatch):
    """Pressing "Run setup" is a request to install, so allow_lazy_installs: false does not refuse it."""
    import pm
    from hermes_cli.tools_config_post_setup import _post_setup_local_stt
    from speech.transcription import whisper_cpp

    installed, fetched = [], []
    monkeypatch.setattr(pm, "ensure", lambda name, *, explicit=False: installed.append((name, explicit)))
    monkeypatch.setattr(tinyasr, "engine_path", lambda: tmp_path if installed else None)
    monkeypatch.setattr(tinyasr, "ensure_models", lambda *names, download=True: fetched.extend(names) or True)
    monkeypatch.setattr(tinyasr, "_system_language", lambda: "en_US")
    assert _post_setup_local_stt({"language": "ja"})
    assert installed == [("hermes-asr", True)]
    assert "ja.tzf" in fetched and "en-es-it-pt.tzf" not in fetched

    # Windows ARM64 runs Whisper through whisper.cpp, not the Python package.
    installed.clear()
    monkeypatch.setattr(whisper_cpp, "supported", lambda: True)
    assert _post_setup_local_stt({"local": {"model": "base"}})
    assert installed == [("whispercpp-cpu", True)]


@pytest.mark.parametrize("stt", [{"local": {"model": "small"}}, {"provider": "local", "local": {"model": "small"}}])
def test_a_whisper_size_that_cannot_install_names_the_way_out(tmp_path, monkeypatch, stt):
    from speech.transcription import transcriber as tr

    monkeypatch.setattr(tr, "read_selection", lambda _section: stt.get("provider"))
    monkeypatch.setattr(tr, "lazy_install_failure", lambda: None)
    monkeypatch.setattr(tinyasr, "engine_path", lambda: tmp_path)
    assert "stt.local.model tinyasr" in tr._no_provider_error("none", stt)["error"]


@pytest.mark.parametrize("before", [None, "stt:\n  enabled: true\n", "_config_version: 66\nstt:\n  enabled: true\n"])
def test_picking_whisper_base_survives_the_migration(tmp_path, monkeypatch, before):
    from hermes_cli.config import migrate_config, read_raw_config, set_config_value

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    if before is not None:
        (tmp_path / "config.yaml").write_text(before, encoding="utf-8")
    set_config_value("stt.local.model", "base")
    migrate_config(interactive=False, quiet=True)
    assert read_raw_config()["stt"]["local"]["model"] == "base"


def test_using_only_what_is_installed_never_installs_ffmpeg(engine, tmp_path, monkeypatch):
    import pm

    voice_note, asked = tmp_path / "clip.ogg", []
    voice_note.write_bytes(b"OggS")
    monkeypatch.setattr(tinyasr, "engine_path", lambda: tmp_path / "hermes-asr")
    monkeypatch.setattr(tinyasr, "_find_ffmpeg_binary", lambda: None)
    monkeypatch.setattr(pm, "installed_package", lambda *_a, **_kw: None)
    monkeypatch.setattr(pm, "ensure", lambda name, **_kw: asked.append(name))

    assert "ffmpeg" in tinyasr.transcribe(str(voice_note), {}, download=False)["error"]
    with tinyasr.downloads_off():
        tinyasr.transcribe(str(voice_note), {})
    assert asked == []

    tinyasr.transcribe(str(voice_note), {})
    assert asked == ["ffmpeg"]


@pytest.mark.parametrize("said", ["Okay. Okay.", "Thank you.", "Bye."])
def test_a_short_spoken_reply_reaches_the_chat(engine, monkeypatch, said):
    """These are Whisper's inventions for silence, which TinyASR does not have."""
    from speech.transcription import transcriber as tr
    from speech.voice.mode import transcribe_recording

    engine["texts"] = {"en": said}
    monkeypatch.setattr(tr, "transcribe_audio", lambda path, **_kw: tinyasr.transcribe(path, {"local": {"language": "en"}}))
    assert transcribe_recording(engine["clip"])["transcript"] == said

    engine["texts"] = {}
    assert transcribe_recording(engine["clip"])["filtered"]

    monkeypatch.setattr(tr, "transcribe_audio", lambda _path, **_kw: {"success": True, "transcript": said, "provider": "local"})
    assert transcribe_recording(engine["clip"]) == {"success": True, "transcript": "", "filtered": True}


def test_an_empty_transcript_is_retried_in_the_users_language_unless_they_set_one(engine):
    engine["heard"], engine["texts"] = {"language": "ja", "p": 0.99, "speech": 8.0}, {"de": "guten Tag"}
    assert tinyasr.transcribe(engine["clip"], {"language": "en"})["transcript"] == "guten Tag"

    engine["asked"].clear()
    assert tinyasr.transcribe(engine["clip"], {"language": "fr"})["transcript"] == ""
    assert engine["asked"] == ["fr"]


def test_the_language_is_reported_with_a_probability_only_when_it_was_detected(engine, monkeypatch):
    def heard(stt, **answer):
        engine["heard"] = {"language": "ja", "p": 0.97, "speech": 8.0, **answer}
        engine["texts"] = {"ja": "\u306f\u3044", "de": "ja", "fr": "oui"}
        result = tinyasr.transcribe(engine["clip"], stt)
        return result["language"], result.get("language_probability")

    assert heard({"language": "en"}) == ("ja", 0.97)
    assert heard({"language": "fr"}) == ("fr", None)  # set by the user
    assert heard({}, language="", p=0.0) == ("de", None)  # nothing recognized: the user's own language
    assert heard({}, language="ru") == ("de", None)  # empty in Russian, retried in the user's own language
    monkeypatch.setattr(tinyasr, "_known_languages", lambda: ["de"])
    assert heard({}, language="de", speech=1.0) == ("de", 0.97)  # short, but the detector was sure
    assert heard({}, language="de", speech=1.0, p=0.4) == ("de", None)  # unsure: the only known language, no detection
