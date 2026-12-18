import runpy
import sys
from pathlib import Path


def test_env_check_reports_presence_without_credential_previews(monkeypatch, capsys):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr("hermes_cli.env_loader.load_hermes_dotenv", lambda **kwargs: None)
    monkeypatch.delenv("DISCORD_ALLOWED_USERS", raising=False)
    credentials = {
        "DISCORD_BOT_TOKEN": "abcd1234",
        "GROQ_API_KEY": "efgh-test-value",
        "ELEVENLABS_API_KEY": "ijkl-test-value",
    }
    for name, value in credentials.items():
        monkeypatch.setenv(name, value)

    script = Path(__file__).resolve().parents[2] / "scripts" / "discord-voice-doctor.py"
    doctor = runpy.run_path(str(script))
    assert doctor["check_env_vars"]() == (True, *credentials.values())
    output = capsys.readouterr().out
    for name, value in credentials.items():
        assert name in output
        assert value[:4] not in output
