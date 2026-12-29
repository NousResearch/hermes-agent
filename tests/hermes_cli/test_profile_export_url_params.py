"""An exported profile carries no literal credential in a URL's query, and every template still works."""

import tarfile

import hermes_yaml as yaml
import pytest

from hermes_cli import profiles


@pytest.fixture
def export(tmp_path, monkeypatch):
    """Export a profile holding *files*; returns each file's text from the archive."""
    def run(files):
        home = tmp_path / "live"
        for rel, text in files.items():
            (home / rel).parent.mkdir(parents=True, exist_ok=True)
            (home / rel).write_bytes(text.encode())
        monkeypatch.setattr(profiles, "_existing_profile_dir", lambda name: ("sample", home))
        archive = profiles.export_profile("sample", str(tmp_path / "out.tar.gz"))
        assert {rel: (home / rel).read_bytes().decode() for rel in files} == files  # the live profile
        with tarfile.open(archive) as tar:
            return {rel: tar.extractfile(f"sample/{rel}").read().decode() for rel in files}
    return run


def test_config_url_loses_its_credential_and_nothing_else(export):
    config = ("mcp_servers:\n"
              "  search:  # my server\n"
              "    url: https://mcp.example.test/mcp?tavilyApiKey=opaque99887766&view=public\n"
              "  flow: {url: 'https://mcp.example.test/sse?api_key=opaque99887766', enabled: true}\n"
              "  args:\n"
              "  - --url\n"
              "  - https://mcp.example.test/?token=opaque99887766\n"
              "  mine:\n"
              "    url: https://mcp.example.test/mcp?api_key=${SEARCH_API_KEY}\n")
    exported = export({"config.yaml": config})["config.yaml"]

    assert exported == config.replace("opaque99887766", "***")
    assert yaml.safe_load(exported)["mcp_servers"]["args"] == ["--url", "https://mcp.example.test/?token=***"]


def test_percent_encoded_credential_is_masked(export):
    exported = export({"SOUL.md": "https://api.example.test/?token=opaque%2F9988%3D%3D&a=1\n"})
    assert exported["SOUL.md"] == "https://api.example.test/?token=***&a=1\n"


def test_text_file_url_loses_its_credential(export):
    text = ("Ask [the API](https://api.example.test/v1?view=public&access_token=opaque99887766), then\n"
            "open https://app.example.test/cb#id_token=opaque99887766.\n")
    exported = export({"SOUL.md": text, "notes.json": '{"u": "wss://x.example.test/?token=opaque99887766"}'})

    assert exported["SOUL.md"] == ("Ask [the API](https://api.example.test/v1?view=public&access_token=***), then\n"
                                   "open https://app.example.test/cb#id_token=***\n")
    assert exported["notes.json"] == '{"u": "wss://x.example.test/?token=***"}'


@pytest.mark.parametrize("line", [
    'url = f"https://api.example.test/revoke?token={creds.token_value}&x=1"',
    'url = "https://api.example.test/v1?api_key=%s" % secret_value',
    'url = "https://api.example.test/v1?api_key=" + secret_value',
    'const url = `https://api.example.test/v1?token=${session.tokenValue}`',
    'curl "https://api.example.test/v1?api_key=$SEARCH_API_KEY"',
    'curl https://api.example.test/v1?api_key=%SEARCH_API_KEY%',
    'curl https://api.example.test/v1?api_key=%SearchKey%',
    'url = "https://api.example.test/v1?auth=Bearer-%s" % secret_value',
    'url: https://api.example.test/v1?api_key=op://vault/item/field',
    'url = "https://api.example.test/v1?api_key=PASSWORD".replace("PASSWORD", secret_value)',
    'url = "https://api.example.test/v1?api_key=YOUR_API_KEY".replace("YOUR_API_KEY", secret_value)',
    'see https://api.example.test/v1?token=<your-token>&page=2',
    'see https://api.example.test/list?page=12345678&author=somebody-long',
    'git clone ssh://git@example.test/a/b https://git@example.test/a/b',
    'a = 1 if ready else 2; token = later(ready)',
])
def test_templates_and_public_parameters_stay_as_written(export, line):
    assert export({"scripts/run.txt": line + "\n"})["scripts/run.txt"] == line + "\n"
