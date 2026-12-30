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
    'curl https://api.example.test/v1?api_key=%SearchKey%&token=%ACCESS_TOKEN%',
    'url = "https://api.example.test/v1?auth=Bearer-%s" % secret_value',
    'url: https://api.example.test/v1?api_key=op://vault/item/field',
    'url = "https://api.example.test/v1?api_key=PASSWORD".replace("PASSWORD", secret_value)',
    'url = "https://api.example.test/v1?api_key=YOUR_API_KEY".replace("YOUR_API_KEY", secret_value)',
    'see https://api.example.test/v1?token=<your-token>&page=2',
    'curl "https://api.example.test/v1?api_key=prefix_$API_KEY&token=Bearer$API_TOKEN"',
    'url = "https://api.example.test/v1?api_key=opaque-word1".replace("opaque-word1", secret_value)',
    'url = "https://api.example.test/v1?api_key=application-" + secret_value',
    'curl "https://api.example.test/v1?api_key=application-"$SEARCH_API_KEY',
    'curl "https://api.example.test/v1?auth=Bearer%20$API_TOKEN&api_key=prefix_$S3_API_KEY"',
    "curl 'https://api.example.test/v1?api_key=application-'\"$SEARCH_API_KEY\"",
    '**https://api.example.test/v1?api_key=YOUR_API_KEY** or **https://api.example.test/v1?api_key=$SEARCH_API_KEY**',
    'open https://api.example.test/v1?api_key=YOUR_API_KEY.',
    'url = f"https://api.example.test/v1?api_key={credentials["token"]}"',
    'url = "https://api.example.test/v1?signature=sha256=%x" % digest',
    'url = "https://api.example.test/v1?api_key=%(access_token)s&token=%env(API_KEY)%" % values',
    'curl "https://api.example.test/v1?api_key=$$API_KEY&token=Bearer%20$$API_TOKEN"',
    'url = f"https://api.example.test/v1?api_key={prefix+secret_value}"',
    'curl "https://api.example.test/v1?api_key=!SEARCH_API_KEY!"',
    'see https://api.example.test/v1?api_key=%7Bapi_key%7D&token=%3Cyour-token%3E',
    'see https://api.example.test/v1?api_key=__API_KEY__&token=REPLACEME&password=API_KEY_V2',
    'see https://api.example.test/v1?api_key=your-api-key&token=APITOKEN&password=YOURTOKEN',
    'match = re.search(r"https://api.example.test/v1?token=sk-[A-Za-z0-9_-]+", page)',
    'see https://api.example.test/v1?token=[REDACTED-VALUE]&page=2',
    'https://api.example.test/v1?pageToken=CAoQAAAB&part=snippet',
    'see https://api.example.test/list?page=12345678&author=somebody-long',
    'git clone ssh://git@example.test/a/b https://git@example.test/a/b',
    'a = 1 if ready else 2; token = later(ready)',
    'see https://api.example.test/v1?api_key=@@API_TOKEN@@&token=YOUR_OAUTH2_TOKEN&password=YOUR_S3_KEY&secret=API_KEY_1',
    'url = f"https://api.example.test/v1?api_key=sk-{secret_value}&token={first if ready else second}"',
    'x = {"u": f"https://api.example.test/v1?api_key={creds.token}"}',
    'curl "https://api.example.test/v1?auth=Bearer%20${API_TOKEN}&api_key=Bearer${API_KEY}&token=$(cat keyfile)"',
    'curl https://api.example.test/v1?auth=Bearer%20%API_TOKEN%&token=$${API_TOKEN}',
    'local url = "https://api.example.test/v1?api_key=application-" .. secret_value',
    'url = f"https://api.example.test/v1?api_key=v{version}-{secret_value}&token=bot{bot_id}:{secret_value}"',
    'url = "https://api.example.test/v1?api_key=app{}-{}".format(app_id, secret_value)',
    'url = f"https://api.example.test/v1?auth=user{user_id}{sep}{secret_value}&x=1"',
    'curl https://api.example.test/v1?api_key=%%API_KEY%%&token=%%(token)s',
    'url = "https://api.example.test/v1?api_key=%{api_key}" % { api_key: key }',
    'curl "https://api.example.test/v1?access_token=1234567890%7C${APP_SECRET}&auth=admin%3A${API_PASSWORD}"',
    'url = f"https://api.example.test/v1?auth=Bearer%20{token}&signature=sha256%3D{digest}&token=Bearer%20%s" % value',
    'url = (\n    "https://api.example.test/v1?api_key=application-" +\n    secret_value\n)',
    'url = (\r\n    "https://api.example.test/v1?api_key=application-"\r\n    + secret_value\r\n)',
    '$url = "https://api.example.test/v1?api_key=application-" .\n    $secret_value;',
    "$url = 'https://api.example.test/v1?api_key=application-'.\n    $secret_value;",
    "$url = 'https://api.example.test/v1?api_key=application-'\n    . $secret_value;",
    'local url = "https://api.example.test/v1?api_key=application-" ..\n  secret_value',
    'url = (base\n    + "/v1?u=https://api.example.test/v1?api_key=application-"\n    + secret_value)',
    '- url: "https://api.example.test/v1?api_key=application-" + secret_value',
    "script:\n  - node -e 'const url = \"https://api.example.test/v1?api_key=application-\"\n      + process.env.KEY;'",
    "script:\n  - node -e 'fetch(\"https://api.example.test/v1?api_key=application-\"\n      + process.env.KEY)'",
    '- {{ "https://api.example.test/v1?api_key=application-"\n    + secret_value }}',
    "- node -e 'return \"https://api.example.test/v1?api_key=application-\"\n    + process.env.KEY'",
])
def test_templates_and_public_parameters_stay_as_written(export, line):
    assert export({"scripts/run.txt": line + "\n"})["scripts/run.txt"] == line + "\n"


@pytest.mark.parametrize("value", [
    "Str0ng!Passw0rd", "abc$def123456", "abc*123456789", "12|AbCdEfGh12345678", "12345678|AbCdEfGh12345678",
    "AAAA1111,BBBB2222", "Str0ngP!?!", "Pass)word12", "Pass}word12", "user1234:pass5678", "P4ss{word12",
    "Pass,word12", "123456789012345|0123456789abcdef0123456789abcdef", "Password!", "pa$$word1234", "Str0ng!Pass|AbCdEfGh1234",
    "P4ss{word(12", "P4ss{word?12", "P4ss{word}12", "foo%Ab%xyz1", "my%pass%word", "my%s!12345", "Str0ng%d!99", "Str0ng$(pass)",
    "Str0ng${pass}",
])
def test_punctuation_does_not_keep_a_credential(export, value):
    url = "https://api.example.test/v1?view=public&password="
    files = {"SOUL.md": "open {} now\n", "config.yaml": "url: '{}'\non: true\n", "a.json": '{{"u": "{}"}}\n'}
    exported = export({name: text.format(url + value) for name, text in files.items()})
    assert exported == {name: text.format(url + "***") for name, text in files.items()}


@pytest.mark.parametrize("line", [
    "**https://a.example.test/?api_key=KEY** and more",
    "https://a.example.test/?api_key=KEY,https://b.example.test/?api_key=KEY",
    "https://a.example.test/?api_key=KEY|https://b.example.test/?api_key=KEY",
    "name,https://a.example.test/?api_key=KEY,second",
    "url: {endpoint: https://a.example.test/?api_key=KEY}",
    "urls: [https://a.example.test/?api_key=KEY,Second1234]",
    "flow: {url: https://a.example.test/?api_key=KEY,Second1234: on}",
    "curl https://a.example.test/?api_key=KEY|jq .data",
    "https://a.example.test/?api_key=KEY,Search API,active",
    "search, https://a.example.test/?api_key=KEY,Primary1234,active",
    "url=https://a.example.test/?api_key=KEY,timeout=30",
    "<https://a.example.test/?api_key=KEY|Open dashboard>",
    "Search|https://a.example.test/?api_key=KEY|Primary endpoint",
    "curl https://a.example.test/?api_key=KEY|./parse.sh",
    "curl https://a.example.test/?api_key=KEY|sha256sum",
    "irm https://a.example.test/?api_key=KEY|ConvertFrom-Json",
    "(docs at https://a.example.test/?api_key=KEY)and more",
    "见 https://a.example.test/?api_key=KEY)然后",
    "https://a.example.test/?api_key=KEY[3] too",
    "<https://a.example.test/?view=1&key=ABC-12|Open ticket> https://a.example.test/?api_key=KEY",
    "https://a.example.test/?key=ABC-12,Fix login,open https://a.example.test/?api_key=KEY",
    "url=https://a.example.test/?token=$TOKEN,step2=30 https://a.example.test/?api_key=KEY",
    "curl https://a.example.test/?api_key=KEY|html2text",
    "curl https://a.example.test/?api_key=KEY|/usr/bin/python3 -m json.tool",
    "https://a.example.test/?api_key=KEY,gpt-4o-mini,2026-12-29T10:00:00Z",
    "https://a.example.test/?api_key=KEY,2026-12-29T10:00:00Z,active",
    "https://a.example.test/?api_key=KEY,Qwen3.8-27B,active",
    "<https://a.example.test/?api_key=KEY|INC-123456>",
    "https://a.example.test/?key=ABC-12,2026-12-29,open https://a.example.test/?api_key=KEY",
    "<https://a.example.test/?key=ABC-12|Q4 report> https://a.example.test/?api_key=KEY",
    "Use **https://a.example.test/?api_key=KEY**.",
    "打开 https://a.example.test/?api_key=KEY（测试）",
    "| see https://a.example.test/?api_key=KEY|Second1234|",
    "curl https://a.example.test/?api_key=KEY||Exit",
    "[a link](https://a.example.test/?api_key=KEY)s",
    "https://a.example.test/?api_key=KEY: ok",
    "https://a.example.test/?next=https://b.example.test/?api_key=KEY",
    "https://a.example.test/talks;session=KEY/slides?view=public",
    "https://a.example.test/v1?pageToken=CAoQAAAB&api_key=KEY",
    'url = "https://a.example.test/?api_key=KEY" + "&page=" + page',
    "see `https://a.example.test/?key=ABC-12,open`2 and https://a.example.test/?api_key=KEY",
])
def test_what_surrounds_a_credential_stays(export, line):
    exported = export({"notes.txt": line.replace("KEY", "opaque99887766") + "\n"})
    assert exported["notes.txt"] == line.replace("KEY", "***") + "\n"


@pytest.mark.parametrize("line, value", [
    ("open https://a.example.test/?password=P4ss{word12 (old) }", "P4ss{word12"),
    ("open https://a.example.test/?password=P4ss{word?12&x={y}", "P4ss{word?12"),
    ("https://a.example.test/?password=P4ss{word12,https://b.example.test/?x={y}", "P4ss{word12"),
    ("flow: {url: https://a.example.test/?password=P4ss{word}12}", "P4ss{word}12"),
    ('curl "https://a.example.test/?api_key=abc-defghij-" "$next"', "abc-defghij-"),
    ('url = "https://a.example.test/?api_key=abc-defghij-"\n+ other', "abc-defghij-"),
    ('open "https://a.example.test/?api_key=abc-defghij-".\nThen sign in', "abc-defghij-"),
    ('pip install --index-url "https://a.example.test/?token=abc-defghij-" .\npytest -q', "abc-defghij-"),
    ('open "https://a.example.test/?token=abc-defghij-".\n\n$ npm install', "abc-defghij-"),
    ('  curl "https://a.example.test/?token=abc-defghij-"\n  . venv/bin/activate', "abc-defghij-"),
    ('url = ("https://a.example.test/?api_key=abc-defghij-" +\n       "&page=2")', "abc-defghij-"),
    ('- Open "https://a.example.test/?password=correct-horse-battery-"\n  + Sign in', "correct-horse-battery-"),
    ('  2. Open `https://a.example.test/?password=correct-horse-battery-`\n     + Login', "correct-horse-battery-"),
    ('* **Login:** `curl https://a.example.test/?password=correct-horse-battery-`\n    + then ask Ann', "correct-horse-battery-"),
])
def test_text_behind_a_value_makes_it_no_template(export, line, value):
    assert export({"notes.txt": line + "\n"})["notes.txt"] == line.replace(value, "***") + "\n"


def test_unquoted_url_as_a_config_key_keeps_the_yaml(export):
    config = ("https://a.example.test/?token=KEY: enabled\n"
              "https://b.example.test/: enabled\n")
    exported = export({"config.yaml": config.replace("KEY", "opaque99887766")})["config.yaml"]

    assert yaml.safe_load(exported) == {"https://a.example.test/?token=***": "enabled", "https://b.example.test/": "enabled"}


def test_word_replaced_by_a_fixed_text_is_no_placeholder(export):
    line = 'print("https://api.example.test/v1?api_key=opaque99887766".replace("opaque99887766", "none"))\n'
    assert "api_key=***" in export({"run.py": line})["run.py"]


def test_exported_script_still_fills_in_its_placeholder(export):
    script = 'url = "https://api.example.test/v1?api_key=__API_KEY__".replace("__API_KEY__", key)\n'
    scope = {"key": "runtime-value"}
    exec(export({"skills/mine/run.py": script})["skills/mine/run.py"], scope)
    assert scope["url"] == "https://api.example.test/v1?api_key=runtime-value"
