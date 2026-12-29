"""``systemctl show`` and ``docker`` / ``podman inspect`` print a unit's or container's environment (#163227).

They print it as several assignments on one line or as a JSON array, so the whole-line pass for program output
does not see the secret-named ones.
"""

import json

import pytest

from agent.redact import redact_terminal_output

PASSWORD = "Zq9xFAKEfakeFAKE1234abcd"
SECRET = "Hw3kFAKEfakeFAKE9876wxyz"
INLINE = f"Id=web.service\nEnvironment=MAX_TOKENS=100 MY_DB_PASSWORD={PASSWORD} APP_SECRET={SECRET} PORT=80\nTasksMax=100\n"
ENTRIES = ["MAX_TOKENS=100", f"MY_DB_PASSWORD={PASSWORD}", "PORT=80", f"APP_SECRET={SECRET}", "LANG=C"]


def _assert_only_secrets_masked(out):
    assert PASSWORD not in out and SECRET not in out
    for kept in ("MAX_TOKENS=100", "MY_DB_PASSWORD=", "PORT=80", "APP_SECRET="):
        assert kept in out


@pytest.mark.parametrize("command", [
    "systemctl show web.service",
    "systemctl --user show -p Environment web.service",
    "systemctl -p Environment show web.service",
    "systemctl -p Id -p Environment -p User show web.service",
    "sudo systemctl show web.service",
    "cd /srv/app\nsystemctl show web.service | grep Environment",
])
def test_assignments_on_one_line_are_masked(command):
    out = redact_terminal_output(INLINE, command, force=True)
    _assert_only_secrets_masked(out)
    assert "Id=web.service" in out and "TasksMax=100" in out


@pytest.mark.parametrize("command", [
    "docker inspect web",
    "docker inspect web | jq '.[0].Config.Env'",
    "docker inspect $(docker ps -q | head -1)",
    "docker container inspect web",
    "docker --context prod container inspect web",
    "docker --config conf --context prod inspect web",
    "docker image inspect web",
    "docker.exe inspect web",
    "sudo DOCKER_HOST=ssh://prod docker inspect web",
    "sudo ENV=p docker inspect web",
    "sudo -u app podman inspect web",
    "/usr/bin/docker inspect web",
    "if true; then docker inspect web; fi",
])
@pytest.mark.parametrize("layout", [{"indent": 4}, {"separators": (",", ":")}], ids=["pretty", "compact"])
def test_entries_of_a_json_array_are_masked(command, layout):
    text = json.dumps([{"Config": {"Env": ENTRIES}}], **layout)
    out = redact_terminal_output(text, command, force=True)
    _assert_only_secrets_masked(out)
    names = [entry.split("=")[0] for entry in json.loads(out)[0]["Config"]["Env"]]
    assert names == [entry.split("=")[0] for entry in ENTRIES]


@pytest.mark.parametrize("layout", [{"indent": 4}, {"separators": (",", ":")}], ids=["pretty", "compact"])
@pytest.mark.parametrize("field", [
    {"Cmd": ["sh", "-c", f"run; export MY_DB_PASSWORD={PASSWORD};"]},
    {"Labels": {"description": f"MY_DB_PASSWORD={PASSWORD}"}},
    {"Labels": {"token": f"{PASSWORD}=="}},
    {"Labels": {"token": PASSWORD}, "Env": ["PORT=80"]},
    {"Cmd": ["run", "-v", "--password", f"{PASSWORD}=="]},
    {"Cmd": ["run", "--password", f"{PASSWORD} two"]},
    {"Cmd": ["sh", "-c", f"run --token {PASSWORD}"]},
    {"Labels": {"description": f'say "hi" MY_DB_PASSWORD={PASSWORD}"abc'}},
])
def test_an_assignment_in_any_json_string_ends_with_the_string(field, layout):
    text = json.dumps([{**field, "Image": "web", "Url": "http://h/?a=1&b=\u00e9"}, {"Env": ["PORT=80"]}], **layout)
    out = redact_terminal_output(text, "docker inspect web api", force=True)
    assert PASSWORD not in out
    first, second = json.loads(out)
    assert first["Image"] == "web" and '"http://h/?a=1&b=\\u00e9"' in out and second == {"Env": ["PORT=80"]}
    note = first.get("Labels", {}).get("description")
    assert note is None or note.startswith(field["Labels"]["description"].partition(PASSWORD)[0])


@pytest.mark.parametrize("last", [f"MY_DB_PASSWORD={PASSWORD}", f"MY_DB_PASSWORD={PASSWORD} second", "MY_DB_PASSWORD="])
def test_fields_around_the_entries_are_kept(last):
    config = {"Env": ["URL=https://example.com/x", f"app_db_password={SECRET}", last], "Cmd": ["run", "--port=80"], "Image": "web"}
    text = json.dumps([config, {"token": f"{PASSWORD}==", "Env": ["PORT=80"]}], separators=(",", ":"))
    out = redact_terminal_output(text, "docker inspect web api", force=True)
    assert PASSWORD not in out and SECRET not in out and "second" not in out
    first, second = json.loads(out)
    assert first["Env"][0] == config["Env"][0] and first["Cmd"] == config["Cmd"] and first["Image"] == "web"
    assert second["Env"] == ["PORT=80"]


def test_one_json_string_per_line_keeps_its_quotes():
    lines = [f"MY_DB_PASSWORD={PASSWORD} second", "PORT=80", f"APP_SECRET={SECRET}"]
    out = redact_terminal_output("\n".join(map(json.dumps, lines)) + "\n", "docker inspect web | jq '.[].Config.Env[]'", force=True)
    shown = [json.loads(line) for line in out.splitlines()]
    assert PASSWORD not in out and SECRET not in out and "second" not in out
    assert [line.split("=")[0] for line in shown] == ["MY_DB_PASSWORD", "PORT", "APP_SECRET"] and shown[1] == "PORT=80"


def test_value_with_spaces_on_its_own_line_is_masked_whole():
    command = "docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' web"
    out = redact_terminal_output(f"PORT=80\nMY_DB_PASSWORD={PASSWORD} second\n", command, force=True)
    assert PASSWORD not in out and "second" not in out and "PORT=80" in out


@pytest.mark.parametrize("command", [
    "systemctl status web.service", "docker ps", "docker logs web | grep inspect",
    "docker exec web grep inspect app.js", "docker logs inspect", "systemctl status show", "grep inspect docker.md",
    "docker show web", "systemctl inspect web.service",
])
def test_other_commands_keep_source_preserving_policy(command):
    text = '{"apiKey":"test","b":["x","y"]}\n    API_KEY=placeholder\n'
    assert redact_terminal_output(text, command, force=True) == text
    assert redact_terminal_output(text, "docker inspect web", force=True) != text


def test_output_is_unchanged_with_redaction_off(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    text = json.dumps(ENTRIES, separators=(",", ":"))
    assert redact_terminal_output(text, "docker inspect web") == text
