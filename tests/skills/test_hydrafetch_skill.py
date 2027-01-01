import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[2] / "optional-skills" / "research" / "hydrafetch" / "SKILL.md"
API = "https://api.hydrafetch.com/v1/web"

FAKE_CURL = """#!/bin/sh
printf '%s\\n' "$@" >> "$ARGS"
printf '%s' "$BODY"
exit "$CURL_EXIT"
"""

needs_shell = [
    pytest.mark.platforms("posix"),
    pytest.mark.skipif(not shutil.which("jq"), reason="jq is not installed"),
]


def _shell(test):
    for mark in needs_shell:
        test = mark(test)
    return test


def _example(url: str) -> str:
    blocks = re.findall(r"```bash\n(.*?)```", SKILL.read_text(encoding="utf-8"), re.DOTALL)
    matches = [b for b in blocks if re.search(rf"{re.escape(API)}/{url}(?=\s)", b)]
    assert len(matches) == 1, f"expected one {url} example, found {len(matches)}"
    return "\n".join(line.strip() for line in matches[0].splitlines())


def _run(tmp_path: Path, url: str, body: str, curl_exit: int = 0):
    curl = tmp_path / "curl"
    curl.write_text(FAKE_CURL)
    curl.chmod(0o755)
    args = tmp_path / "args"
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "ARGS": str(args),
        "BODY": body,
        "CURL_EXIT": str(curl_exit),
        "HYDRAFETCH_API_KEY": "test-key",
    }
    result = subprocess.run(
        ["bash", "-c", _example(url)], env=env, capture_output=True, text=True, timeout=30, check=False
    )
    return result, args.read_text().splitlines()


def test_extract_example_requires_every_field_and_lets_it_be_null():
    payload = re.search(r"-d '(\{.*\})'", _example("extract"), re.DOTALL)
    schema = json.loads(payload.group(1))["schema"]
    assert set(schema["required"]) == set(schema["properties"])
    for name, field in schema["properties"].items():
        assert "null" in field["type"], name


@_shell
def test_batch_submit_prints_the_job_id_and_is_safe_to_resend(tmp_path):
    result, args = _run(tmp_path, "batch", '{"batchId":"job-1","status":"queued"}')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "job-1"
    assert any(arg.startswith("Idempotency-Key: ") for arg in args)


@_shell
@pytest.mark.parametrize(
    "body",
    [
        '{"success":false,"error":{"code":"INSUFFICIENT_CREDITS"}}',
        '{"status":"queued"}',
        '{"batchId":""}',
        '{"batchId":null}',
    ],
)
def test_batch_submit_without_a_job_fails_and_shows_the_response(tmp_path, body):
    result, _ = _run(tmp_path, "batch", body)
    assert result.returncode != 0
    assert result.stdout == ""
    assert json.dumps(json.loads(body), separators=(",", ":")) in result.stderr


@_shell
def test_batch_submit_with_no_answer_prints_no_job_id(tmp_path):
    result, _ = _run(tmp_path, "batch", "", curl_exit=28)
    assert result.stdout == ""


@_shell
def test_batch_poll_prints_the_status(tmp_path):
    result, _ = _run(tmp_path, "batch/BATCH_ID", '{"data":{"status":"completed"}}')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "completed"


@_shell
def test_batch_poll_fails_on_an_error_body(tmp_path):
    result, _ = _run(tmp_path, "batch/BATCH_ID", '{"success":false,"error":{"code":"NOT_FOUND"}}')
    assert result.returncode != 0
    assert "NOT_FOUND" in result.stderr
