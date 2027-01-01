"""Tests for the arXiv skill's temporary-response helper."""
import importlib.util
import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'skills/research/arxiv/scripts/fetch_and_parse.py'
SPEC = importlib.util.spec_from_file_location('arxiv_fetch_and_parse', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
fetch_and_parse = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch_and_parse)


def test_fetch_passes_response_path_as_argument_and_cleans_up(tmp_path, monkeypatch):
    special_temp_root = tmp_path / "special ' \\ path"
    special_temp_root.mkdir()
    monkeypatch.setattr(fetch_and_parse.tempfile, 'tempdir', str(special_temp_root))

    with patch.object(fetch_and_parse.subprocess, "run") as run:
        fetch_and_parse.run(
            'https://example.test/data.json',
            ['-H', 'Content-Type: application/json', '-d', '{"query":"test"}'],
            ['python', '-m', 'json.tool'],
        )

    curl_args = run.call_args_list[0].args[0]
    parser_args = run.call_args_list[1].args[0]
    response_path = Path(curl_args[-2])
    assert curl_args == [
        'curl',
        '-fsS',
        '-H',
        'Content-Type: application/json',
        '-d',
        '{"query":"test"}',
        '-o',
        str(response_path),
        'https://example.test/data.json',
    ]
    assert parser_args == ['python', '-m', 'json.tool', str(response_path)]
    assert not response_path.parent.exists()


def test_fetch_failure_skips_parser_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_and_parse.tempfile, 'tempdir', str(tmp_path))

    with patch.object(
        fetch_and_parse.subprocess,
        'run',
        side_effect=subprocess.CalledProcessError(22, ["curl"]),
    ) as run:
        with pytest.raises(subprocess.CalledProcessError):
            fetch_and_parse.run('https://example.test/data.json', [], ['python', '-m', 'json.tool'])

    assert run.call_count == 1
    response_path = Path(run.call_args.args[0][-2])
    assert response_path.parent.parent == tmp_path
    assert not response_path.parent.exists()


def test_main_separates_curl_options_from_parser_command(monkeypatch):
    calls = []
    monkeypatch.setattr(
        fetch_and_parse,
        'run',
        lambda url, curl_args, parser_command: calls.append((url, curl_args, parser_command)),
    )

    fetch_and_parse.main([
        'https://example.test/data.json',
        '-H',
        'Content-Type: application/json',
        '-d',
        '{"query":"test"}',
        '--',
        'python',
        '-m',
        'json.tool',
    ])

    assert calls == [
        (
            'https://example.test/data.json',
            ['-H', 'Content-Type: application/json', '-d', '{"query":"test"}'],
            ['python', '-m', 'json.tool'],
        )
    ]


def test_cli_returns_curl_failure_status_without_traceback(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        'argv',
        [str(SCRIPT), 'https://example.test/data.json', '--', 'python', '-m', 'json.tool'],
    )
    with patch.object(
        fetch_and_parse.subprocess,
        'run',
        side_effect=subprocess.CalledProcessError(22, ['curl']),
    ):
        with pytest.raises(SystemExit) as error:
            runpy.run_path(str(SCRIPT), run_name='__main__')

    assert error.value.code == 22
    assert 'Traceback' not in capsys.readouterr().err
