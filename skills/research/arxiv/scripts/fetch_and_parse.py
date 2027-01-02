#!/usr/bin/env python
"""Fetch a URL with curl and run a parser with the response file as its final argument."""

import subprocess
import sys
import tempfile
from pathlib import Path


def run(url: str, curl_args: list[str], parser_command: list[str]) -> None:
    if not parser_command:
        raise ValueError('A parser command is required')

    with tempfile.TemporaryDirectory(prefix='hermes-arxiv-') as temp_dir:
        response_path = Path(temp_dir) / 'response'
        subprocess.run(['curl', '-fsS', *curl_args, '-o', str(response_path), url], check=True)
        subprocess.run([*parser_command, str(response_path)], check=True)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    try:
        separator = args.index('--')
    except ValueError:
        separator = -1
    usage = 'Usage: fetch_and_parse.py URL [CURL_ARG ...] -- COMMAND [ARG ...]'
    if separator < 1 or len(args) <= separator + 1:
        raise SystemExit(usage)
    run(args[0], args[1:separator], args[separator + 1:])


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)
