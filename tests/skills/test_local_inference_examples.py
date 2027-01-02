"""Inference-server examples whose client runs on the same machine listen on loopback.

Document contract, not proof of what an agent runs: these reference pages start a model server
for a client on the same machine (three are queried at ``localhost`` right after, the batching
one is a bare launch), so the start command has no reason to listen on every interface (the
server has no authentication by default).
"""
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MLOPS = "optional-skills/mlops"


@pytest.mark.parametrize("reference,servers", [
    (f"{MLOPS}/evaluation/evaluating-llms-harness/references/api-evaluation.md", 2),
    (f"{MLOPS}/inference/llama-cpp/references/server.md", 1),
    (f"{MLOPS}/inference/llama-cpp/references/advanced-usage.md", 1),
])
def test_local_server_examples_bind_loopback(reference, servers):
    text = (REPO / reference).read_text(encoding="utf-8")
    # Container CMD lines spell the flag as a JSON list and are not matched here: inside a
    # container the server must listen on every interface for the published port to work.
    assert "--host 0.0.0.0" not in text
    assert text.count("--host 127.0.0.1") == servers
