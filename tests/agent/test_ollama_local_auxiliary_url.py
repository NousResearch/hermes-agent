"""Tests for the local-Ollama auxiliary URL rewrite.

Ollama serves the OpenAI surface under ``/v1``. An auxiliary ``base_url`` of
``http://localhost:11434`` (no path) made the OpenAI SDK append ``/chat/completions``
to the root, which Ollama answers with ``404 page not found`` — the aux path never
normalized it (the main path does, via the custom provider plugin). Loopback only,
port-anchored to 11434, and no-path only: everything else keeps its URL untouched.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from agent.auxiliary_client import _to_openai_base_url


class TestLocalOllamaBaseUrl:
    def test_localhost_root_gains_v1(self):
        assert _to_openai_base_url("http://localhost:11434") == "http://localhost:11434/v1"

    def test_loopback_ip_root_gains_v1(self):
        assert _to_openai_base_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434/v1"

    def test_ipv6_loopback_root_gains_v1(self):
        assert _to_openai_base_url("http://[::1]:11434") == "http://[::1]:11434/v1"

    def test_trailing_slash_does_not_double(self):
        assert _to_openai_base_url("http://localhost:11434/") == "http://localhost:11434/v1"

    def test_already_v1_is_idempotent(self):
        url = "http://localhost:11434/v1"
        assert _to_openai_base_url(url) == url

    def test_path_already_present_is_kept(self):
        url = "http://localhost:11434/api"
        assert _to_openai_base_url(url) == url

    def test_non_loopback_host_kept(self):
        """A LAN Ollama (another machine) is not touched: only loopback is rewritten."""
        url = "http://192.168.1.45:11434"
        assert _to_openai_base_url(url) == url

    def test_loopback_other_port_kept(self):
        """A user proxy on a different port keeps its root (it may serve OpenAI at /)."""
        url = "http://127.0.0.1:3002"
        assert _to_openai_base_url(url) == url

    def test_remote_openai_host_untouched(self):
        url = "https://api.openai.com/v1"
        assert _to_openai_base_url(url) == url

    def test_anthropic_rewrite_still_wins(self):
        """The pre-existing dual-surface rule keeps priority."""
        assert _to_openai_base_url("https://api.minimax.io/anthropic") == "https://api.minimax.io/v1"
