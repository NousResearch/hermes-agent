"""Unit tests for repetition-dominated model output detection."""

from __future__ import annotations

import random

import pytest

from agent.repetition_guard import (
    MIN_FRAGMENT_LENGTH,
    is_repetition_dominated,
    is_runaway_repetition,
)

# The exact sentence from the #86581 incident (echoed hundreds of times by
# the model before the provider cut it off at finish_reason=length).
_INCIDENT_ECHO = "好，你幫我更改成 Google Gemini 4 31B。"


class TestRepetitionGuard:
    def test_incident_shape_flags_repetition(self):
        # Narration + the echoed sentence on its own line, repeated (line path).
        text = ("We need to verify the model setting.\n" + _INCIDENT_ECHO + "\n") * 800
        assert is_repetition_dominated(text) is True

    def test_repeated_sentence_without_line_breaks_flags(self):
        # Repetition loop with no line breaks — exercises the window path.
        text = _INCIDENT_ECHO * 2000
        assert len(text) >= MIN_FRAGMENT_LENGTH
        assert is_repetition_dominated(text) is True

    def test_multiline_paragraph_run_uses_true_period_coverage(self):
        rng = random.Random(11)
        paragraph = "\n".join(
            "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ") for _ in range(151))
            for _ in range(5)
        ) + "\n"

        # The incident unit was approximately 764 characters. Detection must
        # remain scale-free as the number of exact repeats grows.
        for repeat_count in (100, 1_000, 10_000):
            assert is_repetition_dominated(paragraph * repeat_count) is True

    @pytest.mark.parametrize("shape", ["unique_prefix_suffix", "counter_loop"])
    def test_dominant_run_with_unique_prefix_and_suffix_flags(self, shape):
        if shape == "counter_loop":
            # A changing counter breaks exact periodicity; main's window scan (#86581) must
            # still flag it.
            text = "".join(
                f"Step {i}: I will now carefully re-check the configuration file for the error again.\n"
                for i in range(200)
            )
            assert is_repetition_dominated(text) is True
            return
        paragraph = (
            "A deliberately long repeated paragraph has enough distinct text "
            "to make its period exceed the guard's minimum anchor length.\n"
            "It also spans multiple lines, matching the real incident shape.\n"
        )
        repeated = paragraph * 20
        text = ("unique introduction " * 20) + repeated + (" unique ending" * 20)

        assert len(repeated) > len(text) * 0.5
        assert is_repetition_dominated(text) is True

    def test_long_legitimate_text_not_flagged(self):
        # Long, unique prose — no 60-char window ever repeats.
        text = " ".join(
            f"Sentence number {i} describes a distinct topic with unique words "
            f"such as quasar-{i} and nebula-{i} to keep every window distinct."
            for i in range(1200)
        )
        assert len(text) >= MIN_FRAGMENT_LENGTH
        assert is_repetition_dominated(text) is False

    def test_short_fragment_never_flagged(self):
        # Below MIN_FRAGMENT_LENGTH the guard fails open — short truncations
        # are legitimately continued even if they look repetitive.
        assert is_repetition_dominated("A. " * 50) is False
        assert is_repetition_dominated("hello ") is False

    def test_repeat_not_dominant_not_flagged(self):
        # A repeated sentence scattered through a long unique text: repeated
        # windows exist but cover far less than half of the fragment.
        filler = " ".join(f"unique filler token {i}" for i in range(3000))
        text = filler + ("\n" + _INCIDENT_ECHO + "\n") * 30
        assert is_repetition_dominated(text) is False

    def test_varying_repeated_media_directives_flag_runaway(self):
        # Regression for #167167: changing paths defeat single-line and 60-char
        # window checks, but repeated directive bursts dominate the fragment.
        blocks = [
            f"Day {i:03d}: Example update {i:03d}\n"
            + f"MEDIA:/tmp/hermes-test/clip-{i:03d}.ogg\n" * 5
            for i in range(132)
        ]
        sample = "\n".join(blocks)
        assert is_repetition_dominated(sample) is True
        assert is_runaway_repetition(sample) is True

    def test_intentional_multi_attachment_response_not_flagged(self):
        # Distinct MEDIA: directives (one per attachment) are legitimate.
        blocks = [
            f"Clip {i:03d} summary with unique commentary about topic {i:03d}.\n"
            f"MEDIA:/tmp/hermes-test/clip-{i:03d}.ogg\n"
            for i in range(25)
        ]
        sample = "\n".join(blocks)
        assert len(sample) >= MIN_FRAGMENT_LENGTH
        assert is_repetition_dominated(sample) is False
        assert is_runaway_repetition(sample) is False

    @staticmethod
    def _uniform_yaml(count: int = 100) -> str:
        return "services:\n" + "".join(
            f"  service-{i:03d}:\n"
            f"    image: registry.example.com/platform/service-{i:03d}:2026.12.{i}\n"
            "    restart: unless-stopped\n"
            "    logging:\n"
            "      driver: json-file\n"
            "      options:\n"
            '        max-size: "10m"\n'
            "    healthcheck:\n"
            '      test: ["CMD", "curl", "-fsS", "http://localhost:8080/healthz"]\n'
            "      interval: 30s\n"
            "    deploy:\n"
            "      resources:\n"
            "        limits:\n"
            '          memory: "512M"\n'
            '    labels: {team: "platform-infrastructure", tier: "backend-internal-services"}\n'
            '    command: ["/usr/local/bin/service", "--config", "/etc/platform/service.yaml"]\n'
            '    environment: {LOG_LEVEL: "info", OTEL_EXPORTER_OTLP_ENDPOINT: "http://otel-collector:4317"}\n'
            '    volumes: ["/srv/platform/shared-config:/etc/platform:ro", "/srv/platform/tmp:/tmp"]\n'
            "    networks:\n"
            "      - internal-platform-network\n"
            for i in range(count)
        )

    @staticmethod
    def _json_export(count: int = 120) -> str:
        import json

        rows = [
            {
                "id": f"order-{i:05d}",
                "customer_email": f"customer{i}@example.com",
                "status": "fulfilled_and_shipped_to_customer",
                "currency": "CAD",
                "warehouse": "edmonton-north-distribution-centre",
                "carrier": "standard-ground-shipping-service",
                "notes": "Packed and verified by the fulfilment team before dispatch",
                "return_policy": "Returns accepted within thirty days of delivery",
                "total_cents": 1000 + i * 37,
            }
            for i in range(count)
        ]
        return json.dumps(rows, indent=2)

    @staticmethod
    def _sql_upsert(count: int = 140) -> str:
        return "".join(
            "INSERT INTO inventory_items (sku, name, quantity, warehouse_code)\n"
            f"VALUES ('SKU-{i:05d}', 'Item number {i}', {i * 3}, 'YEG-NORTH-01')\n"
            "ON CONFLICT (sku) DO UPDATE\n"
            "SET quantity = EXCLUDED.quantity, warehouse_code = EXCLUDED.warehouse_code;\n"
            for i in range(count)
        )

    @pytest.mark.parametrize("kind", ["yaml", "json", "sql"])
    def test_structured_output_with_recurring_lines_not_flagged(self, kind):
        # Review on #167240: lines that recur across records (never back to back) are
        # normal structured output, not a runaway loop.
        sample = {"yaml": self._uniform_yaml, "json": self._json_export, "sql": self._sql_upsert}[kind]()
        assert len(sample) >= MIN_FRAGMENT_LENGTH
        assert is_repetition_dominated(sample) is False
        assert is_runaway_repetition(sample) is False

    def test_non_string_inputs(self):
        assert is_repetition_dominated("") is False
        assert is_repetition_dominated(None) is False
        assert is_repetition_dominated(12345) is False


def test_imports_without_httpx_in_fresh_interpreter():
    """Bootstrap installs lack httpx; importing the guard must not require it."""
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys; sys.modules['httpx'] = None\n"
        "from agent.repetition_guard import DegenerateToolArgumentsError, ToolArgsWhitespaceWatch\n"
        "assert issubclass(DegenerateToolArgumentsError, ConnectionError)\n"
        "w = ToolArgsWhitespaceWatch()\n"
        "try:\n"
        "    w.feed(' ' * 5000)\n"
        "except DegenerateToolArgumentsError:\n"
        "    print('ok')\n"
    )
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", code], cwd=repo_root, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_degenerate_tool_args_error_is_httpx_transport_error_when_available():
    httpx = pytest.importorskip("httpx")
    from agent.repetition_guard import DegenerateToolArgumentsError

    assert issubclass(DegenerateToolArgumentsError, httpx.RemoteProtocolError)
