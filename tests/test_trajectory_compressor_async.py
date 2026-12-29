"""Tests for trajectory_compressor AsyncOpenAI event loop binding.

The AsyncOpenAI client was created once at __init__ time and stored as an
instance attribute. When process_directory() calls asyncio.run() — which
creates and closes a fresh event loop — the client's internal httpx
transport remains bound to the now-closed loop. A second call to
process_directory() would fail with "Event loop is closed".

The fix creates the AsyncOpenAI client lazily via _get_async_client() so
each asyncio.run() gets a client bound to the current loop.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


class TestAsyncClientLazyCreation:
    """trajectory_compressor.py — _get_async_client()"""



    def test_get_async_client_creates_fresh_each_call(self):
        """Each call to _get_async_client() creates a NEW client instance,
        so it binds to the current event loop."""
        from trajectory_compressor import TrajectoryCompressor

        comp = TrajectoryCompressor.__new__(TrajectoryCompressor)
        comp.config = MagicMock()
        comp.config.base_url = "https://api.example.com/v1"
        comp._async_client_api_key = "test-key"
        comp.async_client = None

        call_count = 0
        instances = []

        def mock_constructor(**kwargs):
            nonlocal call_count
            call_count += 1
            instance = MagicMock()
            instances.append(instance)
            return instance

        with patch("openai.AsyncOpenAI", side_effect=mock_constructor):
            comp._get_async_client()
            comp._get_async_client()

        # Should have created two separate instances
        assert call_count == 2
        assert instances[0] is not instances[1]




@pytest.mark.asyncio
async def test_generate_summary_async_kimi_omits_temperature():
    """Kimi models should have temperature omitted — server manages it."""
    from trajectory_compressor import CompressionConfig, TrajectoryCompressor, TrajectoryMetrics

    config = CompressionConfig(
        summarization_model="kimi-for-coding",
        temperature=0.3,
        summary_target_tokens=100,
        max_retries=1,
    )
    compressor = TrajectoryCompressor.__new__(TrajectoryCompressor)
    compressor.config = config
    compressor.logger = MagicMock()
    compressor._use_call_llm = False
    async_client = MagicMock()
    async_client.chat.completions.create = MagicMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="[CONTEXT SUMMARY]: summary"))]
    ))
    compressor._get_async_client = MagicMock(return_value=async_client)

    metrics = TrajectoryMetrics()
    result = await compressor._generate_summary_async("tool output", metrics)

    assert result.startswith("[CONTEXT SUMMARY]:")
    assert "temperature" not in async_client.chat.completions.create.call_args.kwargs






@pytest.mark.asyncio
async def test_process_entry_async_passes_non_dict_through():
    """A scalar JSONL line used to crash on '"conversations" not in entry';
    unknown shapes pass through byte-faithful."""
    from trajectory_compressor import TrajectoryCompressor

    compressor = TrajectoryCompressor.__new__(TrajectoryCompressor)
    entry, _metrics = await compressor.process_entry_async(42)
    assert entry == 42


@pytest.mark.parametrize("trusted", [True, False])
def test_tokenizer_remote_code_is_announced_before_it_runs(trusted, caplog):
    """The constructor names the tokenizer repository before that repository's code can run."""
    from trajectory_compressor import CompressionConfig, TrajectoryCompressor

    warned_before_load = []

    def load(name, *, trust_remote_code):
        assert (name, trust_remote_code) == ("example/tokenizer", trusted)
        warned_before_load.extend(r.getMessage() for r in caplog.records if r.levelname == "WARNING")
        return MagicMock()

    transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load))
    config = CompressionConfig(tokenizer_name="example/tokenizer", trust_remote_code=trusted)
    with patch.dict("sys.modules", {"transformers": transformers}), \
            patch.object(TrajectoryCompressor, "_init_summarizer"), \
            caplog.at_level("WARNING", logger="trajectory_compressor"):
        TrajectoryCompressor(config)

    assert ["example/tokenizer" in message for message in warned_before_load] == ([True] if trusted else [])


_KIMI = "moonshotai/Kimi-K2-Thinking"


@pytest.mark.parametrize(
    ("yaml_text", "cli_tokenizer", "name", "runs_code"),
    [
        (None, None, _KIMI, True),  # plain run: the built-in default still loads with its code
        (None, "example/tokenizer", "example/tokenizer", False),
        ("tokenizer:\n  name: example/tokenizer\n", None, "example/tokenizer", False),
        ("compression:\n  target_max_tokens: 9\n", "example/tokenizer", "example/tokenizer", False),
        ("tokenizer:\n  name: example/tokenizer\n  trust_remote_code: true\n", None, "example/tokenizer", True),
        ("tokenizer:\n  trust_remote_code: true\n", "example/tokenizer", "example/tokenizer", True),
        ("tokenizer:\n  name: example/tokenizer\n  trust_remote_code: 'false'\n", None, "example/tokenizer", False),
        ("tokenizer:\n  name: example/tokenizer\n  trust_remote_code: 'true'\n", None, "example/tokenizer", True),
        ("tokenizer:\n  trust_remote_code: false\n", None, _KIMI, False),
        ("tokenizer:\n  trust_remote_code: 'false'\n", None, _KIMI, False),
        ("tokenizer:\n  trust_remote_code:\n", None, _KIMI, True),
        ("tokenizer:\n  name: example/tokenizer\n  trust_remote_code: 1\n", None, "example/tokenizer", True),
        ("tokenizer:\n  name: example/tokenizer\n  trust_remote_code: [false]\n", None, "example/tokenizer", False),
        ("tokenizer:\n  trust_remote_code: {on: false}\n", None, _KIMI, False),
    ],
)
def test_only_the_builtin_tokenizer_runs_repository_code_unasked(yaml_text, cli_tokenizer, name, runs_code, tmp_path):
    """A tokenizer the user swapped in loads without its repository's code unless the config asks for it."""
    from trajectory_compressor import TrajectoryCompressor, _load_cli_config

    config_path = tmp_path / "config.yaml"
    if yaml_text is not None:
        config_path.write_text(yaml_text, encoding="utf-8")
    loads = []
    transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(
        from_pretrained=lambda repo, *, trust_remote_code: loads.append((repo, trust_remote_code))))
    with patch.dict("sys.modules", {"transformers": transformers}), \
            patch.object(TrajectoryCompressor, "_init_summarizer"):
        TrajectoryCompressor(_load_cli_config(str(config_path), None, cli_tokenizer))

    assert loads == [(name, runs_code)]
    assert type(loads[0][1]) is bool


@pytest.mark.parametrize(("trusted", "hinted"), [(None, True), (True, False)])
def test_failed_load_without_repository_code_names_the_setting(trusted, hinted):
    from trajectory_compressor import CompressionConfig, TrajectoryCompressor

    def load(repo, *, trust_remote_code):
        raise ValueError("needs custom code")

    transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load))
    config = CompressionConfig(tokenizer_name="example/tokenizer", trust_remote_code=trusted)
    with patch.dict("sys.modules", {"transformers": transformers}), \
            patch.object(TrajectoryCompressor, "_init_summarizer"), \
            pytest.raises(RuntimeError, match="needs custom code") as raised:
        TrajectoryCompressor(config)

    assert ("tokenizer.trust_remote_code: true" in str(raised.value)) is hinted
