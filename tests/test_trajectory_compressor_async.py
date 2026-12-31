"""The trajectory compressor names a tokenizer repository before that repository's code can run.

Kept as an example test: ``transformers`` is not installed in the project test environment, so reaching the
real ``AutoTokenizer.from_pretrained`` ordering needs a stand-in module in ``sys.modules``. The async client,
Kimi temperature and entry passthrough behaviours this file used to pin are covered zero-mock in
``tests/agent/compaction/test_compaction_d6d_properties/test_lineage_replay_columns_trajectory.py``.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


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
