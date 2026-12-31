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
