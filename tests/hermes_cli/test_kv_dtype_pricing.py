"""The KV cache dtype is decided once (resolve_kv_dtype) and both the launch flags
(context_policy.launch_args) and the estimator's pricing (ctx_bytes) read that decision; the
optional kv_dtype.json knob selects a quantized cache without touching source."""

import pytest

from hermes_cli.local_runtime.context_policy import WindowDecision, launch_args
from hermes_cli.local_runtime.estimator import (
    LayerKind, ModelProfile, ctx_bytes, kv_dtype_factor, kv_dtype_override, kv_dtype_path,
    resolve_kv_dtype)


def _profile() -> ModelProfile:
    return ModelProfile(name="t", weights_bytes=0, embd_table_bytes=0, n_ctx_train=0,
                        layers=[(LayerKind.FULL, 4096)])


def _decision() -> WindowDecision:
    return WindowDecision(window=65536, spill_bytes=0, kv_on_gpu=True)


def _write_knob(text: str) -> None:
    path = kv_dtype_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_factor_and_resolver_defaults():
    assert kv_dtype_factor(True, True) == (34 / 32) / 2.0          # q8_0 under FA
    assert kv_dtype_factor(True, False) == 1.0                      # head dims cannot divide blocks
    assert kv_dtype_factor(False, True) == 1.0                      # no flash attention
    assert resolve_kv_dtype(True) == "q8_0"
    assert resolve_kv_dtype(False) == "f16"
    assert resolve_kv_dtype(True, flash_attention=False) == "f16"
    assert resolve_kv_dtype(True, configured="q4_0") == "q4_0"
    assert resolve_kv_dtype(True, configured="f16") == "f16"
    assert resolve_kv_dtype(True, configured="q6_0") == "q8_0"      # unknown falls back to default
    assert resolve_kv_dtype(False, configured="q4_0") == "f16"      # arch gate beats the knob
    assert resolve_kv_dtype(True, flash_attention=False, configured="q4_0") == "f16"


def test_knob_file_validation(hermes_home):
    assert kv_dtype_override() is None                              # absent -> default
    _write_knob('{"kv_dtype": "Q4_0"}')                             # case/whitespace normalized
    assert kv_dtype_override() == "q4_0"
    _write_knob('{"kv_dtype": "q6_0"}')                             # unknown -> None
    assert kv_dtype_override() is None
    _write_knob("{not json")                                        # corrupt -> fail open
    assert kv_dtype_override() is None
    _write_knob("{}")
    assert kv_dtype_override() is None


def test_q4_knob_halves_kv_pricing(hermes_home):
    assert kv_dtype_factor(True, True, "q4_0") == (18 / 32) / 2.0
    p = _profile()
    _write_knob('{"kv_dtype": "q4_0"}')
    knobbed = ctx_bytes(p, 65536)
    kv_dtype_path().unlink()                                        # stat failure -> fail open
    plain = ctx_bytes(p, 65536)
    assert knobbed < plain
    assert knobbed * 34 == pytest.approx(plain * 18)                # 18/32 vs 34/32 data half


def test_launch_and_pricing_agree(hermes_home):
    p = _profile()
    d = _decision()
    a = launch_args(p, d)
    assert a[a.index("-ctk") + 1] == "q8_0" and a[a.index("-ctv") + 1] == "q8_0"
    assert "-ctk" not in launch_args(p, d, flash_attention=False)   # no FA -> no cache flags
    _write_knob('{"kv_dtype": "q4_0"}')
    a = launch_args(p, d)
    assert a[a.index("-ctk") + 1] == "q4_0" and a[a.index("-ctv") + 1] == "q4_0"
