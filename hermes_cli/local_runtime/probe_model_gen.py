"""Generate the Hermes CUDA card-probe model: a minimal 1-layer 'llama' GGUF.

This script is a DEVELOPMENT tool, not a runtime dependency. It reproduces the
bundled ``probe_model.gguf`` asset byte-for-byte. Regenerate it only to refresh
the asset after a deliberate change to the probe spec.

    python probe_model_gen.py out.gguf

Tooling the bundled asset was produced with (pin these if regenerating):
    Python 3.14.9
    gguf   0.19.0
    numpy  2.6.0

The generated file is deterministic: SEED fixes every weight and the layout is
fixed, so two runs on any platform yield the identical SHA256. The committed
asset's hash is asserted by ``tests/hermes_cli/test_card_preflight.py`` — if it
drifts, the generator (or the asset) changed and both must be re-blessed.

Why the exact spec (learned empirically against llama.cpp b12969):
  * all tensors f32 — the graph feeds f32 activations straight into ggml_mul
    with the norm weights, and the build's binary-op kernels only accept
    matching operand types (f16 weights + f32 activations abort on CPU and CUDA);
  * 'test' tokenizer — maps to a non-NONE vocab type (the sampler asserts
    ``type != LLAMA_VOCAB_TYPE_NONE`` when it queries token attrs even for an
    empty prompt) while being a base no-op tokenizer (no pre-tokenizer regex,
    no merges); a 256-entry token list populates id_to_token for every logits
    index;
  * gated FFN (both ffn_up and ffn_gate) and the b12969 tensor names
    (attn_norm/ffn_norm/output_norm, attention.layer_norm_rms_epsilon).
The weights are random (scaled); the probe only needs the CUDA backend to
initialise and run a single decode on the target card.
"""
import random
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFWriter, TokenType

SEED = 20261231
VOCAB = 256
EMB = 128
N_HEAD = 2
N_KV = 2
FFN = 256
LAYERS = 1
CTX = 256


def f32(name, shape, seed):
    """shape = logical (rows, cols) row-major. The gguf writer reverses the
    shape itself when packing the GGUF file, so pass the natural order."""
    cols = shape[1] if len(shape) > 1 else 1
    rng = random.Random(seed)
    arr = np.array([rng.uniform(-0.05, 0.05) for _ in range(shape[0] * cols)],
                   dtype=np.float32)
    return name, arr, shape


def main(out_path):
    w = GGUFWriter(out_path, "llama")
    w.add_block_count(LAYERS)
    w.add_context_length(CTX)
    w.add_embedding_length(EMB)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_KV)
    w.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_uint32("llama.attention.type_group", 1)
    w.add_feed_forward_length(FFN)

    # 'test' tokenizer: type != NONE (so token_get_attr's assert passes — the
    # sampler queries token attrs even for an empty prompt), base no-op
    # tokenizer (no pre-tokenizer regex, no merges), token->text is hex(id).
    # A 256-entry token list populates id_to_token for all logits indices.
    w.add_tokenizer_model("test")
    w.add_token_list([f"{i:x}" for i in range(VOCAB)])
    w.add_token_types([TokenType.NORMAL] * VOCAB)
    w.add_uint32("llama.vocab_size", VOCAB)

    for name, arr, ggml_shape in (
        f32("token_embd.weight", (VOCAB, EMB), SEED),
        f32("blk.0.attn_q.weight", (EMB, EMB), SEED + 1),
        f32("blk.0.attn_k.weight", (EMB, EMB), SEED + 2),
        f32("blk.0.attn_v.weight", (EMB, EMB), SEED + 3),
        f32("blk.0.attn_output.weight", (EMB, EMB), SEED + 4),
        f32("blk.0.ffn_up.weight", (FFN, EMB), SEED + 5),
        f32("blk.0.ffn_gate.weight", (FFN, EMB), SEED + 51),
        f32("blk.0.ffn_down.weight", (EMB, FFN), SEED + 6),
        f32("blk.0.attn_norm.weight", (EMB,), SEED + 7),
        f32("blk.0.ffn_norm.weight", (EMB,), SEED + 8),
        f32("output_norm.weight", (EMB,), SEED + 9),
        f32("output.weight", (VOCAB, EMB), SEED + 10),
    ):
        w.add_tensor(name, arr, raw_shape=ggml_shape, raw_dtype=GGMLQuantizationType.F32)
    w.write_header_to_file(Path(out_path))
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    import os
    print(f"wrote {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "probe_model.gguf")
