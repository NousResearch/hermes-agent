#!/usr/bin/env python3
"""Standalone NeuTTS synthesis helper.

Called by tts_tool via subprocess so the ~500MB TTS model lives in a process that exits
after synthesis. Usage:
    python -m speech.synthesis.neutts_synth --text "Hello" --out out.wav --ref-audio jo.wav --ref-text jo.txt
Run ``hermes setup tts`` and choose NeuTTS; espeak-ng is also required (apt/brew).
"""

import argparse
import struct
import sys
from pathlib import Path

# Both `python speech/synthesis/neutts_synth.py` and `python -m speech.synthesis.neutts_synth` are supported.
if __package__:
    from .segments import decode_segments, pcm_from_samples, write_pcm_segments
else:
    from segments import decode_segments, pcm_from_samples, write_pcm_segments


def _write_wav(path: str, samples, sample_rate: int = 24000) -> None:
    """Write a WAV file from float32 samples (no soundfile dependency)."""
    import numpy as np
    if not isinstance(samples, np.ndarray):
        samples = np.array(samples, dtype=np.float32)
    pcm = (np.clip(samples.flatten(), -1.0, 1.0) * 32767).astype(np.int16)
    data_size = len(pcm) * 2  # 16-bit mono
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + data_size) + b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
        f.write(b"data" + struct.pack("<I", data_size) + pcm.tobytes())


def main():
    parser = argparse.ArgumentParser(description="NeuTTS synthesis helper")
    speech = parser.add_mutually_exclusive_group(required=True)
    speech.add_argument("--text", help="Text to synthesize")
    speech.add_argument("--segments-stdin", action="store_true", help="Read speech/pause segments as JSON from stdin")
    parser.add_argument("--out", required=True, help="Output WAV path")
    parser.add_argument("--ref-audio", required=True, help="Reference voice audio path")
    parser.add_argument("--ref-text", required=True, help="Reference voice transcript path")
    parser.add_argument("--model", default="neuphonic/neutts-air-q4-gguf",
                        help="HuggingFace backbone model repo")
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda/mps)")
    args = parser.parse_args()
    segments = None
    if args.segments_stdin:
        try:
            segments = decode_segments(sys.stdin.read())
        except (ValueError, TypeError) as exc:
            parser.error(str(exc))

    ref_audio = Path(args.ref_audio).expanduser()
    ref_text_path = Path(args.ref_text).expanduser()
    if not ref_audio.exists():
        print(f"Error: reference audio not found: {ref_audio}", file=sys.stderr)
        sys.exit(1)
    if not ref_text_path.exists():
        print(f"Error: reference text not found: {ref_text_path}", file=sys.stderr)
        sys.exit(1)

    ref_text = ref_text_path.read_text(encoding="utf-8-sig").strip()
    try:
        from neutts import NeuTTS
    except ImportError:
        print("Error: neutts not installed. Run hermes setup tts and choose NeuTTS.", file=sys.stderr)
        sys.exit(1)

    # llama_cpp (backbone) offloads to GPU only for the literal string "gpu";
    # torch (codec) only accepts "cuda". A single --device value can't satisfy
    # both — "cuda" silently no-ops on the backbone, leaving it on CPU.
    tts = NeuTTS(
        backbone_repo=args.model,
        backbone_device="gpu" if args.device == "cuda" else args.device,
        codec_repo="neuphonic/neucodec",
        codec_device=args.device)
    reference = tts.encode_reference(str(ref_audio))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if segments is not None:
        write_pcm_segments(str(out_path), (
            (segment, pcm_from_samples(tts.infer(segment.text, reference, ref_text)))
            for segment in segments))
    else:
        wav = tts.infer(args.text, reference, ref_text)
        try:
            import soundfile as sf
            sf.write(str(out_path), wav, 24000)
        except ImportError:
            _write_wav(str(out_path), wav, 24000)
    print(f"OK: {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
