"""Local speech-to-text engines. Which one runs is decided in ``speech/transcription``."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from pm.package import Package
from pm.packages import _RUST_TRIPLE, _VC_RUNTIME, BinaryPackage, _github_release_digests, _unpack_vc_runtime
from pm.registry import register
from pm.store import ALL_TARGETS, flatten_single_dir
from pm.update import github_release_tags


@register
class HermesAsr(BinaryPackage):
    """The default speech-to-text engine (TinyASR): one static program, see speech/transcription/tinyasr.py."""

    name = "hermes-asr"
    # Optional so a failed download warns instead of failing an install; first use fetches it then.
    optional = True
    default = True
    on_path = False
    binary_rel = {"win32": "hermes-asr.exe", "posix": "hermes-asr"}

    def verify(self, entry: Path, target: str) -> str:
        if target == "linux-arm64-bionic":
            return Package.verify(self, entry, target)
        return super().verify(entry, target)

    def fetch_url(self, version: str, target: str) -> str:
        if target == "linux-arm64-bionic":
            target = "linux-arm64"  # A static musl executable: the same file runs on every Linux.
        triple = _RUST_TRIPLE[target].replace("-unknown-linux-gnu", "-unknown-linux-musl")
        ext = "zip" if target.startswith("win32") else "tar.gz"
        return (f"https://github.com/NousResearch/hermes-asr/releases/download/v{version}/"
                f"hermes-asr-{version}-{triple}.{ext}")

    def known_sha256(self, version: str, url: str) -> Optional[str]:
        return _github_release_digests("NousResearch/hermes-asr", f"v{version}").get(url.rsplit("/", 1)[-1])

    def latest_versions(self, target: str, locked=None) -> list[str]:
        return [tag.removeprefix("v") for tag in github_release_tags("NousResearch/hermes-asr") if tag.startswith("v")]


@register
class WhisperCppCpu(BinaryPackage):
    """Whisper for Windows ARM64, where faster-whisper has no wheel: installed on the first use of a
    Whisper model or of a language TinyASR cannot write."""

    name = "whispercpp-cpu"
    optional = True
    gaps = {target: "uses faster-whisper" for target in ALL_TARGETS
            if target != "win32-arm64"}
    binary_rel = {"win32-arm64": "whisper-cli.exe"}
    probe_args = ["--help"]
    url = "https://github.com/ggml-org/whisper.cpp/releases/download/{version}/whisper-bin-win-cpu-arm64.zip"

    def fetch_urls(self, version: str, target: str) -> list[str]:
        return [self.fetch_url(version, target), _VC_RUNTIME[target]]

    def unpack(self, archive: Path, staged: Path, target: str) -> None:
        if archive.name.endswith(".vsix"):
            _unpack_vc_runtime(self.name, archive, staged, target)
            return
        super().unpack(archive, staged, target)
        # Before the runtime merges in beside Release/, which would leave stage() nothing to hoist.
        flatten_single_dir(staged)
