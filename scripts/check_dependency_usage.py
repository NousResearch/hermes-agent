#!/usr/bin/env python3
"""Compare the shipped tree's imports with pyproject's dependencies using deptry (opt-in, not part of
CI or scripts/check).

    just deps-usage                  # every issue deptry finds in the shipped tree
    just deps-usage --ignore DEP003  # extra arguments go to deptry unchanged

deptry codes: DEP001 imported but not declared, DEP002 declared but never imported, DEP003 imported
but only a transitive dependency, DEP004 a ``[dependency-groups]`` package imported by shipped code.
Only the shipped tree is scanned (the ``[tool.setuptools.packages.find]`` packages and the root
modules): tests, scripts, skills and evals import local helpers and their own tools.

deptry maps an import to a distribution through the installed metadata, so run it from the
activated environment (``just`` does). That environment holds the ``all`` extra only;
``_PACKAGE_MODULES`` names the modules of the extras' distributions whose import name differs from
the distribution name, so they are not reported as missing. A transitive dependency of an extra
that is not installed shows as DEP001 rather than DEP003.

``_IGNORED`` lists what was verified as intended, each with its reason. A new entry needs the same:
the line that imports the module, or the reason a dependency is declared without an import.

Exit status is deptry's: 0 clean, 1 when it reports issues.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Distributions of extras whose modules are named differently; installed ones resolve themselves.
_PACKAGE_MODULES = {
    "azure-identity": ("azure",),
    "discord.py": ("discord",),
    "firecrawl-py": ("firecrawl",),
    "google-cloud-pubsub": ("google",),
    "microsoft-teams-apps": ("microsoft_teams",),
    "parallel-web": ("parallel",),
    "piper-tts": ("piper",),
    "python-olm": ("olm",),
    "python-telegram-bot": ("telegram",),
    "pywinpty": ("winpty",),
    "sherpa-onnx-core": ("sherpa_onnx",),
    # pywin32 puts its modules on sys.path through a .pth file, so its metadata names none of them.
    "pywin32": ("win32api", "win32con", "win32event", "win32file", "win32gui", "win32security",
                "ntsecuritycon", "pywintypes"),
    "winrt-windows-applicationmodel": ("winrt",),
    "winrt-windows-foundation": ("winrt",),
    "winrt-windows-foundation-collections": ("winrt",),
    "winrt-windows-services-store": ("winrt",),
}

# Sibling modules a platform plugin imports flat when it is loaded outside the package.
_PLUGIN_SIBLINGS = (
    "adapter_forwarded", "adapter_image_batch", "adapter_reactions_context", "adapter_slash_lane",
    "adapter_slash_payload", "adapter_socket_lifecycle", "adapter_vault_code", "block_kit",
    "ffmpeg_utils", "voice_mixer",
)

_IGNORED = {
    "DEP001": {
        "cairosvg": "tools/vision_tools_image_prep.py: best-effort SVG renderer, falls back to the next one",
        "svglib": "tools/vision_tools_image_prep.py: best-effort SVG renderer, falls back to the next one",
        "pillow_avif": "agent/image_routing.py: optional AVIF plugin, import suppressed when absent",
        "mutagen": "gateway/run.py, telegram_audio_meta.py: optional audio duration, guarded",
        "setproctitle": "hermes_cli/main.py: optional process title, never fatal",
        "tiktoken": "hermes_cli/tools_config.py: optional token estimate, skipped when absent",
        "transformers": "trajectory_compressor.py: optional HuggingFace tokenizer, guarded",
    },
    "DEP002": {
        "httptools": "uvicorn's HTTP parser, used by uvicorn, not imported",
        "watchfiles": "uvicorn's reloader, used by uvicorn, not imported",
        "uvloop": "event loop uvicorn selects when installed",
        "python-multipart": "FastAPI's form and upload parsing (dashboard uploads)",
        "brotlicffi": "aiohttp's brotli decoder for the messaging adapters",
        "tzdata": "zoneinfo's database on Windows",
        "av": "pinned for faster-whisper (#135245), not imported directly",
        "sentencepiece": "required by the sherpa-onnx wheel",
        "pypinyin": "required by the sherpa-onnx wheel",
        "misaki": "kittentts' phonemizer, pinned to the NousResearch fork",
        "kittentts": "opt-in TTS engine prepared through PM by name",
        "pyasn1": "security floor for a Google SDK transitive",
        "httplib2": "security floor for a Google SDK transitive",
        "google-auth-httplib2": "Google Chat adapter transport, prepared through PM",
        "firecrawl-anydoc": "tools/read_extract.py imports it as importlib.import_module('anydoc')",
        "edge-tts": "tools/tts_tool.py prepares and imports it through PM",
        "lark-oapi": "feishu extra kept for the catalog Feishu plugin, which left core (left_core_migration)",
        "opentelemetry-sdk": "agent/monitoring/otlp_exporter.py imports it lazily by name",
        "opentelemetry-exporter-otlp-proto-http": "agent/monitoring/otlp_exporter.py imports it lazily",
        "resvg-py": "desktop icon renderer that scripts/ (not the shipped tree) imports",
        "jinja2": "imported by bundled skills, which are not scanned",
        "openpyxl": "imported by bundled skills, which are not scanned",
        "pypdf": "imported by bundled skills, which are not scanned",
        "pypdfium2": "imported by bundled skills, which are not scanned",
        "pdfplumber": "imported by bundled skills, which are not scanned",
        "python-docx": "imported by bundled skills, which are not scanned",
        "python-pptx": "imported by bundled skills, which are not scanned",
        "youtube-transcript-api": "imported by bundled skills, which are not scanned",
        "google-cloud-pubsub": "Google Chat adapter SDK, prepared through PM",
        "sherpa-onnx-core": "native runtime of the sherpa-onnx wheel",
    },
    "DEP004": {
        "distlib": "hermes_cli/_launchers.py: Windows launcher maker, falls back to pip's vendored copy",
    },
}


def shipped_roots(root: Path = ROOT) -> set[str]:
    """Top-level packages and root modules a wheel ships."""
    with (root / "pyproject.toml").open("rb") as fh:
        include = tomllib.load(fh)["tool"]["setuptools"]["packages"]["find"]["include"]
    packages = {name for name in include if "." not in name}
    return packages | {p.name for p in root.glob("*.py") if p.name != "setup.py"}


def excluded_entries(root: Path = ROOT) -> list[str]:
    """Every top-level entry outside the shipped tree, as deptry ``--exclude`` patterns."""
    shipped = shipped_roots(root)
    return sorted(f"{p.name}/" if p.is_dir() else p.name for p in root.iterdir()
                  if p.name not in shipped and (p.is_dir() or p.suffix == ".py"))


def deptry_argv(root: Path, extra: list[str]) -> list[str]:
    argv = [sys.executable, "-m", "deptry", "."]
    for entry in excluded_entries(root):
        argv += ["--exclude", "^" + entry.replace(".", r"\.")]
    for module in _PLUGIN_SIBLINGS:
        argv += ["--known-first-party", module]
    argv += ["--package-module-name-map",
             ",".join(f"{dist}={'|'.join(mods)}" for dist, mods in _PACKAGE_MODULES.items())]
    argv += ["--per-rule-ignores",
             ",".join(f"{code}={'|'.join(names)}" for code, names in _IGNORED.items())]
    return argv + extra


def main(argv: list[str]) -> int:
    return subprocess.run(deptry_argv(ROOT, argv), cwd=ROOT, stdin=subprocess.DEVNULL, timeout=900,
                          check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
