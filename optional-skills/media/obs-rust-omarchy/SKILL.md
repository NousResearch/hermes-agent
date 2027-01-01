---
name: obs-rust-omarchy
description: Use when configuring, controlling, or customizing OBS-Studio-Rust on Omarchy/Linux.
version: 1.1.0
author: MCPVOT
license: MIT
platforms: [linux]
metadata:
  hermes:
    tags: [obs, obs-studio-rust, rust, recording, vaapi, nvenc, omarchy, hyprland, wayland, pipewire]
---

# obs-rust-omarchy — OBS-Studio-Rust as an agent-ready Linux/Omarchy app

Repo: https://github.com/MCPVOT/obs-rust-omarchy (public; MIT code, CC BY-SA 4.0 docs/theme).
Hardware-neutral companion for [obs-rust/obs-studio](https://github.com/obs-rust/obs-studio)
with a **Rust CLI** (`cli/`), Cyan HUD theme (`themes/CyanHUD.ovt`), hardware encoder presets,
capped systemd slice, Omarchy bar widget (`MCPVOT/omarchy-obs-rust`), Hermes plugin
(`hermes-plugin/`), and AI customization + product-demo studio guides.

## When to use

- Installing, tuning, or customizing OBS-Studio-Rust on Omarchy / Hyprland / Linux.
- Customizing themes (`CyanHUD.ovt`), encoder profiles (AMD/Intel VAAPI, NVIDIA NVENC, x264),
  keybinds, or local `~/.config/obs-rust-omarchy/config.toml` overrides.
- Recording demos or gameplay with live chapter markers, scene switching, and hardware-accelerated
  FFmpeg post-processing (remux, trim, privacy blur, 9:16 vertical export).
- Diagnosing black previews (Wayland ScreenCast portal) or encoder errors.

## Fast map

- **Diagnostics first:** run `obs-ws doctor` (JSON probe of OBS WS, capture source size,
  Hyprland monitors, and resolved XDG paths — prints zero secrets).
- **Local config (untracked):** `~/.config/obs-rust-omarchy/config.toml` (copy from
  `config.example.toml`). Never commit personal paths, usernames, or private presets to git.
- **Runtime state:** `${XDG_STATE_HOME:-~/.local/state}/obs-rust-omarchy/` (`obs-rec.state`,
  `obs-rust.log`).
- **Rust CLI (`cli/`, 10 binaries, 0 listening ports):** `obs-ws` (`info|list|settings|props|doctor|repair|preview|scene|chapter|pause|mcp|req`),
  `obs-size` (`small|medium|large|full|+|-`), `obs-clip` (`list|probe|remux|web|vertical|blur|sheet|autocut|trim|bundle|captions`),
  `obs-rec` (`SUPER+ALT+O`), `obs-open` (`SUPER+ALT+K`), `obs-close` (`SUPER+ALT+SHIFT+O`),
  `obs-move` (`SUPER+ALT+M`), `obs-zoom +|-|0` (`SUPER+ALT+=/-/0`), `obs-rust`, `obs-leaderboard`.
- **Native Tauri v2 Studio HUD (`studio-app/` → `obs-studio-hud`):** zero-Node, zero-server,
  zero-port desktop app using direct in-process Rust IPC (`cargo build --release --manifest-path studio-app/Cargo.toml`).
- **Lean Rust MCP server (`obs-ws mcp`):** 2 compact tools by default (`obs_ctl` + `obs_help`,
  persistent localhost WebSocket, compact JSON) for minimal token overhead across Hermes,
  DeepSeek V4.1 Flash 1214, Gemini, Claude, or local LLMs (`--full` for 8 separate tools).
- **Hermes plugin:** `hermes-plugin/` v0.3.0 (`obs_rust_status`, `obs_rust_record`,
  `obs_rust_sources`, `obs_rust_studio`, `obs_rust_window`, `obs_rust_clip`).
- **Omarchy widget:** `MCPVOT/omarchy-obs-rust` (left: record, middle: `obs-ws repair`,
  right: Studio HUD), zero-timer `FileView` watching `obs-rec.state`.
- **Guides:** `AGENTS.md`, `docs/AGENT-WORKFLOWS.md`, `docs/AI-CUSTOMIZATION.md`,
  `docs/STUDIO-WORKFLOW.md`, `docs/ARCHITECTURE.md`, `docs/DIAGRAMS.md`, `notes/pitfalls.md`.

## Rules that bite

- **VAAPI HEVC needs `"profile": 1` (integer)** in `recordEncoder.json` — string names parse
  to `0` → `No usable encoding profile found`. Keep encoding on the GPU (VAAPI/NVENC), never
  CPU x264 unless no hardware encoder exists.
- **Portal picker needs Share:** clicking a monitor thumbnail only selects it — press **Share**
  then OK. If `obs-ws doctor` / `obs-ws list` shows `0x0`, run `obs-ws props` to reopen the dialog.
- **Edit OBS configs only while closed** (OBS rewrites `user.ini` on exit).
- **PipeWire restarts drop ScreenCast sessions** — re-pick the monitor in the portal dialog.
- **Never set `hyprbars:no_bar` on OBS** — under Wayland it strips window controls.
- **Theme safety:** never override `--toggle_border` or `--toggle_handle` (they are sizes in
  Yami, not colours); avoid pure `#ffffff` and pink/purple.
- **High-value contributions only:** `cargo fmt --check`, `cargo clippy -- -D warnings`,
  `cargo test`, and live evidence required; no spam commits.