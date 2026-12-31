---
name: obs-rust-omarchy
description: "OBS-Studio-Rust as a first-class Omarchy/Linux app: Cyan HUD theme, encoder profiles, keybinds, obs-websocket CLI, plugins."
version: 1.0.0
author: MCPVOT
license: MIT
platforms: [linux]
metadata:
  hermes:
    tags: [OBS, obs-studio-rust, recording, VAAPI, NVENC, Omarchy, Hyprland, theme, obs-websocket]
    related_skills: [evox2-game-recording, evox2-hud-uiux, omarchy-make-plugin]
---

# obs-rust-omarchy — OBS-Studio-Rust as a first-class desktop app

Repo: https://github.com/MCPVOT/obs-rust-omarchy (public; code MIT, docs/theme CC BY-SA 4.0).
A companion for [obs-rust/obs-studio](https://github.com/obs-rust/obs-studio): the
**Cyan HUD** theme variant, hardware-neutral encoder profiles (VAAPI for AMD/Intel,
NVENC for NVIDIA, x264 fallback), a capped systemd slice, Hyprland keybinds, an
obs-websocket CLI, a Hermes plugin, an Omarchy bar widget, Mermaid engineering maps,
a contributor leaderboard and agent/human templates. The reference machine (Omarchy, Radeon 8060S)
setup is the reference; swap encoder/keybind paths for other hardware.

## Fast map

- Repo: `obs-rust-omarchy` — AGENTS.md, docs/{ARCHITECTURE,DIAGRAMS,WORKFLOWS,
  ROADMAP,LEADERBOARD,AGENT_TEMPLATES,SKILL-AUDIT}.md, notes/pitfalls.md.
- Install: `themes/Cyan HUD.ovt` → `~/.config/obs-studio-rust/themes/`; profile
  `reference machine Game` → `basic/profiles/`; `systemd/obs.slice`; `hypr/obs.lua`; `bin/*` →
  `~/.local/bin/`.
- Control: `obs-open`, `obs-close`, `obs-rec`, `obs-move`, `obs-zoom +/-/0`,
  `obs-ws req GetRecordStatus|GetStats|GetInputKindList`, `obs-ws list|settings|props`.
  Default keybinds: SUPER+ALT+O record toggle, K focus/launch, M move screen,
  SHIFT+O close, = / - / 0 font zoom.
- Hermes plugin (`hermes-plugin/`): tools `obs_rust_status`, `obs_rust_record`,
  `obs_rust_sources`.
- Omarchy plugin (`omarchy-plugin/mcpvot.obs-rust/`): bar widget `● REC / ○ OBS`, click
  toggles `obs-rec`; `omarchy plugin validate`, `omarchy agent look plugin`,
  `omarchy bar put mcpvot.obs-rust --section right`.

## Rules that bite

- VAAPI HEVC needs `"profile": 1` (integer) in `recordEncoder.json` — names parse to 0 →
  `No usable encoding profile found`. Keep encoding on the GPU (VAAPI/NVENC), never x264
  on a machine that also games.
- Edit OBS config only while it is closed; restart via `obs-close`/`obs-open`.
- Restarting PipeWire kills the portal ScreenCast session and Electron/Chromium mic
  clients — re-pick the monitor (Outputs → DP-1 → **Share**) and restart the desktop app.
- Never set `hyprbars:no_bar` on OBS in Omarchy (frameless → no close/move); floating
  workspaces auto-arrange the window (expected).
- Theme: do not override `--toggle_border`/`--toggle_handle` (they are sizes); no pink, no
  pure white (`#fff`), ink is `#e6f3f8`.
- High-value only: no spam commits (leaderboard scores 0); PRs need evidence
  (screenshot / ffprobe / obs-ws / sensors).