---
name: obs-rust-omarchy
description: Use when configuring, controlling, or customizing OBS-Studio-Rust on Omarchy/Linux.
version: 1.2.0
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
- Recording demos or gameplay with live chapter markers, scene switching, audio mute control,
  and hardware-accelerated FFmpeg post-processing (remux, trim, privacy blur, 9:16 vertical export).
- Diagnosing black previews (Wayland ScreenCast portal) or encoder errors.

## Fast map

- **Diagnostics first:** run `obs-ws doctor` — a **read-only** JSON probe of OBS WS, capture
  source size, stale-portal detection, encoders/GPU, Hyprland monitors, disk and resolved
  XDG paths (prints zero secrets). It never repairs; run `obs-ws repair` when it reports
  `0×0` or `portal_stale_after_pipewire_restart`. `obs-ws selftest` is the second read-only
  probe: JSON scorecard for `obs-rust setup --dry-run`, the 2-tool MCP byte budget,
  `obs-clip list`, disk space and zero HUD listening sockets.
- **Local config (untracked):** `~/.config/obs-rust-omarchy/config.toml` (copy from
  `config.example.toml`; `thermal_guard_c` is enforced by `obs-clip`, optional
  `whisper_bin`/`whisper_model`). Never commit personal paths, usernames, or private presets.
- **Runtime state:** `${XDG_STATE_HOME:-~/.local/state}/obs-rust-omarchy/`
  (`obs-rec.state` — written only by `obs-rec`; `active-chapters.json` — live markers,
  finalized to `<stem>.chapters.json` on stop; `obs-rust.log`; `obs-preview.png`).
- **Rust CLI (`cli/`, 10 binaries, 0 listening ports):**
  - `obs-ws` (`info|list|settings|props|toggle-record|start-record|stop-record|chapter|pause|scene|mute [input] [--on|--off]|req|doctor|selftest|repair|preview|mcp` — `mute` lists audio inputs/mute states or toggles one; `doctor` is read-only; `repair` restarts a stale portal, fits canvas, opens the picker, and reconnects stale portals even offline)
  - `obs-size` (`small|medium|large|full|+|-`), `obs-clip` (`list|probe|remux|web|vertical|blur|sheet|autocut|trim|bundle|captions` — `thermal_guard_c` gate on heavy VAAPI ops)
  - `obs-rec` (`SUPER+ALT+O`, `--demo` DND, writes `obs-rec.state` and finalizes the chapter sidecar), `obs-open` (`SUPER+ALT+K`), `obs-close` (`SUPER+ALT+SHIFT+O`), `obs-move` (`SUPER+ALT+M`), `obs-zoom +|-|0` (`SUPER+ALT+=/-/0`), `obs-rust` (launcher + `setup [--dry-run]` for config.toml/obs.slice/portal drop-in/HUD desktop entry + `apply-profile [--dry-run] [--preset vaapi-hevc|vaapi-h264|nvenc]`), `obs-leaderboard`.
- **Native Tauri v2 Studio HUD (`studio-app/` → `obs-studio-hud`):** zero-Node, zero-server,
  zero-port desktop app using direct in-process Rust IPC (`get_state`, `get_preview_data_url`,
  `get_image_data_url({path})`, `get_clips`, `run_action`; `run_action` covers record/pause/
  scene/chapter/mute/repair/props/open/close/move/size/zoom/clip/open_path/apply_profile/
  open_folder). Features: live preview S/M/L/WIDE, Audio Mixer mute buttons, Disk chip +
  low-disk REC guard, Profile/Encoder badge + 1-click **FIX VAAPI** (only enabled while OBS
  is closed), inline TRIM/BLUR drawers, Contact-Sheet QA lightbox (`VIEW SHEET` / `OPEN FILE`
  / `× CLOSE`, `Esc`), last-output bar with `OPEN OUTPUT` (`open_path`), Demo DND cleanup,
  offline repair, zoom-while-recording guard, whisper readiness pill. Build:
  `cargo build --release --manifest-path studio-app/Cargo.toml`.
- **Lean Rust MCP server (`obs-ws mcp`):** 2 compact tools by default (`obs_ctl` + `obs_help`,
  persistent localhost WebSocket, compact JSON) for minimal token overhead across Hermes,
  DeepSeek V4.1 Flash 1214, Gemini, Claude, or local LLMs (`--full` for 8 separate tools).
  `obs_ctl` ops: `status | audio | doctor | repair | record | pause | scene | chapter |
  preview | window (incl. hud) | clip | apply_profile`.
- **Hermes plugin:** `hermes-plugin/` v0.3.0 (`obs_rust_status`, `obs_rust_record`,
  `obs_rust_sources`, `obs_rust_studio`, `obs_rust_window` incl. `hud`, `obs_rust_clip` incl.
  captions `model`).
- **Omarchy widget (packaged):** `MCPVOT/omarchy-obs-rust` / `omarchy-plugin/mcpvot.obs-rust`
  (left: record, middle: `obs-ws repair`, right: Studio HUD), zero-timer `FileView` watching
  `obs-rec.state`.
- **Guides:** `AGENTS.md`, `docs/AGENT-WORKFLOWS.md`, `docs/AI-CUSTOMIZATION.md`,
  `docs/STUDIO-WORKFLOW.md`, `docs/ARCHITECTURE.md`, `docs/DIAGRAMS.md`, `notes/pitfalls.md`.

## Rules that bite

- **VAAPI HEVC needs `"profile": 1` (integer)** in `recordEncoder.json` — string names parse
  to `0` → `No usable encoding profile found`. Use `obs-rust apply-profile --preset
  vaapi-hevc` with OBS closed (backs up to `*.bak-<ts>`; refuses while OBS runs). Keep
  encoding on the GPU (VAAPI/NVENC), never CPU x264 unless no hardware encoder exists.
- **Portal picker needs Share:** clicking a monitor thumbnail only selects it — press **Share**
  then OK. If `obs-ws doctor` / `obs-ws list` shows `0x0` or `portal_stale_after_pipewire_restart`,
  run `obs-ws repair` (it reopens and focuses the dialog; `obs-ws props` only opens the
  Properties dialog and does not reconnect a stale portal). `doctor` is read-only — it
  reports, it never repairs.
- **Edit OBS configs only while closed** (OBS rewrites `user.ini` on exit). `apply-profile`
  and the HUD FIX VAAPI button enforce this; the HUD button is disabled while OBS runs.
- **Zoom restarts OBS:** `obs-zoom` / HUD `A−/100%/A+` restarts OBS (~10 s) and is hard-blocked
  while recording (HUD + CLI/MCP) because it destroys a live take. Change text scale between takes.
- **Disk low guard:** `disk_low` surfaces in `doctor`/`selftest`, the HUD header chip turns
  red, and the HUD warns/blocks REC when `disk_low` is true — free space before a long take.
- **`obs-rec.state` sync:** only `obs-rec` writes it (the bar widget watches it). Recording
  toggled from the HUD or MCP does not update the file, so the widget dot can lag until the
  next `obs-rec` toggle. Live chapters live in `active-chapters.json` and move to
  `<stem>.chapters.json` on stop.
- **PipeWire restarts drop ScreenCast sessions** — re-pick the monitor in the portal dialog.
- **Never set `hyprbars:no_bar` on OBS** — under Wayland it strips window controls.
- **Theme safety:** never override `--toggle_border` or `--toggle_handle` (they are sizes in
  Yami, not colours); avoid pure `#ffffff` and pink/purple.
- **High-value contributions only:** `cargo fmt --check`, `cargo clippy -- -D warnings`,
  `cargo test`, and live evidence required; no spam commits.
