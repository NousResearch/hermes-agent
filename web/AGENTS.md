# web/ + hermes_cli/web_routers/ — the dashboard (`hermes dashboard` → `/chat`)

**The dashboard frontend (`web/src/`) is deprecated and being removed;** the Webapp (`hermes webapp`,
the Desktop renderer) replaces it. Fix regressions here, build nothing new: a feature only the
dashboard has is a gap to close in `apps/desktop/`. The routers stay: Desktop and the Webapp call them.

Applies on top of the root `AGENTS.md`. Backend routers: `hermes_cli/web_routers/*.py`, one file per
dashboard surface, mounted by `hermes_cli/web_server.py` (+ `web_server_*.py` siblings). Frontend:
`web/src/`. Shared JSON-RPC/WS client: `apps/shared` (`@hermes/shared`), also used by the desktop.

## The dashboard embeds the REAL `hermes --tui` — not a rewrite

`hermes_cli/pty_bridge.py` + the `/api/pty` route in `web_routers/chat_ws.py` (helpers: `web_server_chat.py`):

- `web/src/pages/ChatPage.tsx` mounts xterm.js `Terminal` with the WebGL renderer, `@xterm/addon-fit`
  (container-driven resize) and `@xterm/addon-unicode11` (wide-character widths).
- `/api/pty` passes `_ws_gate` before it is accepted: `?token=` (the REST `_SESSION_TOKEN`) without the
  sign-in gate, a one-use `?ticket=` with it (browsers cannot set `Authorization` on a WS upgrade).
- The server spawns exactly what `hermes --tui` would spawn, through `ptyprocess` (POSIX PTY — WSL
  works, native Windows does not).
- Frames are raw PTY bytes each way; resize travels as `\x1b[RESIZE:<cols>;<rows>]`, intercepted
  on the server and applied with `TIOCSWINSZ`.

**Do not re-implement the primary chat experience in React.** Transcript, composer/input flow
(including slash-command behaviour), and the PTY-backed terminal belong to the embedded TUI; anything
added to Ink shows up here automatically. If you are rebuilding the transcript or composer for the
dashboard, stop and extend Ink (`tui_gateway/AGENTS.md`).

**Structured React UI around the TUI is fine when it is not a second chat surface.** Sidebar
widgets, inspectors, summaries, status panels (`ChatSidebar`, `ModelPickerDialog`)
complement the embedded TUI. Keep their state independent of the PTY child's session and surface
their failures non-destructively so the terminal pane keeps working.

## `dashboard` vs `serve`

`dashboard` and `serve` share `cmd_dashboard` / `start_server` but are independent surfaces — neither
launches the other. `serve` is a headless backend; Desktop attaches to the gateway instead and starts
`serve` only on an SSH host whose Hermes is too old to attach (`headless_backend=True`:
`cmd_dashboard` skips `_build_web_ui` and exports `HERMES_SERVE_HEADLESS=1` so `mount_spa()`
disables the SPA even if a stray `web_dist/` exists — only JSON-RPC/WS/API is reachable). The
desktop has no build/runtime dependency on this frontend. Details: `apps/desktop/src/AGENTS.md`.
What each surface (`serve`, `dashboard`, `webapp`) may do is one table,
`hermes_cli/web_server_surface.py`; read it instead of comparing `ui_surface` strings.

## Rules

- Auth: a new REST route relies on the existing auth middleware. HTTP middleware does not run on WS
  upgrades, so a new WS route checks `_ws_auth_ok` and `_ws_request_is_allowed` itself. Never a second scheme.
- Routers are one-file-per-surface; a new surface is a new `web_routers/<surface>.py`, not a growing
  `web_server.py`. After adding or removing a route run `scripts/gen_serve_handler_ledger.py`; gate one that
  only some surfaces serve with `route_on(...)`.
- Tests: Python in `tests/hermes_cli/` (routers, pty bridge); JS in the `web/` vitest suite. Python
  tests must not assert about `package.json` / `.tsx` sources (root testing rules). Root TypeScript
  style rules apply.
