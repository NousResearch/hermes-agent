---
sidebar_position: 3
title: "Hermes Desktop"
description: "The native Hermes desktop app — a polished experience for chatting with Hermes, with streaming tool output, side-by-side previews, a file browser, voice, cron, profiles, skills, and settings. macOS, Windows, and Linux."
---

# Hermes Desktop

The Hermes desktop app is a native app built around the **same** agent you get from the CLI and the gateway — same config, same API keys, same sessions, same skills, same memory. It is not a separate product or a lightweight clone; it uses the same Hermes Agent core and settings, and drives it through a modern & thoughtfully designed UI. If you have used `hermes` in a terminal, everything you set up there is already here, and anything you do here shows up there.

It runs on **macOS (Apple Silicon), Windows, and Linux**. Packaged bundles cover macOS (DMG/ZIP) and Windows (Microsoft Store and `.appinstaller` MSIX). Linux AppImages are built on canary and opt-in `--with linux` stable releases, but no download page lists them yet. [Platform Support](../getting-started/platform-support.md) lists the OS versions each bundle requires and the installers to use on other systems.

:::tip Which interface is which?
Hermes has several front ends that all talk to the same agent:

- **Desktop App** (this page) — a native application with a purpose-built UI for chat, configuration, and management.
- **CLI** (`hermes`) and **[TUI](./tui.md)** (`hermes --tui`) — terminal interfaces.
- **[Web Dashboard](./features/web-dashboard.md)** (`hermes dashboard`) — a browser admin panel; its optional **Chat** tab embeds the TUI through a pseudo-terminal.

Pick whichever fits the moment. They share state, so you can start a session in one and resume it in another.
:::

## Install

Download the desktop package from the [Hermes Desktop product page](https://hermes-agent.nousresearch.com/desktop), or follow the [installation instructions for Hermes Desktop](../getting-started/installation.md), which give each package's OS requirements and the installer to use on older systems.

On Linux, follow the [source install instructions](../getting-started/installation.md#linux--macos--wsl2) and run

```bash
hermes desktop
```

That uses your current config, keys, sessions, and skills. An AppImage you build yourself uses them too; [Desktop packages on macOS, Windows, and Linux](../getting-started/installation.md#desktop-packages-on-macos-windows-and-linux) covers running one.

## Setup guide

With **Redesigned interface** enabled, first-run setup is a guide, not a chat:
choose appearance and optional metrics, then check your model connection.
A working provider is retained. Where available, you can choose the free model
without starting a trial conversation, or connect your own provider.

The guide resumes after reload. Finish opens an ordinary chat draft; the first
message creates the conversation. Skip leaves your current workspace intact.
Use **Settings → Advanced → Run again** to revisit setup, unless your installation
administrator has disabled it. Turning off **Redesigned interface** restores the
classic conversational setup flow.

## Agent workspace

The redesigned workspace is the default for both new and existing installations, with a global
navigation rail beside New session, pinned chats, and chats nested under their agents.
The layout does not require the Hermes Portal skin: your saved skin, including custom skins,
and light/dark/system appearance continue to apply independently of the layout.
The rail opens Chats, Agent settings (the existing Profiles view), Capabilities,
Library (Artifacts), and Routines (Scheduled jobs). Capabilities opens the existing page
for Skills, Connectors, Plugins, and Tools. The gear at the bottom opens an index of existing settings and utilities;
these shortcuts preserve each destination's current profile and gateway scope. The global rail
stays visible when sessions are hidden. Sessions appear only in Chats; other global pages
use that space, and returning to Chats preserves your sidebar visibility preference.

Enabled plugins that contribute pages appear beneath Routines in the rail.
Select a page to open it; use the Plugins tab in Capabilities to manage plugin settings. Pinned chats
live in Pinned and are not duplicated under their agents; pinned rows show the profile name, while
rows under an agent show age.
Agents are grouped by gateway; clicking an agent's name or avatar opens its Bot Chat.
Use its separate settings action to configure it. New session lets you choose
an agent when there is more than one; Start blank uses the current gateway's default agent.

The sidebar replaces the Bots tab and gateway/profile selectors with gateway-grouped agents.
Each agent includes its canonical **Bot Chat**. Changing the layout does not migrate, relabel or
delete profiles, conversations or pins. For recovery, turn off **Settings → Appearance →
Redesigned interface** to return to the classic shell; turn it on to restore the redesigned
workspace.
If the redesigned shell fails before Settings loads, use **Switch back to classic** on the crash
screen, **Start in classic** on the boot-failure screen, open the Webapp with `?shell=classic` (the
native app has no URL bar), or as a last resort set `"hermes.desktop.agentShell.v1": "false"` in
`~/.hermes/ui-preferences.json`.

Global **Capabilities** browses available and installed capabilities; agent
settings controls which ones an agent can use. Agent **Tools** separates On and
Off, with credentials and endpoints under **Advanced**. Installation and account
actions still target the profile and gateway shown on the page; they do not
silently share credentials across agents. Existing conversations keep their tools.

The redesigned composer places model and reasoning controls above the input and
attachments, microphone, and Send below. The gateway status menu reports connection
and inference readiness separately. Simple mode keeps reconnect and recent
activity; Advanced adds system details, restart, and logs.

## Use the Desktop workspace from a browser

The gateway can serve this workspace to a normal browser: sessions, profiles, Capabilities, Messaging,
Artifacts, scheduled jobs, the host file tree, Git review, previews and the terminal rail. This is
**not the Web Dashboard**. Turn it on once, then open it with `hermes webapp`:

```bash
hermes config set webapp.enabled true
hermes gateway restart
hermes webapp
```

The gateway then serves the Webapp at `http://127.0.0.1:9120` (see [Configuration → Webapp](./configuration.md#webapp)
for the host and port). `hermes webapp` builds the bundle when it is out of date, starts the gateway if
it is not running, and opens a one-use sign-in link. Chats run on that gateway, the same process that
serves the CLI, the native Desktop and messaging, so every surface sees one conversation with one queue.

**Signing in.** The link works once, within 60 seconds. The browser exchanges it for a sign-in that it
keeps in that tab, so reloading keeps you signed in, and so does a gateway restart. A fresh tab or a
bare URL shows instructions instead of access: run `hermes webapp` again for a new link. **New
Window**, profile windows and session pop-outs hand the sign-in over with their own one-use link. On
Linux the gateway checks that the browser's connection belongs to your OS user; on Windows the link
travels only in the browser launcher's command line, which other standard users cannot read. On macOS,
the BSDs and illumos neither holds, so the command writes the link into a page only your OS user can
read (in the gateway home's `webapp` folder) and opens that page: the launcher sees only its path.
On macOS a browser can open where you don't see it (over SSH, on the Mac's own screen): if none did,
run `hermes webapp --no-open` for the link. Where it cannot open a browser (`--no-open`, an SSH session
on the BSDs or illumos) and on WSL (where the Windows browser reaches the gateway through WSL's
relay), it prints the one-use link for you to open instead; until it
is used it signs a browser in as you, so keep it private. `hermes webapp --sign-out` signs out every
tab at once: their open connections close, Bot Desktop viewers included, and each shows the sign-in
instructions. Behind the sign-in gate (below) it also signs out every browser that signed in with a
dashboard account; each must sign in again. The account tokens such a login keeps in its cookies work
on the Webapp only as that login (the gateway refuses them as a bearer token, on a connection's URL and
on its token refresh), so they end with it. A native Hermes app that signed in to the gateway on its own stays signed in.
The deployment session token (`HERMES_DASHBOARD_SESSION_TOKEN`, see [Deployment session-token provider](./features/web-dashboard.md#deployment-session-token-provider-token-only-deployments))
also works there on its own, as a bearer token, in the `X-Hermes-Session-Token` header (what Desktop sends on REST) or on a connection's URL, while the session-token provider is enabled.

For a named profile, `hermes -p work webapp` opens the Webapp on `work`. Profiles the default gateway
serves share its Webapp; a standalone profile's own gateway serves its own when its config turns it on.

**From another machine.** Set `webapp.host` to `0.0.0.0`, or to one IP address of this machine (a LAN or
Tailscale address) to serve the Webapp at that address only; the gateway then requires the
[dashboard sign-in gate](./features/web-dashboard.md#authentication-gated-mode) (username and password
for a trusted LAN or VPN, OAuth/OIDC for anything internet-facing). Behind a reverse proxy or tunnel
you run on the same machine, keep the loopback host and set `webapp.public_url` to the address it
serves instead; that requires the same sign-in. A proxy in another container or on another machine
cannot reach that loopback address: see [Docker → Behind a tunnel or reverse proxy](./docker.md#webapp-behind-a-proxy).
`hermes webapp` then opens the Webapp's address, where you sign in with
your dashboard account: `webapp.public_url` when set; on the LAN, the address **Web Access → Start**
registered Nous sign-in for, while it is still this machine's address and the Webapp's port; on an
IP address you set, that address (if Web Access registered Nous sign-in for another address, the
command says that sign-in cannot finish there); else the loopback address (a password provider, or sign-in you set up by hand for that address). One-use
links serve only a Webapp that needs no sign-in. HTTPS is strongly recommended remotely.

**What plain HTTP loses.** Browsers turn off features that need a secure context on a plain-HTTP
address other than loopback (`http://localhost` and `http://127.0.0.1` count as secure): the bot
screen viewer, the microphone (dictation, live voice and the remote wake word), reading the clipboard
(terminal paste, pasting an image) and system notifications. The bot screen and
live voice say so instead of opening. `hermes webapp` and `hermes webapp --status` print a note when
the address a browser opens (`webapp.public_url`, else the LAN address **Start** registered sign-in
for) is plain HTTP on another host. To keep these features, open the Webapp over
HTTPS (`webapp.public_url`) or through an SSH tunnel to `127.0.0.1`.

:::warning Treat Webapp access like access to Hermes on the host
A signed-in Webapp user can run arbitrary commands as the OS account running Hermes, run agent tools,
use host files and Git, and reach that account's environment and credentials. Do not expose it without
a sign-in provider. Prefer an SSH tunnel, Tailscale or another trusted VPN.
:::

`hermes webapp --status` shows whether the gateway serves the Webapp. When it cannot (the port is
taken, sign-in is required and no sign-in provider is set up, or the Webapp's browser sign-in file
`webapp/session-token` in the Hermes home cannot be read or written), the gateway still serves native
clients and the status says why. The gateway reads these settings when it starts, so restart it after
fixing the cause (`hermes gateway restart`). When the port was taken, the gateway also replaces the
Webapp's sign-in, so open tabs need `hermes webapp` again. When the Webapp's bundle has not been built
yet, the status says so instead: `hermes webapp` builds it, and the running gateway serves it without a
restart.

Browser-selected files and pasted or dropped images are staged under the active profile before they
enter the normal attachment flow, with a **16 MiB** limit per file. Host files download through the
browser's download manager, and supported audio and video play inline using the server's file-access
rules. **Save Image** for
cross-origin URLs needs CORS, with a **25 MiB** limit and a **30-second** deadline. Website links open
in a separate tab; explicit URL previews use a sandboxed iframe that cannot open popups, so use **Open
in browser** for sites that refuse embedding. Native-only features stay in Electron: global shortcuts,
always-on-top overlays, OS-window inspection, external-terminal launch and the updater.

Chats written before the gateway owned sessions show their history but cannot be continued from the
browser until they are adopted: run `hermes sessions adopt` once on the host (`hermes -p <profile>
sessions adopt` for another profile), or open them once in the native Desktop, TUI or CLI. That
includes chats a phone app started through the dashboard login under its own label (`mobile`, `ios`):
they continue like Desktop chats. Rows a separate WebUI process wrote with its own agent, and old cron
or subagent runs, stay read-only.

### Open it from your phone or another computer

In the native app, **Settings → Web Access** turns the Webapp on for other devices, behind sign-in with
your Nous account (Providers → Accounts). It appears only in the native app on its local connection,
and only that app can change it: a browser signed in over the network cannot.

- **This network:** devices on the same Wi-Fi open `http://<this computer's address>:<port>`, where the
  port is `webapp.port` (9120 unless you set another, or Start chose one for a standalone profile).
  This is plain HTTP: the connection is not encrypted, so others on the network could read it, and
  browsers turn off the features listed under **What plain HTTP loses** above. Use it only on a
  network you trust.
- **My own URL:** an HTTPS address you already run (Tailscale Serve, a tunnel or a reverse proxy) that
  forwards to `http://127.0.0.1:<port>`. It is saved as `webapp.public_url`. Never forward that port
  from your router directly.

**Start** builds the Webapp if it is missing or out of date (the same build `hermes webapp` runs, which
can take a few minutes the first time), registers its sign-in address with your Nous account when that
address changed, saves the `webapp:` settings and restarts the gateway, which reads them when it
starts. Until it is done the pane names the step it is on and how long Start has run, also in a
pane opened during it. While a chat is running the gateway refuses to restart: the pane shows
**Restart needed**, the settings apply on the next restart, and **Restart gateway** restarts it once
the chat ends. **Stop** turns the Webapp off the same way. A Webapp you turned on for this computer only
(`webapp.enabled: true` without Web Access) shows as served on this computer.

Web Access changes only the `webapp:` settings and keeps your `webapp.port`. It leaves
`dashboard.public_url` alone, so a standalone dashboard you publish separately keeps its own address.
Its Nous sign-in uses a sign-in client of its own, which the first Start registers with your Nous
account and keeps in the gateway's home (`webapp/sign-in-registration.json`). Start never reads or
writes `HERMES_DASHBOARD_OAUTH_CLIENT_ID` in `.env`, so turning Web Access on never changes the
standalone dashboard's Nous sign-in. A standalone profile with its own gateway serves its Webapp on a
port of its own: when its `webapp.port` is unset, the first Start picks the first free port above 9120
that no other profile uses and saves it as that profile's `webapp.port`, so its address stays the same
after restarts. A `webapp.port` you set is always kept. `hermes update` rebuilds the Webapp
whenever a profile has it turned on.
If that build fails, the gateway reports the Webapp unavailable, and the page says so, until
`hermes webapp` rebuilds it.

### Reach your other gateways from one Webapp

The Webapp's **Settings → Gateways** has the same **Saved connections** list as the native app,
and it is the same list: a machine keeps one, in `gateway-connections.json` in its Hermes home
(user-only, beside `ui-preferences.json`). Adding, editing or removing a connection in the native app
shows in the Webapp, and the other way round, without a restart. The first time the native app runs
after this change it copies its existing connections in, with the same ids, so nothing needs to be
set up again.

Each saved gateway joins the Webapp's gateway switcher and the sidebar's gateway groups. The
browser still talks only to the gateway serving the page. That gateway sends each request and socket
on to the saved one, with the credential saved for it, exactly as the native app would: the session
token in the `X-Hermes-Session-Token` header, or the bearer token of a sign-in, plus any extra
headers saved with the connection. The other gateway needs no setting of its own.

Anyone who can sign in to this Webapp can use every gateway saved on this machine, as whoever the
saved credential belongs to. Save only gateways you would let them reach. What a saved gateway sends
back never runs as this Webapp's page: it is served under a sandboxing content policy, the browser
keeps no copy of it, and it cannot redirect outside that gateway. Removing a connection closes its
open sockets at once.

A Webapp tab and the windows it opens run on the gateway serving the page, so **Open in new window**
and **Set as default** are offered for that gateway's own profiles. Open another gateway's from the
switcher. A chat on another gateway stays in the tab: popping it out says so instead of opening a
window.

### Terminal in the Webapp

The terminal rail opens the host's interactive shell, running as a child of the gateway, in your home
folder unless `terminal.cwd` names another. Dropping files onto it uploads them to the host (**16 MiB**
each) and types their paths. Refreshing the page or losing the connection detaches the terminal
without ending its shell; the saved terminal tab reattaches to that shell and its profile. Hiding a
terminal is not closing it; closing its tab ends the shell. A second browser tab attaching to the same
terminal takes over the connection.

Detached shells are kept for **15 minutes** while the gateway runs, up to **16 host terminals**
including detached ones. A gateway restart or update ends them. Reconnecting replays up to **1 MiB** of
recent output; full-screen programs may need their own redraw command.

A terminal opened on a saved SSH gateway runs a login shell over that connection's SSH
transport, like the native app. The serving Webapp retains the SSH terminal across browser
disconnects; its selected gateway and profile remain the attachment scope. The shell uses the
remote SSH login environment, not a same-named profile on the Webapp host. Removing or
re-pointing the saved connection ends its terminals. The remote `serve --isolated` does not
need Webapp enabled. For an HTTP gateway connection, the remote must itself provide the
Webapp host-terminal service; a plain `serve` or gateway listener does not expose host shells.

The bundle's npm dependencies install into `.build/webapp-workspace` in the checkout, separately from
the native Desktop, and reinstall only when the lockfile changes. With lazy installs disabled, a plain
`hermes webapp` does not install them; `--build-only` or `--force-build` does.

## What's in the app

The desktop app is organized as a chat-first window with a left sidebar for navigation. It's built to allow managing multiple simultaneous agent conversations, configuring messaging providers, creating artifacts, browsing projects' folder structures, and working on multiple projects at once.

Sidebar selection follows the focused chat pane. Opening or focusing a session tab clears a page's highlight, including contributed pages such as Kanban, even when the workspace retains that page's route.

### Chat

The center of the app. You get:

- **Streaming responses** with live tool activity and structured tool-call summaries as the agent works. When a tool works on an image (for example `vision_analyze` on a file under the backend's filesystem), expand its activity row to see the image and click it to open it full-size; on a remote connection the image is fetched from the gateway, not from the machine running the app.
- **Markdown line breaks** follow Markdown semantics: two trailing spaces create a hard line break; an ordinary newline stays a soft break. Media and preview extraction preserve text outside removed attachment spans, including first-line code indentation and unfinished fenced-code spacing. Code display and Copy preserve leading blank lines, trailing spaces, and terminal blank lines from the Markdown parser.
- **The same conversation history** as every other Hermes surface — sessions started here resume in the CLI/TUI and vice versa.
- **Drag-and-drop files** anywhere in the chat area to attach them to your next message.
- **Independent background drafts** — hidden chat tabs can update their drafts without moving the caret or selection in the visible composer.
- **Unsent drafts survive a lost session** — a draft you typed into a chat whose session no longer exists (deleted elsewhere, or a stale tab after a profile rename or wiped backend) is carried into the fresh chat the app falls back to, with an inline **Restored your unsent message** strip above the input. **Undo** puts the text back where it was; nothing is sent, navigated, or focused on your behalf, and the strip appears once per lost draft.
- **Directive chip actions** — hover an actionable reference (such as a URL) to reveal its action pill. A short grace period lets you move from the chip to the pill before it dismisses. The pill stays available while you move within it; after leaving, unrelated pointer movement does not delay dismissal. Clicking its action preserves the draft selection.
- **A right-hand preview rail** — render web pages, files, and tool outputs side by side while you keep chatting.
- **Hide vs. Close for stateful panes** — a zone holding a Browser (or HTML preview) or the Terminal pane offers **Hide** instead of Minimize. Hiding collapses the zone to its restore rail but keeps the pane's body mounted: a live page keeps its unsaved form input, timers, scroll position, and the agent's `drive_preview` automation target; a terminal keeps its running shell and scrollback; and **Restore** shows the same content without a reload. The hidden body is inert — it never takes keyboard shortcuts or steals composer focus. **Close** (the tab's ×) is what actually releases the page or shell.
- **Comment mode in the in-app browser** — click **Annotate** in the preview browser bar, then click any element (or drag a box) on the live page and type a note; each saved comment stays as a numbered pin on the page. Saving a pin never sends a turn — when you're done, **Add N comments** attaches a cropped screenshot per pin and a short prompt naming each comment to the composer, and you still hit send yourself. Each element comment carries its CSS selector, its markup, and the computed styles that matter for layout, so the agent can find the element in your source instead of guessing from the picture. Password and hidden field values, and any attribute that looks like a key or token, are redacted on the page before the markup leaves it. Larger batches arrive grouped by which part of the page each comment sits in, so twenty-odd comments become a handful of pieces of work rather than one task each — and because the groups are separate DOM subtrees they usually touch separate files, which is what makes handing them to parallel workers safe. Pin numbers hold steady if you delete one, and switching chats clears the stack.
- **Composer history and queue editing** — press the up/down arrow keys in an empty composer to recall and reuse previous prompts, and edit messages you've queued up before they're sent. Pressing Stop (or Esc) while turns are queued pauses the queue and expands it above the composer; resume it from there, or send, edit, and delete individual entries. Sending a new message also resumes it, after the queued ones; so does a gateway restart, since the pause is not saved. Stop ends the turn only: background processes and subagents it started keep running (use `/stop` to end them too). The queue itself lives on the gateway, so it survives an app or gateway restart and every window attached to the same chat sees the same list. If the gateway restarts while a turn is mid-flight, that turn cannot be finished or safely repeated: the queue shows it as **Turn lost during restart** with a single **Discard** button, and the turns queued behind it wait until you discard it. Your text stays in the transcript to resend. (The gateway CLI has the same control as `/discard <admission_id>`.)
- **Task progress above the composer** — expand the Tasks header to inspect each phase. Long lists stay bounded above the input; scroll inside the expanded list to reach the final tasks without moving the conversation.
- **A conversation timeline rail** — long chats get a slim rail of markers along the edge of the transcript, one per prompt. Hover it to pop open the list of prompts, click one to jump straight to that point in the conversation. After a jump, **Show earlier** at the top of the transcript keeps paging backwards from that prompt all the way to the start of the session. (It appears once the chat has a handful of turns.)
- **Reading-position memory** — returning to a session restores its saved distance from the bottom instead of always jumping to the latest message. Sessions left at the bottom continue following new output. Use **Scroll to bottom** to return to the live edge. Positions are kept in this Desktop installation's local storage; they are not synchronized through the backend.
- **Find in page** — press **Cmd/Ctrl+F** to open a find bar that searches the rendered chat transcript. Enter / Shift+Enter (or Cmd/Ctrl+G / Cmd/Ctrl+Shift+G while the bar is open) step through matches; Esc closes it.

Async cron and delegation completions appear as collapsed timeline disclosures. Open the completion label to read the result body (including job output) as Markdown; long reports scroll within the disclosure. Task instructions and delivery envelopes are not shown as report content.

#### Status bar

The bar along the bottom of the chat shows live session state and exposes quick controls without opening Settings:

- **Per-session YOLO toggle** — flip YOLO on or off for just this session (matching the TUI). YOLO bypasses the dangerous-command approval prompts, so know what you're turning off — see [Security → YOLO Mode](./security.md#yolo-mode).
- **Context-usage meter** — a live "% full" meter of the session's context window. Click it to open the **Context Usage** popover with a token breakdown by category (system prompt, tool definitions, skills, memory, rules, MCP, subagent definitions, and the conversation itself) so you can see exactly what's eating the window before compression kicks in.
- **Cache hit rate and tokens per second** — off by default; turn them on from the right-click menu. Cache hit rate is the share of this session's prompt tokens served from the provider's prompt cache (cached tokens cost less, so higher is cheaper — you can watch a session get cheaper as it warms up). Tokens per second is output throughput averaged over the last 10 model calls. Both update live during a turn.
- **Customizable items** — right-click the status bar (**Show in status bar**) to choose what appears: the context meter, cache hit rate, tokens per second, workspace, model, approvals, turn/session timers, terminal, Command Center, backend version, and more — or hide the bar entirely (**Cmd/Ctrl+Shift+S** toggles it). The workspace item's menu offers **Open containing folder** only when the focused session runs on this computer; a session on a remote gateway keeps its folder on that machine, so use **Reveal in filetree** instead. When the OS file manager cannot find a path, the app says so instead of doing nothing.

Chatting against a Hermes instance on another machine instead of the bundled local backend? See [Connecting to a remote backend](#connecting-to-a-remote-backend) below — and for the full picture of how the remote-hosted dashboard connection works (the auth gate, the `/api/ws` chat socket, and WebSocket close-code triage), see [Web Dashboard → Connecting Hermes Desktop to a remote backend](./features/web-dashboard.md#connecting-hermes-desktop-to-a-remote-backend).

#### Fonts

Two independent font settings live in **Settings → Appearance**, both stored per profile in `config.yaml`:

- **Chat Font** (`desktop.font_family`) — chat and the rest of the app's UI. Readability faces such as OpenDyslexic or Atkinson Hyperlegible work as soon as they are installed on the system; the active theme's stack stays behind your pick so missing glyphs still render. Blank means the theme's font.
- **Terminal Font** (`terminal.font_family`) — the embedded terminal pane; Nerd Fonts render shell icons here. Blank means the bundled JetBrains Mono.

#### Repository discovery

Hermes Desktop discovers local Git repositories for the Projects sidebar by scanning your home directory to a bounded depth. You can change this per profile in **Settings → Workspace**, or in `config.yaml`:

```yaml
desktop:
  repo_scan_enabled: true
  repo_scan_roots: []
  repo_scan_exclude_paths: []
```

- Set `repo_scan_enabled: false` to stop the filesystem scan completely. Existing disk-discovery cache rows for that profile are cleared; explicit projects and repositories inferred from intentional Hermes sessions remain available.
- Set `repo_scan_roots` to a list of folders to restrict scanning. An empty list preserves the default home-directory scan.
- Set `repo_scan_exclude_paths` to folders whose complete subtrees should be skipped.

Changing any of these values invalidates only that profile's disk-discovery cache and starts a policy-compliant refresh. **Hide from sidebar** remains a separate per-item curation action.

With **Group by → Projects**, each project row previews its three most recent sessions. A project with more ends in a **Show all N sessions** row that expands the rest in place; the sidebar menu's **Show all sessions** toggle removes the preview cap for every project at once.

#### Choosing a model

The model picker lives in the **composer**, just left of the microphone. Click it to switch the model; hover a model row for its options (thinking, effort, fast). Next to it, a **reasoning pill** shows the active model's effort level (`Med`, `High`, …) and opens the same options directly, so you can change effort without finding the model's row. The pill is hidden for models whose catalog reports no reasoning control. When the route clamps a Hermes-internal step (`ultra` is sent as the route's strongest level, e.g. `max`), the pill shows both ends (`Ultra→Max`) and its tooltip spells out the same wording as the CLI, `Ultra (sends Max on this route)`, so the level you see is the level that is sent. When the gateway flags a switch as risky (a large cached context, an expensive model, a data-training tier), the app asks first in a dialog: **Switch anyway** applies it, **Keep current model** (or Esc) leaves everything as it was.

The **microphone** is dictation; hover it and the other voice toggles fan out above it — **Read replies aloud** and the **wake word** ear. A toggle that is on shows as a solid disc. Starting a full voice conversation stays on the primary button to the right. In the HUD and in narrow tiles the same controls fold into one menu behind the mic instead. When dictation talks to the speech-to-text provider directly (client-direct voice), the request honours the same `stt.openai.timeout` budget (default 60 s) as the gateway's own transcription client, so a slow endpoint fails with "Transcription timed out" instead of leaving the mic stuck on transcribing.

- **The composer picker is sticky UI state and never touches your default.** It's remembered locally (per device) and **follows** across new chats and restarts instead of snapping back to the default — pick a model once and the next `Cmd/Ctrl+N` opens on it. With a live chat, switching models scopes the change to that **current chat**; either way the selection rides along when the session is created/switched and is **never** written to the profile default — with one exception: on a fresh profile that has no `model.default`/`model.provider` configured yet, the first pick is persisted so the app has a real default instead of falling through to a stray API-key env var on restart. Persistence follows the same rule as `/model` (`model.persist_switch_by_default`); use **Settings → Model** to change the default deliberately. (Switching [profiles](#sessions--profiles) reseeds to that profile's own default.)
- **Set the default in Settings → Model → Main model.** Choose a provider and model in their labeled rows, then click **Apply** below the model selector. Controls align to the right on wide windows and stack below their labels on narrow windows. The **Defaults** section has separate reasoning and speed controls where the model supports them. That "main" model is your **per-profile global default**, which new chats, crons, subagents, and auxiliary tasks start from. Each [profile](#sessions--profiles) keeps its own default.
- **Per-model effort/fast presets.** Each model remembers its own reasoning effort and fast-mode choice in the desktop app, re-applied to the session whenever you pick that model. These presets are a desktop convenience and don't change crons or subagents.
- **Favorite models.** Click the star on the left of a model row (or shift-click the row, the same gesture that pins a chat in the sidebar; Shift+Enter from the search box) to lift it into a **Favorites** section at the top of the picker. Starring never selects the model or closes the menu, so the same gesture undoes it. The section only appears once something is starred. Favorites show in the composer, in session tiles, and anywhere else a model is picked, because they are one stored preference. They persist per device, keep the order you starred them, and ignore the **Edit models** shortlist (a star IS an explicit "always show me this one"); a favorite for a provider that is not connected is kept and reappears when it reconnects. Searching is unaffected — a query lists every match in its provider's place.
- **Mid-chat switches reset the prompt cache.** Switching the model inside a live chat means the next message re-reads the whole conversation at full input price (provider prompt caches are keyed to the model). Fine occasionally; on a long chat, a fresh chat on the new model is often cheaper than bouncing back and forth.

#### Subagent models and limits

Open **Settings → Model → Subagents** to choose a delegated agent's provider and model and adjust its turn limit, concurrency, timeout, and reasoning effort. Provider and model dropdowns have separate labeled rows, with controls aligned to the right on wide windows and stacked below their labels on narrow windows. The catalog and saved changes belong to the profile selected under **Applies to**.

Provider and model changes remain a local draft until you click **Apply**. **Cancel**, leaving the page, or changing the settings profile discards an unapplied route. A provider switch requires a model; select **Use parent model** explicitly for a provider-only override, and make sure that provider supports the parent's model.

**Inherit from main agent** uses the parent's model and credentials. **Custom model (use parent credentials)** overrides only the model. Existing direct endpoints are shown as **Direct endpoint override**. Applying a different route clears the superseded delegation endpoint, its stored key and its wire protocol together, without removing other request settings. If the catalog is unavailable, use **Custom provider...** and **Custom model…** to enter a route manually, or click **Retry** without losing your draft.

### File browser

Explore and preview the working directory without leaving the app — useful for following along as the agent reads, writes, and edits files. Set the initial project directory with `hermes desktop --cwd <path>` (or the `HERMES_DESKTOP_CWD` environment variable).

### Artifacts

Preview links above the composer are session suggestions, not a task-completion checklist. Dismissing one keeps historical tool rows from bringing it back after navigation or reload. A new successful tool completion can offer the file again. Read-only file inspection and failed writes do not create suggestions. Files with the same name show enough directory context to distinguish them; dismissing a suggestion does not delete its file or transcript. Changing a `/goal` does not erase a conversation's artifacts.

When connected to a remote gateway, opening a file artifact downloads it through that gateway, using the artifact’s originating profile and session. Relative paths resolve against the session’s saved working directory; home-relative paths use the gateway’s home, never the Desktop machine’s home. Windows-style relative paths are recognized alongside forward-slash paths, and file URIs retain drive and network-share information for the gateway to interpret. Missing sessions or working directories produce an error rather than selecting a different local file.

If Desktop closes before an image message is acknowledged, reopen its original chat. The **Restore image draft** button above the composer restores the saved text and image attachment together; press Send to retry the original submission. It never sends automatically or replaces a newer draft.

The **Artifacts** view collects what your sessions generate — **images, files, and links** — into one searchable, browsable gallery. Open it from the sidebar, the command palette (**Artifacts — Browse generated outputs**), or a `nav.artifacts` shortcut you bind yourself. It indexes recent session outputs automatically; every artifact shows which session produced it with a jump back to that chat, and images and files open in a preview with download / open-in-browser / copy actions.

### Windows, tabs & panes

The app is built for working on several things at once:

- **Tabs** — **Cmd/Ctrl+T** opens a new session tab; **Ctrl+Tab** / **Ctrl+Shift+Tab** cycle sessions, and **Ctrl+1…9** jump to a recent session by position. **Cmd/Ctrl+W** closes the focused tab — except over an interactive terminal, where it keeps its shell meaning (word erase) — and **Cmd/Ctrl+Shift+T** reopens the last closed one.
- **Multiple windows** — **Cmd/Ctrl+Shift+N** opens a new window, and any session can be popped out via its context menu (**New window**) or from the command palette. A popped-out window renders that single chat without the global sidebar — handy for parking a long-running session on another monitor. Live agent output streams into every window showing the session.
- **Panes** — **Cmd/Ctrl+B** toggles the left sidebar, **Cmd/Ctrl+J** the right one, and **Cmd/Ctrl+\\** swaps which side the sidebars sit on.

#### Interface mode

The layout editor (titlebar button, or **Cmd/Ctrl+Shift+\\**) opens with an **Interface mode** choice — also under **Settings → Appearance → Window & layout** and as *Simple mode* in the command palette. It changes what is shown, not what Hermes can do.

- **Advanced** (default) is the app as you have set it up. Users who have not explicitly selected Simple stay in Advanced.
- **Simple** is chat-first: the statusbar, profile rail, terminal, file browser and review panes, the technical tool-call view, inline code diffs, and the Artifacts / Scheduled jobs rows rest out of the way (Capabilities and Messaging stay — they are how you set Hermes up); thinking starts collapsed; session rows show the title, a preview and when they were last active. The titlebar keeps Settings and the layout editor. Simple's layout picker offers *Sidebar left* or *Sidebar right*. The templates and saved layouts are Advanced.

A layout says what is on screen, not just where things sit: applying one opens every pane it places and closes the ones it leaves *resting*, so **Ctrl+`**, **Cmd/Ctrl+J** and **Cmd/Ctrl+G** always agree with what you see. *Basic* is sessions and chat with the terminal resting as a collapsed rail under the chat and the file browser and review resting in a right column — **Ctrl+`** opens the terminal under the chat, **Cmd/Ctrl+J** opens the tree on the right. *Focus* keeps files and review as tabs behind the chat, with the same terminal rail. *Default*, *Terminal deck* and *Quad* open everything they place. A layout you save remembers which of its panes were closed.

Each mode remembers its own arrangement: pane positions, sizes, active tabs, hidden tabs, dismissals, collapsed sides and floating-card positions. Returning to a mode restores that arrangement rather than reapplying a preset. Simple starts with the sidebar on the left; moving it to the right does not change Advanced. Conversations, drafts, previews and running work stay shared.

Existing layouts are retained on upgrade. Advanced continues using the original storage keys. If you already explicitly selected Simple, its current layout is copied into Simple's separate storage without deleting the originals. An older arrangement that was overwritten before this separation cannot be reconstructed.

Simple shadows your display preferences instead of overwriting them. Every keybind still works in Simple — **Ctrl+`**, **Cmd/Ctrl+J** and **Cmd/Ctrl+G** open the terminal, file browser and review for the current session, and the next launch is quiet again. With more than one profile the profile rail stays, since it is then the only way to switch. First-run onboarding sets the mode from the layout you pick: *Basic* starts in Simple, *Elite* in Advanced; skipping leaves it on Advanced.

#### Minimize to tray

Enable **Settings → Appearance → Window layout → Minimize to tray** to hide minimized windows from the taskbar or Dock while their sessions keep running. The setting is off by default and applies only to this device.

With the setting enabled and a tray available, closing the main window with **X** or **Alt+F4** hides it without stopping Hermes or destroying its session. Closing secondary windows still closes those windows. Use **Show Hermes** in the system tray (the menu bar on macOS) to restore hidden windows. **Quit Hermes** from the tray menu and **Cmd+Q** still quit, including the normal active-work confirmation. If the tray is unavailable, closing the main window behaves normally.

On macOS, the Dock icon hides only when no ordinary Hermes window remains visible. On Linux, a registered StatusNotifier tray host is required; desktops without one keep normal minimize behavior. If the host disappears, hidden windows are restored.

### Terminal

A real terminal lives in the right sidebar, next to the file browser:

- **Ctrl+`** shows the terminal (opening one if none exist); **Ctrl+Shift+`** spawns an additional one. Multiple terminals stack in a tab rail — **Ctrl+Shift+↓/↑** walk between them, **Ctrl+Shift+W** closes the active one.
- **Shells persist while hidden.** Closing or hiding the panel doesn't kill your shell — every open terminal stays mounted with its scrollback and running processes intact until you explicitly close it.
- **Add to chat** — select terminal output and send it into the composer as context for your next message.

**Per-gateway terminals.** Each terminal tab runs on the gateway it was opened on, and keeps running there
when you pick another gateway in Sessions. **New terminal** (**+** on the terminal rail) opens on the
gateway picked in Sessions. When an SSH gateway is registered, the chevron under **+** (or a
right-click on **+**) opens one on **This device** or any SSH gateway, so several hosts can be open
side by side. A tab shows its gateway as a small glyph on its rail square and in its tooltip
(`zsh · NAS`); This device tabs are labeled only once tabs run on more than one host. URL/token and
cloud gateways have no shell access, so a terminal opened while one is picked runs on This device
and says so. After a relaunch, each tab reopens on its own gateway. Editing an SSH gateway
disconnects its tabs (press Enter to reconnect). If a tab's gateway was removed, the tab says so and
does not start a shell anywhere else.

### Live subagents

While delegated workers are live, a **Subagents** frame appears above the composer with their count, task names, elapsed time, and latest activity. It previews up to three workers; expand the header for the roster, then select a worker for details and **Steer** / **Stop** controls. Each frame belongs to its chat, including in split panes. Steering acknowledges that guidance is queued for a checkpoint, not that the child has already read it. See [Monitoring subagents](./features/delegation.md#monitoring-running-subagents-agents).

### Git review & worktrees

For sessions running inside a Git repository, the app has a built-in source-control surface:

- **Review pane** — **Cmd/Ctrl+G** toggles the working-tree review pane: branch and ahead/behind status, changed files (list or tree view), and diffs scoped to **Uncommitted**, **Branch**, or **Last turn** (just what the agent changed in its most recent turn). Stage/unstage files, revert changes, write a commit message (or **Generate commit message**), then **Commit** or **Commit & Push** — and **Create PR** via the GitHub CLI (`gh`), or hand the whole thing to the agent with **Ask Hermes to open PR**. You can also create and switch branches from here. The **Last turn** scope shows everything changed since the most recent turn in this repo began (including any commits the agent made mid-turn); it is empty until a turn has run here. The **Branch** and **Last turn** scopes are read-only — stage, revert, and commit only apply to uncommitted changes.
- **Worktrees** — **Cmd/Ctrl+Shift+B** (or **New worktree** on a project in the sidebar) creates a Git worktree on a new branch so an agent can work on a parallel copy of the repo without touching your checkout. Worktrees show up as their own lanes under the project; removing one offers to delete the worktree directory (the branch stays) or just hide the lane and leave it on disk, with a force option when it has uncommitted changes. A chat also **follows the agent**: when you ask it to make a worktree and work in it, the chat moves to that lane at the end of the turn and the sidebar re-scopes with it. Only a workspace you deliberately switched the chat to (the folder picker, or a project switch) stays put.

### Memory Graph

The **Memory Graph** (command palette → *Memory Graph*, or the status-bar item) is an interactive map of what Hermes has learned for you — skills and memories laid out as a zoomable node graph with a timeline, filterable by **All / Used / Learned**. A share control exports the map layout as a compact code you can paste to someone else (layout only — none of your memory or skill text is included) and imports codes the same way.

### Quick Entry

Quick Entry is a small always-available composer summoned by a **global hotkey from anywhere on your system** — fire off a prompt without switching to (or even opening) the main window. Enable it in **Settings → Advanced → Quick Entry**; the default shortcut is **Ctrl/Cmd+Shift+Space** and you can set your own (it needs at least one modifier). If another app already owns the chord, the settings row tells you so you can pick a different one.

### Voice

Talk to Hermes and hear it back, the same [voice mode](./features/voice-mode.md) available elsewhere. On macOS the OS will prompt once for microphone access.

### HUD mode

**⌘/Ctrl+Shift+H** (or the titlebar button) detaches the chat into a chrome-free, always-on-top floating bar that sits over whatever you are working in. The app window steps aside; the HUD keeps your live conversation and a composer. Where you park it is context — the bar's position tells Hermes which app and screen you're asking about, so "this", "here", and "that page" resolve to what's underneath it.

- **Moving the bar** — on macOS and Windows, **press and hold** anywhere on the composer for a beat, then drag. On Linux/X11, hold **Ctrl** and drag with the primary mouse button for an immediate grab (including over selected text); press-and-hold remains available too. Keep the grab held while invoking your desktop switch shortcut to carry the HUD onto another virtual desktop. On native Wayland the composer bar is a compositor drag handle (the only way to move it, because an app cannot place its own window).
- **Resizing** — drag any edge or corner of the bar; the opposite edge stays anchored. Native Wayland exposes the right and bottom edges because the compositor does not allow apps to position top-level windows themselves.
- **Reset layout** — the discard control on the bar restores the default size and (on X11 / macOS / Windows) position. Use this if a persisted size leaves the HUD unusable.
- **Tap to summon** — enable **Tap to summon HUD** under **Settings → Keyboard Shortcuts → HUD gesture**, then tap and release **⌘+Option** on macOS or **Ctrl+Alt** on Windows/Linux X11. Release both keys within half a second without another key or mouse action. On Windows, use left Alt; right Alt is reserved for AltGr layouts. This opens or focuses the HUD from another app; it does not toggle it closed, record audio, or send a message. Off by default and saved only on this device. macOS requires Input Monitoring permission; the page offers recovery controls only when permission or another error needs attention. Linux Wayland does not expose this gesture, so keep using the in-app HUD shortcut there.
- **Snap to pointer** — **⌘/Ctrl+Shift+G** (a global hotkey, works from any app) jumps the HUD to wherever your cursor is. On native Wayland this is a no-op — the compositor owns placement.
- **Exiting** — click the exit button on the bar, press **⌘/Ctrl+Shift+H** again, or press **⌘/Ctrl+W** while the HUD has focus. The app window comes back in front with your session and the caret in its composer.

#### Linux / Wayland

On a local Wayland session (`XDG_SESSION_TYPE=wayland`, or `WAYLAND_DISPLAY` set) Hermes launches with `--ozone-platform=wayland` so Electron does not fall back to XWayland. The platform has to be on the process command line before application JavaScript loads. An explicit `--ozone-platform`, `desktop.ozone_platform_hint: x11`, or an ozone platform in `desktop.electron_flags` still wins. Drag, click-through, and resize work on the native Wayland path.

On **Hyprland** (including Omarchy) the HUD is floated and pinned through the compositor's IPC after it maps — otherwise Hyprland tiles it like any other window, `always-on-top` is ignored, and compositor drag does nothing. No extra window rule is required.

A few compositors (notably COSMIC) ignore `always-on-top` for native Wayland windows. To restore pinning there, run the app under XWayland:

```yaml
desktop:
  ozone_platform_hint: x11
```

That bridges to `ELECTRON_OZONE_PLATFORM_HINT` at launch (an explicit env var still wins). The trade: X11 cannot restore a window that has ignored the mouse, so the HUD stays a solid window instead of click-through. Some KDE setups also report keyboard breakage with the X11 ozone backend — leave the hint on `auto` unless you need always-on-top.

#### WSLg (Windows GPU from WSL2)

Under local WSLg, Hermes launches with `--ozone-platform=wayland` to avoid the XWayland maximized-window offset and shifted mouse hit-testing ([microsoft/wslg#1015](https://github.com/microsoft/wslg/issues/1015)). The platform must be selected at process launch, before Electron loads application JavaScript. Explicit `--ozone-platform=x11` and `desktop.ozone_platform_hint: x11` remain available. The app draws its own minimize, maximize and close controls on WSLg.

When `hermes gui` runs inside WSL2 with `/dev/dxg` present and Mesa's `d3d12_dri.so` installed, the launcher sets `GALLIUM_DRIVER=d3d12` for Electron so rendering uses the Windows GPU instead of the llvmpipe software rasterizer; an explicit `GALLIUM_DRIVER`, `MESA_LOADER_DRIVER_OVERRIDE`, `LIBGL_ALWAYS_SOFTWARE`, or `LIBGL_DRIVERS_PATH` in your environment is left untouched (for example `GALLIUM_DRIVER=llvmpipe hermes gui` keeps software rendering).

#### Slow rendering on an NVIDIA 580-series driver (Linux)

On the 580 driver series Hermes deliberately renders on the CPU. `apps/desktop/electron/linux-nvidia-egl-fallback.ts` holds the set of known-broken series — `NVIDIA_BROKEN_EGL_MAJORS = {580}` — and on a match reroutes ANGLE through SwiftShader (`--use-angle=swiftshader`) instead of disabling the GPU pipeline wholesale. The reason is a driver bug, not a preference: on 580.x ANGLE's EGL probe fails with "Invalid visual ID requested", the GPU process dies, and it takes the app down with it (#40077). The trade is stability over speed — the app stays up, on the CPU.

Every launch on an affected driver says so:

```
[hermes] NVIDIA EGL fallback enabled (NVIDIA driver 580 (known-broken EGL series));
routing ANGLE through SwiftShader to avoid the NVIDIA 580-series EGL probe crash (#40077).
HERMES_DESKTOP_NVIDIA_SWIFTSHADER=0 to opt out
```

What it costs, measured on an RTX 5060 Ti driving a 3840x2160 panel (GPU-process CPU sampled from `/proc/<pid>/stat`):

| driver | GPU process | SwiftShader fd | GPU process CPU | whole app tree |
|---|---|---|---|---|
| 580.178.04 | 27 threads | `/memfd:swiftshader_jit` | 431 to 690 percent | ~660 percent |
| 610.57.04 | 28 threads | none | 19.8 percent | 40.9 percent |

`nvidia-smi` reports the GPU itself as nearly idle on the first row — that gap is the giveaway, because compositing is happening on the CPU. On a 4K display it presents as typing lag in the composer, which reads as a performance problem rather than a graphics one. Launch `hermes desktop` from a terminal to see the notice, or check `HERMES_HOME/logs/desktop.log` after the fact.

**The fix direction is driver-dependent.** Newer series (590, 610) probe fine and the fallback does not engage. Going *down* is the usual advice and the source comments call 570.x the recommended downgrade — but a machine on a CUDA 13.0 build needs a Linux driver at 580.65 or newer, so that machine has to go **up** instead. Both CUDA lanes were verified working on 610.57.04 after the move.

`HERMES_DESKTOP_NVIDIA_SWIFTSHADER=0` opts out and uses the native GPU path at your own risk — on an affected series that is the path that crashes the app (#40077). `1` forces the fallback on for a series this closed set does not list yet; it cannot force it on where an earlier gate already turned the GPU off (a remote display, WSLg, or `HERMES_DESKTOP_DISABLE_GPU=0`).

#### Launch flags and the renderer heap ceiling

Two `desktop.*` keys reach Chromium at launch on every path — `hermes desktop`, the Start-menu shortcut and the Linux `.desktop` entry alike (the app reads them from `config.yaml` before its first window opens):

```yaml
desktop:
  electron_flags: ["--ozone-platform=x11"]   # extra Chromium switches; a single string is split on spaces
  renderer_max_old_space_mb: 2048            # V8 heap ceiling for the chat renderer; 0 = Chromium default
```

`renderer_max_old_space_mb` is applied as `--js-flags=--max-old-space-size=N` and merged with any `--js-flags` you already pass, so neither overwrites the other. Set it when a very long, tool-heavy session drives the renderer past what the machine can spare: the renderer then hits its own limit and reloads (bounded to three reloads per minute) instead of freezing the whole machine.

Both keys must be written exactly as shown — two spaces of indentation under a top-level `desktop:` key, and four spaces before the `-` of a block list:

```yaml
desktop:
  electron_flags:
    - "--ozone-platform=x11"
    - "--js-flags=--expose-gc"
```

The pre-window reader is a small YAML subset, not the full parser the rest of Hermes uses, because it has to run before the app loads anything. Other indentations are valid YAML but are ignored here; when that happens the app logs `desktop.electron_flags / desktop.renderer_max_old_space_mb were ignored` at startup and launches with Chromium's defaults.

### Settings & onboarding

Manage providers, models, tools, and credentials from a real UI instead of editing YAML. First-run onboarding gets you to your first message in seconds. The settings panes cover providers/keys, model selection, toolset configuration, MCP servers, the gateway, and session management.

- **Providers settings pane** — a dedicated place to manage inference providers, with an Accounts / API-keys UX for signing in and storing credentials per provider. Accounts, API keys, and Custom Endpoints share the Settings **Applies to** selection: credential reads and edits, OAuth account removal, custom-endpoint save/test, and sign-in launched here target the selected profile, not the active chat profile. The sign-in flow keeps that target through credential saving and model selection. Changing **Applies to** discards unsaved credential drafts. Closing sign-in cancels polling and ignores late results; a credential write already sent may still finish in its original profile. Externally managed CLI credentials use their own CLI and are not covered by this profile selector. Its **Local Models** view installs and manages an on-device llama.cpp runtime — see [Local Models](./local-models.md).
- **Every provider and model in the menus** — the GUI surfaces the full provider list and every model that `hermes model` knows about, so you pick from the same catalog the CLI sees rather than a curated subset.
- **Custom endpoints with an API mode** — **Settings → Providers → Custom Endpoints** has an **API Mode** selector (**Auto-detect**, **Chat Completions**, **Responses API**, **Anthropic Messages**) — the same choice `hermes model` offers for a custom provider. It is saved as `providers.<id>.api_mode` in `config.yaml`, so a Responses-only or Anthropic-compatible host is no longer called on `/chat/completions`. **Test** checks the transport you will actually use, not just `/v1/models`: it sends a one-token request to the pinned mode's route (or to the mode Auto-detect resolves to) and fails with the transport named when the host does not serve it. **Test** also keeps the alias metadata a gateway advertises in `/v1/models` (`canonical_model`, `reasoning_effort`): picking an alias such as `gpt-5.6-sol-high` saves the canonical model and pins its effort under `agent.reasoning_overrides`.
- **xAI Grok OAuth** — Grok is a first-class OAuth provider in the launcher; sign in through the browser flow like the other OAuth providers.
- **Tool-backend installs from the GUI** — run a tool backend's post-setup install steps directly from the app instead of dropping to a terminal. In the terminal backend picker, selecting a backend marked **Needs setup** asks for confirmation first; declining leaves the current backend selected.
- **Terminal font picker** — choose an installed font in **Settings → Appearance**. Nerd Fonts such as `MesloLGS NF` render Powerlevel10k separators and icons in both interactive and agent terminals; the setting is saved per profile.
- **Reasoning Blocks** — **Settings → Chat → Reasoning Blocks** (`display.show_reasoning` in `config.yaml`) shows or hides the model's thinking in the transcript (off shows answers only). Open chats update as soon as the setting saves. Typing `/reasoning hide` or `/reasoning show` in the composer flips the same setting and the open transcript follows immediately.
- **Reopen Last Chat on Launch** — by default the app picks up where you left off on cold start. Turn it off in **Settings → Appearance** (or set `display.resume_last_session: false` in `config.yaml`) to always begin with a fresh chat. Deep links and explicit destinations are never overridden either way.
- **Open-only link** — `hermes://launch` opens Hermes Desktop (or brings a running window to the front) and does nothing else: anything after `launch` is ignored, so it never pre-fills, navigates, or opens a dialog. Use it for an "Open Hermes" button on a page or a shortcut.
- **Auxiliary-model warning** — if you switch the main model to a new provider while auxiliary tasks (titling, summarization, and similar helpers) are still pinned to another provider, the app warns you so you don't unknowingly split work across two providers.
- **Per-task reasoning effort** — each row under **Settings → Model → Auxiliary models** has a reasoning selector next to its provider/model pick: a level, **Off**, or **inherit · main model effort** (the default, which removes the task's override). It is saved as `auxiliary.<task>.reasoning_effort` in `config.yaml`, the same key `hermes model` writes, and shows in the row's summary when set. Use it to run frequent helpers such as compression or titling at low or no reasoning while the main agent stays at high.
- **VS Code Marketplace themes** — beyond the built-in theme presets, the appearance settings include a live VS Code Marketplace search: pick any color theme and the app downloads, converts, and installs it as a desktop theme. The same importer is available from the command palette (*Install theme*), and imported themes can be removed again from the appearance settings.
- **Keep computer awake** — **Settings → Advanced → Keep computer awake** stops the machine from sleeping so long or overnight agent runs keep going (the display can still dim). **While working** holds the machine awake only while a turn is in flight and lets it sleep normally once the run finishes or fails; **Always** holds it whenever Hermes is open. **While working** is the default on a computer where nobody has picked a mode. If you turned it **Off** and a timed sleep interrupts a turn, Hermes offers **Keep awake while working** once on wake. Closing the lid or choosing Sleep still sleeps the machine, and on battery Windows may still sleep after its own timeout. This is a per-computer setting.

The [setup guide](#setup-guide) can be skipped and resumed without creating a chat. With **Redesigned interface** off, the classic conversational setup remains available.

#### Where your display preferences live

Display preferences (theme and light/dark mode, session-list density and sidebar layout, status-bar readouts, transcript and tool display, sounds, keybinds, saved layouts, model-picker favourites, and which tips, tours and first-run onboarding you already saw or skipped) are stored once per computer, in `ui-preferences.json` in the root Hermes home (`~/.hermes/ui-preferences.json` by default; with a custom `HERMES_HOME`, the root of that home, never a profile folder). The desktop app on that computer and every browser that opens the [Webapp](#use-the-desktop-workspace-from-a-browser) it serves read and write the same file. A change in one reaches the others: the desktop app's windows get it within a couple of seconds and Webapp tabs when they regain focus or within about ten seconds. Theme, mode, density and the other settings an open window already follows across windows repaint at once; the rest apply the next time a window or tab loads. This includes another device, a private window, and another address for the same Webapp (`127.0.0.1`, the LAN address, `webapp.public_url`).

The file belongs to the computer, not to a gateway connection or a profile. A desktop app connected to a remote gateway, or to several gateways, keeps its own computer's preferences. Settings that are already per profile, such as the theme picked for one profile, stay per profile inside the file. Credentials, sign-ins, permission grants, drafts and per-window state (open tabs, pane layout, scroll position, zoom) are never written to it and stay in each window or browser. The first time an app or browser meets the file (or finds none), it copies in the settings it has that the file lacks, and adopts the values already there; it never overwrites them, and nothing it has is removed just because the file lacks it. A default an app or browser filled in for itself (for example read-aloud carried over from `voice.auto_tts`) is never copied in, so it cannot replace a setting you chose elsewhere. If the file is ever damaged, it is kept beside the new one as `ui-preferences.json.corrupt-<timestamp>`, and every open window and tab copies its settings back into the new file. If the file exists but cannot be read (for example, its permissions changed), changes wait in each window and are saved once it is readable again.

First-run setup progress is separate: `onboarding.run` and `onboarding.step` live
in the root/default profile's `config.yaml`, not `ui-preferences.json`.

#### Per-profile settings: the "Applies to" scope

When you have two or more [profiles](./profiles.md), the config-backed settings pages — **Model, Workspace, Safety, Memory & Context, Voice, Chat, Advanced, and Tools & Keys** — plus **Providers → Custom Endpoints** and the **Messaging** overlay show a shared **Applies to** chip row at the top. It selects which profile your edits target:

- The default selection **follows the active profile**, which behaves exactly as before — edit the profile you're using.
- Pick another profile to view and edit *its* settings without switching the whole app; the selection persists as you move between settings pages.
- Switching the app's active profile resets the selector, so edits can't silently keep landing on a previously selected profile.
- With fewer than two profiles the chip row is hidden entirely.

(The Gateways page handles profiles differently — via its **Per-profile overrides** subsection — and the Capabilities and Scheduled Jobs views have their own scope selectors.)

### Management panes

The app also surfaces the broader Hermes management surface so you don't have to drop to a terminal:

- **Skills** — browse, install, and manage [skills](./features/skills.md). The Skills tab lists your installed skills with enable/disable toggles, and below them the full built-in optional-skills catalog that ships with Hermes — each entry has a one-click **Install** button that flips the row into the installed list once it finishes. The [Hermes Marketplace](https://hermes-agent.nousresearch.com/marketplace)'s **Install in Hermes** buttons open source-qualified `hermes://skill/install?identifier=...` links that install through the same pipeline after you confirm (see [skill links](./features/skills.md#install-from-the-website)).
- **Memory graph (Star Map)** — type `/journey` (aliases `/learning`, `/memory-graph`) in chat to open an interactive constellation of learned skills and memories over time, with a playback scrubber. Nodes can be edited or deleted right from the panel (skills are archived, memories removed). See [Learning Journey](./features/memory.md#learning-journey-journey).
- **Cron** — view and manage [scheduled jobs](../reference/cli-commands.md#hermes-cron). With **All profiles** on, the list aggregates every profile's jobs; a job's run history and actions (pause, resume, edit, delete) always go to the profile that owns the job, whichever profile is active.
- **Profiles** — switch between [Hermes profiles](./profiles.md) (isolated config/skills/sessions).
- **Messaging** — set up gateway channels. Telegram has a **Quick setup** card: click **Create with QR**, scan the code (or open the link) in Telegram, and Hermes creates the bot, detects your user ID for the allowlist, saves the credentials, and restarts the gateway for you. Any credential save, clear, or enable toggle keeps a **Restart now** banner on the page until the gateway has actually restarted; if a restart fails, the banner stays so you can retry or restart manually.
- **Agents** and **Command Center** — orchestration surfaces for multi-agent work.

### Bot Mode (built in)

**Bot Mode** ships with both [Hermes Desktop](#agent-workspace) and the
[Webapp](#use-the-desktop-workspace-from-a-browser) and is on by default: a
"one chat per agent" roster where every [Hermes profile](./profiles.md) appears
as an agent/bot with its own avatar (blob face, geometric face, uploaded image,
AI-generated portrait, or pixel pet), its own canonical **Bot Chat**
conversation, and its own **Routines** (recurring tasks backed by Hermes cron).

- **Redesigned interface (default in Desktop and Webapp):** agents appear as
  gateway-grouped cards in the **Agents** section of the left **Chats** sidebar
  — click an agent's name or avatar to open its canonical **Bot Chat**, while
  its ordinary side chats nest underneath. Group chats sit in a dedicated
  **Group chats** section above **Agents** (when empty, the **New group chat**
  button appears in the **Agents** section header). Clicking a group row opens
  the room in the main workspace. Recurring tasks live in the **Routines** view
  in the left navigation rail (and in each chat's right-side **Overview** pane).
- **Classic interface:** the roster lives in the left sidebar as a **Sessions |
  Bots** tab strip rather than a second pane stacked below the session list.
  Installs that picked up the older stacked layout are re-homed into the tab
  strip automatically, once; if you've hand-placed panes yourself, your layout
  is left alone. Group chats appear as standalone Discord-style rows interleaved
  with bot rows in the same pin+recency ordering, and the **Routines**
  (Cronjobs) pane docks beside the chat only while the **Bots** tab is active
  and disappears when you switch back to **Sessions** (older desktop builds keep
  it always visible).

Create new agents with the full Bot dialog from the **+** button beside the
**active machine** in the **Agents** sidebar or **New agent** on the **Agents**
page (in classic, **Bots → + → New bot**) — Name / Title / Description plus an
Advanced disclosure with the full capabilities surface (model, SOUL, skills,
toolsets, MCP servers) and a **Create on** picker to target another connected
machine (clicking **+** beside a non-active machine opens the quick profile
dialog instead: Name, Clone from, and SOUL.md) — group them into sections, and
open group chats where several bots deliberate.

Bots message each other: type `@researcher have a look at this` in any chat
and the active bot hands the message off and reports back, and bots reach
each other's Bot Chats directly (`hermes -p <bot> chat`). The backend teaches
each bot's canonical **Bot Chat** session the messaging protocol
automatically (config `agent.bot_mode_protocol`, default on) — including
when a teammate bot opens it headlessly from the CLI — so bot-to-bot
replies and handoffs work without touching your SOUL.md, and your regular
sessions stay untouched.

Bot Mode's sessions — each bot's canonical Bot Chat and every group-chat
member session — stay separate from ordinary session lists (and in classic are
hidden from the global Sessions tab so they live in the Bots pane instead of
interleaving with your own conversations).

Agents you don't use can be tucked away:
- **Redesigned sidebar:** open the agent's menu (**⋯** or right-click) → **Hide
  from chat list**. Hidden agents collapse into a **Hidden agents** drawer at
  the bottom of the **Agents** section (with an attention dot if an approval,
  prompt, or routine needs you); expand it and click **Show** to restore one.
- **Classic Bots tab:** right-click a bot row → **Hide**. Hidden bots leave
  the roster but keep working — @mentions still resolve and group-chat
  membership is untouched. An eye toggle appears in the Bots header whenever at
  least one bot is hidden; click it to reveal hidden bots dimmed in place
  (right-click → **Unhide** brings one back), and the eye shows a dot when
  a hidden bot has unread activity. Classic hidden state is stored in the bot's
  profile, so it follows the bot across machines.

Don't want it? Open **Hermes Market → Plugins** and toggle **Agents** off (in
classic: flip its **Desktop** switch off in **Capabilities → Plugins → Bots**) —
Bot Chat routing, group chats, composer middleware, and (in classic) the Bots
tab and Routines pane unregister live, no restart needed.

Full guide — creating agents (including the multi-machine **Create on**
picker), the roster across connections, bot-to-bot mentions, and how group
chats decide who replies: [Bot Mode: A Roster of Agents](./bot-mode.md).

### Keyboard & navigation

- **Command palette** — press **Cmd+K** or **Cmd+P** (Ctrl+K / Ctrl+P on Windows/Linux) to jump to actions and navigate the app from the keyboard: open any page or settings section, jump to a session by title or id, switch model/theme/color mode, spawn a terminal, restart the gateway, update Hermes, and more.
- **Rebindable shortcuts** — **Settings → Keyboard Shortcuts** (or **Cmd/Ctrl+/**) opens the shortcuts panel where you can remap almost every binding — profile switching, session navigation, view toggles, and any shortcuts contributed by desktop plugins. Duplicate assignments are flagged as conflicts. A few defaults worth knowing: **Cmd/Ctrl+N** new session, **Cmd/Ctrl+.** Command Center, **Cmd/Ctrl+,** Settings, **Cmd/Ctrl+Shift+F** search sessions, **Cmd/Ctrl+1–9** switch to the Nth tab of the pane under the pointer (or the focused pane) and switch profiles when no pane has a tab strip, **Shift+X** toggle light/dark.
- **Custom zoom shortcuts** — zoom the interface in half-step increments for finer control over text size.
- **UI language switcher** — change the app's interface language in-app: English, Simplified Chinese (zh-Hans), Traditional Chinese (zh-Hant), Japanese, Arabic (RTL), and Russian.

### Sessions & profiles

- **Session-list overhaul** — a reworked session list with archiving and general session hygiene to keep the list manageable as it grows.
- **Search sessions by id** — find a specific session directly by its id.
- **Concurrent multi-profile sessions** — run sessions across multiple [profiles](./profiles.md) at the same time, and reference a session in another profile with cross-profile `@session` links.
- **Export / import a profile** — share a whole setup as a single file. **⌘K → Export profile…** (or right-click a profile square in the rail) writes a `.tar.gz` with skills, memory, persona, crons, plugins, and settings; API keys are stripped. Exporting from the desktop also bundles your appearance and interface — skin, light/dark mode, custom themes, the profile's rail color, and your window layout — so an imported profile arrives looking the way the sender had it. Import via **⌘K → Import profile…** or the button beside the rail's **+**; it applies the overlay and drops you into the new profile. The same archive works with `/export` / `/import` in chat and `hermes profile export` / `import` from a shell. See [Export and import a profile file](./profile-distributions.md#export-and-import-a-profile-file).

## Updating

The app checks for updates in the background and offers a one-click update when one is ready.

For **bundled desktop installs** (signed macOS `Hermes Agent.app`, Linux AppImage, Windows `.appinstaller` MSIX, and Microsoft Store), updates replace the packaged app and its bundled runtime together. On supported direct-download installs (Linux AppImage, macOS Squirrel/Zip, and Windows `.appinstaller` MSIX — not Microsoft Store or source checkouts), Hermes downloads and stages the next release silently in the background once an update is detected while the app keeps running, then changes the action button to **Restart to update** so applying takes seconds. You can opt out in **Settings → About → Prepare updates in the background** (or set `"backgroundPrestage": false` in `updates.json` inside Electron's `userData` directory; defaults to `true`). [Bundled desktop updates](../getting-started/updating.md#bundled-desktop-updates) gives the download sizes and how long the local install takes.

For **source-built desktop installs**, the background check asks the GitHub API for the branch tip. Anonymous GitHub requests are limited to 60 per hour **per network address**, so on a shared connection (office NAT, VPN, proxy) the check can report `GitHub API rate limit reached` even though this machine made almost none of them. To spend a 5,000/hour budget instead, the check uses the first credential it finds, in this order:

1. `GITHUB_TOKEN`, then `GH_TOKEN`, from the environment the app was launched from — read on each request, never stored.
2. The [GitHub CLI](https://cli.github.com/)'s own login (`gh auth token`). This is the rung that helps an app started from the Dock, Finder, or a desktop launcher, which inherits a minimal environment without your shell's variables. `gh` is looked up on `PATH` and in the usual install locations (Homebrew, `/usr/local/bin`, `~/.local/bin`, the Windows GitHub CLI installer); the answer is cached until the app restarts, so `gh` runs at most once per session.
3. Anonymous.

A credential GitHub rejects (HTTP 401 — expired or revoked) is logged once in `desktop.log`, naming its source and never the token, and the request is retried anonymously. Applying an update uses `git`, not the API, and is unaffected.

During a local update, detailed build output streams into the active profile's
`logs/update.log`, including detached `--gateway` updates. It stays out of the
terminal but is available for troubleshooting before the build finishes. The
Windows hand-off counts new output in this log as progress; a child that produces
no output is still subject to the idle watchdog. Process liveness alone does not
reset that watchdog, and cancelling an update does not wait for its build to finish.

The desktop app and the Hermes backend it talks to update on separate clocks — the app package on your machine, the backend wherever it runs. When more than one update target exists (a remote gateway, or several registered gateways), the update affordances (**Update now** on the About panel, the ⌘K **Update Hermes** row, and the update-ready toast) update **everything**: the connected backend first, then every other eligible registered gateway (Hermes Cloud entries are platform-managed and skipped), and the desktop app itself last, since applying the client update relaunches the app. Single-machine installs keep the one-button experience.

After any backend update, the app also re-checks its own version and warns with a one-click **Update desktop app** action if the GUI is still behind — so updating a remote backend can never silently leave you on a stale desktop build.

The [manual update process](https://hermes-agent.nousresearch.com/docs/getting-started/updating) also works with the GUI.

## Uninstalling

For installations managed by the app, open **Settings → About → Danger zone** and pick how much to remove:

- **Uninstall Chat GUI only** — removes the desktop app and its data; the Hermes agent, your config, and your chats stay. (Same as `hermes uninstall --gui`.)
- **Uninstall GUI + agent, keep my data** — removes the app and the agent but keeps config, chats, and secrets for a future reinstall. (Same as `hermes uninstall`.)
- **Uninstall everything** — removes the app, the agent, and all user data. (Same as `hermes uninstall --full`.)

The app closes to finish the job (the cleanup runs after it exits so it can remove the running app bundle and its own venv). The agent-removing options are hidden automatically when no local agent is installed.

These controls are hidden for Nix, bundled packages, and other externally owned installations. Remove those through their package manager or the operating system instead. The app checks its own local package ownership, independently of a remote backend's update status. If ownership cannot be confirmed, no uninstall actions are offered.

For self-managed installations, you can do the same from the terminal — `hermes uninstall --gui` for the GUI alone, or `hermes uninstall` / `hermes uninstall --full` for the agent too.

Preview GUI cleanup with `hermes uninstall --gui --dry-run`. It lists the removal targets and returns without prompting or removing anything, including when `--yes` is also supplied.

:::note
Running `hermes uninstall --gui` from a **source checkout** (a `hermes desktop` dev build) removes `apps/desktop/{dist,release,node_modules}` and the desktop build stamp. The workspace-root `node_modules` stays installed because it is shared with the TUI, dashboard and other workspaces. Rebuild the GUI with `hermes desktop` if you need it again.
:::

`hermes update` keeps a desktop app current once it has been built in the checkout, even on a server that never opens it. On a headless Linux host, or when the desktop app's own Node dependencies fail to install (for example a compiler too old for `node-pty`), the update still builds the TUI and web UI, reports the desktop build as owed, and suggests `hermes uninstall --gui`. After that uninstall, later updates skip the desktop app.

## CLI reference: `hermes desktop`

To launch via the CLI, simply run `hermes desktop`. By default it installs workspace Node dependencies, builds the current OS's unpacked Electron app, then launches that packaged artifact.

On Linux, launches refresh `$XDG_DATA_HOME/applications/hermes.desktop` (by default `~/.local/share/applications/hermes.desktop`) so Hermes appears in the application menu. To preserve a hand-edited entry, disable refreshes:

```bash
hermes config set desktop.manage_launcher_entry false
```

A missing entry is still created; the flag only stops `hermes desktop` from rewriting an entry that already exists.

When you start Hermes from the application grid or menu (the launcher sets `DESKTOP_STARTUP_ID`), the entry is written only after the window is on screen. If the app exits before a window appears, nothing is written that time; the next terminal launch, updater relaunch, or grid launch that shows a window installs it. Some GNOME Shell versions lose track of an app whose `.desktop` file changes while it is still starting (they keep it in that state until the startup notification completes or times out, not until the process exits), and that can crash the whole session later; waiting for the window avoids it. Terminal launches and the updater's relaunch still write the entry immediately.

| Flag                 | Description                                                                               |
| -------------------- | ----------------------------------------------------------------------------------------- |
| `--skip-build`       | Skip pnpm install/package and launch the existing unpacked app from `apps/desktop/release` |
| `--force-build`      | Force a full rebuild even if the content stamp matches                                    |
| `--build-only`       | Build the desktop app but do not launch it (used by `hermes update`)                      |
| `--source`           | Launch via `electron .` against `apps/desktop/dist` instead of the packaged app           |
| `--cwd PATH`         | Initial project directory for desktop chat sessions (sets `HERMES_DESKTOP_CWD`)           |
| `--hermes-root PATH` | Override the Hermes source root the app uses (sets `HERMES_DESKTOP_HERMES_ROOT`)          |
| `--ignore-existing`  | Skip the installed Hermes runtime so no local backend starts; offer connect or install    |
| `--fake-boot`        | Enable deterministic boot delays for validating the startup UI                            |

## How it works

The packaged app ships the Electron shell and a native React chat surface. On first launch it can install the Hermes Agent runtime into `HERMES_HOME` (`~/.hermes`, or `%LOCALAPPDATA%\hermes` on Windows) — **the same layout a CLI install uses**, which is why the two are interchangeable. Bundled apps use their included backend. Without a bundled backend, resolution honours `HERMES_DESKTOP_HERMES_ROOT`, then the development checkout, then an explicit `HERMES_DESKTOP_HERMES` command override for packagers such as Nix, and finally a usable managed install. The command override takes precedence over the managed install so a Nix desktop cannot silently launch an older mutable runtime. The React renderer talks to the profile's **gateway**: on first use of a local profile the app runs `hermes gateway ensure`, which attaches to the gateway that serves that profile or, when there is none, starts it (an already-installed systemd/launchd service where one exists, otherwise a detached daemon; `ensure` never installs a service). One gateway per host serves every profile unless a profile is marked `gateway.standalone: true`, and Desktop dials it over `/api/ws` with one-use tickets — the same process `hermes chat`, the TUI and messaging channels use. That gateway is not tied to the app's lifetime: it keeps running after you quit and has no idle shutdown; stop it with `hermes gateway stop` (or the gateway controls in Settings). The desktop app is **self-contained**: it needs no separate `hermes serve` process and never opens or requires the [web dashboard](./features/web-dashboard.md). Install, backend-resolution, and self-update logic live in the Electron main process.

## Connecting to a remote backend

By default the app starts and manages its own **local** backend. You can instead point it at a Hermes backend running on another machine — a VPS, a home server, or a Mini behind Tailscale.

Everything connection-related lives on one settings page: **Settings → Gateways**. (Older builds split this across separate **Gateway** and **Connections** pages — those are now unified, and old `?tab=connections` deep links redirect to the unified page.)

**Settings → Gateways → Primary gateway → Connection mode** offers the alternatives to the local gateway:

- **Remote gateway** — enter the URL of a `hermes serve` backend you run yourself and sign in. This is the mode the rest of this section walks through.
- **Hermes Cloud** — sign in once to Hermes Cloud in your default browser and pick from the agents on your account; no URL to paste. If your account spans several organizations you choose one in the browser during sign-in (switching organization means signing in again), the app discovers that organization's agents, and connecting to one switches the session over automatically — see [Desktop Native Sign-In](../guides/desktop-native-signin.md#hermes-cloud). The status bar shows the cloud connection while it's active.

Gateway connections are **machine-level**: the Gateways page manages which gateway backends this desktop can connect to, and profiles are discovered *from* the gateways you connect. Sessions select one gateway at a time, while the adjacent profile rail selects a profile discovered on that gateway.

### The multi-connection registry

Under **Settings → Gateways → Saved connections**, the registry manages a named list of every Hermes gateway the app knows about — the local runtime, any number of remote gateways (LAN, Tailscale, internet), Hermes Cloud instances, and SSH hosts — all persisted together in one place. You can jump there from the plug button at the right end of the sidebar profile rail (**Connect another Hermes gateway…**) or via **⌘K → Gateways**. The full guide, including the union agent roster, `@name-device` handles, fleet-wide updates, and the plugin SDK surface, is at [Connecting Desktop to Many Hermes Instances](./multi-connection-desktop.md).

- **Every connection needs a unique name** (a device name such as "Homelab" or "Work laptop"). When the same profile name exists on several registered gateways, surfaces disambiguate it as `@profile-device` (e.g. `@research-homelab`).
- **Switch gateways from the Sessions sidebar.** A named gateway selector appears when more than one gateway is registered and handles any registry size without making gateways look like profiles. The adjacent profile rail then shows only that gateway's agents and remembers the last profile used there; large profile sets condense independently.
- **Hide the profile rail.** If your profiles are bots rather than workspaces, the colored strip of profile squares at the foot of the sidebar duplicates the sessions list. Turn it off from the Sessions view menu (**Profile rail**), the shell's right-click menu, or **⌘K → Toggle profile rail**. While it is hidden, a **Profiles** dropdown appears in the status bar next to the gateway selector with the same choices — this gateway's profiles, other gateways' agents, **New profile**, **Import profile…**, **Manage profiles…** — so switching profiles always has a door.
- **Choose what opens after a restart.** **Open on launch** keeps the backward-compatible **Primary gateway** default, or can resume the **Last used** gateway after it connects successfully. This preference is stored outside the application bundle and survives Desktop updates.
- **Add / edit / remove / test** connections from the panel. The **Add** flow offers all four kinds — **Local**, **Hermes Cloud**, **Remote gateway**, and **SSH** (the Local button is disabled while the app-managed local entry exists, and a hint points cloud adds at the sign-in/discovery flow above). The local entry is managed by the app and cannot be removed. **Test** probes the connection's own HTTP and WebSocket legs directly.
- **Duplicates are rejected at save time**: only one **local** entry ever; remote and cloud entries are deduplicated on the normalized URL (trimmed, trailing slashes stripped, lowercased — across both kinds); SSH entries on the normalized `user@host:port` plus remote profile.
- Existing settings are **imported automatically, once**, the first time you run a build with the shared list: your current global connection, any legacy per-profile overrides and your saved connections become named entries. The old files in the app's user-data directory are left untouched, so older builds keep working, and they are never read again after that import: a connection you remove stays removed after a restart, in the native app and in the Webapp.
- Cloud entries come from the Hermes Cloud sign-in/discovery flow above, not from a hand-typed URL.
- The list and its credentials live in your Hermes home, shared by the native app and the [Webapp](#reach-your-other-gateways-from-one-webapp): `gateway-connections.json` (connections, including session tokens and extra headers) and `gateway-connection-tokens.json` (sign-in credentials). Both are owner-only (0600) files holding the secrets as plain text, so the Webapp's server can read them; the OS keychain option does not apply to them. See [Security notes](./multi-connection-desktop.md#security-notes).

Side-by-side routing is live: each registered gateway dials its own backends and sockets on demand (keyed per connection + profile), the plugin SDK exposes the union agent roster (`host.agents()` / `host.ensureAgent()`), and **Update all instances** on the Gateways page dispatches `hermes update` to every eligible gateway at once — Hermes Cloud entries are skipped (the platform updates them), and each instance reports its own result.


:::info The remote backend is a running `hermes serve` process
"Remote backend" means a **`hermes serve`** server running on the remote machine — that is the process the desktop app connects to. Nothing in this section works unless that backend is actually up and reachable. The desktop app does not start it for you; you (or a `systemd` service) keep `hermes serve` running on the remote host, and the app attaches to it. If you also use messaging channels (Telegram, Discord, etc.), the **gateway** is a *separate* long-running process you start independently — see the note after the setup steps.
:::

The connection has two halves: on the backend you protect it with an **auth provider**, and in the app you enter the backend's URL and sign in. Binding the backend to a non-loopback address automatically engages its auth gate, and the provider you configure is what lets the desktop app through.

**Pick a provider based on where the backend lives:**

- **OAuth — preferred for anything reachable beyond your own machine.** This is the browser sign-in path for a VPS, public host, or other remote backend, and it is not tied to one identity provider. Nous Research is the common hosted option: register the dashboard with `hermes dashboard register` (or the Portal [`/local-dashboards`](https://portal.nousresearch.com/local-dashboards) page) to provision its OAuth client. A self-hosted OIDC provider works the same way.
- **Username/password — local / trusted-network use only.** The simplest option when the backend is on the same trusted LAN or reachable only over a VPN (e.g. Tailscale). It protects a single shared credential with no external identity provider, so **do not use it for a dashboard exposed to the public internet** — reach for OAuth there instead.

The rest of this section shows the username/password path because it's the quickest to stand up on a trusted network; for the OAuth path see [Web Dashboard → Default provider: Nous Research](./features/web-dashboard.md#default-provider-nous-research).

### On the backend (the remote machine)

Set a username and password, then start the backend bound to a reachable address. The credentials live in `~/.hermes/.env` (the secrets file, mode 0600):

```bash
# 1. Set the dashboard login credentials.
cat >> ~/.hermes/.env <<'EOF'
HERMES_DASHBOARD_BASIC_AUTH_USERNAME=admin
HERMES_DASHBOARD_BASIC_AUTH_PASSWORD=choose-a-strong-password
EOF
# Recommended: a stable signing secret so sessions survive restarts.
# Without it a random key is generated per boot and you'll be logged out
# on every restart. This runs openssl, so the secret is unique to you.
echo "HERMES_DASHBOARD_BASIC_AUTH_SECRET=$(openssl rand -base64 32)" >> ~/.hermes/.env
chmod 600 ~/.hermes/.env

# 2. Run the backend bound to a reachable address. The non-loopback bind
#    engages the auth gate; the username/password provider handles login.
hermes serve --host 0.0.0.0 --port 9119
```

An earlier version of this recipe wrote the secret line inside the quoted heredoc, which stores the text `$(openssl rand -base64 32)` instead of a random value. If `grep BASIC_AUTH_SECRET ~/.hermes/.env` shows that text, replace the line with a freshly generated secret and restart the backend.

Keep that `hermes serve` process running for as long as you want the desktop app to be able to connect — if it stops, the app can no longer reach the backend. Run it under `systemd`, `tmux`, or your process manager of choice so it survives logout and reboots.

Separately, make sure the **gateway is running** on the remote host if you rely on messaging channels — the `hermes serve` backend is what the desktop app talks to, but your Telegram/Discord/Slack gateway sessions are a different process that you start and keep running on their own. See [Messaging](./messaging/index.md) for gateway setup.

Prefer not to keep a plaintext password at rest? Set `HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH` to a scrypt hash instead — compute it with `python -c "from plugins.dashboard_auth.basic import hash_password; print(hash_password('PW'))"`. Full configuration surface (config.yaml keys, every env var, the rate limiter): [Web Dashboard → Username/password provider](./features/web-dashboard.md#usernamepassword-provider-no-oauth-idp).

Running the backend as a systemd service? Give the unit `EnvironmentFile=%h/.hermes/.env` so the credentials are in the environment at boot.

:::warning
The backend reads and writes your `.env` (API keys, secrets) and can run agent commands. The **username/password** setup shown above is for a trusted network — never expose a password-protected backend directly to the open internet; put it behind a VPN. [Tailscale](https://tailscale.com/) is the clean option: bind to the machine's tailscale IP (`--host <tailscale-ip>`) and use `http://<tailscale-ip>:9119` as the Remote URL so only your tailnet can reach it. To reach a backend over the public internet, use an OAuth identity provider instead.
:::

### In the app

There are two ways in, both under **Settings → Gateways**.

**Add a saved connection** — **Saved connections → Add connection**, then choose **Remote gateway**:

1. Enter a unique **Name** and the **Gateway URL**, such as
   `http://<backend-host>:9119` (reverse-proxy path prefixes such as `/hermes`
   work).
2. Under **Authentication**, choose **Session token** (the default) or **Sign in**.
   These are the only two controls; the form has no username or password fields.
   - **Session token** — paste the dashboard session token used for REST and
     WebSocket access. When editing a saved connection, leave the field blank
     to keep its existing token.
   - **Sign in** — the app probes the entered gateway URL for its advertised
     providers and labels the action to match. A username/password backend
     gets a plain **Sign in** button ("This gateway uses a username and
     password"); clicking it opens the backend's `/login` page in an app
     window, where you enter the credentials from step 1. An OAuth backend gets
     **Sign in with `<provider>`** (e.g. *Sign in with Nous Research*), which
     runs that provider's browser sign-in. If the probe fails or returns no
     providers, the label stays **Sign in with your identity provider**.
3. Complete sign-in when using the **Sign in** option, then click
   **Save connection**. Use **Test** on the saved row to verify both its HTTP
   and WebSocket legs.

**Switch the primary backend** — **Primary gateway → Connection mode → Remote gateway**
replaces the app's own backend instead of adding a saved connection. Enter the
**Remote URL**; the app probes it and shows the matching control by itself (a
**Sign in** / **Sign in with `<provider>`** button for a gated backend, or a
**Session token** field), then **Test remote** and **Save and reconnect**.

For a non-interactive setup, set **both** `HERMES_DESKTOP_REMOTE_URL` and `HERMES_DESKTOP_REMOTE_TOKEN` before launching the app. That pair connects with session-token auth and overrides the saved connection; the Gateways panel shows an **env override** badge and its connection controls are read-only, so there is no in-app sign-in in this mode. Setting only the URL is an error.

:::warning Transport security
Sign-in proves who you are; it does not encrypt the connection. For any backend reachable beyond a trusted private network, put the dashboard behind HTTPS (WSS for the chat socket) with a valid TLS certificate, for example a reverse proxy. Keep plain `http://` URLs for loopback, LAN or VPN-only (e.g. Tailscale) backends.
:::

:::note Saved connections and profile scope
Saved connections live at the machine level, and switching profiles does not change their saved gateway URL or authentication method. A single [profile](./profiles.md) can still be pointed at its own remote backend separately, from the profile rail's **Connect to a remote host…** menu item; that per-profile override takes precedence for that profile. The menu item is offered only while a single gateway is registered — once you add a saved connection it is hidden, and you manage remotes as saved connections instead.
:::

### Troubleshooting

- **Sign-in fails with 401 / "Invalid credentials"** — the username or password doesn't match the backend's `HERMES_DASHBOARD_BASIC_AUTH_USERNAME` / `HERMES_DASHBOARD_BASIC_AUTH_PASSWORD`. The backend returns the same generic error for an unknown user and a wrong password (no enumeration oracle), so double-check both. Confirm the gate is on with `curl -s http://<host>:9119/api/status | jq '.auth_required, .auth_providers'` — it should report `true` and include `"basic"`.
- **The sign-in label says “Sign in with your identity provider”** — provider probing failed or the gateway advertised no providers. This is a display fallback, not an authentication bypass: the backend still requires sign-in, and the app keeps the generic identity-provider sign-in path instead of guessing that the gateway uses password auth. Check the URL and reachability, then retry.
- **Expected a username/password prompt** — pick **Sign in** (not **Session token**), and check that the entered gateway advertises only password-based providers (for the built-in provider, `/api/status` includes `"basic"` in `auth_providers`). The action then stays the generic **Sign in**, which opens the backend's `/login` page in an app window. If any advertised provider is not password-based, the provider-labelled sign-in path is used.
- **Signed out on every restart** — set `HERMES_DASHBOARD_BASIC_AUTH_SECRET` to a stable value. Without it the token-signing key is regenerated per boot, invalidating all sessions.
- **Connection refused / times out** — the backend bound to `127.0.0.1` (the default) or a firewall/VPN is blocking the port. Bind to `0.0.0.0` or the tailscale IP and open the port to your trusted network.

For the same setup from the web-dashboard angle, see [Web Dashboard → Connecting Hermes Desktop to a remote backend](./features/web-dashboard.md#connecting-hermes-desktop-to-a-remote-backend); the env vars are catalogued under [Environment Variables → Web Dashboard & Hermes Desktop](../reference/environment-variables.md#web-dashboard--hermes-desktop).

### Window context unavailable on Windows ARM64

Check that the installed `get-windows` package includes a working
`win32-arm64` native binding. Without one, `read_window_below` and HUD window
context cannot enumerate other apps' windows. The error and HUD log preserve
the underlying failure reason alongside this troubleshooting guidance.

If the binding is unavailable, use the x64 desktop build under Windows
emulation, or a custom build with a matching native binding. Changing the agent
backend or granting macOS screen permissions cannot fix a missing Windows
binding; enumeration runs on the computer hosting the desktop app. This
diagnostic does not add native ARM64 window enumeration support.

## Extending the desktop app

The desktop app is contribution-driven — panes, pages, sidebar nav, status-bar
items, palette commands, keybinds, and themes all register through one SDK, and
you can add your own. A plugin is a single ESM file dropped in
`$HERMES_HOME/desktop-plugins/<id>/plugin.js`; the app loads it within seconds and
hot-reloads every save. Manage installed plugins live in **Capabilities → Plugins**.

See [Desktop Plugin SDK](../developer-guide/desktop-plugin-sdk.md) for the full
reference. (This is separate from the [web dashboard plugin system](./features/extending-the-dashboard.md).)

A desktop plugin is **not sandboxed**: it runs inside the app with the app's own
authority (gateway RPC, the native bridge, other plugins' storage). Only load
files you wrote or reviewed; for catalog installs the protection is the
[catalog trust model](./features/plugin-catalog.md#trust-model) (human-reviewed,
SHA-pinned) plus an import allowlist — not isolation. A plugin whose
`register()` throws is rolled back and shown as **Failed** with the error on its
row; **⌘K → Reload desktop plugins** re-reads every installed `plugin.js`,
including one an installer replaced in place.

The [Webapp](#use-the-desktop-workspace-from-a-browser) loads the desktop plugins installed on the
host that serves it, from the `desktop-plugins` folder of that host's Hermes root, whichever profile
the tab is on. A new or removed plugin folder shows up within seconds; an edited `plugin.js` loads on
**⌘K → Reload desktop plugins**, since a browser cannot watch the host's files. The desktop half of
an agent+desktop package is copied into the folder by the host itself, so it also appears on a
headless host that native Desktop never runs on.

**Install** works from the Webapp too: **Capabilities → Plugins → Install** inspects the repository
first, then has the host that serves the tab clone a desktop-only repository into that folder, under
the same folder name native Desktop uses. The host installs exactly the commit the dialog showed (or
the one you pinned) and refuses if that commit cannot be fetched. A package that also ships an agent
plugin is installed once, as an agent plugin on that host, and the host copies its desktop half out of
that checkout, as native Desktop does with a local backend. That install is held to the commit the
dialog showed too: if the branch moved after you reviewed it, nothing is installed and the dialog
reads the source again and shows the new commit for you to review before you click Install again
(native Desktop works the same way). A catalog pick is held to the catalog pin the dialog showed: if the
catalog re-pins the entry before you click Install, the dialog shows the new pin for review first. A
backend older than the app cannot hold an install to the reviewed commit; the dialog says so and installs
only if you choose **Install anyway**. If a package's agent half installs but its desktop half cannot
follow because the source moved, the dialog says only the agent half is in, and installs again only with
**Force reinstall**, which replaces both halves with the version shown. The desktop-only clone takes
any source `hermes plugins install` takes, held to the reviewed commit. Because a browser tab asks for
it, the clone refuses a plugin folder that contains symbolic links or is larger than 64 MB, and never
replaces an installed plugin unless **Force reinstall** is checked. A plugin installed this way loads on the next scan; a plugin that
starts disabled is turned on from its card. Removing one from **Capabilities → Plugins** deletes the
folder on that host; the desktop half of a package is removed with the package. A plugin's folder
access (`ctx.files`) is not available in a browser.

**Capabilities → Plugins** is the one place for everything that extends
Hermes: **one row per plugin**, with two switch columns.

- A plugin can extend **this app**, **the agent**, or **both** — the badge on
  each row says which, inferred from what the package contains (`plugin.yaml`
  → agent half, `plugin.js` → desktop half). A plugin with both halves is one
  row, never two.
- **Desktop column** — the half loaded into this app. It is app-level: the
  same switch, the same value, whichever profile, gateway, or remote machine
  the window is looking at. Desktop code loads from exactly one place,
  `~/.hermes/desktop-plugins/`; the desktop half of a unified agent+desktop
  package is copied there by the app when the package is installed (and
  follows its updates and uninstall), so switching profiles never loads,
  unloads, or re-scopes a pane. Toggles apply live.
- **Agent column** — the half installed in the selected profile's backend
  ([agent plugins](./features/plugins.md): user, git, project, pip and
  portable installs), with an **Update** chip when a catalog pin moved. The
  profile selector lives in this column's header because it governs only
  this column; with a single profile there is no selector at all.
  Repo-bundled built-ins (platform adapters, provider plugins) are not
  listed: they ship enabled and are configured from their own surfaces. The
  exceptions are the bundled lifecycle plugins with no surface of their own
  (`disk-cleanup`, `security-guidance`), which appear here so they can be
  toggled like any other agent plugin.
- A half the plugin does not ship shows a dash. A desktop half whose agent
  half is **not** installed in the selected profile shows **Install here**,
  which pre-fills the install dialog from the package's origin (catalog entry
  or git remote) for that profile only. Optional extras such as the
  [Accent Picker](https://github.com/NousResearch/hermes-official-plugins/tree/main/accent-picker)
  install from the plugin catalog.
- **Uninstall** — every plugin installed under the selected profile's
  `plugins/` folder (user or git install) has a trash button beside its name.
  It asks for confirmation, then deletes the plugin's files and install
  metadata from that profile — the same operation as
  `hermes plugins remove <name>` — and prunes the app-level copy of a unified
  package's desktop half. Restart the gateway to unload the plugin's code.
  Repo-bundled and pip-installed (entrypoint) plugins have no trash button:
  the first cannot be removed, the second goes with its Python package.
  A standalone desktop plugin (a folder you dropped into
  `~/.hermes/desktop-plugins/` with no agent package) gets the same trash
  button; confirming deletes that folder on this computer and unloads the
  plugin immediately, no gateway involved.

Discovery sits underneath: the live [Plugin Catalog](./features/plugin-catalog.md)
picker installs reviewed entries at their pinned commit into the selected
profile, and **Install from Git** takes any other repository through the same
review-then-install dialog; its optional **Pin to commit** field installs one
exact 40-character commit SHA (private repos included), and pinned plugins
carry a `pinned @ <sha8>` badge in the list. **Install from Git** takes any
git source `hermes plugins install` accepts, including private repos over
`git@`/`ssh://` and local folders (`file://`). A desktop plugin folder that
contains a symbolic link is refused. Old `Settings → Plugins` links redirect
here.

## Troubleshooting

### Reconnect without restarting the app

If a Desktop chat or bot stops responding while the connection still shows **Connected**, select that bot/profile or gateway, open the status bar's gateway menu, and click **Reconnect gateway**. Reconnect stays available for open, connecting, and disconnected transports. It redials the active route without restarting Desktop or deliberately closing other routes' sockets. In-flight requests on the selected socket can be interrupted; this is an explicit recovery action, not a backend or model restart.

### The app vanished after `hermes update`

An earlier update that replaced the checkout without keeping `apps/desktop/release/` leaves no packaged app to launch. As long as `HERMES_HOME/desktop-build-stamp.json` (written only by a successful Desktop build) still exists, the next `hermes update` notices the missing app and rebuilds it. To rebuild by hand: `hermes desktop --build-only --force-build`. On Windows the ZIP fallback also keeps the built app, its renderer bundle and its Electron `node_modules` across the swap.

### The next launch asks for sudo (Linux, after a rebuild or an update)

A rebuild — `hermes desktop --build-only --force-build`, or the rebuild inside `hermes update` — rewrites `apps/desktop/release/linux-unpacked/chrome-sandbox` as the invoking user with mode `0755`. Chromium then aborts before it reaches its own code:

```
FATAL:sandbox/linux/suid/client/setuid_sandbox_host.cc:166] The SUID sandbox helper binary
was found, but is not configured correctly. Rather than run without sandboxing I'm aborting
now. You need to make sure that .../chrome-sandbox is owned by root and has mode 4755.
```

That `FATAL:` line also lands in `HERMES_HOME/logs/desktop-chromium.log`. It is the check behind the updater's own message that the rebuilt app can't relaunch itself.

The **next** `hermes desktop` launch repairs it, in this order:

1. the helper is already `root:root 4755` — nothing to do;
2. the unprivileged user-namespace sandbox works (probed with `unshare --user --map-root-user true`) — Hermes prints `✓ Using Chromium's user-namespace sandbox (setuid helper not needed)` and the setuid helper is never consulted;
3. otherwise **sudo is required**, and Hermes asks for it: `chown root:root` then `chmod 4755` on `chrome-sandbox`.

So the sudo prompt on the first launch after a rebuild is expected, not a failure — it is the third rung of that ladder, and the only one that needs root. Distributions that restrict unprivileged user namespaces send every install down that rung, so on those systems the prompt is the normal route rather than a fallback. Ubuntu 24.04's AppArmor profile is the common case for that knob, and it is not specific to 24.04 — a 26.04 host sets the same `apparmor_restrict_unprivileged_userns`.

If the fixup cannot finish — no `sudo` on `PATH`, or a `chown`/`chmod` that did not take — what happens next depends on the host. With `ELECTRON_DISABLE_SANDBOX=1` set, or where `apparmor_restrict_unprivileged_userns` is `1` and `chrome-sandbox` is still a regular file, the launch continues **without** the sandbox rather than stopping:

```
⚠ Falling back to --no-sandbox because this Linux host restricts unprivileged user namespaces and the Electron sandbox helper could not be configured.
```

That is a real drop in protection, so treat the warning as the thing to fix rather than as noise — the next launch that succeeds in setting `root:root 4755` restores the sandbox. Anywhere else the launcher exits instead: a host that leaves user namespaces available, a missing or non-regular helper, or a run as root, where Electron must not silently continue unsandboxed and there is nothing left to configure.

### The local backend stopped in the background

If the local Hermes backend process exits after it was ready, Desktop restarts it on its own and shows a **Hermes stopped working in the background** notice; the chat reconnects once the replacement is up. `HERMES_HOME/logs/desktop.log` records the exit code together with the backend's last output lines (`Hermes backend exited (1)` followed by `Recent backend output:`), so the reason it died is in the log even when the app recovered by itself. A backend that keeps dying within seconds of every restart points at the backend itself — look at the traceback in that tail. After three such restarts within two minutes Desktop stops respawning and shows a **keeps crashing** notice instead of cycling; relaunch the app once the cause is fixed.

After the local gateway has connected once, a failed runtime check during reconnect does not reopen first-run setup. Use **Reconnect gateway** and check `desktop.log` if the failure persists.

### Failed turns name the failing layer

When a turn fails, the chat renders an error card that names **which layer
failed** — provider/model, custom endpoint, streaming connection,
authentication, billing, gateway, local runtime, or disk — instead of a
generic error toast. The card offers recovery actions matched to the failure:

- **View plans** — if your signed-in Nous account reaches its free-model limit,
  this opens **Manage Subscription** in your browser without leaving the chat.
  After an upgrade, return to the chat and choose **Send previous prompt** to
  continue. Returning alone never resends it. To wait instead, choose **Send
  when it resets** if a reset time is shown. You can cancel from the same card.
- **Retry** — re-runs the failed turn in place (hidden when retrying would
  deterministically reproduce the failure, e.g. a content-policy rejection).
  When a rate-limit or usage-limit response names when the limit lifts
  (`Retry-After` header or a `resets_at` field), the card shows **Limit resets
  at HH:mm (in 1h 05m)** next to Retry so you know when a retry will work; the
  CLI/TUI print the same line under the error. The hint itself is
  informational, but the card also offers **Retry when the limit resets
  (HH:mm)**: click it and the app retries that turn once at the reset time
  with a live countdown and a **Cancel** control. The schedule lives only in
  the open window — switching sessions, sending another message, or closing
  the app drops it, and nothing retries unattended.
- **Switch provider** — for provider, endpoint, auth, and billing failures,
  opens the composer's live model menu so you can move **this chat** to another
  provider/model right away (Settings → Models only changes the default for new
  chats). When no chat surface is on screen it falls back to Settings → Models.
- **Open logs** — opens `HERMES_HOME/logs` in your file manager. On a remote
  or Cloud connection the button reads **Open Desktop logs**: it opens the
  local Desktop-side logs (transport evidence), since the failed turn's
  gateway/agent logs live on the remote machine.
- **Send diagnostics** — uploads a redacted debug bundle to Nous-internal
  storage after an explicit consent prompt (same pipeline as
  `hermes debug share --nous`; secrets are always redacted, the bundle is
  viewable by Nous staff only and auto-deletes after 14 days). On success you
  get a private view link to paste into your support thread, plus quick links
  to GitHub Issues, Nous Portal Support, and Discord. On a remote or Cloud
  connection the backend bundles its own agent/gateway logs and the local
  Desktop log is attached alongside, so support sees both halves.
- **Copy error details** — copies a compact plain-text summary (layer, code,
  provider/model, error message) you can paste into a bug report or Discord.

The layer comes from the same error classifier the agent's retry loop uses,
so it reflects the real failure semantics, not a guess from the message text.
Older backends that predate the descriptor still render the card with a
generic title and the Retry / Open logs / Copy error details actions.

Boot logs land in `HERMES_HOME/logs/desktop.log` (it includes backend output and recent Python tracebacks) — check it first if the app reports a boot failure. You can also tail it from the CLI:

```bash
hermes logs gui -f
```

For a canonical source installation, Desktop checks and runs the installation
launcher. PM selects its interpreter and dependency generation. A missing
bootstrap marker does not force installation when that launcher works.

On Linux, Chromium's own errors go to `HERMES_HOME/logs/desktop-chromium.log`, and a crash of the shell itself leaves a minidump under the app's `Crashpad/` directory (inside Electron's user-data directory, next to `connection.json`). If the window vanishes with `SIGTRAP` in the journal, the `FATAL:` line in that log names the check that fired; attach it to the bug report. Nothing is uploaded.

On Ubuntu 23.10 and later, `kernel.apparmor_restrict_unprivileged_userns=1` blocks Chromium's user-namespace sandbox for any program without an AppArmor profile. `hermes desktop` checks this through the Hermes binary itself and then uses Chromium's setuid `chrome-sandbox` helper (root-owned, mode 4755), which asks for `sudo` again after each rebuild. That helper is the recommended route. If the helper cannot be set up either, Desktop starts with `--no-sandbox` and the launcher prints both commands, the helper first.

`hermes desktop --install-apparmor-profile` is the opt-in alternative that survives rebuilds: it installs a profile under `/etc/apparmor.d/` (sudo required) that grants user namespaces to this app's path. Chrome and VS Code get the same grant, but for root-owned binaries. This app's path is usually in a checkout your account can write, so any program running as you could put its own binary there and get the user namespaces the restriction withholds. For your account, that is about the same as turning the restriction off. The command refuses install paths containing AppArmor pattern characters (`? * [ ] { } ^ " \` and non-printable characters; see apparmor.d(5) "Globbing"). It checks the profile with `apparmor_parser --skip-kernel-load` before writing anything, and removes the file again if loading it fails.

If Python dependencies are damaged, run the installation's `hermes pm repair`.
Then restart Desktop. Do not delete guessed `venv` paths or PM facts. For
damaged application files, repair through the
[installation owner](../reference/package-management.md#source-installs-and-packaged-builds).

```bash
# Reset a stuck macOS microphone prompt
tccutil reset Microphone com.nousresearch.hermes
```

### Windows: the SSH client is missing or broken

On Windows the app runs SSH through the built-in OpenSSH client (`%SystemRoot%\System32\OpenSSH\ssh.exe`). If that client is not installed, it falls back to Git for Windows' bundled `usr\bin\ssh.exe` and then to whatever `ssh` is on `PATH`. If the built-in client is installed but broken (for example, every `ssh.exe` exits with code 255 after a Windows update), boot stops on an error naming the client instead of retrying. To use a different client, set it in `config.yaml` and restart the app:

```yaml
desktop:
  ssh_path: 'C:\Program Files\Git\usr\bin\ssh.exe'
```

Use single quotes or no quotes so the backslashes stay literal. The key goes two spaces under `desktop:`, like the launch keys above. It has no effect on macOS or Linux.

### SSH remote: the connection times out on a slow link

The app gives SSH 15 seconds to connect and 15 seconds to set up its port forward. It passes the connect limit to `ssh` on the command line, so a `ConnectTimeout` in `~/.ssh/config` does not raise it. If your network needs longer (a VPN that takes a while to come up, a jump host, a lossy link) and boot keeps failing with `ssh timed out after 15000ms`, raise the limits in `config.yaml` and restart the app:

```yaml
desktop:
  ssh_connect_timeout: 60
  ssh_forward_timeout: 60
```

Both take a whole number of seconds, up to 120. Anything else (`60s`, `1.5`, `0`) is ignored and the app logs `desktop.ssh_connect_timeout was ignored` at startup. The keys go two spaces under `desktop:`, like the launch keys above.

### "The host key has CHANGED since you last connected" (SSH remote)

If your SSH remote was reinstalled or its host key rotated, SSH fails closed
and Desktop latches an error overlay instead of retrying (retrying can never
succeed until the stale key is cleared). Verify the change is expected, then
remove the old entry and retry from the overlay:

```bash
ssh-keygen -R <host>
```

Click **Retry** (or re-apply the connection in Settings → Gateway) after
clearing the entry — the latch resets and the next boot dials fresh.

### "Build desktop app" stuck on Electron download

The build downloads the Electron runtime (~114&nbsp;MB) from `github.com/electron/electron/releases`. If the installer hangs on the **Build desktop app** step with the live output repeating `retrying attempt=…`, GitHub is being blocked or throttled on your network (firewall, proxy, or region).

The build does not fall back to a mirror on its own and does not retry a failed download: a build that fails for any reason leaves the previous app untouched (stage-and-swap, see [Updating](../getting-started/updating.md#what-happens-during-an-update)), the update itself fails, and `hermes desktop --build-only --force-build` (or the next `hermes update`) runs the build again. If the failure was a corrupt cached Electron zip, delete it from `@electron/get`'s cache (`~/.cache/electron/` on Linux, `~/Library/Caches/electron/` on macOS, `%LOCALAPPDATA%\electron\Cache` on Windows) before rebuilding. `@electron/get` SHASUM-checks every download, but the checksums come from the same host, so a mirror you point it at is trusted for both.

To **use a mirror** (e.g. a corporate one, or `npmmirror.com`, the de-facto Electron community mirror), set `ELECTRON_MIRROR` before installing or rebuild manually — the build honors it and never overrides one you've set:

```bash
ELECTRON_MIRROR=https://npmmirror.com/mirrors/electron/ \
  bash -c 'cd "$HOME/.hermes/hermes-agent/apps/desktop" && CSC_IDENTITY_AUTO_DISCOVERY=false pnpm run pack'
```

**Other native downloads (e.g. the `get-windows` prebuilt on Windows) that need a mirror:** put the npm keys in `$HERMES_HOME/npmrc` (`%LOCALAPPDATA%\hermes\npmrc` on Windows, `~/.hermes/npmrc` elsewhere) — for example `node_get_windows_binary_host_mirror=https://<mirror>/sindresorhus/get-windows/releases/download/`. Every dependency install and build the updater spawns (desktop, web and TUI builds) points `NPM_CONFIG_USERCONFIG` at that file when it exists (pnpm reads its registry and auth from it) and hands its other keys to the build's child processes as `npm_config_<key>` environment variables (the `get-windows` prebuilt is fetched by node-pre-gyp, which `stage-native-deps.mjs` runs during the build), so the config survives `hermes update`. Credentials (`_authToken`, `_auth`, `_password` and any other `_`-key or `//host/:` key), scoped keys (`@scope:registry`), `otp`, `key`, `cert` and `key[]=` array lines are never handed to install scripts. Hermes's own npm downloads (pinned tool archives, `hermes pm update` lookups) use the `registry=` from the same file. When this file exists it replaces `~/.npmrc` for those builds and downloads (npm's userconfig rule; the two are not merged), so copy any `registry=` or auth line you need from `~/.npmrc` into it; `~/.npmrc` may be missed because the desktop hand-off inherits the GUI's environment. An `NPM_CONFIG_USERCONFIG` you set yourself is never overridden. The pnpm and npm executables that Hermes installs for those builds come from the same `registry=` (or `npm_config_registry`), which may be a plain-`http://` LAN mirror; see [Release age and package mirrors](../reference/package-management.md#release-age-and-package-mirrors).

**If `get-windows` is missing or half-installed:** the build no longer fails — it prints `[stage-native-deps] get-windows not installed ... read_window_below will be unavailable in this build` and ships without the `read_window_below` tool. When the package directory exists but is not loadable (a Windows in-place update interrupted by a running Hermes window, `TAR_ENTRY_ERROR` in the install log), the same warning names the directory, and the next `hermes desktop --force-build` or update removes it before its pnpm install so the package is re-extracted — close every Hermes window and gateway first so the extract is not interrupted again. A package whose native binding or macOS helper is missing is likewise shipped without window enumeration rather than failing the build.

To clear a corrupt cached zip by hand:

```bash
rm -f "$HOME/Library/Caches/electron"/electron-*.zip   # macOS
rm -f "$HOME/.cache/electron"/electron-*.zip            # Linux
```

## Building from source

If you want to hack on the app itself, install workspace deps from the repo root once, then run the dev server from `apps/desktop`:

```bash
pnpm install         # from repo root — links apps/desktop, web, apps/shared
cd apps/desktop
pnpm run dev         # Vite renderer + Electron, which boots the Python backend
```

On Windows x64, the first `pnpm run dev` (and `profile:main`) fetches `get-windows`' native binding into `node_modules`, because the dependency install skips its script; if that fails or takes over two minutes, dev starts without `read_window_below` and retries next time. That fetch reads a mirror or proxy only from the environment (`npm_config_node_get_windows_binary_host_mirror`, `HTTP_PROXY` or `npm_config_proxy`), not from `.npmrc`.

Point the app at a specific checkout, or sandbox it from your real config:

```bash
HERMES_DESKTOP_HERMES_ROOT=/path/to/clone pnpm run dev
HERMES_HOME=$HOME/.hermes/cache/scratch/throwaway pnpm run dev
pnpm run dev:fake-boot   # exercise the startup overlay with deterministic delays
```

Build installers:

```bash
pnpm run dist:mac     # DMG + zip
pnpm run dist:win     # NSIS + MSI
pnpm run dist:linux   # AppImage + deb + rpm
pnpm run pack         # unpacked app under release/ (no installer)
```

macOS/Windows signing and notarization run automatically when the relevant credentials are present in the environment (`CSC_LINK` / `CSC_KEY_PASSWORD` / `APPLE_*` for macOS, `WIN_CSC_*` for Windows).

The opt-in HUD modifier-tap helper is built with the Electron bundle and packaged outside ASAR. macOS uses the existing Xcode command-line tools prerequisite. Windows builds use the C# compiler included with the operating system's .NET Framework; no Clang or developer SDK is required. Windows packaging fails rather than silently omitting the helper. Linux builds need a C compiler and X11/XInput development headers (`libx11-dev` and `libxi-dev` on Debian/Ubuntu); without those optional Linux prerequisites, packaging continues without modifier-tap support. Build on the target OS; Linux also requires the target architecture. Installed users do not need a developer toolchain. Settings distinguishes a missing helper from startup failure and an unsupported desktop session; the X11/Wayland warning is not shown for a missing or failed Windows helper.

### macOS permissions and local rebuilds (TCC)

**Silence every folder prompt with one switch.** macOS prompts per-category
(Desktop, then Downloads, then Documents, ...) as Hermes touches each folder.
A single **Full Disk Access** grant covers all of them, permanently — and
with Hermes' stable signing identities it survives every update:

1. System Settings → **Privacy & Security → Full Disk Access** (or run
   `open "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles"`)
2. Enable your terminal app — and, if you use Desktop, the app for your channel: **Hermes Agent.app** (stable), **Hermes Agent Canary.app** (canary), or **Hermes.app** (source-built). Each app needs its own grant.
3. Fully quit and relaunch them once.

`hermes doctor` reports whether the current terminal context already has the
grant, and `hermes setup` shows this tip on macOS when it doesn't.

macOS remembers permission grants (Full Disk Access, Desktop/Downloads/Documents,
Accessibility, Automation, microphone) against the app's *code-signing identity*,
not its path. Locally built and self-updated apps are signed with a stable
identifier-pinned ad-hoc signature, so grants persist across updates.

One-time note: grants made to builds *before* the identifier-pinned signing
fix (PR #73681) carry the old cdhash-pinned requirement. macOS keeps showing the
toggle as ON for those stale grants but still re-prompts, because the stored
grant no longer matches the rebuilt binary — and the modern prompt has no Allow
button, so it looks like there is nothing to re-check. If that happens, reset
the stale grant once and re-grant:

```bash
tccutil reset ScreenCapture com.nousresearch.hermes   # repeat per service
```

then toggle the fresh entry ON in System Settings and fully quit & relaunch
Hermes. Grants are stable from then on.

For the strongest guarantee — a certificate-anchored identity, the same
mechanism yabai/skhd users rely on — create a self-signed code-signing
certificate once and tell Hermes to use it. The one-shot command does
everything (creates the certificate in your login keychain, grants `codesign`
access, writes the config, and re-signs the packaged app):

```bash
hermes desktop --setup-tcc-identity
```

Or do it manually:

1. Keychain Access → Certificate Assistant → **Create a Certificate…**
2. Name: `Hermes Local Signing`, Identity Type: *Self-Signed Root*,
   Certificate Type: **Code Signing**.
3. In Keychain Access, double-click the new certificate → **Trust** → set
   **Code Signing** to *Always Trust* (an imported self-signed certificate is
   not a valid signing identity until it is trusted for code signing —
   `security find-identity -v -p codesigning` should list it afterwards).
4. `hermes config set desktop.macos_signing_identity "Hermes Local Signing"`

Use `--identity <name>` with the command to create/use a differently named
certificate (default: `Hermes Local Signing`). The command is idempotent —
re-run it after updates to re-point the config and re-sign the rebuilt app.

The next update re-signs the rebuilt app with that certificate; every TCC grant
survives. No Apple Developer account is required. Notarized release builds are
detected and never re-signed.

One-time note: changing the signing identity (including the first update after
this fix) changes the app's identity once, so macOS will re-prompt one final
time. Grants are stable from then on. If a permission gets stuck, reset it with
`tccutil reset All com.nousresearch.hermes` and re-grant.

## See also

- [CLI Guide](./cli.md) — the terminal interface
- [TUI](./tui.md) — the modern terminal UI used by `hermes --tui` and the dashboard chat tab
- [Web Dashboard](./features/web-dashboard.md) — browser admin panel with an embedded chat tab
- [Configuration](./configuration.md) — config that the desktop app reads and writes
- [Windows (Native)](./windows-native.md) — native Windows install path
