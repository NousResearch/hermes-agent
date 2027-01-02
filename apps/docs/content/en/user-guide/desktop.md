---
sidebar_position: 3
title: "Hermes Desktop"
sidebar_label: "Desktop & Webapp"
description: "The native Hermes desktop app and browser Webapp — chat with streaming tool output, side-by-side previews, a file browser, voice, cron, agents, skills, and settings on macOS, Windows, and Linux."
---

# Hermes Desktop

The Hermes desktop app is a native app built around the **same** agent you get from the CLI and the gateway: same config, same API keys, same sessions, same skills, same memory. It drives the same Hermes Agent core through a graphical workspace. Everything you configure in the terminal carries over, and everything you do in the app shows up back in the CLI.

It runs on **macOS (Apple Silicon), Windows, and Linux**. Packaged bundles cover macOS (DMG/ZIP) and Windows (Microsoft Store and `.appinstaller` MSIX). Linux AppImages come with [Canary](../getting-started/updating.md#canary-nightly-builds) and with Stable releases that include Linux. [Platform Support](../getting-started/platform-support.md) lists the OS versions each bundle requires and the installers to use on other systems.

:::tip[Which interface is which?]
Hermes ships several front ends that all talk to the same agent and share state:

- **Desktop App** (this page) — a native application (`hermes desktop`) with a graphical workspace for chat, files, previews, terminals, and settings.
- **Webapp** ([below](#use-the-desktop-workspace-from-a-browser)) — the same Desktop workspace served directly by the gateway to any browser (`hermes webapp`), locally or over the network with [Webapp Authentication](./features/webapp-auth.md).
- **[Hermes Mobile](./mobile.md)** — the native mobile app connecting to the same gateway Webapp listener (default port `9120`) over Tailscale Serve, Cloudflare Tunnel, or [Hermes Cloud](https://portal.nousresearch.com/cloud).
- **CLI** (`hermes`) and **[TUI](./tui.mdx)** (`hermes --tui`) — terminal interfaces.
- **[Web Dashboard](./features/web-dashboard.md)** (`hermes dashboard`, *deprecated*) — the legacy browser admin panel, slated for removal in favor of the Webapp and Desktop app.

Pick whichever fits the moment. You can start a session in one and resume it in another.
:::

## Install

Download the desktop package from the [Hermes Desktop product page](https://hermesagent.com/desktop), or follow the [installation instructions for Hermes Desktop](../getting-started/installation.md), which give each package's OS requirements and the installer to use on older systems.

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
The rail opens Chats, Agent settings (the existing Agents view), Capabilities,
Library (Artifacts), and Routines (Scheduled jobs). Capabilities opens the existing page
for Skills, Connectors, Plugins, and Tools. The gear at the bottom opens an index of existing settings and utilities;
these shortcuts preserve each destination's current agent and machine scope. The global rail
stays visible when sessions are hidden. Sessions appear only in Chats; other global pages
use that space, and returning to Chats preserves your sidebar visibility preference.

A file row's **Attach to draft** button adds that file to the chat you are drafting in (the one
**Chats** takes you back to, split or tab included), next to whatever you already typed. Nothing is
sent until you send it. Hermes uses the file from the source chat, even if the receiving chat has a
file with the same name. Only a draft on the same machine and profile can take it. For files larger
than 16 MiB on the gateway computer, Hermes attaches the file there rather than downloading it
through the preview reader. Files in a separate SSH workspace still use the reader's size limit.
If the file changed since the chat listed it, Hermes asks before attaching the current version.
If it changes again before you send, Hermes stops and asks you to attach it again.

Tick the box on Library files and images to select several; Shift+click selects a range, and the
selection is kept while you search, change tabs or open a preview. **Download ZIP** saves them as one
archive and names any item it could not include, such as one that is gone or too large. **Attach to
draft** adds the selected files to the chat you are drafting in, **Ask in new chat** starts a new
draft on the machine and profile that own them, and **Continue in chat** adds them to the draft of
the chat they came from when they share one. Files are added all together or not at all, and nothing
is sent for you. These buttons add files, not images; links are not selectable.

You can also drag files and images from the Library onto a chat that is open beside it. Dragging a
ticked item takes the whole selection. The items must belong to that chat's own machine and profile.
Files keep the same check before sending, and pictures are attached like any picture you drop.

Enabled plugins that contribute pages appear beneath Routines in the rail.
Select a page to open it; when you return to Chats you land back in the conversation you left,
on the same machine and agent. If you were working in a split or a stacked tab, Chats brings that
conversation back to the front for as long as its tab is open; a tab you closed stays closed, and
choosing a different chat replaces it. Use the Plugins tab in Capabilities to manage plugin settings. Pinned chats
live in Pinned and are not duplicated under their agents; pinned rows show the agent name, while
rows under an agent show age.
Drag the line under Pinned (or focus it and use the arrow keys, Home and End) to give Pinned more or
less of the column; double-click it or press Delete to return to the default split. Agents always keeps
room for its caption.
The eye on the Pinned caption hides each pinned row's agent and machine, leaving the title and age;
click it again to bring them back.
Agents are grouped by machine; clicking an agent's name or avatar opens its Bot Chat.
Use its separate settings action to configure it. New session lets you choose
an agent when there is more than one; Start blank uses the current machine's default agent.

The sidebar replaces the Bots tab and machine/agent selectors with machine-grouped agents.
Each agent includes its canonical **Bot Chat**. Changing the layout does not migrate, relabel or
delete agents, conversations or pins. For recovery, turn off **Settings → Appearance →
Redesigned interface** to return to the classic shell; turn it on to restore the redesigned
workspace.
If the redesigned shell fails before Settings loads, use **Switch back to classic** on the crash
screen, **Start in classic** on the boot-failure screen, open the Webapp with `?shell=classic` (the
native app has no URL bar), or as a last resort set `"hermes.desktop.agentShell.v1": "false"` in
`~/.hermes/ui-preferences.json`.

Global **Capabilities** browses available and installed capabilities; agent
settings controls which ones an agent can use. Agent **Tools** separates On and
Off, with credentials and endpoints under **Advanced**. Installation and account
actions still target the agent and machine shown on the page; they do not
silently share credentials across agents. Existing conversations keep their tools.

The redesigned composer places model and reasoning controls above the input and
attachments, microphone, and Send below. The machine status menu reports connection
and inference readiness separately. Simple mode keeps reconnect and recent
activity; Advanced adds system details, restart, and logs.

## Use the Desktop workspace from a browser

The gateway can serve this same workspace directly to any normal browser: sessions, agents, Capabilities, Messaging, Artifacts, scheduled jobs, the host file tree, Git review, previews, and the terminal rail. This is the **Webapp** (the replacement for the deprecated Web Dashboard).

To open it locally, run one command:

```bash
hermes webapp
```

`hermes webapp` turns `webapp.enabled` on if it is still off, builds the bundle when out of date, starts or restarts the gateway if needed, and opens a one-use sign-in link at `http://127.0.0.1:9120` (see [Configuration → Webapp](./configuration.mdx#webapp) for host and port options). Chats run inside that gateway, the same process that serves the CLI, native Desktop, and messaging, so every client sees one conversation and one queue.

For a named agent, run `hermes -p work webapp`. Agents served by the default gateway share its Webapp; a standalone agent with its own gateway serves its own.

### How local sign-in and sessions work

- **One-use launch links:** On loopback (`127.0.0.1`), `hermes webapp` mints a link valid for 60 seconds and a single use. The browser exchanges it for a tab-scoped sign-in that survives reloads and gateway restarts. Opening a bare URL or a fresh tab shows sign-in instructions until you run `hermes webapp` again. **New Window**, profile windows, and session pop-outs pass their own one-use links automatically.
- **OS-level link protection:** On Linux, the gateway verifies that the browser connection belongs to your OS user, or to the login you ran `hermes webapp` from: if you SSH in as yourself with a tunnel and switch to the user that runs Hermes with `su` or `sudo`, the link opens through your tunnel (when Linux recorded your login, as SSH logins on most distributions do). Any other user's connection is refused, and the page says so. On Windows, the link travels only in the browser launcher's command line, which other standard users cannot read. On macOS, BSDs, and illumos, `hermes webapp` writes the link to an owner-only HTML file in the gateway home's `webapp` folder so the launcher only sees a file path.
- **Headless / SSH / WSL:** When `hermes webapp` cannot open a browser (`--no-open`, SSH on BSDs/illumos, or WSL where the Windows browser connects through WSL's relay), it prints the one-use link instead. On macOS over SSH, a browser may open on the Mac's local display; run `hermes webapp --no-open` to print the link in your terminal. Keep printed links private until used.
- **Signing out (`hermes webapp --sign-out`):** Closes all active Webapp sockets (including Agent Screen viewers), invalidates one-use links, and signs out every browser authenticated through the sign-in gate. Account tokens stored in browser cookies work on the Webapp only as that browser login (the gateway refuses them as standalone bearer tokens, query tokens, or refresh tokens), so signing out ends them completely. Native Hermes apps that signed in on their own stay signed in.
- **Deployment session tokens:** When `HERMES_DASHBOARD_SESSION_TOKEN` is provisioned and the `session-token` provider is enabled, that token is also accepted on its own as a bearer token, in the `X-Hermes-Session-Token` header (used by Desktop on REST), or on a WebSocket URL. See [Deployment session token](./features/webapp-auth.md#deployment-session-token).

### Opening the Webapp from another machine

Binding the Webapp beyond loopback (`0.0.0.0`, `::`, or a LAN/Tailscale IP) or setting `webapp.public_url` turns on the [Webapp sign-in gate](./features/webapp-auth.md). The gateway refuses to serve the Webapp remotely until at least one sign-in provider is configured.

```bash
# Recommended: Tailscale Serve or Cloudflare Tunnel (or a TLS reverse proxy) with Nous Portal OAuth
hermes auth add nous
hermes webapp register --public-url https://hermes.example.com
hermes webapp --host 127.0.0.1 --port 9120 --no-open   # keeps loopback when the tunnel/proxy runs on this machine
hermes gateway restart --detach                        # reload public_url & OAuth registration if 9120 was already running
hermes webapp --status

# Local network only (plain HTTP — prefer HTTPS above; never port-forward 9120 to the web)
hermes webapp register --lan
hermes webapp --host 0.0.0.0
```

:::danger[Never directly port-forward Hermes without SSL/TLS]
**Never directly port-forward port `9120` to the public internet without a reverse proxy or tunnel terminating SSL/TLS in front of it.** Use [Tailscale Serve](./features/webapp-auth.md#example-tailscale-serve) or [Cloudflare Tunnel](./features/webapp-auth.md#example-cloudflare-tunnel) (recommended), or terminate HTTPS with Caddy, nginx, or Traefik. Basic username/password auth is discouraged and should only be used as an offline/isolated LAN fallback ([Webapp Authentication](./features/webapp-auth.md#username-password)).
:::

If your reverse proxy or tunnel runs on the same machine, keep `webapp.host` on `127.0.0.1` and set `webapp.public_url` (`hermes webapp register --public-url` does this for you). A proxy in another container or on another host cannot reach container/host loopback; see [Docker → Behind a tunnel or reverse proxy](./docker.md#webapp-behind-a-proxy) and [Public URL and trusted proxies](./features/webapp-auth.md#public-url-and-trusted-proxies).

When the sign-in gate is active, `hermes webapp` opens the Webapp's address directly instead of minting a one-use link:

1. `webapp.public_url`, if set.
2. The specific `webapp.host` IP you configured (if Nous sign-in was registered for a different address, the command warns that sign-in cannot complete there).
3. On a wildcard LAN bind (`0.0.0.0`), the LAN address registered for Nous sign-in by `hermes webapp register` or **Web Access → Start**, as long as it still matches this machine's IP and `webapp.port`.
4. Otherwise `127.0.0.1:<port>` (for password sign-in or manually configured auth).

**What plain HTTP loses.** Browsers disable secure-context APIs on plain HTTP outside loopback (`http://localhost` and `http://127.0.0.1` count as secure): the Agent Screen viewer, microphone (dictation, live voice, remote wake word), clipboard reads (terminal paste, pasting images), and system notifications. `hermes webapp` and `hermes webapp --status` print a reminder whenever the address is plain HTTP on another host. To keep those features, serve the Webapp over HTTPS (`webapp.public_url`) or tunnel over SSH to `127.0.0.1`.

:::warning[Treat Webapp access like shell access on the host]
A signed-in Webapp user can run arbitrary commands as the OS account running Hermes, invoke agent tools, read host files and Git repositories, and access that account's environment and credentials. Never expose it without a sign-in provider, and prefer HTTPS over an SSH tunnel, Tailscale, or another trusted VPN.
:::

**Checking status (`hermes webapp --status`).** Shows whether the gateway is serving the Webapp and at which address. If the Webapp cannot start (port in use, missing sign-in provider for a remote bind, or unreadable `webapp/session-token`), the gateway still serves native clients and `--status` explains why. Restart the gateway (`hermes gateway restart`) after fixing config or provider issues. If the port was taken, the gateway rotates the browser credential so existing tabs need `hermes webapp` again. If only the frontend bundle is missing, `hermes webapp` builds it and the running gateway starts serving it without a restart.

Browser-selected files and pasted or dropped images are staged under the active agent before they
enter the normal attachment flow, with a **16 MiB** limit per file. Host files download through the
browser's download manager, and supported audio and video play inline using the server's file-access
rules. **Save Image** for
cross-origin URLs needs CORS, with a **25 MiB** limit and a **30-second** deadline. Website links open
in a separate tab; explicit URL previews use a sandboxed iframe that cannot open popups, so use **Open
in browser** for sites that refuse embedding. Native-only features stay in Electron: global shortcuts,
always-on-top overlays, OS-window inspection, external-terminal launch and the updater.

Chats written before the gateway owned sessions show their history but cannot be continued from the
browser until they are adopted: run `hermes sessions adopt` once on the host (`hermes -p <profile>
sessions adopt` for another agent), or open them once in the native Desktop, TUI or CLI. That
includes chats a phone app started through the dashboard login under its own label (`mobile`, `ios`):
they continue like Desktop chats. Rows a separate WebUI process wrote with its own agent, and old cron
or subagent runs, stay read-only.

### Open it from your phone or another computer

In the native app, **Settings → Machines → Web access** (listed directly as **Settings → Web access** in the classic shell) turns the Webapp on for other devices, behind sign-in with
your Nous account (Providers → Accounts). It appears only in the native app on its local connection,
and only that app can change it: a browser signed in over the network cannot.

- **This network:** devices on the same Wi-Fi open `http://<this computer's address>:<port>`, where the
  port is `webapp.port` (9120 unless you set another, or Start chose one for a standalone agent).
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
**Restart needed**, the settings apply on the next restart, and **Restart Hermes** restarts it once
the chat ends. **Stop** turns the Webapp off the same way. A Webapp you turned on for this computer only
(`webapp.enabled: true` without Web Access) shows as served on this computer.

Web Access changes only the `webapp:` settings and keeps your `webapp.port`. It leaves
`dashboard.public_url` alone, so a standalone dashboard you publish separately keeps its own address.
Its Nous sign-in uses a sign-in client of its own, which the first Start registers with your Nous
account and keeps in the gateway's home (`webapp/sign-in-registration.json`). Start never reads or
writes `HERMES_DASHBOARD_OAUTH_CLIENT_ID` in `.env`, so turning Web Access on never changes the
standalone dashboard's Nous sign-in. A standalone agent with its own gateway serves its Webapp on a
port of its own: when its `webapp.port` is unset, the first Start picks the first free port above 9120
that no other agent uses and saves it as that agent's `webapp.port`, so its address stays the same
after restarts. A `webapp.port` you set is always kept. `hermes update` rebuilds the Webapp
whenever an agent has it turned on.
If that build fails, the gateway reports the Webapp unavailable, and the page says so, until
`hermes webapp` rebuilds it.

### Reach your other machines from one Webapp [#reach-your-other-gateways-from-one-webapp]

The Webapp's **Settings → Machines** has the same **Saved connections** list as the native app,
and it is the same list: a machine keeps one, in `gateway-connections.json` in its Hermes home
(user-only, beside `ui-preferences.json`). Adding, editing or removing a connection in the native app
shows in the Webapp, and the other way round, without a restart. The first time the native app runs
after this change it copies its existing connections in, with the same ids, so nothing needs to be
set up again.

Each saved machine joins the Webapp's machine switcher and the sidebar's machine groups. The
browser still talks only to the machine serving the page. That machine sends each request and socket
on to the saved one, with the credential saved for it, exactly as the native app would: the session
token in the `X-Hermes-Session-Token` header, or the bearer token of a sign-in, plus any extra
headers saved with the connection. The other machine needs no setting of its own.

Anyone who can sign in to this Webapp can use every machine saved on this one, as whoever the
saved credential belongs to. Save only machines you would let them reach. What a saved machine sends
back never runs as this Webapp's page: it is served under a sandboxing content policy, the browser
keeps no copy of it, and it cannot redirect outside that machine. Removing a connection closes its
open sockets at once.

A Webapp tab and the windows it opens run on the machine serving the page, so **Open in new window**
and **Set as default** are offered for that machine's own agents. Open another machine's from the
switcher. A chat on another machine stays in the tab: popping it out says so instead of opening a
window.

### Terminal in the Webapp

The terminal rail opens the host's interactive shell, running as a child of the gateway, in your home
folder unless `terminal.cwd` names another. Dropping files onto it uploads them to the host (**16 MiB**
each) and types their paths. Refreshing the page or losing the connection detaches the terminal
without ending its shell; the saved terminal tab reattaches to that shell and its agent. Hiding a
terminal is not closing it; closing its tab ends the shell. A second browser tab attaching to the same
terminal takes over the connection.

Detached shells are kept for **15 minutes** while the gateway runs, up to **16 host terminals**
including detached ones. A gateway restart or update ends them. Reconnecting replays up to **1 MiB** of
recent output; full-screen programs may need their own redraw command.

A terminal opened on a saved SSH machine runs a login shell over that connection's SSH
transport, like the native app. The serving Webapp retains the SSH terminal across browser
disconnects; its selected machine and agent remain the attachment scope. The shell uses the
remote SSH login environment, not a same-named agent on the Webapp host. Removing or
re-pointing the saved connection ends its terminals. The remote `serve --isolated` does not
need Webapp enabled.

The gateway's Webapp listener also serves its host terminal, to the same callers the listener
already authorizes: signed-in callers behind the sign-in gate, or local callers on a loopback bind.
Native Desktop uses this for terminals on URL and Cloud machines (see
[Agents across machines](./multi-connection-desktop.md#agents-across-gateways)).

The bundle's npm dependencies install into `.build/webapp-workspace` in the checkout, separately from
the native Desktop, and reinstall only when the lockfile changes. With lazy installs disabled, a plain
`hermes webapp` does not install them; `--build-only` or `--force-build` does.

## What's in the app

The desktop app is organized as a chat-first window with a left sidebar for navigation. It's built to allow managing multiple simultaneous agent conversations, configuring messaging providers, creating artifacts, browsing projects' folder structures, and working on multiple projects at once.

Sidebar selection follows the focused chat pane. Opening or focusing a session tab clears a page's highlight, including contributed pages such as Kanban, even when the workspace retains that page's route.

### Chat

Right-click a chat and choose **Mark as unread** or **Mark as read**. The sidebar updates immediately, even on a slow connection. If the save fails, the previous mark returns and you see an error.

The center of the app. You get:

- **Streaming responses** with live tool activity and structured tool-call summaries as the agent works. When a tool works on an image (for example `vision_analyze` on a file under the backend's filesystem), expand its activity row to see the image and click it to open it full-size; on a remote connection the image is fetched from the remote machine, not from the computer running the app.
- **Markdown line breaks** follow Markdown semantics: two trailing spaces create a hard line break; an ordinary newline stays a soft break. Media and preview extraction preserve text outside removed attachment spans, including first-line code indentation and unfinished fenced-code spacing. Code display and Copy preserve leading blank lines, trailing spaces, and terminal blank lines from the Markdown parser.
- **The same conversation history** as every other Hermes surface — sessions started here resume in the CLI/TUI and vice versa.
- **Suggested next prompt** — after a reply, the empty composer can show a dim guess at your next message with a **Tab** badge. **Tab**, **→** or clicking the badge fills it in as an editable draft; it is never sent for you. Typing hides it and **Esc** dismisses it until the next reply. It costs one extra request per turn on the chat's own model, which reuses the turn's prompt cache, and is skipped when the provider reports no cache reads or the model runs on a local server, where the guess would occupy the model while you type your next message (and backs off to every 10th turn after 20 unused guesses in a row). Turn it off with `display.prompt_suggestions: false`.
- **Drag-and-drop files** anywhere in the chat area to attach them to your next message.
- **Independent background drafts** — hidden chat tabs can update their drafts without moving the caret or selection in the visible composer.
- **A chat that falls behind catches up on its own** — one chat can miss updates while the connection looks fine because other chats keep it busy. The app then fetches just that chat's missing updates, in order. A reply that has gone quiet is checked after about 12 seconds; one that is only taking its time is left alone. Your message is never sent again.
- **Unsent drafts survive a lost session** — a draft you typed into a chat whose session no longer exists (deleted elsewhere, or a stale tab after an agent rename or wiped backend) is carried into the fresh chat the app falls back to, with an inline **Restored your unsent message** strip above the input. **Undo** puts the text back where it was; nothing is sent, navigated, or focused on your behalf, and the strip appears once per lost draft.
- **Directive chip actions** — hover an actionable reference (such as a URL) to reveal its action pill. A short grace period lets you move from the chip to the pill before it dismisses. The pill stays available while you move within it; after leaving, unrelated pointer movement does not delay dismissal. Clicking its action preserves the draft selection.
- **Library views** — **Grouped** shows a sample of each kind. **List** puts everything in one timeline, and **Grid** uses cards. Sort by newest, oldest or name. **Filters** narrows results by date or chat, with agent and machine choices when more than one is available. These controls only affect indexed results.
- **Library search** — Search by name, path, URL or chat title. The tabs count matching items. Use **View all** or switch tabs to narrow the results without retyping. Press Escape to return from an image or Markdown preview to the item you opened.
- **Library previews** — click a file to see it in the Library: images, Markdown, PDF, web pages, CSV and TSV tables, code and text, audio and video. Other types, such as Word files and archives, open in their own app. The arrows step to the next item, and in a wide window **Show beside the list** keeps the list in view. In an image preview, **Compare** puts a second image next to the open one at the same zoom; the arrows then change the second image.
- **Search inside Library files** — Type a phrase in the Library's search on **All** or **Files**, then press **Search inside N text files**. Hermes reads the text files the Library already lists (Markdown, plain text, CSV, JSON, HTML and code) from the machine and agent that made them, and shows the passage it found with a link to the file. Typing alone never opens a file. One search reads the newest 200 files, and at most about 64 MB of text; for a file over 8 MB only the first part is searched. Files on a network share are not opened. **Stop** ends a search early, and the list of files it could not fully search appears under the results. The text is not saved or sent to a model, and changing the phrase or switching machines clears the results. PDF and Office files are not searched.
- **Show in Explorer / Finder** — every file Hermes shows you has a folder button that opens your file manager with the file selected: file cards, images, audio and video, edited files, the preview rail and the Library. It appears only when the file is on this computer. For an agent on another machine that means a file it wrote or worked on here through [Execution on this computer](./features/execution-on-this-computer.md); its other files stay on its own machine and offer **Download**. The Webapp never shows it.
- **Library on a narrow window or phone** — each file and link row ends with a **⋯** menu: the full path or URL, copy, open, **Download** (files) and **Open chat**, plus the folder action when the file is on this computer.
- **Library versions and copies** — a file in the Library has a clock button for its [saved versions](./checkpoints-and-rollback.md) and **Save a copy**, which saves the file's current contents where you choose. The Library lists files where they are; it does not keep copies of them, so save one if you need the file to outlast its folder.
- **Where a Library item came from** — every file and link row in the Library, and every image or file preview, has a **Details** button. It shows the request that asked for the item, the reply that delivered it, and everything else that request made under **Created together**. **Go to message** opens the chat at that reply. **Use request in new chat** puts the same words in a new chat's message box, with the agent that made the item, for you to edit and send; nothing is sent for you, and files attached to the original request are not added. The details are read from that one chat when you open them, so they need the computer that holds the chat to be reachable.
- **A right-hand preview rail** — render web pages, files, and tool outputs side by side while you keep chatting.
- **Export a Markdown report** — open **Export** on a rendered `.md` preview to see which formats the computer running Hermes can write. Word needs the documents environment (`hermes pm environment documents --extra documents`); PDF also needs LibreOffice. Unavailable formats are disabled with a reason. Export saves only the selected formats from the text visible when you opened the menu. Look beside the report for `<name>-export` (a new folder with a suffix on repeat exports). In Word and PDF, `[n]` links to the corresponding Sources entry, HTTP(S) links are clickable, and tables, evidence quotes and local charts are carried over. Failed checks stop publication. Open the PDF or Markdown copy from the notification, or use **Show in folder** for local files. SSH workspace exports aren't supported. The `microsoft-office` skill's `report_export.py` provides the same export from the command line.
- **Browser address field** — type an address to open it or words to search the web (DuckDuckGo). Text without a space is searched only when it is plainly a word, or two or three short ones joined by a slash (`tcp/ip`). Everything else, such as an address, a sign-in (`name:password@host`), an app link or a file path, opens, or the field turns red. Text with a space is searched, unless it holds `://` or `name@host`. Without a typed scheme, servers on your own machine or network (`192.168.1.20:3000`, `nas.local`, `devbox:5173`) open as `http`, everything else as `https`. While a page loads, the reload button is **Stop**; **Esc** in the address field stops it too.
- **Recent pages** — pages you visited are suggested while you type in the address field (arrow keys and **Enter**, or a click; **Enter** alone always opens what you typed) and listed on an empty Browser page, where you can remove one or clear them all. Up to 100 are kept per agent and machine, only on this device, and they go when you delete the agent or remove the machine. A page on a remote machine's `localhost` is kept under that address and opens again through a new connection. Pages the agent opened by itself, pages that failed to load, sign-in pages and one-time links (a password reset, an invite, a signed download) whose address carries anything are not kept, and an address is stored without its password and without parameters named like a secret (`code`, `key`, `sig`).
- **Browser keys** — with the keyboard in a page of the in-app Browser: **Cmd/Ctrl+R** or **F5** reloads, **Cmd/Ctrl+Shift+R** reloads without the cache, **Alt+Left** / **Alt+Right** (**Cmd+[** / **Cmd+]** on macOS) and a mouse's side buttons go back and forward, **Cmd/Ctrl+L** goes to the address field, **Cmd/Ctrl+F** finds, **Cmd/Ctrl+T** opens a new Browser tab, **Cmd/Ctrl+W** closes the tab, **Cmd/Ctrl+Shift+T** brings back what you closed last (a page returns to the chat, agent and machine it belonged to, with the address it showed; if that chat is not in front, Hermes opens it), **Ctrl+Tab** / **Ctrl+Shift+Tab** change tabs and **Cmd/Ctrl+P** prints. Keys you changed in the shortcuts panel count here too, and a page that uses one of these keys itself keeps it. The reload and Back/Forward keys also work from the address field. Elsewhere the same keys keep their meaning in the app: **Cmd/Ctrl+T** opens a session tab and **Cmd/Ctrl+P** the command palette. A Browser popped out into its own window has one page, so the tab keys do nothing there.
- **Print, save and search from a page** — **Cmd/Ctrl+P**, a page's own **Print** button and the right-click menu save the page as a PDF, which you can print from any viewer. A page that prints only a part of itself, such as a shipping label, offers your system browser instead. A page can ask to print only right after you click or press something in it. Right-click a page for Back, Forward, Reload, **Save page as** and **Print to PDF**, or selected text to search the web for it in a new Browser tab. Hermes itself cannot start a print. Browser tabs show the site's own icon.
- **Browser permissions** — pages in the in-app Browser get video fullscreen and can write to the clipboard (a site's own **Copy** buttons work). When the page you're looking at wants your **camera** or **microphone**, a prompt on its tab names the site and lets you **Allow** or **Block** it; Hermes can neither see nor press it. **Allow** lasts for that site, in that agent's Browser, until you quit the app, and nothing is saved. **Block**, or closing the prompt, lasts until the page is reloaded or left. A page that was given either shows a camera or microphone button in the browser bar: click it to stop the page's access and reload it, without asking about unsaved text. When you leave that page for another chat, another agent or Settings, the call goes on, and a strip at the bottom of the window names the site, with **Show page** and **Stop**. Only `https` sites and `localhost` can ask; another site's frame, a hidden tab and a popup window are refused without a question. On macOS and Windows, the system must also let Hermes use the device. Requests for notifications, location, screen sharing or reading your clipboard are refused. Link-title lookups and remote-gateway sign-in windows get no browser permissions. Open a site in your system browser when it needs any of these.
- **New tabs and sign-in popups in the in-app Browser** — a link that asks for a new tab opens one beside the page you're on, in the same chat, and the first page stays as it was. **Ctrl/Cmd+click** or a middle-click sends any link to your system browser instead. **Shift+click** a web link in a chat to open it in a new in-app tab rather than replacing the open page. Sign-in popups open as a small window that shares the page's sign-ins, shows the site's address in its title, and closes with its tab. If that page needs a browser password, or runs on your own computer or network with an untrusted certificate, the popup steps aside and the tab that opened it asks, naming the popup's site; the popup then goes on where it was. If that tab is not on screen, or nobody may accept the certificate, the popup's page opens as a tab of its own instead, which asks or explains why. A page can only open something when you click or press a key in it, once per click, and an ad inside the page can't use a click you made elsewhere on it. A Browser popped out into its own window sends new-tab links to your system browser.
- **Leaving a page with unsaved text** — when a page in the in-app Browser says it has unsaved changes, going to another address, Back, Forward, Reload, a link in the page and closing its tab ask **Leave this page?** first. **Stay** keeps the page and what you typed; **Leave** goes on with what you asked for. When Hermes tries to leave such a page, the page stays, Hermes is told so, and you see the question if the page is on screen.
- **Fill the workspace with the Browser** — the expand button in the browser bar grows the page over the whole work area, chat included. The same button, or **Esc** while focus is in the app and not in the page, puts everything back at its old size. The page is not reloaded. Switching chats, hiding or closing the Browser, popping it out or restarting the app also ends it. So does a chat under the page that starts waiting for you (an approval, a question, a password): its card is on screen again, and your typing stays in the page. While the page is expanded, no key reaches a terminal or another pane under it; the terminal shortcut brings the layout back and shows the terminal. The classic layout has no such button.
- **Tools stay where you dock them** — drag the Files, Review, Terminal or Browser tab out of the right sidebar to put it below the chat, in a column of its own or in the chat's tab strip. Hiding and showing the sidebar leaves it there and on screen. Drop it back beside **Overview** to make it part of the sidebar again.
- **The Browser stays where you put it** — if you hide the Browser, coming back to its chat doesn't open it again. It returns when you or Hermes opens a page. Closing it shuts the side panel if the page had opened it, and puts the dividers back unless you moved one meanwhile. **Pop in** brings the page back to the front of its chat.
- **Browser page zoom** — a page in the in-app Browser starts at 100% whatever the app's UI scale. With focus in the page, **Cmd/Ctrl** with **+**, **-** or **0** (or Cmd/Ctrl+wheel over it) zooms that page only; anywhere else those keys scale the app. The **···** menu in the browser bar has the same controls, and a page that is not at 100% shows its percent in the bar: click it to reset. The classic layout and a popped-out Browser window have the keys and the wheel only. Zoom is remembered per site. If a wide page doesn't fit, zoom out, or scroll sideways with Shift+wheel.
- **Sites that ask for a password before the page opens** — a staging server, router or other site behind HTTP Basic or Digest sign-in shows a sign-in prompt over its Browser tab, naming the site that asks. The password goes to that site only: it stays in memory until you quit the app, is never saved, and Hermes cannot see or fill the prompt. **Cancel** shows the site's own 401 page and answers every other password question that page has waiting. Only the page itself and requests to its own address can ask, and only in a tab you can see.
- **Certificates that are not trusted** — for a page on your own computer or network (`localhost`, `127.x.x.x`, `::1`, `10.x`, `172.16`–`172.31`, `192.168.x`, `.local`), the error page offers **Open anyway**. It applies to that exact host, port and certificate, for the current agent profile, until you quit the app; a changed certificate asks again. Public sites have no such button. On Linux, the in-app Browser also accepts certificate authorities installed in the system store, not only those in your user NSS database.
- **What Hermes sees and does on a page** — ask "what am I looking at?" and Hermes knows which part of the page is on your screen and what text you have selected; contents of password and other protected fields are never included. Text it types keeps its line breaks, and in a chat box a line break does not send the message. When something such as a cookie notice covers a button, Hermes says what is in the way instead of clicking it.
- **Browser work continues in other tabs** — each open chat uses its own page in the in-app Browser, so you can switch to another chat tab while Hermes clicks, types and reads in the first one. Nothing moves in the chat you're looking at. You can also look at another Browser tab of the same chat: until Hermes has answered, it stays on the page it is using. Your next message starts from the page you have in front. A chat tab in the background leaves pages pinned by other chats alone until you bring it to the front; the main chat can always use them. Saved logins are only filled in the main chat or the chat tab in front. A site that downloads a file still asks where to save it.
- **A page waits for you** — a page belongs to the chat it was opened in. A page you open in a new chat before the first message belongs to the agent that chat is for, on that agent's machine. Go to another chat or another agent and come back: the page, the text you typed into it and your place on it are as you left them. Up to 8 hidden pages stay loaded; past that the one hidden longest is let go and loads again from its address. A page with something typed into it, with sound playing, or that an agent is working on is kept longer, up to 16 in all. Closing the tab, deleting the chat or deleting the agent ends the page.
- **What Hermes can see and use on a page** — in the in-app Browser, Hermes reads and works everything you can see: ordinary controls, forms inside web components, plain boxes that act as buttons, and pages embedded from the same site. Text embedded from another site, such as a payment or sign-in form, is read and labelled with that site's address, but Hermes cannot click or type in it; do those steps yourself. What a password field holds, or anything a page marks as secret, is never included, also while **Show password** has the page showing it.
- **Hide vs. Close for stateful panes** — a zone holding a Browser (or HTML preview) or the Terminal pane offers **Hide** instead of Minimize. Hiding collapses the zone to its restore rail but keeps the pane's body mounted: a live page keeps its unsaved form input, timers, scroll position, and the agent's `drive_preview` automation target; a terminal keeps its running shell and scrollback; and **Restore** shows the same content without a reload. The hidden body is inert — it never takes keyboard shortcuts or steals composer focus. **Close** (the tab's ×) is what actually releases the page or shell.
- **Interactive HTML** — open a self-contained dashboard from a remote agent in Preview. Its built-in JavaScript runs automatically in an isolated frame, so buttons, filters and charts work without switching views. Bundle scripts, styles, fonts and images into the file. The preview blocks external scripts, API requests, pop-ups and form submissions. For links to other sites, use a downloaded copy in your browser.
- **Large remote HTML files** — for reports over 16 MB and up to 64 MB, choose **Preview anyway** to load the whole page, including embedded images. **Source** shows only the first 512 KB. Both Desktop and the gateway need the full-page preview update.
- **Local HTML previews stay in their folder** — a local `.html` page in the preview can load stylesheets, scripts, images and `fetch` data from its own folder and its subfolders only. Files elsewhere, and credential files such as `.env` or SSH keys even inside that folder, are refused. A page opened straight from your home folder, a temp folder or a filesystem or drive root, or from anywhere inside the Hermes home or a profile home (chat attachments, uploads, caches, and any project or checkout kept there), loads only itself. A multi-file page that needs its stylesheets, scripts or data files must live outside the Hermes home and every profile home (a linked profile counts as inside). Local pages cannot start web workers. Opening another local file as the page (address bar, link, agent) still works, but a page cannot navigate itself onto a network share on another host; open a page on a share in a new preview tab.
- **Comment mode in the in-app browser** — click **Annotate** in the preview browser bar, then click any element (or drag a box) on the live page and type a note; each saved comment stays as a numbered pin on the page. Saving a pin never sends a turn — when you're done, **Add N comments** attaches a cropped screenshot per pin and a short prompt naming each comment to the composer, and you still hit send yourself. Each element comment carries its CSS selector, its markup, and the computed styles that matter for layout, so the agent can find the element in your source instead of guessing from the picture. This works inside frames of the same site and inside web components too, and a pin moves with its element when the page or a box in it scrolls. Password and hidden field values, everything inside an element marked `data-secret`, and any attribute that looks like a key or token, are redacted on the page before the markup leaves it. Larger batches arrive grouped by which part of the page each comment sits in, so twenty-odd comments become a handful of pieces of work rather than one task each — and because the groups are separate DOM subtrees they usually touch separate files, which is what makes handing them to parallel workers safe. Pin numbers hold steady if you delete one, and switching chats clears the stack. From a popped-out Browser window the comments go to the chat you popped it out of; if that chat is not on screen, nothing is added and your comments stay in the window until you open it again.
- **Send an attachment while Hermes is working** — in Interrupt mode, sending an image or file stops the current reply and sends the attachment with your message, even without a caption. It runs alone. Previously queued messages stay in order and are combined as usual afterward. Use `/queue` to wait instead. Attachments also wait in Queue or Steer mode, during compaction, or while an approval is pending.
- **Composer history and queue editing** — press the up/down arrow keys in an empty composer to recall and reuse previous prompts, and edit messages you've queued up before they're sent. Pressing Stop (or Esc) while turns are queued pauses the queue and expands it above the composer; resume it from there, or send, edit, and delete individual entries. **Next** on an entry (**Send** when nothing is running) stops the current reply and runs that message first, on its own; the others keep their order behind it, and a paused queue resumes. An entry on a gateway that predates this, or a background result, has no such button. At the next turn, Hermes combines waiting messages and background results in order into one prompt. Anything that arrives after that waits for the next turn. Commands and inputs that need a different author or execution mode run separately. Sending a new message also resumes the queue, adding it after the waiting messages, unless a turn lost during a restart is still waiting for Discard. The pause is saved, so it survives a gateway restart; if the gateway could not save it, Stop says so, and a restart would resume the queue. Stop ends the turn only: background processes and subagents it started keep running (use `/stop` to end them too). The queue itself lives on the gateway, so it survives an app or gateway restart and every window attached to the same chat sees the same list. A message the app itself has to hold (an older gateway, or a chat that is not created yet) is saved on your device; if that save fails, the app tells you to stay open until the message is sent. While that chat's machine is offline the queue says it is waiting to reconnect, and the messages go out once it is connected again, even if another chat is open. Waiting messages never wake a sleeping Hermes Cloud machine: they go out when it is awake and connected, or when you press **Send**. If the connection dropped just as one was sent and an older gateway cannot say whether it arrived, it stays in the queue with a note, and only your **Send** sends it again. If the gateway restarts while a turn is mid-flight, that turn cannot be finished or safely repeated: the queue shows it as **Turn lost during restart** with a single **Discard** button, and the turns queued behind it wait until you discard it. Your text stays in the transcript to resend. (The gateway CLI has the same control as `/discard <admission_id>`.) If the connection drops while you **Steer** a queued entry into the running turn, the app never sends it again: it asks the gateway what happened to it and reports that (the agent replied after it, it was sent but the turn ended unanswered, the queue ran it as its own turn instead (and whether that turn failed), or delivery could not be confirmed). While the answer is still open (the app is offline, or the correction is still waiting on the running turn) it asks again when the turn ends, the connection comes back or the entry moves in the queue, and it only says the entry was not sent once the gateway shows it reached no turn at all (it was withdrawn, or the gateway refused the Steer and kept it queued). After five minutes without an answer it stops asking and says delivery could not be confirmed.
- **Task progress above the composer** — expand the Tasks header to inspect each phase. Long lists stay bounded above the input; scroll inside the expanded list to reach the final tasks without moving the conversation.
- **A conversation timeline rail** — long chats get a slim rail of markers along the edge of the transcript, one per prompt. Hover it to pop open the list of prompts, click one to jump straight to that point in the conversation. After a jump, **Show earlier** at the top of the transcript keeps paging backwards from that prompt all the way to the start of the session. (It appears once the chat has a handful of turns.)
- **Reading-position memory** — when you scroll up, Desktop remembers a visible saved reply and its position on screen. If new output arrives while you’re away, returning to the chat keeps that reply in place. If the reply isn’t available, Desktop uses the saved distance from the bottom instead. Sessions left at the bottom continue following new output. Use **Scroll to bottom** to return to the live edge. Positions are kept in this Desktop installation's local storage; they are not synchronized through the backend.
- **Find in page** — press **Cmd/Ctrl+F** to open a find bar that searches the rendered chat transcript. Enter / Shift+Enter (or Cmd/Ctrl+G / Cmd/Ctrl+Shift+G while the bar is open) step through matches; Esc closes it. With focus in an in-app Browser page, it searches that page instead, and Esc returns you to the page. A page with its own Cmd/Ctrl+F search keeps it.
- **Work log** — while the agent works, each thought and tool call is its own one-line row (`Thinking …`, `Read config.yaml`, `Ran du -sh ~/.hermes`), with whatever the agent says between steps. When the turn finishes, the thoughts, the tool calls and the notes the agent wrote between them fold into one **Worked for 1m 3s** line, followed by its final message. Click the line to bring the notes and steps back in the order they happened, and click a step to see the command it ran and its output. The final message never folds, and if you stop a turn before it, the last thing the agent wrote stays in view. A long answer (over about 600 characters) that the agent followed with more steps and a shorter closing line such as "Done." stays in view as well. Generated images, setup cards and notes that hand you a file stay outside the fold too: work on either side of one gets its own line, with its own length. If you send a message while the agent works, the work before and after it folds separately, and with tool activity turned off (`display.tool_progress: off`) nothing folds. A thought row shows its newest line while it streams; turn off **Settings → Appearance → Collapse thinking by default** to watch the full reasoning stream instead. Whether a finished turn folds at all is a separate switch: turn off **Settings → Appearance → Fold finished turns into one line** to leave every thought row, tool row and note exactly where the live turn put them.

Async cron and delegation completions appear as collapsed timeline disclosures. Open the completion label to read the result body (including job output) as Markdown; long reports scroll within the disclosure. Task instructions and delivery envelopes are not shown as report content.

#### Status bar

The bar along the bottom of the chat shows live session state and exposes quick controls without opening Settings:

- **Per-session YOLO toggle** — flip YOLO on or off for just this session (matching the TUI). YOLO bypasses the dangerous-command approval prompts, so know what you're turning off — see [Security → YOLO Mode](./security.md#yolo-mode).
- **Context-usage meter** — a live "% full" meter of the session's context window. Click it to open the **Context Usage** popover with a token breakdown by category (system prompt, tool definitions, skills, memory, rules, MCP, subagent definitions, and the conversation itself) so you can see exactly what's eating the window before compression kicks in. When the focused chat's provider reports a subscription allowance (a usage-window plan, or a provider that publishes its own usage windows), the popover also shows a **Plan allowance** section: how much of each window is used and when it resets. The two are different meters: context is this chat's working memory, measured in tokens, while the allowance is shared by every chat on that plan, so a new chat or **Compact conversation** frees context but never resets the allowance. Local and custom endpoints, pay-as-you-go keys and multi-account pools show no allowance section. In a split view the section follows the focused pane's own chat, and a window drops out the moment it resets, even with the popover open. When the provider's usage endpoint refuses a refresh (rate limited) or the refresh fails, the last reading stays visible for up to six hours, greyed out and marked with when it was read and when Hermes will try again; it is never shown as a live figure or as an exhausted plan, and signing in to a different account removes the previous account's reading at once. The model picker's usage chip follows the same rule. The chip sits beside every signed-in subscription that reports usage: what's left for a single login, or the account count for several logins, with each account's remaining usage on hover. It turns amber when a limit is close or reached.
- **Cache hit rate and tokens per second** — off by default; turn them on from the right-click menu. Cache hit rate is the share of this session's prompt tokens served from the provider's prompt cache (cached tokens cost less, so higher is cheaper — you can watch a session get cheaper as it warms up). Tokens per second is output throughput averaged over the last 10 model calls. Both update live during a turn.
- **Customizable items** — right-click the status bar (**Show in status bar**) to choose what appears: the context meter, cache hit rate, tokens per second, workspace, model, approvals, turn/session timers, terminal, Command Center, backend version, and more — or hide the bar entirely (**Cmd/Ctrl+Shift+S** toggles it). The workspace item's menu offers **Open containing folder** only when the focused session runs on this computer; a session on a remote machine keeps its folder there, so use **Reveal in filetree** instead. When the OS file manager cannot find a path, the app says so instead of doing nothing.
- **Reorder items** — drag a status-bar item to move it (a click still opens it). From the keyboard, focus an item, press Space or Enter to pick it up, move it with the arrow keys, and press Space or Enter to drop it (Escape cancels). **Reset order** in the right-click menu restores the default order.

Chatting against a Hermes instance on another machine instead of the bundled local backend? See [Connecting to a remote backend](#connecting-to-a-remote-backend) below — and for the full sign-in provider reference (Nous Portal OAuth, username/password, deployment session tokens, self-hosted OIDC, and `webapp.public_url`), see [Webapp Authentication](./features/webapp-auth.md).

#### Fonts

Two independent font settings live in **Settings → Appearance**, both stored per agent in `config.yaml`:

- **Chat Font** (`desktop.font_family`) — chat and the rest of the app's UI. Readability faces such as OpenDyslexic or Atkinson Hyperlegible work as soon as they are installed on the system; the active theme's stack stays behind your pick so missing glyphs still render. Blank means the theme's font.
- **Terminal Font** (`terminal.font_family`) — the embedded terminal pane; Nerd Fonts render shell icons here. Blank means the bundled JetBrains Mono.

#### Repository discovery

Hermes Desktop discovers local Git repositories for the Projects sidebar by scanning your home directory to a bounded depth. You can change this per agent in **Settings → Workspace**, or in `config.yaml`:

```yaml
desktop:
  repo_scan_enabled: true
  repo_scan_roots: []
  repo_scan_exclude_paths: []
```

- Set `repo_scan_enabled: false` to stop the filesystem scan completely. Existing disk-discovery cache rows for that agent are cleared; explicit projects and repositories inferred from intentional Hermes sessions remain available.
- Set `repo_scan_roots` to a list of folders to restrict scanning. An empty list preserves the default home-directory scan.
- Set `repo_scan_exclude_paths` to folders whose complete subtrees should be skipped.

Changing any of these values invalidates only that agent's disk-discovery cache and starts a policy-compliant refresh. **Hide from sidebar** remains a separate per-item curation action.

With **Group by → Projects**, each project row previews its three most recent sessions. A project with more ends in a **Show all N sessions** row that expands the rest in place, or in **Load older** when one click cannot show them all; the sidebar menu's **Show all sessions** toggle removes the preview cap for every project at once.

In Advanced mode, a new chat's composer carries a **project tab** on its top-left edge. It shows the project and folder the chat will start in. Open it to search your projects, create one (name and folder), open a folder (which joins the project that already holds it, or makes a new one named after it), or choose **No project**. The list, and the folders you browse, are those of the machine and agent the chat is for. Choosing keeps the message you were writing. The tab leaves with the first message: it never moves a chat that has started. It sets where the agent starts working, not what it may reach. Use approvals or a sandboxed terminal backend for that.

To reorder projects, drag a project row onto another, or use **Move up** / **Move down** in the project's menu. The order is saved per agent.

#### Choosing a model

The model picker lives in the **composer**, just left of the microphone. Click it to switch the model; hover a model row for its options (thinking, effort, fast). Next to it, a **reasoning pill** shows the active model's effort level (`Med`, `High`, …) and opens the same options directly, so you can change effort without finding the model's row. The pill is hidden for models whose catalog reports no reasoning control. When the route clamps a Hermes-internal step (`ultra` is sent as the route's strongest level, e.g. `max`), the pill shows both ends (`Ultra→Max`) and its tooltip spells out the same wording as the CLI, `Ultra (sends Max on this route)`, so the level you see is the level that is sent. When the gateway flags a switch as risky (a large cached context, an expensive model, a data-training tier), the app asks first in a dialog: **Switch anyway** applies it, **Keep current model** (or Esc) leaves everything as it was.

The **microphone** is dictation. While you speak, your words appear in the message box and a live waveform fills the bar, with two buttons beside it: **Stop** keeps the words in the message box so you can edit them, and **Send** stops and sends them right away. Hover the microphone and the other voice toggles fan out above it — **Read replies aloud** and the **wake word** ear. A toggle that is on shows as a solid disc. Starting a full voice conversation stays on the primary button to the right. In the HUD and in narrow tiles the same controls fold into one menu behind the mic instead. When dictation talks to the speech-to-text provider directly (client-direct voice), the request honours the same `stt.openai.timeout` budget (default 60 s) as the gateway's own transcription client, so a slow endpoint fails with "Transcription timed out" instead of leaving the mic stuck on transcribing.

- **The composer picker is sticky UI state and never touches your default.** It's remembered locally (per device) and **follows** across new chats and restarts instead of snapping back to the default — pick a model once and the next `Cmd/Ctrl+N` opens on it. With a live chat, switching models scopes the change to that **current chat**; either way the selection rides along when the session is created/switched and is **never** written to the agent default — with one exception: on a fresh agent that has no `model.default`/`model.provider` configured yet, the first pick is persisted so the app has a real default instead of falling through to a stray API-key env var on restart. Persistence follows the same rule as `/model` (`model.persist_switch_by_default`); use **Settings → Model** to change the default deliberately. The reasoning effort and speed you pick are remembered the same way, per agent; without a pick, new chats follow that agent's settings, `agent.reasoning_overrides` included. **Use Settings default** in the model list of a new chat clears all three. A model picked in an open chat is remembered for that chat's agent, whichever agent the window is on. If the picked provider is later removed from the agent's config, new chats go back to its configured model. Opening a chat that runs at other values changes neither. (Switching [agents](#sessions--profiles) reseeds to that agent's own default.)
- **Set the default in Settings → Model → Main model.** Choose a provider and model in their labeled rows, then click **Apply** below the model selector. Controls align to the right on wide windows and stack below their labels on narrow windows. The **Defaults** section has separate reasoning and speed controls where the model supports them. That "main" model is your **per-agent global default**, which new chats, crons, subagents, and auxiliary tasks start from. Each [agent](#sessions--profiles) keeps its own default.
- **Per-model effort/fast presets.** Each model remembers its own reasoning effort and fast-mode choice in the desktop app, re-applied to the session whenever you pick that model. These presets are a desktop convenience and don't change crons or subagents.
- **Favorite models.** Click the star on the left of a model row (or shift-click the row, the same gesture that pins a chat in the sidebar; Shift+Enter from the search box) to lift it into a **Favorites** section at the top of the picker. Starring never selects the model or closes the menu, so the same gesture undoes it. The section only appears once something is starred. Favorites show in the composer, in session tiles, and anywhere else a model is picked, because they are one stored preference. They persist per device, keep the order you starred them, and ignore the **Edit models** shortlist (a star IS an explicit "always show me this one"); a favorite for a provider that is not connected is kept and reappears when it reconnects. Searching is unaffected — a query lists every match in its provider's place.
- **Mid-chat switches reset the prompt cache.** Switching the model inside a live chat means the next message re-reads the whole conversation at full input price (provider prompt caches are keyed to the model). Fine occasionally; on a long chat, a fresh chat on the new model is often cheaper than bouncing back and forth.

#### Subagent models and limits

If Desktop can’t refresh a running subagent’s status, **Subagent updates delayed** shows how long updates have been delayed. Desktop retries automatically while the pane is visible, backing off to once a minute. Select **Refresh** to try immediately. A delay doesn’t mean the subagent has stopped.

Open **Settings → Model → Subagents** to choose a delegated agent's provider and model and adjust its turn limit, concurrency, timeout, and reasoning effort. Provider and model dropdowns have separate labeled rows, with controls aligned to the right on wide windows and stacked below their labels on narrow windows. The catalog and saved changes belong to the agent selected under **Applies to**.

Provider and model changes remain a local draft until you click **Apply**. **Cancel**, leaving the page, or changing the settings agent discards an unapplied route. A provider switch requires a model; select **Use parent model** explicitly for a provider-only override, and make sure that provider supports the parent's model.

**Inherit from main agent** uses the parent's model and credentials. **Custom model (use parent credentials)** overrides only the model. Existing direct endpoints are shown as **Direct endpoint override**. Applying a different route clears the superseded delegation endpoint, its stored key and its wire protocol together, without removing other request settings. If the catalog is unavailable, use **Custom provider...** and **Custom model…** to enter a route manually, or click **Retry** without losing your draft.

In the **Model routes** routing mode, the route dialog has the same **Fallback models** section as **Settings → Model**: add, reorder and remove the provider and model pairs tried when the route's model fails. Choose both in every row before saving; the route list then shows the chain, for example `gpt-6.3-astra → gpt-6.2-sol → qwen4-35b-a3b`.

### File browser

Explore and preview the working directory without leaving the app — useful for following along as the agent reads, writes, and edits files. Set the initial project directory with `hermes desktop --cwd <path>` (or the `HERMES_DESKTOP_CWD` environment variable).

To ask about part of a file, select text in its preview, or click a line number and Shift-click another, then press **Cmd/Ctrl+L**: a reference to those lines goes into the message box of the chat the preview belongs to (a pinned preview belongs to every chat, so it uses the one you typed in last). It works in the file editor too. While the editor has unsaved changes, the selected text itself is added as a code block, because the file on disk does not hold it yet.

### Artifacts

Preview links above the composer are session suggestions, not a task-completion checklist. Dismissing one keeps historical tool rows from bringing it back after navigation or reload. A new successful tool completion can offer the file again. Read-only file inspection and failed writes do not create suggestions. Files with the same name show enough directory context to distinguish them; dismissing a suggestion does not delete its file or transcript. Changing a `/goal` does not erase a conversation's artifacts.

When connected to a remote machine, opening a file artifact downloads it through that machine, using the artifact’s originating agent and session. Relative paths resolve against the session’s saved working directory; home-relative paths use the remote machine’s home, never the Desktop computer’s home. Windows-style relative paths are recognized alongside forward-slash paths, and file URIs retain drive and network-share information for the remote machine to interpret. Missing sessions or working directories produce an error rather than selecting a different local file.

You can attach a file to a slash command that sends a message to an agent. For example, paste a screenshot and type `/goal fix the layout in this screenshot`. The screenshot goes with the first goal message. Skills and commands such as `/moa`, `/loop`, `/queue`, `/btw`, and `/background` carry attachments too. A running `/steer` gives the agent a reference to the file; use `/queue` to send it as part of the next turn instead. Commands that don’t use the files leave them in the composer.

On the shared gateway, `/retry` with attachments sends the last question again as a new turn, keeping the original answer even if the upload fails. Without attachments, `/retry` still replaces the last turn. `/refine` starts only if the review model supports the attached media and all files can be prepared.

If Desktop closes before an image message is acknowledged, reopen its original chat. The **Restore image draft** button above the composer restores the saved text and image attachment together; press Send to retry the original submission. It never sends automatically or replaces a newer draft.

The **Artifacts** view collects what your sessions generate — **images, files, and links** — into one searchable, browsable gallery. Open it from the sidebar, the command palette (**Artifacts — Browse generated outputs**), or a `nav.artifacts` shortcut you bind yourself. It indexes the outputs of your 30 most recent sessions automatically. In the redesigned **Library**, the line at the foot says how many chats the items come from, and **Search older chats** looks through 30 more each time you press it. The gateway keeps the list of items it found per chat (names, paths and links, never messages), so another browser or computer opens the Library without reading those chats again; deleting a chat deletes its list. Every artifact shows which session produced it with a jump back to that chat, and images and files open in a preview with download / open-in-browser / copy actions.

In the redesigned layout this view is the **Library**. The menu on each card and row adds an item to **favorites** or to a **collection** you name, or hides it from the Library. The **Saved** menu beside the search field shows your favorites, collections, recently opened and hidden items, and saves the current search so you can run it again later. These lists belong to the connection you are on and are kept in this app or browser, so they do not follow you to another device. Hiding an item or deleting a collection can be undone and never changes a file. Favorites and collected items stay listed after their chat drops out of the recent chats the Library reads; an image that exists only inside its chat is the exception.

### Windows, tabs & panes

The app is built for working on several things at once:

- **Tabs** — **Cmd/Ctrl+T** opens a new session tab; **Ctrl+Tab** / **Ctrl+Shift+Tab** cycle sessions, and **Ctrl+1…9** jump to a recent session by position. **Cmd/Ctrl+W** closes the focused tab — except over an interactive terminal, where it keeps its shell meaning (word erase) — and **Cmd/Ctrl+Shift+T** reopens the last closed one.
- **Multiple windows** — **Cmd/Ctrl+Shift+N** opens a new window, and any session can be popped out via its context menu (**New window**) or from the command palette. A popped-out window renders that single chat without the global sidebar — handy for parking a long-running session on another monitor. Live agent output streams into every window showing the session.
- **Panes** — **Cmd/Ctrl+B** toggles the left sidebar, **Cmd/Ctrl+J** the right one, and **Cmd/Ctrl+\\** swaps which side the sidebars sit on.

#### Interface mode

The layout editor (titlebar button, or **Cmd/Ctrl+Shift+\\**) opens with an **Interface mode** choice — also under **Settings → Appearance → Window & layout** and as *Simple mode* in the command palette. It changes what is shown, not what Hermes can do.

- **Advanced** (default) is the app as you have set it up. Users who have not explicitly selected Simple stay in Advanced.
- **Simple** is chat-first: the statusbar, agent rail, terminal, file browser and review panes, the technical tool-call view, inline code diffs, and the Artifacts / Scheduled jobs rows rest out of the way (Capabilities and Messaging stay — they are how you set Hermes up); thinking starts collapsed; session rows show the title, a preview and when they were last active. The titlebar keeps Settings and the layout editor. Simple's layout picker offers *Sidebar left* or *Sidebar right*. The templates and saved layouts are Advanced.

A layout says what is on screen, not just where things sit: applying one opens every pane it places and closes the ones it leaves *resting*, so **Ctrl+`**, **Cmd/Ctrl+J** and **Cmd/Ctrl+G** always agree with what you see. *Basic* is sessions and chat with the terminal resting as a collapsed rail under the chat and the file browser and review resting in a right column — **Ctrl+`** opens the terminal under the chat, **Cmd/Ctrl+J** opens the tree on the right. *Focus* keeps files and review as tabs behind the chat, with the same terminal rail. *Default*, *Terminal deck* and *Quad* open everything they place. A layout you save remembers which of its panes were closed.

Each mode remembers its own arrangement: pane positions, sizes, active tabs, hidden tabs, dismissals, collapsed sides and floating-card positions. Returning to a mode restores that arrangement rather than reapplying a preset. Simple starts with the sidebar on the left; moving it to the right does not change Advanced. Conversations, drafts, previews and running work stay shared.

Existing layouts are retained on upgrade. Advanced continues using the original storage keys. If you already explicitly selected Simple, its current layout is copied into Simple's separate storage without deleting the originals. An older arrangement that was overwritten before this separation cannot be reconstructed.

Simple shadows your display preferences instead of overwriting them. Every keybind still works in Simple — **Ctrl+`**, **Cmd/Ctrl+J** and **Cmd/Ctrl+G** open the terminal, file browser and review for the current session, and the next launch is quiet again. With more than one agent the agent rail stays, since it is then the only way to switch. First-run onboarding sets the mode from the layout you pick: *Basic* starts in Simple, *Elite* in Advanced; skipping leaves it on Advanced.

#### Minimize to tray

Enable **Settings → Appearance → Window layout → Minimize to tray** to hide minimized windows from the taskbar or Dock while their sessions keep running. The setting is off by default and applies only to this device.

With the setting enabled and a tray available, closing the main window with **X** or **Alt+F4** hides it without stopping Hermes or destroying its session. Closing secondary windows still closes those windows. Use **Show Hermes** in the system tray (the menu bar on macOS) to restore hidden windows. **Quit Hermes** from the tray menu and **Cmd+Q** still quit. Hermes asks first if quitting would lose something: unsaved file edits, unsaved text in a Browser page, or running chats while an SSH connection has a server that stops with the app. Otherwise running chats continue on their gateway, and Hermes quits without asking. If the tray is unavailable, closing the main window behaves normally.

On macOS, the Dock icon hides only when no ordinary Hermes window remains visible. On Linux, a registered StatusNotifier tray host is required; desktops without one keep normal minimize behavior. If the host disappears, hidden windows are restored.

### Terminal

A real terminal lives in the right sidebar, next to the file browser:

- **Ctrl+`** shows the terminal (opening one if none exist); **Ctrl+Shift+`** spawns an additional one. Multiple terminals stack in a tab rail — **Ctrl+Shift+↓/↑** walk between them, **Ctrl+Shift+W** closes the active one.
- **Shells persist while hidden.** Closing or hiding the panel doesn't kill your shell — every open terminal stays mounted with its scrollback and running processes intact until you explicitly close it.
- **Add to chat** — select terminal output and send it into the composer as context for your next message.

**Per-machine terminals.** Each terminal tab runs on the machine it was opened on, and keeps running there
when you pick another machine in Sessions. **New terminal** (**+** on the terminal rail) opens on the
machine picked in Sessions, in the folder of the chat in front. When an SSH machine is registered, the chevron under **+** (or a
right-click on **+**) opens one on **This device** or any SSH machine, so several hosts can be open
side by side. A tab shows its machine as a small glyph on its rail square and in its tooltip
(`zsh · NAS`); This device tabs are labeled only once tabs run on more than one host. URL/token and
cloud machines have no shell access, so a terminal opened while one is picked runs on This device
and says so. After a relaunch, each tab reopens on its own machine. Editing an SSH machine
disconnects its tabs (press Enter to reconnect). If a tab's machine was removed, the tab says so and
does not start a shell anywhere else.

### Live subagents

While delegated workers are live, a **Subagents** frame appears above the composer with their count, task names, elapsed time, and latest activity. It previews up to three workers; expand the header for the roster, then select a worker for details and **Steer** / **Stop** controls. Each frame belongs to its chat, including in split panes. Steering acknowledges that guidance is queued for a checkpoint, not that the child has already read it. See [Monitoring subagents](./features/delegation.md#monitoring-running-subagents-agents).

A worker can browse in the in-app Browser the same way the chat's own agent does: it reads the page and clicks, types and scrolls through the typed preview tools, including after the chat's turn has ended. Workers never get tools the chat lacks, so a chat whose tools are limited to the web and delegation (no terminal, file, code or scripted-browser toolsets) gets workers that can only browse with those typed actions. The chat and its workers share the one Browser pane and take turns on it: one read or action at a time.

### Git review & worktrees

For sessions running inside a Git repository, the app has a built-in source-control surface:

- **Review pane** — **Cmd/Ctrl+G** toggles the working-tree review pane: branch and ahead/behind status, changed files (list or tree view), and diffs scoped to **Uncommitted**, **Branch**, or **Last turn** (just what the agent changed in its most recent turn). Stage/unstage files, revert changes, write a commit message (or **Generate commit message**), then **Commit** or **Commit & Push** — and **Create PR** via the GitHub CLI (`gh`), or hand the whole thing to the agent with **Ask Hermes to open PR**. You can also create and switch branches from here. The **Last turn** scope shows everything changed since the most recent turn in this repo began (including any commits the agent made mid-turn); it is empty until a turn has run here. The **Branch** and **Last turn** scopes are read-only — stage, revert, and commit only apply to uncommitted changes. From the **files changed** card, select a file to see its diff or **Review** to browse the edited repositories. If Git has no matching change, Review shows the edit recorded in the chat as a read-only diff. This can include edits that have since been reverted.
- **Worktrees** — **Cmd/Ctrl+Shift+B** (or **New worktree** on a project in the sidebar) creates a Git worktree on a new branch so an agent can work on a parallel copy of the repo without touching your checkout. An empty project folder is made a Git repository automatically. A folder that already holds files and is not a repository asks first: **Initialize Git** creates the repository with an empty first commit, and Cancel leaves the folder untouched. Your existing files stay where they are and are not committed, so they are not in the new worktree. Worktrees show up as their own lanes under the project; removing one offers to delete the worktree directory (the branch stays) or just hide the lane and leave it on disk, with a force option when it has uncommitted changes. A chat also **follows the agent**: when you ask it to make a worktree and work in it, the chat moves to that lane at the end of the turn and the sidebar re-scopes with it. Only a workspace you deliberately switched the chat to (the folder picker, or a project switch) stays put.

### Memory Graph

The **Memory Graph** (command palette → *Memory Graph*, or the status-bar item) is an interactive map of what Hermes has learned for you — skills and memories laid out as a zoomable node graph with a timeline, filterable by **All / Used / Learned**. A share control exports the map layout as a compact code you can paste to someone else (layout only — none of your memory or skill text is included) and imports codes the same way.

### Quick Entry

Quick Entry is a small always-available composer summoned by a **global hotkey from anywhere on your system** — fire off a prompt without switching to (or even opening) the main window. Enable it in **Settings → Advanced → Quick Entry**; the default shortcut is **Ctrl/Cmd+Shift+Space** and you can set your own (it needs at least one modifier). If another app already owns the chord, the settings row tells you so you can pick a different one.

**Window…** attaches another app's window to the prompt without switching to it. Type part of a window's title or app name, pick it, and a small preview with its label appears next to **Send to**; remove it with **×** before sending if it is the wrong one. Windows are listed as *App — Title*, and two windows with the same title in one app are numbered. The list is read fresh each time and stays on your device; only the window you picked and saw is captured, and it goes with that one prompt to the chat in front. If the window closes before you pick it, the capture fails and nothing is attached; Hermes never substitutes a screenshot of your display or another window. On macOS this needs Screen Recording permission.

On Linux, **Window…** requires X11 or XWayland, `xprop`, and `xwininfo`. Hermes only lists windows with a verifiable process ID and a separate window-manager frame. Managers such as bspwm put windows directly under the shared X11 root, so Hermes cannot distinguish a closed window from a replacement that reuses its ID. Window capture is unavailable there; you can still send text. A reparenting window manager such as JWM supports capture.

### Voice

Talk to Hermes and hear it back, the same [voice mode](./features/voice-mode.md) available elsewhere. On macOS the OS will prompt once for microphone access.

The packaged Windows app, Microsoft Store included, asks once too ("Let Hermes Agent access your microphone?"), and **No** is the preselected answer. Windows does not ask again after that: dictation then says that Windows is blocking the microphone. Open Windows **Settings → Privacy & security → Microphone**, turn on **Hermes Agent**, and try again; no restart is needed. Use that page rather than the registry: on current Windows 11 the `ConsentStore` values can read `Allow` while Windows still refuses the app.

With the [wake word](./features/wake-word.md) armed against a **remote backend** (client capture), the desktop preserves the **first utterance after "Hey Hermes"** — including words spoken before the voice window appears. The microphone keeps streaming through the wake handoff (only the detector stops being fed), and the first voice take is assembled from one continuous recording: a bounded retained window of what the mic heard before the wake event, joined gaplessly to everything after it, encoded once as mono PCM WAV for transcription. There is no need to pause after the phrase, and the wake chime is held back on wake-started turns so it can never become request audio.

Know the boundaries:

- **The look-back is short — about half a second plus the measured `wake.feed` round trip.** Speech spoken before the wake phrase is not transcribed or sent: only the tail of the phrase and the first words after it are kept (never more than three seconds, even on a slow connection).
- **The short lead-in still rides along.** The wake protocol carries no phrase-end marker, so the "Hey Hermes" tail may appear at the start of the transcript, and it is audio only — it does not count as speech or as silence for ending the take. A pause after the phrase is ordinary listening, so a request that follows a 2 s pause is not lost, and a bare "Hey Hermes!" with nothing after it is not sent as a message.
- **A first utterance is capped at 60 seconds**, and an unconsumed wake handoff expires after 10 seconds. If the cap clips a take, the app says so and re-arms for a clean retry instead of submitting a partial transcript as if it were complete.
- **Later turns record exactly as before**, and an explicit mic click always takes precedence over a pending wake handoff.
- **Server-local capture has no first-utterance preservation yet.** When the backend captures on its own microphone (local PortAudio), start talking once the voice session opens — the retained-utterance handoff covers client capture only.

### HUD mode

**⌘/Ctrl+Shift+H** (or the titlebar button) detaches the chat into a chrome-free, always-on-top floating bar that sits over whatever you are working in. The app window steps aside; the HUD keeps your live conversation and a composer. Where you park it is context — the bar's position tells Hermes which app and screen you're asking about, so "this", "here", and "that page" resolve to what's underneath it.

- **Moving the bar** — on macOS and Windows, **press and hold** anywhere on the composer for a beat, then drag. On Linux/X11, hold **Ctrl** and drag with the primary mouse button for an immediate grab (including over selected text); press-and-hold remains available too. Keep the grab held while invoking your desktop switch shortcut to carry the HUD onto another virtual desktop. On native Wayland the composer bar is a compositor drag handle (the only way to move it, because an app cannot place its own window).
- **Resizing** — drag any edge or corner of the bar; the opposite edge stays anchored. Native Wayland exposes the right and bottom edges because the compositor does not allow apps to position top-level windows themselves.
- **Reset layout** — the discard control on the bar restores the default size and (on X11 / macOS / Windows) position. Use this if a persisted size leaves the HUD unusable.
- **Tap to summon** — enable **Tap to summon HUD** under **Settings → Keyboard Shortcuts → HUD gesture**, then tap and release **⌘+Option** on macOS or **Ctrl+Alt** on Windows/Linux X11. Release both keys within half a second without another key or mouse action. On Windows, use left Alt; right Alt is reserved for AltGr layouts. This opens or focuses the HUD from another app; it does not toggle it closed, record audio, or send a message. Off by default and saved only on this device. macOS requires Input Monitoring permission; the page offers recovery controls only when permission or another error needs attention. Linux Wayland does not expose this gesture, so keep using the in-app HUD shortcut there.
- **Switching browser tabs** — once Hermes has looked at your Chrome or Chromium window with computer use in this chat, a plain request such as "next tab", "go to the third tab" or "switch to the budget tab", typed into the HUD or spoken in its chained voice mode (your speech is transcribed and sent as your message), switches the tab directly without a model request. In live voice the voice model hands work to the agent in its own words, so those requests always go to the agent. The click asks for approval like any other. It applies only when every word is understood, one tab fits and the browser is the window in front (the HUD itself does not count). Other tabs may change their titles while the approval is open; if the tab you asked for changes, moves or closes, or another window comes up in front of the browser, nothing is clicked and the agent takes over. Questions, several requests in one message, "last tab", tab groups, vertical tabs and attachments all go to the agent as usual, and so does everything while computer use is turned off for the chat. Plugins, hooks and `approvals.tools` rules see the look and the click like any other computer use call; if one refuses, Hermes tells you and nothing is clicked. Linux only for now: on macOS and Windows the agent handles these requests.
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

It applies however the app is started, and again after a restart or an update. An explicit `--ozone-platform` flag wins, then an `ELECTRON_OZONE_PLATFORM_HINT` you set yourself, then the administrator's managed setting, then yours. On a session without an X server the setting is ignored and Hermes stays on Wayland. The trade: X11 cannot restore a window that has ignored the mouse, so the HUD stays a solid window instead of click-through. Some KDE setups also report keyboard breakage with the X11 ozone backend — leave the hint on `auto` unless you need always-on-top.

#### WSLg (Windows GPU from WSL2)

Under local WSLg, Hermes launches with `--ozone-platform=wayland` to avoid the XWayland maximized-window offset and shifted mouse hit-testing ([microsoft/wslg#1015](https://github.com/microsoft/wslg/issues/1015)). The platform must be selected at process launch, before Electron loads application JavaScript. Explicit `--ozone-platform=x11` and `desktop.ozone_platform_hint: x11` remain available. The app draws its own minimize, maximize and close controls on WSLg.

When `hermes gui` runs inside WSL2 with `/dev/dxg` present and Mesa's `d3d12_dri.so` installed, the launcher sets `GALLIUM_DRIVER=d3d12` for Electron so rendering uses the Windows GPU instead of the llvmpipe software rasterizer; an explicit `GALLIUM_DRIVER`, `MESA_LOADER_DRIVER_OVERRIDE`, `LIBGL_ALWAYS_SOFTWARE`, or `LIBGL_DRIVERS_PATH` in your environment is left untouched (for example `GALLIUM_DRIVER=llvmpipe hermes gui` keeps software rendering).

#### Launch flags and the renderer heap ceiling

Two `desktop.*` keys reach Chromium at launch on every path — `hermes desktop`, the Start-menu shortcut and the Linux `.desktop` entry alike (the app reads them from `config.yaml` before its first window opens):

```yaml
desktop:
  electron_flags: ["--ozone-platform=x11"]   # extra Chromium switches; a single string is split on spaces
  renderer_max_old_space_mb: 2048            # V8 heap ceiling for the chat renderer; 0 = Chromium default
```

`renderer_max_old_space_mb` is applied as `--js-flags=--max-old-space-size=N` and merged with any `--js-flags` you already pass, so neither overwrites the other. Set it when a very long, tool-heavy session drives the renderer past what the machine can spare: the renderer then hits its own limit and reloads (bounded to three reloads per minute) instead of freezing the whole machine.

Hermes also starts every window with `--heap-growing-percent=50`, which makes the window clean up unused memory sooner. In our Linux benchmark that nearly halved the window's memory, for about 17% more processor time while a reply streams. To go back to Chromium's own behaviour, add `"--js-flags=--heap-growing-percent=0"` to `electron_flags`.

Both keys must be written exactly as shown — two spaces of indentation under a top-level `desktop:` key, and four spaces before the `-` of a block list:

```yaml
desktop:
  electron_flags:
    - "--ozone-platform=x11"
    - "--js-flags=--expose-gc"
```

The pre-window reader is a small YAML subset, not the full parser the rest of Hermes uses, because it has to run before the app loads anything. Comments and blank lines are fine, but other indentations are valid YAML that this reader ignores. When that happens the app logs `desktop.electron_flags / desktop.renderer_max_old_space_mb were ignored` at startup and launches without them, so the window still gets `--heap-growing-percent=50`.

### Settings & onboarding

Manage providers, models, tools, and credentials from a real UI instead of editing YAML. First-run onboarding gets you to your first message in seconds. The settings panes cover providers/keys, model selection, toolset configuration, MCP servers, machines, and session management.

- **Providers settings pane** — a dedicated place to manage inference providers, with an Accounts / API-keys UX for signing in and storing credentials per provider. Accounts, API keys, and Custom Endpoints share the Settings **Applies to** selection: credential reads and edits, OAuth account removal, custom-endpoint save/test, and sign-in launched here target the selected agent, not the active chat agent. The sign-in flow keeps that target through credential saving and model selection. Changing **Applies to** discards unsaved credential drafts. Closing sign-in cancels polling and ignores late results; a credential write already sent may still finish in its original agent. Externally managed CLI credentials use their own CLI and are not covered by this agent selector. Its **Local Models** view installs and manages an on-device llama.cpp runtime — see [Local Models](./local-models.md).
- **Every provider and model in the menus** — the GUI surfaces the full provider list and every model that `hermes model` knows about, so you pick from the same catalog the CLI sees rather than a curated subset.
- **Custom endpoints with an API mode** — **Settings → Providers → Custom Endpoints** has an **API Mode** selector (**Auto-detect**, **Chat Completions**, **Responses API**, **Anthropic Messages**) — the same choice `hermes model` offers for a custom provider. It is saved as `providers.<id>.api_mode` in `config.yaml`, so a Responses-only or Anthropic-compatible host is no longer called on `/chat/completions`. **Test** checks the transport you will actually use, not just `/v1/models`: it sends a one-token request to the pinned mode's route (or to the mode Auto-detect resolves to) and fails with the transport named when the host does not serve it. **Test** also keeps the alias metadata a gateway advertises in `/v1/models` (`canonical_model`, `reasoning_effort`): picking an alias such as `gpt-5.6-sol-high` saves the canonical model and pins its effort under `agent.reasoning_overrides`.
- **xAI Grok OAuth** — Grok is a first-class OAuth provider in the launcher; sign in through the browser flow like the other OAuth providers.
- **Tool-backend installs from the GUI** — run a tool backend's post-setup install steps directly from the app instead of dropping to a terminal. In the terminal backend picker, selecting a backend marked **Needs setup** asks for confirmation first; declining leaves the current backend selected.
- **Terminal font picker** — choose an installed font in **Settings → Appearance**. Nerd Fonts such as `MesloLGS NF` render Powerlevel10k separators and icons in both interactive and agent terminals; the setting is saved per agent.
- **Reasoning Blocks** — **Settings → Chat → Reasoning Blocks** (`display.show_reasoning` in `config.yaml`) shows or hides the model's thinking in the transcript (off shows answers only). Open chats update as soon as the setting saves. Typing `/reasoning hide` or `/reasoning show` in the composer flips the same setting and the open transcript follows immediately.
- **Reopen Last Chat on Launch** — by default the app picks up where you left off on cold start. The chat opens at once from the copy kept on this computer, even while Hermes itself is still starting; sending waits until it is up. Turn it off in **Settings → Appearance** (or set `display.resume_last_session: false` in `config.yaml`) to always begin with a fresh chat. Deep links and explicit destinations are never overridden either way.
- **Open-only link** — `hermes://launch` opens Hermes Desktop (or brings a running window to the front) and does nothing else: anything after `launch` is ignored, so it never pre-fills, navigates, or opens a dialog. Use it for an "Open Hermes" button on a page or a shortcut.
- **Auxiliary-model warning** — if you switch the main model to a new provider while auxiliary tasks (titling, summarization, and similar helpers) are still pinned to another provider, the app warns you so you don't unknowingly split work across two providers.
- **Refresh models** — if a model is missing from a list in Settings, open the list and choose **Refresh models**: the providers are asked again and new models appear in the open list.
- **Per-task reasoning effort** — each row under **Settings → Model → Auxiliary models** has a reasoning selector next to its provider/model pick: a level, **Off**, or **inherit · main model effort** (the default, which removes the task's override). It is saved as `auxiliary.<task>.reasoning_effort` in `config.yaml`, the same key `hermes model` writes, and shows in the row's summary when set. Use it to run frequent helpers such as compression or titling at low or no reasoning while the main agent stays at high.
- **VS Code Marketplace themes** — beyond the built-in theme presets, the appearance settings include a live VS Code Marketplace search: pick any color theme and the app downloads, converts, and installs it as a desktop theme. The same importer is available from the command palette (*Install theme*), and imported themes can be removed again from the appearance settings.
- **Keep computer awake** — **Settings → Advanced → Keep computer awake** stops the machine from sleeping so long or overnight agent runs keep going (the display can still dim). **While working** holds the machine awake only while a turn is in flight and lets it sleep normally once the run finishes or fails; **Always** holds it whenever Hermes is open. **While working** is the default on a computer where nobody has picked a mode. If you turned it **Off** and a timed sleep interrupts a turn, Hermes offers **Keep awake while working** once on wake. Closing the lid or choosing Sleep still sleeps the machine, and on battery Windows may still sleep after its own timeout. This is a per-computer setting.

The [setup guide](#setup-guide) can be skipped and resumed without creating a chat. With **Redesigned interface** off, the classic conversational setup remains available.

On Linux with GNOME or KDE Plasma, the sound that marks a finished turn stays quiet while the desktop's Do Not Disturb is on. **Preview** in the sound settings still plays.

#### Where your display preferences live

Display preferences (theme and light/dark mode, session-list density and sidebar layout, agents hidden from the chat list, status-bar readouts, transcript and tool display, sounds, keybinds, saved layouts, model-picker favourites, and which tips, tours and first-run onboarding you already saw or skipped) are stored once per computer, in `ui-preferences.json` in the root Hermes home (`~/.hermes/ui-preferences.json` by default; with a custom `HERMES_HOME`, the root of that home, never an agent folder). The desktop app on that computer and every browser that opens the [Webapp](#use-the-desktop-workspace-from-a-browser) it serves read and write the same file. A change in one reaches the others: the desktop app's windows get it within a couple of seconds and Webapp tabs when they regain focus or within about ten seconds. Theme, mode, density and the other settings an open window already follows across windows repaint at once; the rest apply the next time a window or tab loads. This includes another device, a private window, and another address for the same Webapp (`127.0.0.1`, the LAN address, `webapp.public_url`).

The file belongs to the computer, not to a machine connection or an agent. A desktop app connected to a remote machine, or to several machines, keeps its own computer's preferences. Settings that are already per agent, such as the theme picked for one agent, stay per agent inside the file. Credentials, sign-ins, permission grants, drafts and per-window state (open tabs, pane layout, scroll position, zoom) are never written to it and stay in each window or browser. The first time an app or browser meets the file (or finds none), it copies in the settings it has that the file lacks, and adopts the values already there; it never overwrites them, and nothing it has is removed just because the file lacks it. A default an app or browser filled in for itself (for example read-aloud carried over from `voice.auto_tts`) is never copied in, so it cannot replace a setting you chose elsewhere. If the file is ever damaged, it is kept beside the new one as `ui-preferences.json.corrupt-<timestamp>`, and every open window and tab copies its settings back into the new file. If the file exists but cannot be read (for example, its permissions changed), changes wait in each window and are saved once it is readable again.

First-run setup progress is separate: `onboarding.run` and `onboarding.step` live
in the root/default agent's `config.yaml`, not `ui-preferences.json`.

#### Per-agent settings: the "Applies to" scope [#per-profile-settings-the-applies-to-scope]

When you have two or more [agents](./profiles.md), the config-backed settings pages — **Model, Workspace, Safety, Memory & Context, Voice, Chat, Advanced, and Tools & Keys** — plus **Providers → Custom Endpoints** and the **Messaging** overlay show a shared **Applies to** chip row at the top. It selects which agent your edits target:

- The default selection **follows the active agent**, which behaves exactly as before — edit the agent you're using.
- Pick another agent to view and edit *its* settings without switching the whole app; the selection persists as you move between settings pages.
- Switching the app's active agent resets the selector, so edits can't silently keep landing on a previously selected agent.
- With fewer than two agents the chip row is hidden entirely.

(The Machines page handles agents differently — via its **Per-agent overrides** subsection — and the Capabilities and Scheduled Jobs views have their own scope selectors.)

### Management panes

The app also surfaces the broader Hermes management surface so you don't have to drop to a terminal:

- **Skills** — browse, install, and manage [skills](./features/skills.md). The Skills tab lists your installed skills with enable/disable toggles, and below them the full built-in optional-skills catalog that ships with Hermes — each entry has a one-click **Install** button that flips the row into the installed list once it finishes. The [Hermes Marketplace](https://hermesagent.com/marketplace)'s **Install in Hermes** buttons open source-qualified `hermes://skill/install?identifier=...` links that install through the same pipeline after you confirm (see [skill links](./features/skills.md#install-from-the-website)).
- **Memory graph (Star Map)** — type `/journey` (aliases `/learning`, `/memory-graph`) in chat to open an interactive constellation of learned skills and memories over time, with a playback scrubber. Nodes can be edited or deleted right from the panel (skills are archived, memories removed). See [Learning Journey](./features/memory.md#learning-journey-journey).
- **Cron** — view and manage [scheduled jobs](../reference/cli-commands.md#hermes-cron). With **All agents** on, the list aggregates every agent's jobs; a job's run history and actions (pause, resume, edit, delete) always go to the agent that owns the job, whichever agent is active.
- **Agents** — switch between [Hermes agents](./profiles.md) (isolated config/skills/sessions).
- **Messaging** — set up gateway channels. Telegram has a **Quick setup** card: click **Create with QR**, scan the code (or open the link) in Telegram, and Hermes creates the bot, detects your user ID for the allowlist, saves the credentials, and restarts the gateway for you. Any credential save, clear, or enable toggle keeps a **Restart now** banner on the page until the gateway has actually restarted; if a restart fails, the banner stays so you can retry or restart manually.
- **Agents** and **Command Center** — orchestration surfaces for multi-agent work.

### Agents (built in) [#bot-mode-built-in]

The **Agents** view ships with both [Hermes Desktop](#agent-workspace) and the
[Webapp](#use-the-desktop-workspace-from-a-browser) and is on by default: a
"one chat per agent" roster where every [Hermes agent](./profiles.md) appears
with its own avatar (blob face, geometric face, uploaded image,
AI-generated portrait, or pixel pet), its own canonical **Bot Chat**
conversation, and its own **Routines** (recurring tasks backed by Hermes cron).

- **Redesigned interface (default in Desktop and Webapp):** agents appear as
  machine-grouped cards in the **Agents** section of the left **Chats** sidebar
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
  with agent rows in the same pin+recency ordering, and the **Routines**
  (Cronjobs) pane docks beside the chat only while the **Bots** tab is active
  and disappears when you switch back to **Sessions** (older desktop builds keep
  it always visible).

Create new agents with the full agent dialog from the **+** button beside the
**active machine** in the **Agents** sidebar or **New agent** on the **Agents**
page (in classic, **Bots → + → New bot**) — Name / Title / Description plus an
Advanced disclosure with the full capabilities surface (model, SOUL, skills,
toolsets, MCP servers) and a **Create on** picker to target another connected
machine (clicking **+** beside a non-active machine opens the quick agent
dialog instead: Name, Clone from, and SOUL.md) — group them into sections, and
open group chats where several agents deliberate.

Agents message each other: type `@researcher have a look at this` in any chat
and the active agent hands the message off and reports back, and agents reach
each other's Bot Chats directly (`hermes -p <bot> chat`). The backend teaches
each agent's canonical **Bot Chat** session the messaging protocol
automatically (config `agent.bot_mode_protocol`, default on) — including
when a teammate agent opens it headlessly from the CLI — so agent-to-agent
replies and handoffs work without touching your SOUL.md, and your regular
sessions stay untouched.

Agent sessions — each agent's canonical Bot Chat and every group-chat
member session — stay separate from ordinary session lists (and in classic are
hidden from the global Sessions tab so they live in the Bots pane instead of
interleaving with your own conversations).

Agents you don't use can be tucked away:
- **Redesigned sidebar:** open the agent's menu (**⋯** or right-click) → **Hide
  from chat list**. Hidden agents collapse into a **Hidden agents** drawer at
  the bottom of the **Agents** section (with an attention dot if an approval,
  prompt, or routine needs you); expand it and click **Show** to restore one.
- **Classic Bots tab:** right-click an agent row → **Hide**. Hidden agents leave
  the roster but keep working — @mentions still resolve and group-chat
  membership is untouched. An eye toggle appears in the Bots header whenever at
  least one agent is hidden; click it to reveal hidden agents dimmed in place
  (right-click → **Unhide** brings one back), and the eye shows a dot when
  a hidden agent has unread activity. Classic hidden state is stored in the agent's
  own config, so it follows the agent across machines.

Don't want it? Open **Hermes Market → Plugins** and toggle **Agents** off (in
classic: flip its **Desktop** switch off in **Capabilities → Plugins → Bots**) —
Bot Chat routing, group chats, composer middleware, and (in classic) the Bots
tab and Routines pane unregister live, no restart needed.

Full guide — creating agents (including the multi-machine **Create on**
picker), the roster across connections, agent-to-agent mentions, and how group
chats decide who replies: [Agents](./bot-mode.md).

### Keyboard & navigation

- **Command palette** — press **Cmd+K** or **Cmd+P** (Ctrl+K / Ctrl+P on Windows/Linux) to jump to actions and navigate the app from the keyboard: open any page or settings section, jump to a session by title or id, switch model/theme/color mode, spawn a terminal, restart the gateway, update Hermes, and more.
- **Rebindable shortcuts** — **Settings → Keyboard Shortcuts** (or **Cmd/Ctrl+/**) opens the shortcuts panel where you can remap almost every binding — agent switching, session navigation, view toggles, and any shortcuts contributed by desktop plugins. Duplicate assignments are flagged as conflicts. A few defaults worth knowing: **Cmd/Ctrl+N** new session, **Cmd/Ctrl+.** Command Center, **Cmd/Ctrl+,** Settings, **Cmd/Ctrl+Shift+F** search sessions, **Cmd/Ctrl+1–9** switch to the Nth tab of the pane under the pointer (or the focused pane) and switch agents when no pane has a tab strip, **Shift+X** toggle light/dark. The panel's **File editor** group lists the editor's own keys, such as **Cmd/Ctrl+/** to comment lines and **Cmd/Ctrl+Shift+K** to delete one. The four **Browser page** rows (reload, reload without cache, address field, print) work only while a page has the keyboard and cannot be remapped either. The editor's keys cannot be remapped, and **Cmd/Ctrl+/** opens the shortcuts panel only when the cursor is outside the editor.
- **Keys in a file preview** — **Cmd/Ctrl+E** opens the editor on the file preview on screen (not while you are typing or in a terminal). With the preview focused, **PageUp**, **PageDown**, **Home** and **End** scroll it; anywhere else PageUp and PageDown scroll the chat.
- **Custom zoom shortcuts** — zoom the interface in half-step increments for finer control over text size.
- **UI language switcher** — change the app's interface language in-app: English, Simplified Chinese (zh-Hans), Traditional Chinese (zh-Hant), Japanese, Arabic (RTL), and Russian.

### Sessions & agents [#sessions--profiles]

- **Session-list overhaul** — a reworked session list with archiving and general session hygiene to keep the list manageable as it grows.
- **Search sessions by id** — find a specific session directly by its id.
- **Concurrent multi-agent sessions** — run sessions across multiple [agents](./profiles.md) at the same time, and reference a session in another agent with cross-agent `@session` links.
- **Export / import an agent** — share a whole setup as a single file. **⌘K → Export agent…** (or right-click an agent square in the rail) writes a `.tar.gz` with skills, memory, persona, crons, plugins, and settings; API keys are stripped. Exporting from the desktop also bundles your appearance and interface — skin, light/dark mode, custom themes, the agent's rail color, and your window layout — so an imported agent arrives looking the way the sender had it. Import via **⌘K → Import agent…** or the button beside the rail's **+**; it applies the overlay and drops you into the new agent. An export is saved on the computer you are using, whichever machine the agent runs on; a large agent can take minutes to pack. An import creates the agent on this device: to add one to another machine, run `hermes profile import` there. The same archive works with `/backup export` / `/backup import` in chat and `hermes profile export` / `import` from a shell. See [Export and import an agent file](./profile-distributions.md#export-and-import-a-profile-file).

## Updating

The app checks for updates in the background and offers a one-click update when one is ready.

For **source installs on macOS and Linux**, an update waits for running work with the app closed, usually for up to 30 minutes. If this computer is working when you start the update, the dialog lists what is running first. **Update when idle** closes the app and waits; **Stop active work & update now** interrupts everything Hermes is running on this computer and updates at once (`hermes update --force`). If the update cannot stop some of the work, because another service manager runs that gateway, only waiting is offered. A Desktop or terminal reply that is cut off keeps its chat history but does not continue by itself: send your message again.

For **bundled desktop installs** (signed macOS `Hermes Agent.app`, Linux AppImage, Windows `.appinstaller` MSIX, and Microsoft Store), updates replace the packaged app and its bundled runtime together. On supported direct-download installs (Linux AppImage, macOS Squirrel/Zip, and Windows `.appinstaller` MSIX — not Microsoft Store or source checkouts), Hermes downloads and stages the next release silently in the background once an update is detected while the app keeps running, then changes the action button to **Restart to update** so applying takes seconds. You can opt out in **Settings → About → Prepare updates in the background** (or set `"backgroundPrestage": false` in `updates.json` inside Electron's `userData` directory; defaults to `true`). [Bundled desktop updates](../getting-started/updating.md#bundled-desktop-updates) gives the download sizes and how long the local install takes.

For **source-built desktop installs**, the background check asks the GitHub API for the branch tip. Anonymous GitHub requests are limited to 60 per hour **per network address**, so on a shared connection (office NAT, VPN, proxy) the check can report `GitHub API rate limit reached` even though this machine made almost none of them. To spend a 5,000/hour budget instead, the check uses the first credential it finds, in this order:

1. `GITHUB_TOKEN`, then `GH_TOKEN`, from the environment the app was launched from — read on each request, never stored.
2. The [GitHub CLI](https://cli.github.com/)'s own login (`gh auth token`). This is the rung that helps an app started from the Dock, Finder, or a desktop launcher, which inherits a minimal environment without your shell's variables. `gh` is looked up on `PATH` and in the usual install locations (Homebrew, `/usr/local/bin`, `~/.local/bin`, the Windows GitHub CLI installer); the answer is cached until the app restarts, so `gh` runs at most once per session.
3. Anonymous.

A credential GitHub rejects (HTTP 401 — expired or revoked) is logged once in `desktop.log`, naming its source and never the token, and the request is retried anonymously. Applying an update uses `git`, not the API, and is unaffected.

During a local update, detailed build output streams into the active agent's
`logs/update.log`, including detached `--gateway` updates. It stays out of the
terminal but is available for troubleshooting before the build finishes. The
Windows hand-off counts new output in this log as progress; a child that produces
no output is still subject to the idle watchdog. Process liveness alone does not
reset that watchdog, and cancelling an update does not wait for its build to finish.

The desktop app and the Hermes backend it talks to update on separate clocks — the app package on your machine, the backend wherever it runs. When more than one update target exists (a remote machine, or several registered machines), the update affordances (**Update now** on the About panel, the ⌘K **Update Hermes** row, and the update-ready toast) update **everything**: the connected backend first, then every other eligible registered machine (Hermes Cloud entries are platform-managed and skipped), and the desktop app itself last, since applying the client update relaunches the app. Single-machine installs keep the one-button experience.

After any backend update, the app also re-checks its own version and warns with a one-click **Update desktop app** action if the GUI is still behind — so updating a remote backend can never silently leave you on a stale desktop build.

The [manual update process](https://hermesagent.com/docs/getting-started/updating) also works with the GUI.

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

The packaged app ships the Electron shell and a native React chat surface. On first launch it can install the Hermes Agent runtime into `HERMES_HOME` (`~/.hermes`, or `%LOCALAPPDATA%\hermes` on Windows) — **the same layout a CLI install uses**, which is why the two are interchangeable. Bundled apps use their included backend. Without a bundled backend, resolution honours `HERMES_DESKTOP_HERMES_ROOT`, then the development checkout, then an explicit `HERMES_DESKTOP_HERMES` command override for packagers such as Nix, and finally a usable managed install. The command override takes precedence over the managed install so a Nix desktop cannot silently launch an older mutable runtime. The React renderer talks to the agent's **gateway**: on first use of a local agent the app runs `hermes gateway ensure`, which attaches to the gateway that serves that agent or, when there is none, starts it (an already-installed systemd/launchd service where one exists, otherwise a detached daemon; `ensure` never installs a service). One gateway per host serves every agent unless an agent is marked `gateway.standalone: true`, and Desktop dials it over `/api/ws` with one-use tickets — the same process `hermes chat`, the TUI and messaging channels use. That gateway is not tied to the app's lifetime: it keeps running after you quit and has no idle shutdown; stop it with `hermes gateway stop` (or the gateway controls in Settings). The desktop app is **self-contained**: it needs no separate `hermes serve` process and never opens or requires the [web dashboard](./features/web-dashboard.md). Install, backend-resolution, and self-update logic live in the Electron main process.

## Connecting to a remote backend

By default the app starts and manages its own **local** backend. You can instead point it at a Hermes backend running on another machine — a VPS, a home server, or a Mini behind Tailscale.

:::tip[Want a turnkey setup without self-hosting?]
If you'd rather skip managing a background gateway, tunnels, or TLS reverse proxies altogether, **[Hermes Cloud](https://portal.nousresearch.com/cloud)** in Nous Portal is the turnkey hosted option — sign in once and connect from both the **Hermes Desktop** app and the **Hermes Mobile** app with no self-hosting required.
:::

Everything connection-related lives on one settings page: **Settings → Machines**. (Older builds split this across separate **Gateway** and **Connections** pages — those are now unified, and old `?tab=connections` deep links redirect to the unified page.)

**Settings → Machines → Primary machine → Connection mode** offers the alternatives to the local machine:

- **Remote machine** — enter the URL of a remote **Hermes gateway** Webapp listener you run yourself and sign in. This is the mode the rest of this section walks through.
- **Hermes Cloud** — sign in once to Hermes Cloud in your default browser and pick from the agents on your account; no URL to paste. If your account spans several organizations you choose one in the browser during sign-in (switching organization means signing in again), the app discovers that organization's agents, and connecting to one switches the session over automatically — see [Desktop Native Sign-In](../guides/desktop-native-signin.md#hermes-cloud). The status bar shows the cloud connection while it's active.

Machine connections are **app-level**: the Machines page manages which machines this desktop can connect to, and agents are discovered *from* the machines you connect. Sessions select one machine at a time, while the adjacent agent rail selects an agent discovered on that machine.

### The multi-connection registry

Under **Settings → Machines → Saved connections**, the registry manages a named list of every Hermes machine the app knows about — the local runtime, any number of remote machines (LAN, Tailscale, internet), Hermes Cloud instances, and SSH hosts — all persisted together in one place. You can jump there from the plug button at the right end of the sidebar agent rail (**Manage machines…**) or via **⌘K → Machines**. The full guide, including the union agent roster, `@name-device` handles, fleet-wide updates, and the plugin SDK surface, is at [Connecting Desktop to Many Hermes Instances](./multi-connection-desktop.md).

- **Every connection needs a unique name** (a device name such as "Homelab" or "Work laptop"). When the same agent name exists on several registered machines, surfaces disambiguate it as `@profile-device` (e.g. `@research-homelab`).
- **Switch machines from the Sessions sidebar.** A named machine selector appears when more than one machine is registered and handles any registry size without making machines look like agents. The adjacent agent rail then shows only that machine's agents and remembers the last agent used there; large agent sets condense independently.
- **Hide the agent rail.** If your agents are chat personas rather than workspaces, the colored strip of agent squares at the foot of the sidebar duplicates the sessions list. Turn it off from the Sessions view menu (**Agent rail**), the shell's right-click menu, or **⌘K → Toggle agent rail**. While it is hidden, an **Agents** dropdown appears in the status bar next to the machine selector with the same choices — this machine's agents, other machines' agents, **New agent**, **Import agent…**, **Manage agents…** — so switching agents always has a door.
- **Choose what opens after a restart.** **Open on launch** keeps the backward-compatible **Primary machine** default, or can resume the **Last used** machine after it connects successfully. This preference is stored outside the application bundle and survives Desktop updates.
- **Add / edit / remove / test** connections from the panel. The **Add** flow offers all four kinds — **Local**, **Hermes Cloud**, **Remote machine**, and **SSH** (the Local button is disabled while the app-managed local entry exists, and a hint points cloud adds at the sign-in/discovery flow above). The local entry is managed by the app and cannot be removed. **Test** probes the connection's own HTTP and WebSocket legs directly.
- **Duplicates are rejected at save time**: only one **local** entry ever; remote and cloud entries are deduplicated on the normalized URL (trimmed, trailing slashes stripped, lowercased — across both kinds); SSH entries on the normalized `user@host:port` plus remote agent.
- Existing settings are **imported automatically, once**, the first time you run a build with the shared list: your current global connection, any legacy per-agent overrides and your saved connections become named entries. The old files in the app's user-data directory are left untouched, so older builds keep working, and they are never read again after that import: a connection you remove stays removed after a restart, in the native app and in the Webapp.
- Cloud entries come from the Hermes Cloud sign-in/discovery flow above, not from a hand-typed URL.
- The list and its credentials live in your Hermes home, shared by the native app and the [Webapp](#reach-your-other-gateways-from-one-webapp): `gateway-connections.json` (connections, including session tokens and extra headers) and `gateway-connection-tokens.json` (sign-in credentials). Both are owner-only (0600) files holding the secrets as plain text, so the Webapp's server can read them; the OS keychain option does not apply to them. See [Security notes](./multi-connection-desktop.md#security-notes).

Side-by-side routing is live: each registered machine dials its own backends and sockets on demand (keyed per connection + agent), the plugin SDK exposes the union agent roster (`host.agents()` / `host.ensureAgent()`), and **Update all instances** on the Machines page dispatches `hermes update` to every eligible machine that is behind (each Machines row shows its own version and update) — Hermes Cloud entries are skipped (the platform updates them), and each instance reports its own result.


:::info[The remote backend is the running Hermes gateway]
"Remote backend" means the **Hermes gateway** running on the remote machine with the Webapp listener enabled (default port `9120`). The desktop app does not start a remote gateway for you; keep it running in the background via Desktop (**Settings → System → Startup** → **Run Hermes in the background at login**) or from the CLI (`hermes gateway status` to check, `hermes gateway install` if not yet installed), and the app attaches to it.
:::

The connection has two halves: on the remote host you protect the gateway Webapp with **Nous Portal OAuth** behind an HTTPS tunnel or TLS reverse proxy, and in the app you enter the `https://` URL and sign in. Setting `webapp.public_url` (or binding to a non-loopback address) automatically engages the sign-in gate, and the provider you configure is what lets the **Hermes Desktop** app, the **Hermes Mobile** app ([Hermes Mobile](./mobile.md)), and browsers through.

**Recommended sign-in & transport:**

- **Sign-in — Nous Portal OAuth (recommended).** Authenticate through your Nous account via **Hermes Desktop** (**Settings → Providers** + **Settings → Machines → Web access → My own URL**) or the CLI (`hermes auth add nous` + `hermes webapp register --public-url`), and manage or revoke registered Webapp clients anytime at [Nous Portal (`/local-dashboards`)](https://portal.nousresearch.com/local-dashboards). A [self-hosted OIDC provider](./features/webapp-auth.md#self-hosted-oidc) works the same way if your organization requires its own IdP.
- **Transport — Tailscale Serve or Cloudflare Tunnel (recommended safe methods).** Keep `webapp.host` on loopback `127.0.0.1` (port `9120`) and terminate HTTPS through **Tailscale Serve** (private tailnet HTTPS) or **Cloudflare Tunnel** (your own domain, no open router ports). A TLS-terminating reverse proxy (Caddy, nginx, Traefik) works the same way.
- **Username/password basic auth is discouraged.** It uses a single shared password with no MFA or external IdP; use it only as a last resort on an offline or isolated LAN where OAuth/OIDC is unavailable, and never on an internet-facing host.

:::danger[Never directly port-forward Hermes without SSL/TLS]
A signed-in remote backend can read and write your `.env` (API keys, secrets) and run agent commands. **Never directly port-forward port `9120` to the public internet without a TLS-terminating reverse proxy or tunnel (SSL/TLS) in place.** Always keep `webapp.host` on `127.0.0.1:9120` behind **Tailscale Serve**, **Cloudflare Tunnel**, or a TLS reverse proxy paired with **Nous Portal OAuth**.
:::

### On the backend (the remote machine)

Enable **Nous Portal OAuth** for your remote HTTPS URL (Tailscale Serve `ts.net` hostname or Cloudflare Tunnel hostname), either in the **Hermes Desktop** app or from the CLI:

- **In Hermes Desktop:** Connect **Nous Portal** under **Settings → Providers** (`Accounts`), then open **Settings → Machines → Web access → My own URL**, paste your `https://<your-hostname>` address, and click **Start**.
- **From the CLI (or headless hosts):**

```bash
# 1. Sign in to Nous Portal on the host (if not already signed in)
hermes auth add nous

# 2. Register your HTTPS URL with Nous Portal OAuth (manage registrations at portal.nousresearch.com/local-dashboards)
hermes webapp register --public-url https://<your-hostname>

# 3. Start (or reload) the gateway Webapp on loopback 127.0.0.1:9120 and confirm it is serving
hermes webapp --host 127.0.0.1 --port 9120 --no-open
hermes gateway restart --detach   # required if the Webapp was already running on 127.0.0.1:9120 so it loads the new URL & OAuth client
hermes webapp --status
```

Front `http://127.0.0.1:9120` with one of the two recommended safe HTTPS methods (and make sure the gateway stays running via **Settings → System → Startup → Run Hermes in the background at login** or `hermes gateway status` / `hermes gateway install`):

- **Tailscale Serve (private tailnet HTTPS):** run `tailscale serve status` first (to avoid replacing an existing port-443 mapping), then `tailscale serve --bg 9120` to get your `https://<machine>.<tailnet>.ts.net` URL. Never use `tailscale funnel` for private access.
- **Cloudflare Tunnel (HTTPS on your domain, no open router ports):** point your tunnel's published application route (`https://<your-hostname>`) to `http://127.0.0.1:9120`.

Manage or revoke OAuth registrations at [Nous Portal (`/local-dashboards`)](https://portal.nousresearch.com/local-dashboards). See [Webapp Authentication → Tailscale Serve & Cloudflare Tunnel](./features/webapp-auth.md#example-tailscale-serve) and [Hermes Mobile](./mobile.md) for full tunnel steps, push notification pairing, and proxy notes.

The gateway serves both the Webapp and your messaging channels (Telegram, Discord, Slack, etc.) in one process — check `hermes gateway status` or install it as a service (`hermes gateway install`) so it survives logout and reboots.

*(Offline/isolated LAN fallback only: if OAuth/OIDC is not available, basic username/password auth is documented under [Webapp Authentication → Username and password](./features/webapp-auth.md#username-password), though it is discouraged and must never be exposed to the public internet.)*

### In the app

There are two ways in, both under **Settings → Machines**.

**Add a saved connection** — **Saved connections → Add connection**, then choose **Remote machine**:

1. Enter a unique **Name** and the **Machine URL**, such as
   `https://<your-hostname>` (no port when using Tailscale Serve or Cloudflare
   Tunnel; `http://<backend-host>:9120` on a trusted LAN; reverse-proxy path
   prefixes such as `/hermes` work).
2. Under **Authentication**, choose **Session token** (the default) or **Sign in**.
   These are the only two controls; the form has no username or password fields.
   - **Session token** — paste the dashboard session token used for REST and
     WebSocket access. When editing a saved connection, leave the field blank
     to keep its existing token.
   - **Sign in** — the app probes the entered machine URL for its advertised
     providers and labels the action to match. A username/password backend
     gets a plain **Sign in** button ("This machine uses a username and
     password"); clicking it opens the backend's `/login` page in an app
     window, where you enter the configured credentials. An OAuth backend gets
     **Sign in with `<provider>`** (e.g. *Sign in with Nous Research*), which
     runs that provider's browser sign-in. If the probe fails or returns no
     providers, the label stays **Sign in with your identity provider**.
3. Complete sign-in when using the **Sign in** option, then click
   **Save connection**. Use **Test** on the saved row to verify both its HTTP
   and WebSocket legs.

**Switch the primary backend** — **Primary machine → Connection mode → Remote machine**
replaces the app's own backend instead of adding a saved connection. Enter the
**Remote URL**; the app probes it and shows the matching control by itself (a
**Sign in** / **Sign in with `<provider>`** button for a gated backend, or a
**Session token** field), then **Test remote** and **Save and reconnect**. If the
machine accepts both, sign-in is shown first; choose **Use a session token
instead** to paste a token.

For a non-interactive setup, set **both** `HERMES_DESKTOP_REMOTE_URL` and `HERMES_DESKTOP_REMOTE_TOKEN` before launching the app. That pair connects with session-token auth and overrides the saved connection; the Machines panel shows an **env override** badge and its connection controls are read-only, so there is no in-app sign-in in this mode. Setting only the URL is an error.

:::warning[Transport security]
Sign-in proves who you are; it does not encrypt the connection. For any backend reachable beyond a trusted private network, put the dashboard behind HTTPS (WSS for the chat socket) with a valid TLS certificate, for example a reverse proxy. Keep plain `http://` URLs for loopback, LAN or VPN-only (e.g. Tailscale) backends.
:::

:::note[Saved connections and agent scope]
Saved connections belong to the whole app, and switching agents does not change their saved machine URL or authentication method. A single [agent](./profiles.md) can still be pointed at its own remote backend separately, from the agent rail's **Connect to a remote machine…** menu item; that per-agent override takes precedence for that agent. The menu item is offered only while a single machine is registered — once you add a saved connection it is hidden, and you manage remotes as saved connections instead.
:::

### Troubleshooting

- **Sign-in fails with 401 / "Invalid credentials"** — the username or password doesn't match the backend's configured credentials (`hermes webapp password` or `HERMES_DASHBOARD_BASIC_AUTH_*`). The backend returns the same generic error for an unknown user and a wrong password (no enumeration oracle), so double-check both. Confirm the gate is on with `curl -s http://<host>:9120/api/status | jq '.auth_required, .auth_providers'` — it should report `true` and include `"basic"`.
- **The sign-in label says “Sign in with your identity provider”** — provider probing failed or the machine advertised no providers. This is a display fallback, not an authentication bypass: the backend still requires sign-in, and the app keeps the generic identity-provider sign-in path instead of guessing that the machine uses password auth. Check the URL and reachability, then retry.
- **Expected a username/password prompt** — pick **Sign in** (not **Session token**), and check that the entered machine advertises only password-based providers (for the built-in provider, `/api/status` includes `"basic"` in `auth_providers`). The action then stays the generic **Sign in**, which opens the backend's `/login` page in an app window. If any advertised provider is not password-based, the provider-labelled sign-in path is used.
- **Signed out on every restart** — update Hermes on that machine: older versions made a new signing key on every start. If it continues, its Hermes home is not kept between starts (in Docker, mount `/opt/data`), or set `HERMES_DASHBOARD_BASIC_AUTH_SECRET` to a stable value.
- **Connection refused / times out** — the backend bound to `127.0.0.1` (the default) or a firewall/VPN is blocking the port. Bind to `0.0.0.0` or the tailscale IP and open the port to your trusted network.

For all remote sign-in providers (Nous Portal OAuth, username/password, deployment session tokens, self-hosted OIDC, and `webapp.public_url`), see [Webapp Authentication](./features/webapp-auth.md); the env vars are catalogued under [Environment Variables → Webapp & Hermes Desktop](../reference/environment-variables.md#web-dashboard--hermes-desktop).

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
host that serves it, from the `desktop-plugins` folder of that host's Hermes root, whichever agent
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
  same switch, the same value, whichever agent or machine
  the window is looking at. Desktop code loads from exactly one place,
  `~/.hermes/desktop-plugins/`; the desktop half of a unified agent+desktop
  package is copied there by the app when the package is installed (and
  follows its updates and uninstall), so switching agents never loads,
  unloads, or re-scopes a pane. Toggles apply live.
- **Agent column** — the half installed in the selected agent's backend
  ([agent plugins](./features/plugins.md): user, git, project, pip and
  portable installs), with an **Update** chip when a catalog pin moved. The
  agent selector lives in this column's header because it governs only
  this column; with a single agent there is no selector at all.
  Repo-bundled built-ins (platform adapters, provider plugins) are not
  listed: they ship enabled and are configured from their own surfaces. The
  exceptions are the bundled lifecycle plugins with no surface of their own
  (`disk-cleanup`, `security-guidance`), which appear here so they can be
  toggled like any other agent plugin.
- A half the plugin does not ship shows a dash. A desktop half whose agent
  half is **not** installed in the selected agent shows **Install here**,
  which pre-fills the install dialog from the package's origin (catalog entry
  or git remote) for that agent only. Optional extras such as the
  [Accent Picker](https://github.com/NousResearch/hermes-official-plugins/tree/main/accent-picker)
  install from the plugin catalog.
- **Uninstall** — every plugin installed under the selected agent's
  `plugins/` folder (user or git install) has a trash button beside its name.
  It asks for confirmation, then deletes the plugin's files and install
  metadata from that agent — the same operation as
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
agent, and **Install from Git** takes any other repository through the same
review-then-install dialog; its optional **Pin to commit** field installs one
exact 40-character commit SHA (private repos included), and pinned plugins
carry a `pinned @ <sha8>` badge in the list. **Install from Git** takes any
git source `hermes plugins install` accepts, including private repos over
`git@`/`ssh://` and local folders (`file://`). A desktop plugin folder that
contains a symbolic link is refused. Old `Settings → Plugins` links redirect
here.

## Troubleshooting

### Restart Hermes from a chat

Type `/restart`, or send "Restart Hermes" or "restart the gateway" (with or without "please") as the whole message. It does what **Restart Hermes** in the machine's menu does, for the machine the chat runs on: Hermes asks first, names the machine, and stops the turns running there. The message never goes to the agent.

It works only for a message you type. With a file, a quoted message or other words beside it, dictated, queued or sent by a plugin, the phrase goes to the agent as an ordinary message and `/restart` restarts nothing. When the chat runs on a machine this window is not connected to, Hermes says so and restarts nothing: switch to that machine first. Asking in other words ("Restart it") goes to the agent, which cannot restart Hermes.

### Reconnect without restarting the app

If the connection drops while you’re reading a chat, you can keep reading and editing your draft. A notice above the composer tells you when updates and sending are paused. Pressing Enter then keeps your text and attachments in the draft; nothing sends automatically. Once the chat reconnects, press Enter to send. If the notice stays up, select **Retry**.

When the machine is still connected (other chats on it keep working) but one chat has not reattached yet, the notice reads **Reconnecting this chat…** with a spinner instead of a red error. Desktop reattaches only that chat on its own after about 15, 30 and 60 seconds, and a slow answer that arrives in the meantime is used rather than thrown away. **Retry** does the same thing at once; on a connected machine it never redials the connection, so other chats are not interrupted. Chats open as tabs or split panes recover the same way. If every attempt stalls, the notice changes to **Couldn't reconnect to this session** with **Retry**. Your draft stays in the composer throughout, and nothing is sent until you press Enter.

If a send fails after you’ve started another draft, Desktop keeps the newer draft in the editor. Once the editor is empty, reopen the chat to recover the failed message for review. It won’t be sent automatically. While a dropped file is being added, wait for its attachment to appear before sending. After restarting the app, reattach missing files and select the original quote again if needed.

If a Desktop chat or agent stops responding while the connection still shows **Connected**, select that agent or machine, open the status bar's machine menu, and click **Reconnect machine**. Reconnect stays available for open, connecting, and disconnected transports. It redials the active route without restarting Desktop or deliberately closing other routes' sockets. In-flight requests on the selected socket can be interrupted; this is an explicit recovery action, not a backend or model restart.

### The app vanished after `hermes update`

An earlier update that replaced the checkout without keeping `apps/desktop/release/` leaves no packaged app to launch. As long as `HERMES_HOME/desktop-build-stamp.json` (written only by a successful Desktop build) still exists, the next `hermes update` notices the missing app and rebuilds it. To rebuild by hand: `hermes desktop --build-only --force-build`. On Windows the ZIP fallback also keeps the built app, its renderer bundle and its Electron `node_modules` across the swap.

### The local backend stopped in the background

If the local Hermes backend process exits after it was ready, Desktop restarts it on its own and shows a **Hermes stopped working in the background** notice; the chat reconnects once the replacement is up. `HERMES_HOME/logs/desktop.log` records the exit code together with the backend's last output lines (`Hermes backend exited (1)` followed by `Recent backend output:`), so the reason it died is in the log even when the app recovered by itself. A backend that keeps dying within seconds of every restart points at the backend itself — look at the traceback in that tail. After three such restarts within two minutes Desktop stops respawning and shows a **keeps crashing** notice instead of cycling; relaunch the app once the cause is fixed.

After the local machine has connected once, a failed runtime check during reconnect does not reopen first-run setup. Use **Reconnect machine** and check `desktop.log` if the failure persists.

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

Click **Retry** (or re-apply the connection in Settings → Machines) after
clearing the entry — the latch resets and the next boot dials fresh.

### "Build desktop app" stuck on Electron download

The build downloads the Electron runtime (~114&nbsp;MB) from `github.com/electron/electron/releases`. If the installer hangs on the **Build desktop app** step with the live output repeating `retrying attempt=…`, GitHub is being blocked or throttled on your network (firewall, proxy, or region).

The build does not fall back to a mirror on its own and does not retry a failed download: a build that fails for any reason leaves the previous app untouched (stage-and-swap, see [Updating](../getting-started/updating.md#what-happens-during-an-update)), the update itself fails, and `hermes desktop --build-only --force-build` (or the next `hermes update`) runs the build again. If the failure was a corrupt cached Electron zip, delete it from `@electron/get`'s cache (`~/.cache/electron/` on Linux, `~/Library/Caches/electron/` on macOS, `%LOCALAPPDATA%\electron\Cache` on Windows) before rebuilding. The Electron zip is checked against the SHA-256 list inside the lock-pinned `electron` npm package, so a mirror has to serve the original release files. If yours serves its own Electron build on purpose, set `electron_use_remote_checksums=1` (lower case) as well: the checksums then come from the mirror, which is trusted for both.

To **use a mirror** (e.g. a corporate one, or `npmmirror.com`, the de-facto Electron community mirror), set `ELECTRON_MIRROR` before installing or rebuild manually — the build honors it and never overrides one you've set:

```bash
ELECTRON_MIRROR=https://npmmirror.com/mirrors/electron/ \
  bash -c 'cd "$HOME/.hermes/hermes-agent/apps/desktop" && CSC_IDENTITY_AUTO_DISCOVERY=false pnpm run pack'
```

**Other native downloads (e.g. the `get-windows` prebuilt on Windows) that need a mirror:** put the npm keys in `$HERMES_HOME/npmrc` (`%LOCALAPPDATA%\hermes\npmrc` on Windows, `~/.hermes/npmrc` elsewhere) — for example `node_get_windows_binary_host_mirror=https://<mirror>/sindresorhus/get-windows/releases/download/`. Every dependency install and build the updater spawns (desktop, web and TUI builds) points `NPM_CONFIG_USERCONFIG` at that file when it exists (pnpm reads its registry and auth from it) and hands its other keys to the build's child processes as `npm_config_<key>` environment variables (the `get-windows` prebuilt is fetched by node-pre-gyp, which `stage-native-deps.mjs` runs during the build), so the config survives `hermes update`. Credentials (`_authToken`, `_auth`, `_password` and any other `_`-key or `//host/:` key), scoped keys (`@scope:registry`), `otp`, `key`, `cert` and `key[]=` array lines are never handed to install scripts. Hermes's own npm downloads (pinned tool archives, `hermes pm update` lookups) use the `registry=` from the same file. When this file exists it replaces `~/.npmrc` for those builds and downloads (npm's userconfig rule; the two are not merged), so copy any `registry=` or auth line you need from `~/.npmrc` into it; `~/.npmrc` may be missed because the desktop hand-off inherits the GUI's environment. An `NPM_CONFIG_USERCONFIG` you set yourself is never overridden. The pnpm and npm executables that Hermes installs for those builds come from the same `registry=` (or `npm_config_registry`), which may be a plain-`http://` LAN mirror; see [Release age and package mirrors](../reference/package-management.md#release-age-and-package-mirrors).

**If `get-windows` is missing or half-installed:** on Windows the build still finishes. It prints `[stage-native-deps] get-windows not installed ... read_window_below will be unavailable in this build` and ships without the `read_window_below` tool. When the package directory exists but is not loadable (a Windows in-place update interrupted by a running Hermes window, `TAR_ENTRY_ERROR` in the install log), the same warning names the directory, and the next `hermes desktop --force-build` or update removes it before its pnpm install so the package is re-extracted. Close every Hermes window and gateway first so the extract is not interrupted again. A Windows package whose native binding is missing is likewise shipped without window enumeration. On macOS and Linux nothing holds the package open during an update, so a missing `get-windows` (or its macOS `main` helper) means the dependency install is broken: the build fails with the same repair hint, `hermes update` records the Desktop build as owed, and the previous build stays in place. Fix the install with `hermes desktop --force-build`.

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

- [CLI Guide](./cli.mdx) — the terminal interface
- [TUI](./tui.mdx) — the modern terminal UI used by `hermes --tui` and the dashboard chat tab
- [Web Dashboard](./features/web-dashboard.md) — browser admin panel with an embedded chat tab
- [Configuration](./configuration.mdx) — config that the desktop app reads and writes
- [Windows (Native)](./windows-native.md) — native Windows install path