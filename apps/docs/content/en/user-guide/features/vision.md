---
title: Vision & Image Paste
description: Paste images from your clipboard into the Hermes CLI for multimodal vision analysis.
sidebar_label: Vision & Image Paste
sidebar_position: 7
---

# Vision & Image Paste

Hermes Agent supports **multimodal vision** — you can paste images from your clipboard directly into the CLI and ask the agent to analyze, describe, or work with them. Images are sent to the model as base64-encoded content blocks, so any vision-capable model can process them.

:::tip
Portal subscribers get vision-capable models (Claude, GPT-5, Gemini) in the same catalog — no extra credentials needed. See [Nous Portal](../../integrations/nous-portal.md).
:::

## How It Works

1. Copy an image to your clipboard (screenshot, browser image, etc.)
2. Attach it using one of the methods below
3. Type your question and press Enter
4. The image appears as a `[📎 Image #1]` badge above the input
5. On submit, the image is sent to the model as a vision content block

You can attach multiple images before sending — each gets its own badge. Press `Ctrl+C` to clear all attached images.

Images are saved to `~/.hermes/images/` as PNG files with timestamped filenames.

## Paste Methods

How you attach an image depends on your terminal environment. Not all methods work everywhere — here's the full breakdown:

### `/paste` Command

**The most reliable explicit image-attach fallback.**

```
/paste
```

Type `/paste` and press Enter. Hermes checks your clipboard for an image and attaches it. This is the safest option when your terminal rewrites `Cmd+V`/`Ctrl+V`, or when you copied only an image and there is no bracketed-paste text payload to inspect.

### Ctrl+V / Cmd+V

Hermes now treats paste as a layered flow:
- normal text paste first
- native clipboard / OSC52 text fallback if the terminal did not deliver text cleanly
- image attach when the clipboard or pasted payload resolves to an image or image path

This means pasted macOS screenshot temp paths and `file://...` image URIs can attach immediately instead of sitting in the composer as raw text.

:::warning
If your clipboard has **only an image** (no text), terminals still cannot send binary image bytes directly. Use `/paste` as the explicit image-attach fallback.
:::

### `/terminal-setup` for VS Code / Cursor / Windsurf

If you run the TUI inside a local VS Code-family integrated terminal on macOS, Hermes can install the recommended `workbench.action.terminal.sendSequence` bindings for better multiline and undo/redo parity:

```text
/terminal-setup
```

This is especially useful when `Cmd+Enter`, `Cmd+Z`, or `Shift+Cmd+Z` are being intercepted by the IDE. Run it on the local machine only — not inside an SSH session.

## Platform Compatibility

| Environment | `/paste` | Cmd/Ctrl+V | `/terminal-setup` | Notes |
|---|:---:|:---:|:---:|---|
| **macOS Terminal / iTerm2** | ✅ | ✅ | n/a | Best experience — native clipboard + screenshot-path recovery |
| **Apple Terminal** | ✅ | ✅ | n/a | If Cmd+←/→/⌫ gets rewritten, use Ctrl+A / Ctrl+E / Ctrl+U fallbacks |
| **Linux X11 desktop** | ✅ | ✅ | n/a | Requires `xclip` (`apt install xclip`) |
| **Linux Wayland desktop** | ✅ | ✅ | n/a | Requires `wl-paste` (`apt install wl-clipboard`) |
| **WSL2 (Windows Terminal)** | ✅ | ✅ | n/a | Uses `powershell.exe` — no extra install needed |
| **VS Code / Cursor / Windsurf (local)** | ✅ | ✅ | ✅ | Recommended for better Cmd+Enter / undo / redo parity |
| **VS Code / Cursor / Windsurf (SSH)** | ❌² | ❌² | ❌³ | Run `/terminal-setup` on the local machine instead |
| **SSH terminal (any)** | ❌² | ❌² | n/a | Remote clipboard not accessible |

² See [SSH & Remote Sessions](#ssh--remote-sessions) below
³ The command writes local IDE keybindings and should not be run from the remote host

## Platform-Specific Setup

### macOS

**No setup required.** Hermes uses `osascript` (built into macOS) to read the clipboard. For faster performance, optionally install `pngpaste`:

```bash
brew install pngpaste
```

### Linux (X11)

Install `xclip`:

```bash
# Ubuntu/Debian
sudo apt install xclip

# Fedora
sudo dnf install xclip

# Arch
sudo pacman -S xclip
```

### Linux (Wayland)

Modern Linux desktops (Ubuntu 22.04+, Fedora 34+) often use Wayland by default. Install `wl-clipboard`:

```bash
# Ubuntu/Debian
sudo apt install wl-clipboard

# Fedora
sudo dnf install wl-clipboard

# Arch
sudo pacman -S wl-clipboard
```

:::tip[How to check if you're on Wayland]
```bash
echo $XDG_SESSION_TYPE
# "wayland" = Wayland, "x11" = X11, "tty" = no display server
```
:::

### WSL2

**No extra setup required.** Hermes detects WSL2 automatically (via `/proc/version`) and uses `powershell.exe` to access the Windows clipboard through .NET's `System.Windows.Forms.Clipboard`. This is built into WSL2's Windows interop — `powershell.exe` is available by default.

The clipboard data is transferred as base64-encoded PNG over stdout, so no file path conversion or temp files are needed.

:::info[WSLg Note]
If you're running WSLg (WSL2 with GUI support), Hermes tries the PowerShell path first, then falls back to `wl-paste`. WSLg's clipboard bridge only supports BMP format for images — Hermes auto-converts BMP to PNG using Pillow (if installed) or ImageMagick's `convert` command.
:::

#### Verify WSL2 clipboard access

```bash
# 1. Check WSL detection
grep -i microsoft /proc/version

# 2. Check PowerShell is accessible
which powershell.exe

# 3. Copy an image, then check
powershell.exe -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.Clipboard]::ContainsImage()"
# Should print "True"
```

## SSH & Remote Sessions

**Clipboard image paste does not fully work over SSH.** When you SSH into a remote machine, the Hermes CLI runs on the remote host. Clipboard tools (`xclip`, `wl-paste`, `powershell.exe`, `osascript`) read the clipboard of the machine they run on — which is the remote server, not your local machine. Your local clipboard image is therefore inaccessible from the remote side.

Text can sometimes still bridge through terminal paste or OSC52, but image clipboard access and local screenshot temp paths remain tied to the machine running Hermes.

### Workarounds for SSH

1. **Upload the image file** — Save the image locally, upload it to the remote server via `scp`, VSCode's file explorer (drag-and-drop), or any file transfer method. Then reference it by path. *(A `/attach <filepath>` command is planned for a future release.)*

2. **Use a URL** — If the image is accessible online, just paste the URL in your message. The agent can use `vision_analyze` to look at any image URL directly.

3. **X11 forwarding** — Connect with `ssh -X` to forward X11. This lets `xclip` on the remote machine access your local X11 clipboard. Requires an X server running locally (XQuartz on macOS, built-in on Linux X11 desktops). Slow for large images.

4. **Use a messaging platform** — Send images to Hermes via Telegram, Discord, Slack, or WhatsApp. These platforms handle image upload natively and are not affected by clipboard/terminal limitations.

## Why Terminals Can't Paste Images

This is a common source of confusion, so here's the technical explanation:

Terminals are **text-based** interfaces. When you press Ctrl+V (or Cmd+V), the terminal emulator:

1. Reads the clipboard for **text content**
2. Wraps it in [bracketed paste](https://en.wikipedia.org/wiki/Bracketed-paste) escape sequences
3. Sends it to the application through the terminal's text stream

If the clipboard contains only an image (no text), the terminal has nothing to send. There is no standard terminal escape sequence for binary image data. The terminal simply does nothing.

This is why Hermes uses a separate clipboard check — instead of receiving image data through the terminal paste event, it calls OS-level tools (`osascript`, `powershell.exe`, `xclip`, `wl-paste`) directly via subprocess to read the clipboard independently.

## Supported Models

Image paste works with any vision-capable model. The image is sent as a base64-encoded data URL in the OpenAI vision content format:

```json
{
  "type": "image_url",
  "image_url": {
    "url": "data:image/png;base64,..."
  }
}
```

Most modern models support this format, including GPT-4 Vision, Claude (with vision), Gemini, and open-source multimodal models served through OpenRouter.

## Image Routing (Vision-Capable vs Text-Only Models)

When a user attaches an image — from the CLI clipboard, the gateway (Telegram/Discord photo), or any other entry point — Hermes routes it based on whether your current model actually supports vision:

| Your model | What happens to the image |
|---|---|
| **Vision-capable** (GPT-4V, Claude with vision, Gemini, Qwen-VL, MiMo-VL, DeepSeek Flash / V4.1-Flash, etc.) | Sent as **real pixels** using the provider's native image content format above. No text summary layer. |
| **Text-only** (DeepSeek V4 Pro, DeepSeek V3, smaller open-source models, older chat-only endpoints) | Routed through the `vision_analyze` auxiliary tool — an auxiliary vision model describes the image, and the text description is injected into the conversation. |

You don't configure this — Hermes looks up your current model's capability in the provider metadata and picks the right path automatically. For models served through Nous Portal, that metadata is the image-input flag in the Portal's own model list. The practical effect: you can switch between vision and non-vision models mid-session and image handling "just works" without changing your workflow. Text-only models get coherent context about the image rather than a broken multimodal payload they'd have to reject.

To override the automatic choice, set `agent.image_input_mode` in `config.yaml`:

| Value | Behavior |
|-------|----------|
| `auto` (default) | Native pixels when the model reports vision support, `vision_analyze` description otherwise. Configuring an explicit `auxiliary.vision` backend (a `provider` other than `auto`, or a `model` / `base_url`) also selects the description path, even for a vision-capable main model. |
| `native` | Always attach pixels, even when the catalog says the model is text-only. |
| `text` | Always route images through the `vision_analyze` describer, never attach pixels to the main request. |

This is the knob to reach for when a backend accepts text but rejects native image input (for example an `openai-codex` account whose backend answers image requests with `server_error`): keep your main model and point `auxiliary.vision` at a different vision-capable provider and model (with `auxiliary.vision.provider: auto` the describer would auto-detect the same main model again). That alone switches images to the description path in `auto` mode; `agent.image_input_mode: text` makes the same choice explicit.

Which auxiliary model handles the text-description path is configurable under `auxiliary.vision` — see [Auxiliary Models](../configuration.mdx#auxiliary-models).

### Audio files and videos

Models that take audio natively (for example GPT-6.3 Astra on the OpenAI API, a Codex subscription, Nous Portal or OpenRouter) receive attached audio files as real audio. They can hear tone, music and background sound, not only the words. Voice notes keep going through speech-to-text.

How a video is sent depends on what the provider accepts:

| Model and route | What Hermes sends |
|-----------------|-------------------|
| A model that lists video input (Gemini, Qwen, MiMo, Kimi, GLM and others on Nous Portal, OpenRouter or a compatible API) | The video file, with its soundtrack |
| GPT-6.3 Astra on the OpenAI API | A reference to the video. Astra asks for the time ranges, frame rate and size it wants, and Hermes cuts those frames and audio from the file on your machine |
| Any other vision-capable model, including Astra on a Codex subscription or Nous Portal | Up to 32 evenly spaced, timestamped frames, plus the soundtrack when the model takes audio |

Providers limit the size of a request (10 MB on Nous Portal), so a larger clip, or one that is not an MP4, is re-encoded to fit before it is sent. A clip too long to fit at a usable quality is sent as frames. When several clips share one request, the newest takes priority. If a provider refuses the file, Hermes retries with frames. To mark a custom model as video-capable, set `supports_video: true` and `supports_vision: true` in its `models:` entry.

Two `config.yaml` keys choose the path, with the same values as `agent.image_input_mode`:

| Key | `auto` (default) | `native` | `text` |
|-----|------------------|----------|--------|
| `agent.audio_input_mode` | Native audio when the model reports audio input (`supports_audio` override, the Nous Portal catalog, or models.dev) | Always attach the audio | Leave a file-path note for a transcription or media tool |
| `agent.video_input_mode` | Attach the video when the model takes images natively, in the form listed above | Always attach it | Leave a file-path note for `video_analyze` |

A clip is converted to MP3 unless it is already WAV or MP3. A recording longer than 20 minutes is not attached: the model's limit is 20 minutes per clip, and the user is told why. To mark a custom model as audio-capable, set `supports_audio: true` next to `supports_vision` in its `models:` entry.

### `vision_analyze` has the same dual behavior

The `vision_analyze` tool itself follows the same routing. When the active main model is vision-capable **and** its provider supports image content inside tool results (currently the Anthropic, OpenAI, Azure-OpenAI, and Gemini 3.x stacks), `vision_analyze` short-circuits the auxiliary describer and returns the raw image pixels as a multimodal tool-result envelope. The main model sees the image natively on its next turn — no aux call, no text-summary information loss, no extra latency. One exception: an image that is already attached natively to the current user message is not re-embedded — `vision_analyze` on that same path returns a short text result saying the image is already in context (pass a `region` to zoom into part of it, which does embed the crop).

For text-only main models (or providers whose tool-result channel doesn't carry images), `vision_analyze` falls back to the legacy path: it asks the configured auxiliary vision model to describe the image and returns the description as plain text. Either way the calling tool signature is the same — the tool decides which path to take at runtime based on the active model.

Every other tool that hands the model an image uses this same decision: browser screenshots, `computer_use` captures (which are described by the auxiliary vision model when the main model can't take them natively), and [MCP image results](mcp.md#image-results). `agent.image_input_mode: text` therefore keeps pixels out of all of them.

### Native video fast-path (`agent.video_input_mode`)

`agent.video_input_mode` controls native video delivery across two complementary paths:

- **Inbound chat & catalog-routed `@file:` videos** follow [Audio files and videos](#audio-files-and-videos) (`agent.media_input` / `agent.native_video`): catalog-listed video models receive the MP4 clip within the per-request budget (10 MB default, 5 MB on Nous Portal) with automatic re-encoding or fallback to up to 32 timestamped frames, and do not consult `auxiliary.video` / `auxiliary.vision`.
- **Public YouTube `@url:` links, unlisted-Gemini direct `@file:` videos, and Gemini 3+ `video_analyze` tool results** (via both the Interactions API and `generateContent`) use `agent.native_media_routing`: inline files are capped at **15 MB raw (~20 MB base64)** per file and share a **20 MB raw / 8 attachments per turn** ceiling on user turns, while public YouTube URLs are passed directly by URI reference without downloading.

Desktop **Settings -> Chats & History** (Portal) and **Settings -> Chat -> Attachments** (Classic) expose all four attachment modes (`image_input_mode`, `pdf_input_mode`, `audio_input_mode`, `video_input_mode`).

To override the automatic choice, set `agent.video_input_mode` in `config.yaml`:

| Value | Behavior |
|-------|----------|
| `auto` (default) | Inbound/catalog-routed chat videos attach natively whenever the model supports vision/video (per the table above). On the `native_media_routing` fast-path (YouTube `@url:`, unlisted-Gemini `@file:` videos, and Gemini 3+ `video_analyze` tool results), attaches natively when the model declares video support (`models.dev` or `model.supports_video: true`) and no explicit `auxiliary.video`, `auxiliary.vision`, or `AUXILIARY_VIDEO_MODEL` override is configured; falls back to the auxiliary describer otherwise. |
| `native` | Force native video delivery whenever the active route accepts video in that position (non-supporting providers such as Anthropic still fall back safely to the auxiliary describer). |
| `text` (legacy alias `auxiliary`) | Always analyze videos through the configured auxiliary vision/video model and return plain text (and leave path notes on the sampled-frame path). |

Native inline video tool embeds are capped at **20 MB** (base64) to keep multi-turn session history bounded; on native Gemini routes, public YouTube URLs are passed directly as URI references without downloading or inflating session size. If a session later switches or falls back to a model that does not support video input, historical video parts are replaced with a short text note on the outbound request copy without altering persisted history.

### Native audio & PDF fast-path (`agent.audio_input_mode`, `agent.pdf_input_mode`)

Two matching `config.yaml` keys (also configurable in Desktop **Settings -> Chats & History** and **Settings -> Chat -> Attachments**) control how audio attachments and PDF documents reach multimodal models (neither checks `auxiliary.vision`):

- **`agent.audio_input_mode`** (`auto` | `native` | `text`, legacy alias `auxiliary`; default `auto`) — inbound chat audio files and catalog-routed `@file:` audio attachments follow [Audio files and videos](#audio-files-and-videos) (`input_audio` up to 20 min, converted to MP3 unless already WAV/MP3) while voice notes keep STT active for steer/interrupt/clarify routing. Direct `@file:` audio on unlisted Gemini models and Gemini 3+ `video_analyze` audio tool results (`.mp3`/`.wav`/`.ogg`/`.opus`/`.flac`/`.aac`/`.m4a`/`.aiff`) pass natively up to **15 MB raw (~20 MB base64)** per file (**20 MB raw / 8 attachments per turn** on user turns, magic-byte validated, with `audio/x-*`, `audio/wave`, `audio/m4a`, and `audio/mp3` MIME normalization). Unsupported routes fall back safely even when set to `native`.
- **`agent.pdf_input_mode`** (`auto` | `native` | `text`, legacy alias `auxiliary`; default `auto`) — on PDF-capable routes (native Gemini 2.5+ and Anthropic Messages for user turns; Gemini 3+ for `read_file` tool results), unpaginated `read_file` calls (default `offset == 1`, non-tail, on host local backends outside hosted scopes and never for programmatic `execute_code` callers), Desktop `pdf.attach` (bypassing `pdftoppm`), Desktop/TUI `@file:` PDF attachments, and inbound gateway PDFs are attached natively (up to **15 MB raw / ~20 MB base64** per file, **20 MB raw / 8 attachments per turn**, `%PDF-` magic-checked, `O_NOFOLLOW` bounded read, fail-closed PDF secret-redaction scan, subject to `vision.max_calls_per_image` repeat caps for subagents and a 4-read identical-file loop guard for the main agent). On non-native models or unsupported routes, `read_file` falls back to text extraction and `pdf.attach` falls back to `pdftoppm` PNG rendering. For secret-bearing, encrypted, or undecodable PDFs, `read_file` falls back to redacted text extraction while native `pdf.attach` fails closed (error `4017`, without falling through to `pdftoppm` PNG rendering).

If a conversation switches or falls back to a model that does not support audio or native documents, Hermes strips only the unsupported modality on an outbound copy (leaving persisted history intact) and tracks rejections per modality so an audio/PDF rejection never disables image vision.

### SVG and other non-raster images on Responses backends

Responses-style backends (for example `openai-codex`) accept only inline JPEG, PNG, GIF and WebP; any other `data:image/*` part makes them reject the **whole** request, and because the part stays in history every later turn fails the same way. Hermes handles this at the send layer: an inline **SVG** is rasterized to PNG when a rasterizer is installed (`cairosvg`, `svglib`+`reportlab`, `rsvg-convert`, or `inkscape` — the same soft dependencies `vision_analyze` uses), so the model still sees the drawing. Without a rasterizer, an SVG — and any other unsupported inline format such as BMP or TIFF — is replaced by a short text placeholder (`[image omitted: image/svg+xml is not a supported image format]`) while the valid images in the same message are still sent.

### Native embeds ride the session: `vision.embed_target_bytes` and `vision.max_calls_per_image`

A native `vision_analyze` result bakes the image into the tool result, and that result is re-sent on every later API call of the session. Two `config.yaml` keys bound the recurring cost:

```yaml
vision:
  embed_target_bytes: 262144   # per-embed byte budget; clamped 64 KiB..4 MiB (default 256 KB)
  max_calls_per_image: 3       # unset = 3 inside delegated subagents, unlimited for the main agent
```

- **`embed_target_bytes`** — images above the budget (or wider than 1568 px) are downscaled to a JPEG that fits. 256 KB keeps ordinary screenshots cheap; dense phone screenshots of tables can come out unreadable at that size, so raise it (say `1048576`) when the model keeps calling figures "unreadable". Browser screenshots delivered natively use the same budget.
- **`max_calls_per_image`** — how often the *same* image (region crops of it included; local paths compare by resolved path) may be embedded per session. Once the cap is hit the tool returns `"vision_analyze refused: this image has already been loaded into context N time(s) …"` instead of another embed, so the model answers from what it already sees. Left unset, only delegated `delegate_task` subagents are capped (at 3): they run unattended and cannot be steered mid-loop from the CLI, and a re-load loop there once burned 158 calls on five files. Set a number to cap every session, or `0` for unlimited everywhere.

### Images in follow-up turns: `vision.replay_recent_images`

The session database stores user messages as text, with one `[screenshot]` line per attached image. A turn whose history is rebuilt from the database (every request to the [API server](api-server.md) that continues a session with `X-Hermes-Session-Id`, `hermes chat --resume`, a gateway restart) used to show the model that placeholder, so a follow-up question about a photo sent one message earlier got a guess.

When the model takes images natively (see [Image Routing](#image-routing-vision-capable-vs-text-only-models)), Hermes now sends the most recent of your images again, in their original message:

```yaml
vision:
  replay_recent_images: 3   # default; 0 = never re-send earlier images
```

- The bytes come from the copy Hermes already keeps for every attached image under `cache/documents/native-inputs/` in the agent's Hermes home. The database and session messages API stay text only. On filesystems with hard links, new attachments also get a short absolute path such as `/home/alex/.hermes/cache/documents/files/blue-river-fox.png`. This is another name for the same file, not a second copy. The model can pass it directly to tools and scripts. Name collisions add another word. The short path expires with the attachment; a small name reservation prevents reuse for a different file. Older attachments and filesystems without hard links keep their original paths. Remote backends that sync files individually rather than mounting the cache can transfer the attachment twice, once per name.
- Images the agent opened itself (a native `vision_analyze` result or browser screenshot) are kept in the same folder and re-sent too. The window does not apply to them: all of them go back, up to the same request limits as within a turn, so the prompt cache survives into your next message. The 24-hour cleanup below removes them like an image attached in chat.
- A re-sent message is byte-identical to the request that first carried the image, so the provider's prompt cache stays valid. Older images leave the window in batches: with the default 3, the newest 3 to 5 images are re-sent, and every third new image drops the oldest batch at once. An earlier message is rewritten at most once per batch, not on every new photo, and an image that left the window does not come back.
- Replay reaches only images whose kept copy still exists. On the gateway, the kept copy of an image attached in chat is removed once it is older than the media-cache age (24 hours), so a follow-up more than a day later sees `[screenshot]` again. The removal can also happen in the middle of a session, which changes the request once. Images sent to the API server stay with the API request record that carried them and are not removed by that 24-hour cleanup.
- Images outside the window, images sent as remote URLs (they can expire, which would fail every later turn), and retained files that are missing or changed keep the `[screenshot]` text.
- With `agent.image_input_mode: text`, or a model without native vision, nothing is re-sent. A value that is not a non-negative integer logs a warning and disables the replay.

### Audio files and videos in follow-up turns

An audio file or video you attached is re-sent the same way, from the same kept copy, when the model takes that kind of input. Only the newest message that holds one gets it back, and `replay_recent_images` does not affect it. Hermes opens only files the chat itself recorded as attached; a path or label typed into a message opens nothing. For an older clip, or one whose kept copy is gone (after about 24 hours), the model is told the clip is not visible and where its file was, so attach it again to ask more about it.

A large video is re-encoded once to fit the request. That copy is kept as long as the video is, so later requests repeat the same bytes and the prompt cache stays valid.
