---
title: "Web To Video — Render web/HTML to shareable MP4; source stock/seed media"
sidebar_label: "Web To Video"
description: "Render web/HTML to shareable MP4; source stock/seed media"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Web To Video

Render web/HTML to shareable MP4; source stock/seed media.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/media/web-to-video` |
| Path | `optional-skills/media/web-to-video` |
| Version | `1.0.0` |
| Author | 123mikeyd |
| License | MIT |
| Platforms | windows, macos, linux |
| Tags | `video`, `ffmpeg`, `playwright`, `stock-footage`, `animation` |
| Related skills | [`claude-design`](../../bundled/creative/creative-claude-design.md), [`ascii-video`](../../bundled/creative/creative-ascii-video.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Rendering web/HTML content to a shareable MP4

Turn a self-contained HTML page or animation into a video file for upload to
Discord, Twitter/X, or as a launch/product teaser, and source free stock
footage or a brand seed image for an image-to-video pipeline. It does not edit
existing video or do general-purpose editing — it renders web content and
prepares seed media.

## When to Use

- A self-contained HTML page/animation needs to become a video file.
- You need free stock footage, or a brand seed image for an AI-video pipeline.

## Prerequisites

- Playwright. On Windows, use the preinstalled Edge (`channel: 'msedge'`); on
  other platforms, `browser_exec` or a Playwright Chromium install.
- Playwright's bundled ffmpeg: run `npx playwright install ffmpeg` once, or
  `newContext({recordVideo})` fails with `Executable doesn't exist at
  …ms-playwright/ffmpeg-…`.
- System `ffmpeg` for the final webm→mp4 conversion.

## Core workflow: HTML → MP4

1. Render with Playwright on a bundled browser channel rather than a
   downloaded Chromium: `chromium.launch({ channel: 'msedge', headless: true
   })`. Edge already ships on Windows, skipping the large `playwright install
   chromium` download.
2. Playwright's video recorder uses its OWN bundled ffmpeg, never the system
   one (see Prerequisites).
3. Give the exact target size in `recordVideo: { dir, size: {width, height} }`
   and a matching viewport. Record the full animation duration plus a ~2s tail
   so an end card has time to land.
4. Hide any on-page player HUD before recording, or the export reads as a
   screen recording of a player: `await page.addStyleTag({ content:
   '#hud{display:none !important}' })`.
5. Prewarm muted `<video>` elements right after load
   (`document.querySelectorAll('video').forEach(v => v.load())`) so a montage
   scene later in the timeline isn't blank.
6. Convert webm → mp4 for upload compatibility (H.264 + yuv420p + AAC +
   faststart):

   ```bash
   ffmpeg -i out.webm -i audio.wav -c:v libx264 -pix_fmt yuv420p -crf 20 \
     -c:a aac -b:a 160k -movflags +faststart -shortest out.mp4
   ```

## Verify before shipping

Extract stills and look at them (vision tool) before declaring it done —
confirm scene timings line up and media actually loaded:
`ffmpeg -ss <t> -i in.mp4 -frames:v 1 f.png` (extract by seek + one frame).

## Typography & wordmarks

A generic system-sans headline reads as a cheap knockoff — for any brand
wordmark or title you bake into a video or seed, use a *designed* display face,
embedded as a base64 `@font-face` (data URLs load near-instantly and don't
taint the canvas). Because font taste is subjective and you will guess wrong,
show a side-by-side comparison page in the preview pane before rendering the
final video. Recipe + candidate faces: `references/fonts-and-wordmarks.md`.

## Gotchas

- `file://` is blocked two ways you'll hit: the harness browser refuses to
  *navigate* to `file://` URLs, and the desktop preview pane renders a
  `file://` HTML page but NOT local media (`<video>`/audio) that page
  references — images show, embedded videos stay black. Playwright's own
  browser loads `file://` fine. For any surface that needs local media, serve
  the folder with `python -m http.server <port>` (terminal background) and
  open `http://localhost:<port>/…`; confirm the asset actually streams with
  `curl -s -o /dev/null -w '%{content_type}' http://localhost:<port>/<file>`.
- Sterile static SVG art reads as a blob. Generate geometry in a script
  (`execute_code`), not hand-guessed beziers, then render-and-look.
- If the user has a real reference logo, USE it — a redraw always reads as
  'off'. Isolate it by color-threshold extraction, crop to bbox, upscale ~2x
  with LANCZOS, and embed as a base64 data URL so the canvas isn't tainted and
  `getImageData()` works.
- Render length: headless browsers can stop emitting frames once the page goes
  visually static, so the recorded webm may be ~2–3s SHORTER than your
  `waitForTimeout`. Verify the END state by extracting the last still — don't
  trust the reported duration.
- Spacing QA on a text-under-logo lockup: measure the gap objectively with PIL
  rather than trusting a vision read — vision overcalls 'tangent/overlap' at
  sharp tips/particles.
- If the export comes out tiny / mostly black, an embedded asset failed to
  load: the anim clock gates on `img.onload` and stalls at t=0. Classic cause:
  re-injecting base64 and DROPPING the `data:<mime>;base64,` prefix (the image
  errors, `naturalWidth` is 0, `onload` never fires). Keep the prefix in
  exactly one place.
- Don't gate the animation clock on `document.fonts.load(...)` — in headless
  it can hang or reject and freeze the timeline. Fonts embedded as data URLs
  are ready near-instantly; fire-and-forget a warmup load.

## References

- `references/stock-footage.md` — free stock video direct-URL sourcing (Pexels).
- `references/ai-video-prompting.md` — image-to-video prompt structure for
  cinematic clips.
- `references/fonts-and-wordmarks.md` — designed display faces for wordmarks:
  woff2 sourcing, base64 embed, comparison-first workflow.
