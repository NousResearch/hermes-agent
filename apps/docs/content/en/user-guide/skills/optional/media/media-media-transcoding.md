---
title: "Media Transcoding — Transcode audio, video, and GIFs for sharing with ffmpeg"
sidebar_label: "Media Transcoding"
description: "Transcode audio, video, and GIFs for sharing with ffmpeg"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Media Transcoding

Transcode audio, video, and GIFs for sharing with ffmpeg.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/media/media-transcoding` |
| Path | `optional-skills/media/media-transcoding` |
| Version | `1.0.0` |
| Author | 123mikeyd |
| License | MIT |
| Platforms | windows, macos, linux |
| Tags | `ffmpeg`, `transcoding`, `gif`, `video`, `audio`, `sharing` |
| Related skills | [`web-to-video`](../../optional/media/media-web-to-video.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Media Transcoding for Sharing

Prepare a local GIF, video, or audio file for easier sharing: smaller copies,
GIF conversions, audio excerpt cuts, and simple burned-in caption overlays.
Preserve the original and produce a clearly named derivative. This is
conversion and stitching — not editing, generation, or installation into a game.

## When to Use

The user supplies a local GIF/video/audio file and asks for a smaller or
share-friendly copy, a GIF conversion, a caption overlay, an audio excerpt, or
to stitch selected clips into a review reel.

## Prerequisites

`ffmpeg` and `ffprobe` on PATH. For spoken readbacks, the `text_to_speech` tool.

## Workflow

1. **Inspect first.** `ffprobe` for codec, dimensions, duration, frame rate, and
   size. Don't make content claims without inspecting when the request depends
   on them.
2. **Keep the source untouched.** Write outputs beside the media with a
   descriptive suffix (`_compressed`, `_share`, `_texting-warning`).
3. **Use a delivery-aware target.** Distinguish chat attachments from custom
   server emojis. For Discord custom emoji, target below 256,000 bytes and
   verify current platform requirements. For ordinary GIF attachments, aim
   below 10 MiB unless another limit applies. Measure the final byte size;
   never estimate it.
4. **Verify the result.** Re-run `ffprobe` and report only verified duration,
   dimensions, frame rate, and size. Attach the output with `MEDIA:`.

## Proven FFmpeg recipes

### GIF → smaller, share-friendly GIF

Two-pass palette (materially better than a direct encode):

```bash
ffmpeg -y -i INPUT.gif \
  -vf "fps=6,scale='min(360,iw)':-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=32:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 OUTPUT_discord.gif
```

For a short vertical clip, a good start is 360 px wide, 8 fps, 48 colors. If
still too large, reduce frame rate before resolution.

### MP4 → compact shareable MP4

Keep geometry and audio, use fast-start metadata:

```bash
ffmpeg -y -i INPUT.mp4 -map 0:v:0 -map 0:a? \
  -c:v libx264 -preset slow -crf 29 -pix_fmt yuv420p -movflags +faststart \
  -c:a aac -b:a 64k OUTPUT_compressed.mp4
```

### MP4 → shareable GIF

```bash
ffmpeg -y -i INPUT.mp4 \
  -vf "fps=8,scale='min(360,iw)':-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=48:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 OUTPUT_share.gif
```

Decode the final GIF with `ffmpeg -v error -i OUTPUT.gif -f null -` as well as
probing metadata.

### Precise audio excerpt (decoded-sample cut)

```bash
ffmpeg -i SOURCE -af "atrim=start=START:end=END,asetpts=PTS-STARTPTS" -c:a pcm_s16le DERIVATIVE.wav
```

Avoid MP3 packet-copy cuts for precise short speech boundaries, then verify
duration with `ffprobe`.

### Burned-in warning/caption overlay

Use a readable lower-third from the MP4 source (not a prior GIF, to avoid
compounding palette artifacts). Use a local bold TTF with a *relative* filename
from the working directory — FFmpeg filter strings use `:` as separators and a
raw `C:/...` path breaks them. After scaling to a known target (e.g. 360×640),
use numeric pixel coordinates for `drawbox`/`drawtext`, then a two-pass palette:

```bash
ffmpeg -y -i INPUT.mp4 -vf "fps=8,scale=360:-2:flags=lanczos,drawbox=x=0:y=506:w=iw:h=102:color=black@0.68:t=fill,drawtext=fontfile=arialbd.ttf:text='WARNING TEXT':fontcolor=white:fontsize=16:x=(w-text_w)/2:y=534:shadowcolor=black:shadowx=2:shadowy=2,palettegen=max_colors=64:stats_mode=diff" -frames:v 1 -update 1 palette.png
ffmpeg -y -i INPUT.mp4 -i palette.png -lavfi "fps=8,scale=360:-2:flags=lanczos,drawbox=x=0:y=506:w=iw:h=102:color=black@0.68:t=fill,drawtext=fontfile=arialbd.ttf:text='WARNING TEXT':fontcolor=white:fontsize=16:x=(w-text_w)/2:y=534:shadowcolor=black:shadowx=2:shadowy=2 [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" -loop 0 OUTPUT_warning.gif
```

Remove temporary palette/font copies after success and re-verify the byte size.

## Stitching generated clips

Probe both inputs, trim repeated setup from the incoming clip, prefer a
deliberate cut over a dissolve that doubles the subject, reset stream timestamps
before concat, then verify the exact join frames:

```bash
ffmpeg -i A.mp4 -i B.mp4 -filter_complex \
  "[0:v]trim=start_frame=0:end_frame=72,setpts=PTS-STARTPTS[a];[1:v]trim=start_frame=12,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]" \
  -map "[v]" -an -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p \
  -movflags +faststart stitched.mp4
```

Then run a full decode check (`ffmpeg -v error -i stitched.mp4 -f null -`) and
probe the result.

## Pitfalls

- Do not overwrite originals.
- Do not assume a file is share-ready merely because it is smaller; check the
  final byte count.
- On FFmpeg 9 builds, chronological frame extraction may reject removed
  `-vsync`; use output `-fps_mode vfr` with `select` instead.
- `drawtext`/`drawbox` use `:` as separators and expression aliases differ by
  build; fall back to literal pixel coordinates and a relative font path.
- Avoid sending an oversized first draft for a casual-sharing request.
