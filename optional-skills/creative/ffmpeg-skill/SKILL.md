---
name: ffmpeg-skill
description: Local FFmpeg video and audio editing CLI, upstream-kept.
version: 5.7.1
author: kajisho5
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [ffmpeg, video, audio, captions, subtitles, transcode, loudness, reels, shorts, editing, local]
    category: creative
    related_skills: [ascii-video, manim-video, ai-presenter-video]
    upstream:
      repo: kajisho5/ffmpeg-skill
      path: skills/ffmpeg-skill
---

# ffmpeg-skill (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [kajisho5/ffmpeg-skill](https://github.com/kajisho5/ffmpeg-skill).
> `hermes skills install official/creative/ffmpeg-skill` pulls the current
> `skills/ffmpeg-skill/` directory (one `SKILL.md`) live from that repo. Like
> any hub install, it is quarantined and scanned first. This directory holds
> only the catalog metadata.

ffmpeg-skill turns a natural-language editing request ("make it vertical and
60 seconds", "caption this reel", "normalise to -14 LUFS for YouTube") into
one call of the `ffmpeg-skill` command line program, which drives a local
`ffmpeg` and checks the file it wrote. `edit` covers cut, join, crossfade,
resize and reframe, captions, text, music, noise removal, loudness, speed,
chapters, GIF and thumbnails. `make short` turns a talk into a finished
vertical clip. `check --platform` measures a file against YouTube, Reels,
TikTok, X or LinkedIn limits. Editing runs on the local machine, with no
account or API key.

## Prerequisites

- Node.js 18+ for `npx -y ffmpeg-skill`, which downloads the program from npm
  on first use. The installed skill is instructions only; the program is not
  part of the hub install and is not covered by its scan.
- `ffmpeg` and `ffprobe` on `PATH`.
- Automatic captions and filler-word removal need a speech model:
  `ffmpeg-skill setup speech` downloads one (about 250 MB) from Hugging Face,
  once. Everything else works without it.
- Analysis results (transcript words, face positions, video fragments) are
  cached under `~/.cache/ffmpeg-skill` on Linux; `FFMPEG_SKILL_CACHE=off`
  disables the cache.
- Upstream publishes often, sometimes several releases a day. Put
  `ffmpeg-skill --version` in the report.

## When to prefer it

- Any request that names a media file (mp4, mov, mkv, wav, m4a), footage, a
  clip, captions, a reel/short, LUFS or transcoding, even when the user does
  not say "edit".
- `ascii-video` and `manim-video` generate footage and `ai-presenter-video`
  builds a presenter pipeline; ffmpeg-skill is the general-purpose editor for
  footage you already have.

Full documentation: https://github.com/kajisho5/ffmpeg-skill#readme
