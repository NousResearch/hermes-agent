---
name: youtube-srt-summary
description: "Use for YouTube links: download SRT and summarize."
version: 1.1.0
author: Hermes Agent
license: MIT
platforms: [windows, linux, macos]
metadata:
  hermes:
    tags: [youtube, subtitles, summary, srt]
    category: productivity
    requires_toolsets: [terminal]
---

# YouTube SRT summary

Use when the user pastes a YouTube URL and wants the video summarized directly in chat.

## When to Use

- The user provides a YouTube link and asks for a summary, transcript or subtitles.
- The user wants the SRT saved to a specific folder before receiving the summary.

## Procedure

1. Run the bundled downloader:

   `python3 "${HERMES_SKILL_DIR}/scripts/fetch_youtube_srt.py" "YOUTUBE_URL"`

   Optional arguments: `--lang it` or `--lang en` to force a language, and `--output-dir "PATH"` to override the destination. By default files go to `Documents/youtube-srt` under the user home directory.

2. The script uses `yt-dlp`, prefers Italian, then English, then any available language. It checks manual captions before automatic captions and saves `<video-id>.<language>.srt`. It prints JSON metadata containing the title, language, caption source and SRT path.

3. Read the returned SRT file with `read_file`, paginating if necessary.

4. Reply in the user's language with:
   - the video title, subtitle language and whether captions were manual or automatic;
   - a download link using `MEDIA:/absolute/path/to/file.srt`;
   - a concise summary whose main sections include timestamps, for example `00:00–02:00`;
   - a note that automatic captions may contain transcription errors and that unverified speaker claims should not be presented as facts.

5. If subtitles are unavailable or `yt-dlp` is missing, report the exact blocker. Never invent a transcript or summary.

## Pitfalls

- Use `${HERMES_SKILL_DIR}` for bundled scripts — hardcoded user paths break on other machines.
- Prefer original caption tracks (`*-orig`) over automatic translations — translated captions can introduce wording errors.
- Never summarize from the video title alone — the SRT is the evidence for the summary.
