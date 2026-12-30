---
title: "Youtube Srt Summary — Use for YouTube links: download SRT and summarize"
sidebar_label: "Youtube Srt Summary"
description: "Use for YouTube links: download SRT and summarize"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Youtube Srt Summary

Use for YouTube links: download SRT and summarize.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/youtube-srt-summary` |
| Path | `optional-skills/productivity/youtube-srt-summary` |
| Version | `1.2.0` |
| Author | paviano, Hermes Agent |
| License | MIT |
| Platforms | windows, linux, macos |
| Tags | `youtube`, `subtitles`, `summary`, `srt` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# YouTube SRT summary

Use when the user pastes a YouTube URL and wants the video summarized directly in chat.

## When to Use

- The user provides a YouTube link and asks for a summary, transcript or subtitles.
- The user wants the SRT saved to a specific folder before receiving the summary.

## Prerequisites

- Python 3.10+ and `yt-dlp` on PATH.
- Hermes `terminal` and `read_file` tools.
- Internet access to YouTube and write permission to the output directory.

## How to Run

`python3 "${HERMES_SKILL_DIR}/scripts/fetch_youtube_srt.py" "YOUTUBE_URL"`

Optional arguments: `--lang it` or `--lang en` to force a language, and `--output-dir "PATH"` to override the destination.

## Quick Reference

| Argument | Effect |
| --- | --- |
| `--lang it` | Force Italian captions. |
| `--lang en` | Force English captions. |
| `--output-dir "PATH"` | Override the default output directory. |

The default output is `Documents/youtube-srt` under the user home directory. The script saves `<video-id>.<language>.srt` and prints JSON metadata with the title, language, caption source and SRT path.

## Procedure

1. Run the bundled downloader with the command above.
2. The script uses `yt-dlp` and prefers Italian, then English, then any available language. Within each language, manual captions are preferred; automatic captions prefer `*-orig` tracks over translations.
3. Read the returned SRT file with `read_file`, paginating if necessary. Do not summarize from memory or from the video title alone.
4. Reply in the user's language with the video title, subtitle language, caption source, a `MEDIA:/absolute/path/to/file.srt` link, and a concise summary whose main sections include timestamps.
5. Note that automatic captions may contain transcription errors and that unverified speaker claims should not be presented as facts.
6. If subtitles are unavailable or `yt-dlp` is missing, report the exact blocker. Never invent a transcript or summary.

## Pitfalls

- Use `${HERMES_SKILL_DIR}` for bundled scripts; hardcoded user paths break on other machines.
- Prefer original caption tracks (`*-orig`) over automatic translations because translated captions can introduce wording errors.
- Never summarize from the video title alone; the SRT is the evidence for the summary.

## Verification

- `python3 "${HERMES_SKILL_DIR}/scripts/fetch_youtube_srt.py" --help` exits 0.
- Run with a YouTube URL and confirm that the JSON metadata and SRT file are produced.
- Confirm that the chat summary includes timestamps and notes automatic-caption limitations.
