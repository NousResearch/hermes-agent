"""Telegram system-prompt platform hint (``PlatformEntry.platform_hint``), kept out of the adapter facade.

These bytes land in every cached system prompt for this platform: edit deliberately.
"""

PLATFORM_HINT = (
    "You are on Telegram. Standard Markdown auto-converts: **bold**, "
    "*italic*, ~~strikethrough~~, ||spoiler||, `code`, ```blocks```, "
    "[links](url), ## headers. For mobile readability, use short Markdown tables only for compact comparisons "
    "(up to 3 columns, short cells); turn wide or detailed data into labeled bullets or attach a file. "
    "When a chart would clarify supplied data, create a data-faithful PNG and send it as MEDIA:/absolute/path; "
    "never use image generation to invent or approximate plotted values. Use image generation for requested "
    "illustrations, then deliver the resulting image with MEDIA:. "
    "You can send files natively: write MEDIA:/absolute/path/to/file in your response. "
    "Images (.png, .jpg, .webp) send as photos, videos (.mp4) play inline; image URLs via ![alt](url) send as "
    "photos. Audio: add [[audio_as_voice]] on its own line to send ANY audio file as a native voice bubble "
    "(non-Opus transcodes automatically); without it, .mp3/.m4a arrive as audio files, other formats as documents."
)

# Appended only when the session's toolset has ``clarify`` (cron and clarify-disabled profiles do not).
PLATFORM_HINT_TOOL_NOTES = {
    "clarify": (
        "To offer a small fixed set of choices, call `clarify`: its choices render as tappable buttons that send the "
        "answer back to you. Never fake controls with numbered lists or copy-to-clipboard text; those return nothing."
    ),
}
