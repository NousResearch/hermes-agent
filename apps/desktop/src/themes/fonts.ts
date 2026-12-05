// The system faces every built-in theme falls back to. Kept in their own module so the Portal skin
// (themes/portal.ts) and the theme presets (themes/presets.ts) can share them without an import cycle.

// Color-emoji fonts to append to every stack as a last resort. None of the UI text/mono fonts carry
// emoji glyphs, so without this emoji render as tofu boxes on platforms whose default text font lacks
// them (e.g. Linux/#40364). Covers macOS, Windows, Linux, plus the `emoji` generic for anything else.
export const EMOJI_FALLBACK = '"Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol", "Noto Color Emoji", emoji'

export const SYSTEM_SANS =
  '"Segoe WPC", "Segoe UI", -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif, ' + EMOJI_FALLBACK

// Keep the bundled JetBrains Mono first in every mono fallback chain. Several theme display fonts
// (Courier Prime, IBM Plex Mono) do not cover Vietnamese / Latin Extended glyphs; falling directly to
// platform UI fonts makes code blocks visibly non-monospace. JetBrains Mono is bundled with the app and
// covers those glyphs, while the Linux fallbacks catch distros without it.
export const SYSTEM_MONO =
  '"JetBrains Mono", "Cascadia Code", "Cascadia Mono", "DejaVu Sans Mono", "Liberation Mono", "Noto Sans Mono", ' +
  '"Noto Mono", "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace, ' +
  EMOJI_FALLBACK
