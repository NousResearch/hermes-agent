// Color-emoji fonts to append to every stack as a last resort. None of the UI
// text/mono fonts carry emoji glyphs, so without this emoji render as tofu
// boxes on platforms whose default text font lacks them (e.g. Linux/#40364).
// Covers macOS, Windows, Linux, plus the `emoji` generic for anything else.
export const EMOJI_FALLBACK = '"Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol", "Noto Color Emoji", emoji'

// Neo-grotesque Thai fallbacks matching Mona Sans's proportions across Linux, macOS, and Windows (HADESK-266).
// Noto Sans Thai is bundled (styles.css @font-face, Thai code points only), so it is there on every host.
export const THAI_SANS_FALLBACK = '"Noto Sans Thai", "Sukhumvit Set", "Thonburi", "Leelawadee UI"'
