export const LARGE_PASTE = { lines: 5 }

// A paste reaching either limit becomes a chip; below both it stays as text. Mirrors the
// paste_collapse_* defaults in hermes_cli/config_defaults.py; keep them equal.
export const DEFAULT_PASTE_COLLAPSE_LINES = 50
export const DEFAULT_PASTE_COLLAPSE_CHARS = 10_000

// The defaults for a paste that would run as a command if it stayed text.
export const COMMAND_PASTE_COLLAPSE_LINES = 5
export const COMMAND_PASTE_COLLAPSE_CHARS = 2_000

export const LIVE_RENDER_MAX_CHARS = 16_000
export const LIVE_RENDER_MAX_LINES = 240

// Persisted verbose tool-trail blocks (Args/Result embedded in a completed
// tool line) are kept for the WHOLE session in transcript Msg.tools[] and
// rendered expanded by default, so a render-node tree is built for every one
// of up to MAX_HISTORY messages at once. Capping these to the live-render
// budget (16KB) let a heavy browser/large-output session retain ~12MB of
// strings that exploded into a few hundred MB of Ink nodes and silently OOM-
// killed the Node parent (→ stdin EOF, gateway death; issue #34095). The live
// streaming tail still uses the larger LIVE_RENDER budget — only the persisted
// per-call block shrinks to a readable preview here. Full output remains in the
// agent context and the SQLite session; the trail is a glance, not a log.
export const VERBOSE_TRAIL_MAX_CHARS = 800
export const VERBOSE_TRAIL_MAX_LINES = 12

export const LONG_MSG = 300
export const MAX_HISTORY = 800
export const THINKING_COT_MAX = 160

// Rows per wheel event (pre-accel). 1 keeps Ink's DECSTBM fast path live
// (each scroll < viewport-1) and produces smooth motion. wheelAccel.ts
// ramps this on sustained scrolls.
export const WHEEL_SCROLL_STEP = 1

// Cell budget for an inline image in the transcript (see components/inlineImage.tsx).
// Mirrors hermes_cli/cli_inline_images.py _MAX_COLS/_MAX_ROWS (the classic CLI's budget); keep them equal.
export const INLINE_IMAGE_MAX_COLS = 64
export const INLINE_IMAGE_MAX_ROWS = 16
