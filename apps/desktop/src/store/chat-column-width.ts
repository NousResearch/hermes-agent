import { atom } from 'nanostores'

import { persistString, storedString } from '@/lib/storage'

/**
 * CHAT COLUMN WIDTH — how wide the conversation is allowed to get.
 *
 * The transcript and the composer share one measure (`--composer-width`), so
 * on a wide window a short line of prose ends up 1,400px from its first word
 * and the eye loses the return. A cap turns those pixels into gutters, and the
 * gutter is draggable: the value here is the ONE number the whole surface
 * reads, so a drag and the settings row can never disagree.
 *
 * `0` means "no cap" (full width) and is the only value without a px unit.
 */
// v2: the shipped default moved from 900 to 720. A v1 key would pin every
// existing install to the old measure, so the preference starts over — it is a
// column width, not data worth migrating.
const KEY = 'hermes.desktop.chat-column-width.v2'

export const CHAT_COLUMN_WIDTH_MIN = 420
export const CHAT_COLUMN_WIDTH_MAX = 1400
/** A comfortable measure for prose at the default text size (≈65 characters). */
export const CHAT_COLUMN_WIDTH_DEFAULT = 720

export const CHAT_COLUMN_WIDTH_PRESETS = [
  { id: 'full', width: 0 },
  { id: 'wide', width: 1000 },
  { id: 'comfortable', width: CHAT_COLUMN_WIDTH_DEFAULT },
  { id: 'narrow', width: 600 }
] as const

export type ChatColumnWidthPreset = (typeof CHAT_COLUMN_WIDTH_PRESETS)[number]['id']

export function clampChatColumnWidth(value: number): number {
  if (!Number.isFinite(value) || value <= 0) {
    return 0
  }

  return Math.round(Math.min(CHAT_COLUMN_WIDTH_MAX, Math.max(CHAT_COLUMN_WIDTH_MIN, value)))
}

function storedChatColumnWidth(): number {
  const raw = storedString(KEY)?.trim()

  // Absent or blank means "never chose" — `Number('')` is 0, which would read as
  // an explicit full-width choice and make a corrupt write look deliberate.
  if (!raw) {
    return CHAT_COLUMN_WIDTH_DEFAULT
  }

  const parsed = Number(raw)

  // An explicit `0` is a real choice (full width) and must survive a reload;
  // anything unreadable falls back to the default.
  return Number.isFinite(parsed) ? clampChatColumnWidth(parsed) : CHAT_COLUMN_WIDTH_DEFAULT
}

export const $chatColumnWidth = atom<number>(storedChatColumnWidth())

/** The cap as a CSS length: `100%` when uncapped, `<n>px` otherwise. */
export function chatColumnWidthCss(width: number): string {
  return width > 0 ? `${width}px` : '100%'
}

export function setChatColumnWidth(value: number): void {
  const width = clampChatColumnWidth(value)

  $chatColumnWidth.set(width)
}

export function resetChatColumnWidth(): void {
  setChatColumnWidth(CHAT_COLUMN_WIDTH_DEFAULT)
}

/** Paint a width onto the document without committing it (mid-drag frames). */
export function paintChatColumnWidth(value: number): void {
  if (typeof document !== 'undefined') {
    document.documentElement.style.setProperty(
      '--chat-column-max-width',
      chatColumnWidthCss(clampChatColumnWidth(value))
    )
  }
}

// Desktop-local presentation, independent of the window zoom and active profile.
// Only an explicit choice is written: an untouched default stays absent from
// storage, so a later change to the default reaches people who never set one.
if (typeof window !== 'undefined') {
  // `listen` skips the initial value, so paint it once up front: the CSS
  // default is `100%` and an untouched install must still get the cap.
  paintChatColumnWidth($chatColumnWidth.get())

  $chatColumnWidth.listen(width => {
    paintChatColumnWidth(width)
    persistString(KEY, width === CHAT_COLUMN_WIDTH_DEFAULT ? null : String(width))
  })
}
