import { atom } from 'nanostores'

export const DEFAULT_TERMINAL_FONT_FAMILY = "'JetBrains Mono', 'Cascadia Code', 'SF Mono', Menlo, Consolas, monospace"

export const TERMINAL_FONT_SUGGESTIONS = [
  'MesloLGS NF',
  'JetBrainsMono Nerd Font',
  'CaskaydiaCove Nerd Font',
  'FiraCode Nerd Font',
  'Hack Nerd Font',
  'SauceCodePro Nerd Font',
  'JetBrains Mono',
  'SF Mono',
  'Menlo',
  'Cascadia Code'
] as const

/** The profile-backed value as written in config.yaml. Empty means bundled default. */
export const $terminalFontFamily = atom('')

/** Profile-backed terminal font size. 11 is the long-standing built-in default. */
export const DEFAULT_TERMINAL_FONT_SIZE = 11
export const TERMINAL_FONT_SIZE_MIN = 8
export const TERMINAL_FONT_SIZE_MAX = 32
export const TERMINAL_FONT_SIZE_SUGGESTIONS = [10, 11, 12, 13, 14, 16, 18] as const

export const $terminalFontSize = atom<number>(DEFAULT_TERMINAL_FONT_SIZE)

/** Accept a config number, a numeric string, or nothing at all — always land in range. */
export function normalizeTerminalFontSize(value: unknown): number {
  if (typeof value !== 'number' && typeof value !== 'string') {
    return DEFAULT_TERMINAL_FONT_SIZE
  }

  const text = String(value).trim()

  if (!text) {
    return DEFAULT_TERMINAL_FONT_SIZE
  }

  const numeric = Number(text)

  // Blank sentinels (0, '') mean "unset"; everything else clamps into the band.
  if (!Number.isFinite(numeric) || numeric <= 0) {
    return DEFAULT_TERMINAL_FONT_SIZE
  }

  return Math.min(TERMINAL_FONT_SIZE_MAX, Math.max(TERMINAL_FONT_SIZE_MIN, Math.round(numeric)))
}

export function setTerminalFontSizeFromConfig(value: unknown): void {
  $terminalFontSize.set(normalizeTerminalFontSize(value))
}

export function normalizeTerminalFontFamily(value: unknown): string {
  return typeof value === 'string' ? value.trim() : ''
}

function quoteSingleFamily(value: string): string {
  return `'${value.replace(/\\/g, '\\\\').replace(/'/g, "\\'")}'`
}

/** Accept a friendly single family name or an authored CSS font stack. */
export function resolveTerminalFontFamily(value: unknown): string {
  const configured = normalizeTerminalFontFamily(value)

  if (!configured) {
    return DEFAULT_TERMINAL_FONT_FAMILY
  }

  const preferred = configured.includes(',') || /['"]/.test(configured) ? configured : quoteSingleFamily(configured)

  return `${preferred}, ${DEFAULT_TERMINAL_FONT_FAMILY}`
}

export function setTerminalFontFamilyFromConfig(value: unknown): void {
  $terminalFontFamily.set(normalizeTerminalFontFamily(value))
}

type FontFaceLoader = Pick<FontFaceSet, 'load'>

function browserFontSet(): FontFaceLoader | undefined {
  return typeof document === 'undefined' ? undefined : document.fonts
}

/** Warm every face xterm uses before WebGL builds its glyph texture atlas. */
export async function warmTerminalFontFamily(
  fontFamily: string,
  fontSet: FontFaceLoader | undefined = browserFontSet()
): Promise<void> {
  if (!fontSet?.load) {
    return
  }

  await Promise.allSettled(
    ['400', '700', 'italic 400'].map(descriptor =>
      Promise.resolve().then(() => fontSet.load(`${descriptor} 11px ${fontFamily}`))
    )
  )
}

/**
 * Wait for the newest requested family before mounting xterm. Config can arrive
 * after the terminal component renders; this loop prevents opening WebGL with
 * stale fallback metrics and then immediately rebuilding it.
 */
export async function prepareTerminalFontFamily(
  getLatest: () => string,
  isCurrent: () => boolean,
  warm: (fontFamily: string) => Promise<void> = warmTerminalFontFamily
): Promise<string | null> {
  let candidate = getLatest()

  while (isCurrent()) {
    await warm(candidate)

    if (!isCurrent()) {
      return null
    }

    const latest = getLatest()

    if (latest === candidate) {
      return candidate
    }

    candidate = latest
  }

  return null
}

export interface TerminalFontTarget {
  options: { fontFamily?: string; fontSize?: number }
  rows: number
  refresh: (start: number, end: number) => void
}

interface RepaintOptions {
  clearTextureAtlas: () => void
  fit: () => void
  term: TerminalFontTarget
}

interface ApplyTerminalFontOptions extends RepaintOptions {
  fontFamily: string
  isCurrent: () => boolean
  warm?: (fontFamily: string) => Promise<void>
}

/** xterm re-measures cells on its own; the WebGL atlas keyed by size/family must be rebuilt. */
function repaintTerminal({ clearTextureAtlas, fit, term }: RepaintOptions): void {
  fit()

  try {
    clearTextureAtlas()
  } catch {
    // WebGL context lost or uninitialized — the DOM fallback has no atlas.
  }

  if (term.rows > 0) {
    term.refresh(0, term.rows - 1)
  }
}

/** Apply a live font change without recreating the xterm instance or its PTY. */
export async function applyTerminalFontFamily({
  clearTextureAtlas,
  fit,
  fontFamily,
  isCurrent,
  term,
  warm = warmTerminalFontFamily
}: ApplyTerminalFontOptions): Promise<boolean> {
  await warm(fontFamily)

  if (!isCurrent()) {
    return false
  }

  term.options.fontFamily = fontFamily
  repaintTerminal({ clearTextureAtlas, fit, term })

  return true
}

interface ApplyTerminalFontSizeOptions extends RepaintOptions {
  isCurrent: () => boolean
  size: number
}

/** Same live path as the family: an option write plus an atlas rebuild, no PTY churn. */
export function applyTerminalFontSize({
  clearTextureAtlas,
  fit,
  isCurrent,
  size,
  term
}: ApplyTerminalFontSizeOptions): boolean {
  if (!isCurrent()) {
    return false
  }

  term.options.fontSize = size
  repaintTerminal({ clearTextureAtlas, fit, term })

  return true
}
