import { atom } from 'nanostores'

import { browserUiScale } from '@/lib/browser-zoom'

export const BASE_TERMINAL_FONT_SIZE = 11

export const DEFAULT_TERMINAL_FONT_FAMILY = "'JetBrains Mono', 'Cascadia Code', 'SF Mono', Menlo, Consolas, monospace"

/**
 * Resolve the emulator font size for the active Webapp UI scale. Because
 * `[data-xterm-host]` counter-zooms back to effective 1× CSS zoom so xterm's
 * WebGL canvas and pointer mapper stay in 1:1 coordinate space, scaling the
 * font size preserves perceived size with native-DPI glyph rendering.
 */
export function scaledTerminalFontSize(scale?: number): number {
  // Read `--browser-ui-scale` (via element-less browserUiScale()), not
  // `documentElement.currentCSSZoom`: in Blink, `currentCSSZoom` lags a live
  // `documentElement.style.zoom` write until the second animation frame, which
  // would leave `zoom.onChanged` reading the previous scale.
  const resolved = scale ?? (typeof document === 'undefined' ? 1 : browserUiScale())
  const factor = Number.isFinite(resolved) && resolved > 0 ? resolved : 1

  return Math.max(1, Math.round(BASE_TERMINAL_FONT_SIZE * factor * 100) / 100)
}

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

let terminalFontPrewarmStarted = false

/** Start warming the configured terminal face as soon as the shell is up.
 *
 *  The open path awaits the same faces, so a face that is not ready yet cannot
 *  mount on fallback metrics. The load is only the first family and the bundled
 *  face, not the system fallbacks in the stack. */
export function startTerminalFontPrewarm(): void {
  if (terminalFontPrewarmStarted) {
    return
  }

  terminalFontPrewarmStarted = true

  const warmCurrent = () => {
    void warmTerminalFontFamily(resolveTerminalFontFamily($terminalFontFamily.get()))
  }

  // subscribe() calls the listener once right away: that is the boot warm.
  $terminalFontFamily.subscribe(warmCurrent)
}

type FontFaceLoader = Pick<FontFaceSet, 'load'> & { check?: FontFaceSet['check'] }

function browserFontSet(): FontFaceLoader | undefined {
  return typeof document === 'undefined' ? undefined : document.fonts
}

const BUNDLED_TERMINAL_FACE = "'JetBrains Mono'"

const GENERIC_FAMILIES = new Set([
  'monospace',
  'ui-monospace',
  'serif',
  'sans-serif',
  'system-ui',
  'cursive',
  'fantasy'
])

/** The first family of a CSS stack as a `font` shorthand accepts it. A quoted
 *  name may hold commas; an unquoted one with an apostrophe (`Foo's Mono`) is
 *  quoted, or the shorthand would not parse. */
function firstFamily(stack: string): string {
  const first = /^\s*(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|[^,]*)/.exec(stack)?.[0].trim() ?? ''

  if (!first || /^['"]/.test(first) || GENERIC_FAMILIES.has(first.toLowerCase())) {
    return first
  }

  return quoteSingleFamily(first)
}

/** The face xterm will use, plus the bundled face when a custom first choice is not that. */
function facesToWarm(fontFamily: string): string[] {
  const first = firstFamily(fontFamily) || BUNDLED_TERMINAL_FACE
  const bare = first.replace(/^['"]|['"]$/g, '')

  if (bare === 'JetBrains Mono') {
    return [first]
  }

  return [first, BUNDLED_TERMINAL_FACE]
}

/** Warm the faces xterm will measure before WebGL builds its glyph texture atlas.
 *
 *  The stack passed to xterm still lists system fallbacks, but `fonts.load` of
 *  that whole list waits on faces that are not installed (Cascadia, SF Mono,
 *  Menlo). The first reveal was that wait. Only the first family and the
 *  bundled face decide the metrics. */
export async function warmTerminalFontFamily(
  fontFamily: string,
  fontSet: FontFaceLoader | undefined = browserFontSet()
): Promise<void> {
  if (!fontSet?.load) {
    return
  }

  const specs: string[] = []

  for (const face of facesToWarm(fontFamily)) {
    for (const descriptor of ['400', '700', 'italic 400']) {
      const spec = `${descriptor} 11px ${face}`

      // check() throws on a spec it cannot parse. Treat that as not ready:
      // load() below reports it inside allSettled, so the open path goes on.
      let ready = false

      try {
        ready = fontSet.check?.(spec) ?? false
      } catch {
        // see above
      }

      if (ready) {
        continue
      }

      specs.push(spec)
    }
  }

  if (specs.length === 0) {
    return
  }

  await Promise.allSettled(specs.map(spec => Promise.resolve().then(() => fontSet.load(spec))))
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
  options: { fontFamily?: string }
  rows: number
  refresh: (start: number, end: number) => void
}

interface ApplyTerminalFontOptions {
  clearTextureAtlas: () => void
  fit: () => void
  fontFamily: string
  isCurrent: () => boolean
  term: TerminalFontTarget
  warm?: (fontFamily: string) => Promise<void>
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
  fit()

  try {
    clearTextureAtlas()
  } catch {
    // WebGL context lost or uninitialized — the DOM fallback has no atlas.
  }

  if (term.rows > 0) {
    term.refresh(0, term.rows - 1)
  }

  return true
}
