import type { Writable } from 'stream'

import { coerce } from 'semver'

import { env } from '../utils/env.js'
import { gte } from '../utils/semver.js'

import { getClearTerminalSequence } from './clearTerminal.js'
import type { Diff } from './frame.js'
import { cursorMove, cursorTo, eraseLines } from './termio/csi.js'
import { BSU, ESU, HIDE_CURSOR, SHOW_CURSOR } from './termio/dec.js'
import { link } from './termio/osc.js'

export type Progress = {
  state: 'running' | 'completed' | 'error' | 'indeterminate'
  percentage?: number
}

/**
 * Checks if the terminal supports OSC 9;4 progress reporting.
 * Supported terminals:
 * - ConEmu (Windows) - all versions
 * - Ghostty 1.2.0+
 * - iTerm2 3.6.6+
 *
 * Note: Windows Terminal interprets OSC 9;4 as notifications, not progress.
 */
export function isProgressReportingAvailable(): boolean {
  // Only available if we have a TTY (not piped)
  if (!process.stdout.isTTY) {
    return false
  }

  // Explicitly exclude Windows Terminal, which interprets OSC 9;4 as
  // notifications rather than progress indicators
  if (process.env.WT_SESSION) {
    return false
  }

  // ConEmu supports OSC 9;4 for progress (all versions)
  if (process.env.ConEmuANSI || process.env.ConEmuPID || process.env.ConEmuTask) {
    return true
  }

  const version = coerce(process.env.TERM_PROGRAM_VERSION)

  if (!version) {
    return false
  }

  // Ghostty 1.2.0+ supports OSC 9;4 for progress
  // https://ghostty.org/docs/install/release-notes/1-2-0
  if (process.env.TERM_PROGRAM === 'ghostty') {
    return gte(version.version, '1.2.0')
  }

  // iTerm2 3.6.6+ supports OSC 9;4 for progress
  // https://iterm2.com/downloads.html
  if (process.env.TERM_PROGRAM === 'iTerm.app') {
    return gte(version.version, '3.6.6')
  }

  return false
}

/**
 * Checks if the terminal supports DEC mode 2026 (synchronized output).
 * When supported, BSU/ESU sequences prevent visible flicker during redraws.
 */
export function isSynchronizedOutputSupported(env: NodeJS.ProcessEnv = process.env): boolean {
  // tmux parses and proxies every byte but doesn't implement DEC 2026.
  // BSU/ESU pass through to the outer terminal but tmux has already
  // broken atomicity by chunking. Skip to save 16 bytes/frame + parser work.
  if (env.TMUX) {
    return false
  }

  // Zellij is the same class of hazard as tmux: it sits between us and the
  // outer terminal, parsing/proxying (and chunking) the stream, so we can't
  // trust the outer terminal's DEC 2026 support advertised via TERM_PROGRAM
  // (e.g. WezTerm). Trusting it wraps frames in BSU/ESU that Zellij has
  // already broken atomicity on, repeating old frames into scrollback.
  // Zellij sets ZELLIJ to the session index (e.g. "0"), so guard on presence.
  if (env.ZELLIJ) {
    return false
  }

  const termProgram = env.TERM_PROGRAM
  const term = env.TERM

  // Modern terminals with known DEC 2026 support
  if (
    termProgram === 'iTerm.app' ||
    termProgram === 'WezTerm' ||
    termProgram === 'WarpTerminal' ||
    termProgram === 'ghostty' ||
    termProgram === 'contour' ||
    termProgram === 'vscode' ||
    termProgram === 'alacritty'
  ) {
    return true
  }

  // kitty sets TERM=xterm-kitty or KITTY_WINDOW_ID
  if (term?.includes('kitty') || env.KITTY_WINDOW_ID) {
    return true
  }

  // Ghostty may set TERM=xterm-ghostty without TERM_PROGRAM
  if (term === 'xterm-ghostty') {
    return true
  }

  // foot sets TERM=foot or TERM=foot-extra
  if (term?.startsWith('foot')) {
    return true
  }

  // Alacritty may set TERM containing 'alacritty'
  if (term?.includes('alacritty')) {
    return true
  }

  // Zed uses the alacritty_terminal crate which supports DEC 2026
  if (env.ZED_TERM) {
    return true
  }

  // Windows Terminal
  if (env.WT_SESSION) {
    return true
  }

  // VTE-based terminals (GNOME Terminal, Tilix, etc.) since VTE 0.68
  const vteVersion = env.VTE_VERSION

  if (vteVersion) {
    const version = parseInt(vteVersion, 10)

    if (version >= 6800) {
      return true
    }
  }

  return false
}

// -- XTVERSION-detected terminal name (populated async at startup) --
//
// TERM_PROGRAM is not forwarded over SSH by default, so env-based detection
// fails when the process runs remotely inside a VS Code integrated terminal.
// XTVERSION (CSI > 0 q → DCS > | name ST) goes through the pty — the query
// reaches the *client* terminal and the reply comes back through stdin.
// App.tsx fires the query when raw mode enables; setXtversionName() is called
// from the response handler. Readers should treat undefined as "not yet known"
// and fall back to env-var detection.

let xtversionName: string | undefined

/** Record the XTVERSION response. Called once from App.tsx when the reply
 *  arrives on stdin. No-op if already set (defend against re-probe). */
export function setXtversionName(name: string): void {
  if (xtversionName === undefined) {
    xtversionName = name
  }
}

/** True if running in an xterm.js-based terminal (VS Code, Cursor, Windsurf
 *  integrated terminals). Combines TERM_PROGRAM env check (fast, sync, but
 *  not forwarded over SSH) with the XTVERSION probe result (async, survives
 *  SSH — query/reply goes through the pty). Early calls may miss the probe
 *  reply — call lazily (e.g. in an event handler) if SSH detection matters. */
export function isXtermJs(): boolean {
  if (process.env.TERM_PROGRAM === 'vscode') {
    return true
  }

  return xtversionName?.startsWith('xterm.js') ?? false
}

export function needsAltScreenResizeScrollbackClear(env: NodeJS.ProcessEnv = process.env): boolean {
  return (env.TERM_PROGRAM ?? '').trim() === 'Apple_Terminal'
}

// -- OSC-detected terminal colors (populated async at startup) --
//
// Env heuristics (COLORFGBG, TERM_PROGRAM allow-lists) can't see the actual
// terminal colors — xterm.js hosts (VS Code / Cursor) set neither, so a
// light-themed editor terminal reads as "dark" and gets an unreadable
// palette. OSC 11 (background) and OSC 10 (foreground) ask the terminal
// directly; App.tsx fires both in the same startup batch as XTVERSION.
// The foreground matters because transparent profiles LIE about the
// background (xterm reports the unset default, pure black) while reporting
// the theme's real foreground — its luminance is the only trustworthy
// polarity signal on such hosts. Readers treat undefined as "not yet
// known / unsupported".

interface ReportedColorSlot {
  set(hex: string): void
  get(): string | undefined
  on(listener: (hex: string) => void): void
  /** Re-probe answer: records a value that DIFFERS from the current one and
   *  notifies `onChange` listeners (the terminal theme changed mid-session). */
  update(hex: string): void
  onChange(listener: (hex: string) => void): void
}

function reportedColorSlot(): ReportedColorSlot {
  let value: string | undefined
  const listeners = new Set<(hex: string) => void>()
  const changeListeners = new Set<(hex: string) => void>()

  return {
    // First writer wins (defend against re-probe).
    set(hex) {
      if (value !== undefined) {
        return
      }

      value = hex

      for (const listener of listeners) {
        listener(hex)
      }

      listeners.clear()
    },
    get: () => value,
    update(hex) {
      if (value === undefined) {
        this.set(hex)

        return
      }

      if (hex === value) {
        return
      }

      value = hex

      for (const listener of changeListeners) {
        listener(hex)
      }
    },
    onChange(listener) {
      changeListeners.add(listener)
    },
    // Fires immediately when already known, otherwise once on the reply.
    on(listener) {
      if (value !== undefined) {
        listener(value)

        return
      }

      listeners.add(listener)
    }
  }
}

const background = reportedColorSlot()
const foreground = reportedColorSlot()

/** Record the OSC 11 response. */
export const setTerminalBackgroundHex = (hex: string): void => background.set(hex)

/** The terminal's reported background as `#rrggbb`, or undefined if the
 *  reply hasn't arrived (or the terminal ignored the query). */
export const terminalBackgroundHex = (): string | undefined => background.get()

/** Subscribe to the background color. */
export const onTerminalBackground = (listener: (hex: string) => void): void => background.on(listener)

/** Record a re-probed OSC 11 answer (focus regain / color-scheme notice). */
export const updateTerminalBackgroundHex = (hex: string): void => background.update(hex)

/** Subscribe to mid-session background changes (fires only on a change). */
export const onTerminalBackgroundChange = (listener: (hex: string) => void): void => background.onChange(listener)

/** Record the OSC 10 response. */
export const setTerminalForegroundHex = (hex: string): void => foreground.set(hex)

/** The terminal's reported foreground as `#rrggbb`, or undefined if the
 *  reply hasn't arrived (or the terminal ignored the query). */
export const terminalForegroundHex = (): string | undefined => foreground.get()

/** Subscribe to the foreground color. */
export const onTerminalForeground = (listener: (hex: string) => void): void => foreground.on(listener)

/**
 * Parse an OSC color reply payload into `#rrggbb`.
 *
 * Terminals answer OSC 10/11 queries with X11 color specs: most commonly
 * `rgb:RRRR/GGGG/BBBB` (1-4 hex digits per channel, scaled to the channel
 * max), sometimes `rgba:...` (alpha ignored) or a plain `#hex` form.
 * Returns undefined for anything unrecognized.
 */
export function parseOscColor(data: string): string | undefined {
  const value = data.trim().toLowerCase()

  const scaled = (component: string): null | number => {
    if (!/^[0-9a-f]{1,4}$/.test(component)) {
      return null
    }

    const max = 16 ** component.length - 1

    return Math.round((parseInt(component, 16) / max) * 255)
  }

  const rgbMatch = /^rgba?:([0-9a-f]{1,4})\/([0-9a-f]{1,4})\/([0-9a-f]{1,4})(?:\/[0-9a-f]{1,4})?$/.exec(value)

  if (rgbMatch) {
    const channels = [rgbMatch[1]!, rgbMatch[2]!, rgbMatch[3]!].map(scaled)

    if (channels.every(c => c !== null)) {
      return '#' + channels.map(c => c!.toString(16).padStart(2, '0')).join('')
    }

    return undefined
  }

  const hexMatch = /^#?([0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{12})$/.exec(value)

  if (!hexMatch) {
    return undefined
  }

  const hex = hexMatch[1]!

  if (hex.length === 6) {
    return `#${hex}`
  }

  if (hex.length === 3) {
    return `#${hex[0]}${hex[0]}${hex[1]}${hex[1]}${hex[2]}${hex[2]}`
  }

  // 12-digit form: 4 digits per channel, take the top byte of each.
  return `#${hex.slice(0, 2)}${hex.slice(4, 6)}${hex.slice(8, 10)}`
}

// Terminals known to correctly implement the Kitty keyboard protocol
// (CSI >1u) and/or xterm modifyOtherKeys (CSI >4;2m) for ctrl+shift+<letter>
// disambiguation. We previously enabled unconditionally (#23350), assuming
// terminals silently ignore unknown CSI — but some terminals honor the enable
// and emit codepoints our input parser doesn't handle (notably over SSH and
// in xterm.js-based terminals like VS Code). tmux is allowlisted because it
// accepts modifyOtherKeys and doesn't forward the kitty sequence to the outer
// terminal.
const EXTENDED_KEYS_TERMINALS = ['iTerm.app', 'kitty', 'WezTerm', 'ghostty', 'tmux', 'windows-terminal', 'vscode']

/** True if this terminal correctly handles extended key reporting
 *  (Kitty keyboard protocol + xterm modifyOtherKeys). */
export function supportsExtendedKeys(): boolean {
  return EXTENDED_KEYS_TERMINALS.includes(env.terminal ?? '')
}

/** True when the Kitty keyboard protocol push (CSI >1u) must be skipped for
 *  this terminal even though extended keys are supported. Ghostty's Kitty
 *  disambiguate-mode implementation strips the Alt modifier from Backspace —
 *  Option+Backspace arrives as bare \x7f instead of CSI-u \x1b[127;3u —
 *  breaking backward-kill-word. Ghostty implements modifyOtherKeys correctly,
 *  so it gets only that push (mirrors cli.py's Ghostty exception). */
export function skipKittyKeyboardProtocol(): boolean {
  return env.terminal === 'ghostty'
}

/** True if the terminal scrolls the viewport when it receives cursor-up
 *  sequences that reach above the visible area. On Windows, conhost's
 *  SetConsoleCursorPosition follows the cursor into scrollback
 *  (microsoft/terminal#14774), yanking users to the top of their buffer
 *  mid-stream. WT_SESSION catches WSL-in-Windows-Terminal where platform
 *  is linux but output still routes through conhost. */
export function hasCursorUpViewportYankBug(): boolean {
  return process.platform === 'win32' || !!process.env.WT_SESSION
}

// Seeded at module load from env vars, then upgraded by the DECRQM probe.
//
// Env detection alone is blind over SSH: sshd forwards TERM but not
// TERM_PROGRAM, KITTY_WINDOW_ID, VTE_VERSION, WT_SESSION or ZED_TERM, so a
// remote session on a DEC 2026-capable terminal reads as unsupported
// (TERM normalizes to xterm-256color) and every frame paints un-atomically —
// visible tearing/flicker on exactly the terminals that could avoid it.
// DECRQM goes through the pty, so the query reaches the *client* terminal and
// the reply comes back on stdin — the same trick XTVERSION already uses.
// Readers must call isSyncOutputSupported() at use time, not snapshot it.
let syncOutputSupported = isSynchronizedOutputSupported()

/** True when frames may be wrapped in BSU/ESU (DEC 2026). */
export function isSyncOutputSupported(): boolean {
  return syncOutputSupported
}

/** Record the DECRQM mode-2026 probe result. Called from App.tsx when the
 *  reply arrives. Multiplexers are never upgraded: tmux/Zellij proxy the
 *  query to the outer terminal, so an affirmative reply describes the OUTER
 *  terminal while the multiplexer has already broken frame atomicity by
 *  re-chunking the stream (#66490). Downgrades always apply. */
export function setSynchronizedOutputSupported(supported: boolean): void {
  if (supported && (process.env.TMUX || process.env.ZELLIJ)) {
    return
  }

  syncOutputSupported = supported
}

export type Terminal = {
  stdout: Writable
  stderr: Writable
}

export function writeDiffToTerminal(
  terminal: Terminal,
  diff: Diff,
  skipSyncMarkers = false,
  onDrain?: () => void
): { bytes: number; backpressure: boolean } {
  // No output if there are no patches
  if (diff.length === 0) {
    return { bytes: 0, backpressure: false }
  }

  // BSU/ESU wrapping is opt-out to keep main-screen behavior unchanged.
  // Callers pass skipSyncMarkers=true when the terminal doesn't support
  // DEC 2026 (e.g. tmux) AND the cost matters (high-frequency alt-screen).
  const useSync = !skipSyncMarkers

  // Buffer all writes into a single string to avoid multiple write calls
  let buffer = useSync ? BSU : ''

  for (const patch of diff) {
    switch (patch.type) {
      case 'stdout':
        buffer += patch.content

        break

      case 'clear':
        if (patch.count > 0) {
          buffer += eraseLines(patch.count)
        }

        break

      case 'clearTerminal':
        buffer += getClearTerminalSequence()

        break

      case 'cursorHide':
        buffer += HIDE_CURSOR

        break

      case 'cursorShow':
        buffer += SHOW_CURSOR

        break

      case 'cursorMove':
        buffer += cursorMove(patch.x, patch.y)

        break

      case 'cursorTo':
        buffer += cursorTo(patch.col)

        break

      case 'carriageReturn':
        buffer += '\r'

        break

      case 'hyperlink':
        buffer += link(patch.uri)

        break

      case 'styleStr':
        buffer += patch.str

        break
    }
  }

  // Add synchronized update end and flush buffer
  if (useSync) {
    buffer += ESU
  }

  // Node's Writable.write returns false when the internal buffer is full
  // (backpressure). On a slow terminal parser that's the tell: we're
  // producing bytes faster than the outer terminal can consume them.
  // The 2-arg form attaches a drain callback that fires once the chunk
  // is actually flushed to the OS socket/pipe — giving us end-to-end
  // drain timing, not just "queued in Node".
  const wrote = onDrain ? terminal.stdout.write(buffer, () => onDrain()) : terminal.stdout.write(buffer)

  return { bytes: Buffer.byteLength(buffer, 'utf8'), backpressure: !wrote }
}
