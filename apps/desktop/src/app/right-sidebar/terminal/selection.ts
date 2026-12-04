import type { ITheme, Terminal } from '@xterm/xterm'
import type { CSSProperties } from 'react'

import { browserUiScale } from '@/lib/browser-zoom'
import { isComposerChord } from '@/lib/keybinds/chords'
import { isMacPlatform } from '@/lib/platform'
import type { DesktopTerminalPalette } from '@/themes/types'

// VS Code's default integrated-terminal palette (terminalColorRegistry.ts) — a
// fixed table per theme type, not luminance-derived. Light/dark diverge on
// purpose so each stays legible (e.g. mustard yellow on white).
const DARK_THEME: ITheme = {
  background: '#1e1e1e',
  foreground: '#cccccc',
  cursor: '#cccccc',
  cursorAccent: '#1e1e1e',
  selectionBackground: '#264f7866',
  black: '#000000',
  red: '#cd3131',
  green: '#0dbc79',
  yellow: '#e5e510',
  blue: '#2472c8',
  magenta: '#bc3fbc',
  cyan: '#11a8cd',
  white: '#e5e5e5',
  brightBlack: '#666666',
  brightRed: '#f14c4c',
  brightGreen: '#23d18b',
  brightYellow: '#f5f543',
  brightBlue: '#3b8eea',
  brightMagenta: '#d670d6',
  brightCyan: '#29b8db',
  brightWhite: '#e5e5e5'
}

const LIGHT_THEME: ITheme = {
  background: '#ffffff',
  foreground: '#333333',
  cursor: '#333333',
  cursorAccent: '#ffffff',
  selectionBackground: '#add6ff80',
  black: '#000000',
  red: '#cd3131',
  green: '#00bc00',
  yellow: '#949800',
  blue: '#0451a5',
  magenta: '#bc05bc',
  cyan: '#0598bc',
  white: '#555555',
  brightBlack: '#666666',
  brightRed: '#cd3131',
  brightGreen: '#14ce14',
  brightYellow: '#b5ba00',
  brightBlue: '#0451a5',
  brightMagenta: '#bc05bc',
  brightCyan: '#0598bc',
  brightWhite: '#a5a5a5'
}

// Palette by painted mode, optionally overlaid with an imported theme's ANSI
// palette (Solarized terminal for the Solarized skin, etc.). `palette` only
// fills the slots it defines, so a partial import keeps the mode defaults for
// the rest. `background` is a fallback only — withSurface swaps in the live skin
// surface at runtime (keeping transparency); minimumContrastRatio keeps colors
// crisp against it.
export function terminalTheme(mode: 'light' | 'dark', palette?: DesktopTerminalPalette): ITheme {
  const base = mode === 'dark' ? DARK_THEME : LIGHT_THEME

  if (!palette) {
    return base
  }

  const overlay = { ...base } as Record<string, string>

  for (const [slot, value] of Object.entries(palette)) {
    if (value) {
      overlay[slot] = value
    }
  }

  return overlay as ITheme
}

// One probe per turn. Mounting the user terminal and the agent mirror each
// resolved the surface, and each probe flushed layout. The theme effect reads
// again on the next frame, after ThemeProvider has repainted the CSS variables,
// so the cache dies at that frame instead of keeping the pre-paint color.
let cachedSurface: string | null = null
let surfaceCacheFrame = 0

function dropSurfaceCacheNextFrame(): void {
  if (surfaceCacheFrame !== 0 || typeof window === 'undefined' || typeof window.requestAnimationFrame !== 'function') {
    return
  }

  surfaceCacheFrame = window.requestAnimationFrame(() => {
    cachedSurface = null
    surfaceCacheFrame = 0
  })
}

// Resolve --ui-terminal-surface-background (a color-mix on the skin seed) to a
// concrete color for the WebGL renderer + contrast clamp. Custom props don't
// resolve via getComputedStyle, so probe a real background-color. Read AFTER
// applyTheme repaints (mount / rAF post-change) or it lags a frame behind.
export function resolveSurfaceColor(fallback: string): string {
  if (cachedSurface !== null) {
    return cachedSurface
  }

  if (typeof document === 'undefined' || !document.body) {
    return fallback
  }

  const probe = document.createElement('span')
  probe.style.cssText =
    'position:absolute;visibility:hidden;pointer-events:none;background-color:var(--ui-terminal-surface-background)'
  document.body.appendChild(probe)
  const resolved = getComputedStyle(probe).backgroundColor
  probe.remove()
  const surface = resolved && resolved !== 'rgba(0, 0, 0, 0)' ? resolved : fallback

  cachedSurface = surface
  dropSurfaceCacheNextFrame()

  return surface
}

export { isMacPlatform }

/** Whether this terminal session should own a global ⌘/Ctrl+L keydown.
 *  `active` gates the fanout: every open tab stays mounted, so an inactive
 *  tab must never claim the press (#76116). */
export function shouldOwnAddSelectionShortcut(event: KeyboardEvent, opts: { active: boolean; hasSelection: boolean }) {
  return opts.active && opts.hasSelection && isComposerChord(event)
}

export function terminalSelectionLabel(term: Terminal, shellName: string, text: string) {
  const pos = term.getSelectionPosition()

  if (pos) {
    return pos.start.y === pos.end.y ? `${shellName}:${pos.start.y}` : `${shellName}:${pos.start.y}-${pos.end.y}`
  }

  const lines = Math.max(1, text.trim().split(/\r?\n/).length)

  return `${shellName}:${lines} line${lines === 1 ? '' : 's'}`
}

export function terminalSelectionAnchor(host: HTMLDivElement): CSSProperties | null {
  const rect = Array.from(host.querySelectorAll<HTMLElement>('.xterm-selection div'))
    .map(node => node.getBoundingClientRect())
    .filter(r => r.width > 0 && r.height > 0)
    .at(-1)

  if (!rect) {
    return null
  }

  const parent = host.parentElement
  const parentRect = parent?.getBoundingClientRect()
  const anchor = parent && parentRect && parentRect.width > 0 && parentRect.height > 0 ? parent : host
  const anchorRect = anchor === parent && parentRect ? parentRect : host.getBoundingClientRect()
  const scale = browserUiScale(anchor, anchorRect)
  const width = anchorRect.width > 0 ? anchorRect.width / scale : host.clientWidth
  const height = anchorRect.height > 0 ? anchorRect.height / scale : host.clientHeight
  const buttonWidth = 128
  const left = Math.min(Math.max((rect.left - anchorRect.left) / scale, 8), Math.max(8, width - buttonWidth - 8))
  const top = Math.min(Math.max((rect.bottom - anchorRect.top) / scale + 4, 8), Math.max(8, height - 34))

  return { left, top }
}
