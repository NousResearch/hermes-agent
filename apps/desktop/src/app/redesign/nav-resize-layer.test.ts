// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { afterEach, beforeEach, describe, expect, it } from 'vitest'

const LAYERS_CSS = readFileSync(resolve(process.cwd(), 'src/app/redesign/tokens/layers.css'), 'utf8')
const SHELL_CSS = readFileSync(resolve(process.cwd(), 'src/app/redesign/portal-shell.css'), 'utf8')

/** Extract top-level (non-`@media`) rule blocks matching the portal stacking contract so jsdom
 *  computes real CSS cascade winners without tripping on unsupported CSS nesting syntax. */
function extractTopLevelRules(css: string, selectorMatchers: readonly RegExp[]): string {
  const cleaned = css.replace(/\/\*[\s\S]*?\*\//g, '')
  const out: string[] = []
  let depth = 0
  let start = 0

  for (let i = 0; i < cleaned.length; i += 1) {
    const ch = cleaned[i]
    if (ch === '{') {
      if (depth === 0) {
        start = i
      }
      depth += 1
    } else if (ch === '}') {
      depth -= 1
      if (depth === 0) {
        const blockEnd = i + 1
        const headerStart = cleaned.lastIndexOf('}', start - 1) + 1
        const selector = cleaned.slice(headerStart, start).trim()
        if (!selector.startsWith('@') && selectorMatchers.some(re => re.test(selector))) {
          out.push(cleaned.slice(headerStart, blockEnd).trim())
        }
      }
    }
  }

  return out.join('\n')
}

function resolvedZIndex(el: HTMLElement): number {
  const raw = window.getComputedStyle(el).zIndex
  if (raw.startsWith('var(')) {
    const varName = raw.slice(4, -1).trim()
    const token = window.getComputedStyle(window.document.documentElement).getPropertyValue(varName).trim()
    return Number.parseInt(token, 10)
  }
  return Number.parseInt(raw, 10)
}

describe('portal global-nav resize handle stacking contract (HADESK-422)', () => {
  let styleEl: HTMLStyleElement
  let hostEl: HTMLDivElement

  beforeEach(() => {
    window.document.documentElement.setAttribute('data-shell', 'portal')
    styleEl = window.document.createElement('style')
    const relevantShell = extractTopLevelRules(SHELL_CSS, [
      /\[data-overlay-surface\]\[data-page-surface\]/,
      /\.portal-nav-resize-handle$/
    ])
    styleEl.textContent = `${LAYERS_CSS}\n${relevantShell}`
    window.document.head.appendChild(styleEl)
    hostEl = window.document.createElement('div')
    window.document.body.appendChild(hostEl)
  })

  afterEach(() => {
    hostEl.remove()
    styleEl.remove()
    window.document.documentElement.removeAttribute('data-shell')
    window.document.documentElement.removeAttribute('data-portal-sheet')
  })

  it('stacks the resize handle above full-page route overlays and strictly below z-50 sheets, menus, and popovers', () => {
    const nav = window.document.createElement('nav')
    nav.setAttribute('data-slot', 'global-nav')
    const handle = window.document.createElement('div')
    handle.className = 'portal-nav-resize-handle'
    nav.appendChild(handle)

    const pageOverlay = window.document.createElement('div')
    pageOverlay.setAttribute('data-overlay-surface', '')
    pageOverlay.setAttribute('data-page-surface', '')

    const sheetWithPageSurface = window.document.createElement('div')
    sheetWithPageSurface.setAttribute('data-page-surface', '')

    const routeTile = window.document.createElement('div')
    routeTile.setAttribute('data-overlay-surface', '')
    routeTile.setAttribute('data-page-surface', '')
    routeTile.setAttribute('data-in-tile', 'true')

    hostEl.append(nav, pageOverlay, sheetWithPageSurface, routeTile)

    const rootStyles = window.getComputedStyle(window.document.documentElement)
    const sheetScrimZ = Number.parseInt(rootStyles.getPropertyValue('--portal-layer-sheet-scrim'), 10)
    const sheetZ = Number.parseInt(rootStyles.getPropertyValue('--portal-layer-sheet'), 10)
    const statusBarZ = Number.parseInt(rootStyles.getPropertyValue('--portal-layer-status-bar'), 10)
    const sheetRailZ = Number.parseInt(rootStyles.getPropertyValue('--portal-layer-sheet-rail'), 10)

    const pageZ = resolvedZIndex(pageOverlay)
    const handleZ = resolvedZIndex(handle)

    // Full ordering invariant: sheet-scrim < sheet < page < nav-resize < 50 (z-50 sheets/menus/popovers/status-bar) < sheet-rail
    expect(sheetScrimZ).toBeLessThan(sheetZ)
    expect(sheetZ).toBeLessThan(pageZ)
    expect(pageZ).toBeLessThan(handleZ)
    expect(handleZ).toBeLessThan(50)
    expect(handleZ).toBeLessThan(statusBarZ)
    expect(statusBarZ).toBeLessThan(sheetRailZ)

    // Non-overlay sheets carrying data-page-surface (e.g. RoutineSheet) and split tiles stay unaffected.
    expect(window.getComputedStyle(sheetWithPageSurface).zIndex).toBe('auto')
    expect(window.getComputedStyle(routeTile).zIndex).toBe('auto')
  })

  it('yields the resize handle beneath open medium/narrow shell sheets', () => {
    const handle = window.document.createElement('div')
    handle.className = 'portal-nav-resize-handle'
    hostEl.appendChild(handle)

    expect(resolvedZIndex(handle)).toBeGreaterThan(45)

    window.document.documentElement.setAttribute('data-portal-sheet', 'sessions')
    const styles = window.getComputedStyle(handle)
    expect(styles.zIndex).toBe('auto')
    expect(styles.pointerEvents).toBe('none')
  })
})
