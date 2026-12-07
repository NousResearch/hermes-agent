import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { cleanup, render } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'

import { Sheet, SheetContent } from './sheet'

const read = (path: string) =>
  readFileSync(resolve(process.cwd(), path), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')

const content = () => globalThis.document.querySelector<HTMLElement>('[data-slot="sheet-content"]')

function renderSheet(node: ReactNode) {
  return render(
    <I18nProvider>
      <Sheet open>{node}</Sheet>
    </I18nProvider>
  )
}

afterEach(cleanup)

describe('sheet side', () => {
  it('names the animated right drawer’s side so the caption clearance can target it', () => {
    renderSheet(<SheetContent>body</SheetContent>)

    expect(content()?.dataset.sheetMotion).toBe('right')
    expect(content()?.dataset.sheetSide).toBe('right')
  })

  it('names a static right drawer’s side (the mobile sidebar) without animation', () => {
    renderSheet(<SheetContent data-sidebar="">body</SheetContent>)

    expect(content()?.dataset.sheetMotion).toBeUndefined()
    expect(content()?.dataset.sheetSide).toBe('right')
  })

  it('names a static left drawer’s side so only trailing sheets clear the caption band', () => {
    renderSheet(<SheetContent side="left">body</SheetContent>)

    expect(content()?.dataset.sheetSide).toBe('left')
  })
})

describe('right sheet caption clearance', () => {
  it('seats the sheet below the band only on hosts whose native buttons hold the trailing edge', () => {
    const css = read('src/app/redesign/portal-floating.css')
    const rule =
      /:root\[data-shell='portal'\]\[data-window-controls-end\]\s*\[data-slot='sheet-content'\]\[data-sheet-side='right'\]\s*\{([^}]*)\}/.exec(
        css
      )

    // macOS (lights on the left), the browser and fullscreen never carry the attribute, so the
    // selector only matches Windows/Linux/WSLg — the top edge and the × start under `- □ ×`.
    expect(rule?.[1]).toContain('inset-block-start: var(--portal-workspace-inset-top);')
    // Both inset edges set: the panel stretches from the band down to the floor.
    expect(rule?.[1]).toContain('height: auto;')
  })

  it('clears the top edge only under the Windows/Linux attribute — macOS and web stay put', () => {
    const css = read('src/app/redesign/portal-shell.css')
    // The raised frame inset and every rule that reads it sit behind the marker; without it the
    // 6px frame (macOS traffic lights live in the rail) and the browser's band are untouched.
    const raisedInset =
      /:root\[data-shell='portal'\]\[data-window-controls-end\][^{]*\{[^}]*--portal-workspace-inset-top[^}]*\}/.exec(
        css
      )
    expect(raisedInset).not.toBeNull()

    // No unconditional rule re-seats sheets by the native overlay either.
    const floating = read('src/app/redesign/portal-floating.css')
    const sheetTops = floating
      .split('}')
      .filter(part => /\[data-slot='sheet-content'\]/.test(part) && /inset-block-start/.test(part))

    expect(sheetTops.length).toBeGreaterThan(0)

    for (const rule of sheetTops) {
      expect(rule).toContain('[data-window-controls-end]')
    }
  })

  it('clears the taller of the logical band and the physical overlay (low zoom clamp)', () => {
    const css = read('src/app/redesign/portal-shell.css')
    const rule = /:root\[data-shell='portal'\]\[data-window-controls-end\]\s*\{([^}]*)\}/.exec(css)

    expect(rule?.[1]).toContain(
      '--portal-workspace-inset-top: max(var(--titlebar-band-height, 2.125rem), var(--window-native-top, 0rem));'
    )
  })
})
