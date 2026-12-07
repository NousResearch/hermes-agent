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
const sided = () => globalThis.document.querySelector<HTMLElement>('[data-sheet-side]')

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

  it.each(['connection-sheet', 'platform-sheet'])(
    'keeps the right-side marker when %s overrides data-slot',
    slot => {
      renderSheet(<SheetContent data-slot={slot}>body</SheetContent>)

      expect(sided()?.dataset.slot).toBe(slot)
      expect(sided()?.dataset.sheetSide).toBe('right')
    }
  )

  it('names a static right drawer’s side (the mobile sidebar) without animation', () => {
    renderSheet(<SheetContent data-sidebar="">body</SheetContent>)

    expect(content()?.dataset.sheetMotion).toBeUndefined()
    expect(content()?.dataset.sheetSide).toBe('right')
  })

  it('keeps the right-side marker when the mobile Sidebar overrides data-slot', () => {
    renderSheet(
      <SheetContent data-sidebar="" data-slot="sidebar">
        body
      </SheetContent>
    )

    expect(sided()?.dataset.slot).toBe('sidebar')
    expect(sided()?.dataset.sheetSide).toBe('right')
  })

  it('names a static left drawer’s side so only trailing sheets clear the caption band', () => {
    renderSheet(<SheetContent side="left">body</SheetContent>)

    expect(content()?.dataset.sheetSide).toBe('left')
  })
})

describe('right sheet caption clearance', () => {
  it('seats every right sheet below the band only on hosts whose native buttons hold the trailing edge', () => {
    const css = read('src/app/redesign/portal-floating.css')
    const rule = /:root\[data-shell='portal'\]\[data-window-controls-end\]\s*\[data-sheet-side='right'\]\s*\{([^}]*)\}/.exec(
      css
    )

    // The selector keys off the side marker alone: Connections, the platform/catalog drawers and the
    // mobile Sidebar override data-slot, so gating on [data-slot='sheet-content'] would miss them.
    expect(rule).not.toBeNull()
    expect(rule?.[1]).toContain('inset-block-start: var(--portal-sheet-inset-top);')
    // Both inset edges set: the panel stretches from the band down to the floor.
    expect(rule?.[1]).toContain('height: auto;')
  })

  it('floors the sheet inset at 34px, so a pre-nativeChrome frame still clears the OS band', () => {
    const css = read('src/app/redesign/portal-shell.css')

    // 2.125rem = 34px: the first max() argument wins over the frame's 6px band and a zero
    // --window-native-top until native chrome reports (then the physical overlay can raise it).
    expect(css).toContain(
      '--portal-sheet-inset-top: max(2.125rem, var(--titlebar-band-height, 0rem), var(--window-native-top, 0rem));'
    )
  })

  it('leaves the workspace frame inset alone so HADESK-278 owns the band', () => {
    const css = read('src/app/redesign/portal-shell.css')
    const gated = css.split('}').filter(part => part.includes('[data-window-controls-end]'))

    expect(gated.length).toBeGreaterThan(0)

    for (const rule of gated) {
      expect(rule).not.toContain('--portal-workspace-inset-top:')
    }
  })

  it('seats the right narrow overlay by its top edge, not inner padding', () => {
    const css = read('src/app/redesign/portal-shell.css')
    const rule = /\[data-window-controls-end\]\s*\[data-narrow-overlay-side='right'\]\s*\{([^}]*)\}/.exec(css)

    expect(rule?.[1]).toContain('inset-block-start: var(--portal-sheet-inset-top);')
    expect(rule?.[1]).toContain('height: auto;')
  })

  it('keeps the ordinary 6px inner padding on macOS, the browser and fullscreen', () => {
    const css = read('src/app/redesign/portal-shell.css')
    const rule =
      /:root\[data-shell='portal'\]:not\(\[data-window-controls-end\]\)\s*\[data-narrow-overlay-side='right'\]\s*\{([^}]*)\}/.exec(
        css
      )

    expect(rule?.[1]).toContain('padding-block-start: var(--portal-workspace-inset-top);')
  })
})
