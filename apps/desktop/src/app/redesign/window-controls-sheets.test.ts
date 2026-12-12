import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

// Self-drawn window controls on Windows/Linux: full-height right sheets with a lowered × and
// symmetrical top clearance. These are CSS/DOM contracts, so the test reads the sources (the
// jsdom suite cannot resolve the cascade).

const read = (path: string) => readFileSync(resolve(process.cwd(), 'src', path), 'utf8')
const stripComments = (source: string) => source.replace(/\/\*[\s\S]*?\*\//g, '')
const rung = (css: string, name: string) => {
  const match = css.match(new RegExp(`${name}:\\s*(\\d+);`))

  if (!match) {
    throw new Error(`missing ${name}`)
  }

  return Number(match[1])
}

describe('full-height right sheets under the window-controls bar', () => {
  const floating = stripComments(read('app/redesign/portal-floating.css'))

  it('pads every right sheet by its side attribute, custom data-slots included', () => {
    // ConnectionSheet / PlatformSheet / CatalogSheet / Sidebar replace data-slot, so the
    // attribute that always survives (added by both sheet content paths) is the selector.
    expect(floating).toMatch(
      /\[data-sheet-side='right'\]:not\(\.agent-sheet\)\s*\{\s*padding-block-start:\s*2\.125rem;/
    )
  })

  it('drops the sheet\'s own direct-child × 14px below the bar', () => {
    // Flow headers keep their own close button; only the sheet-level × is offset.
    expect(floating).toMatch(
      /\[data-sheet-side='right'\]:not\(\.agent-sheet\)\s*>\s*:is\(\.sheet-close-button,\s*\[data-slot='sheet-close'\]\)\s*\{\s*top:\s*calc\(2\.125rem \+ 0\.875rem\);/
    )
  })

  it('desktop: pads to the 54px cluster bottom (6px card inset + 48px chat bar)', () => {
    expect(floating).toMatch(
      /@media \(min-width: 640px\)[\s\S]*?\[data-sheet-side='right'\]:not\(\.agent-sheet\)\s*\{\s*padding-block-start:\s*calc\(var\(--portal-workspace-inset-top\) \+ var\(--portal-chat-bar-height\)\);/
    )
  })

  it('desktop: drops the direct-child × to 54px + 14px = 68px', () => {
    expect(floating).toMatch(
      /@media \(min-width: 640px\)[\s\S]*?\[data-sheet-side='right'\]:not\(\.agent-sheet\)\s*>\s*:is\(\.sheet-close-button,\s*\[data-slot='sheet-close'\]\)\s*\{\s*top:\s*calc\(var\(--portal-workspace-inset-top\) \+ var\(--portal-chat-bar-height\) \+ 0\.875rem\);/
    )
  })

  it('keeps the Radix right panels full height in both content paths', () => {
    const sheet = read('components/ui/sheet.tsx')

    // Animated right sheet and static right sheet both ride from the window's top edge.
    expect(sheet.match(/inset-y-0 right-0/g)).toHaveLength(2)
    expect(sheet).toContain('data-sheet-side="right"')
    expect(sheet).toContain('data-sheet-side={side}')
  })
})

describe('agent sheet math', () => {
  const css = stripComments(read('app/agent-settings/agent-settings.css'))

  it('stays full height behind the top-right cluster', () => {
    expect(css).toMatch(/\.agent-sheet\s*\{[^}]*inset-block:\s*0\.3125rem;/)
  })

  it('puts its top row 16px below the 34px bar (5px inset + 45px padding = 50px)', () => {
    expect(css).toMatch(
      /:root\[data-shell='portal'\]\[data-window-controls-end\]\s+\.agent-sheet\s*\{\s*padding-block-start:\s*calc\(2\.125rem \+ 0\.6875rem\);/
    )
  })

  it('uses the compact 16px rhythm when flush with the window top', () => {
    expect(css).toMatch(
      /@media \(max-width: 639\.98px\)[\s\S]*?\[data-window-controls-end\]\s+\.agent-sheet\s*\{\s*padding-block-start:\s*calc\(2\.125rem \+ 1rem\);/
    )
  })

  it('desktop: 5px inset + 65px padding puts the × at 70px, 16px below the 54px cluster', () => {
    expect(css).toMatch(
      /@media \(min-width: 640px\)[\s\S]*?\[data-window-controls-end\]\s+\.agent-sheet\s*\{\s*padding-block-start:\s*calc\(var\(--portal-workspace-inset-top\) \+ var\(--portal-chat-bar-height\) \+ 0\.6875rem\);/
    )
  })
})

describe('right narrow sheet', () => {
  it('keeps full height and clears the 34px bar with its top padding', () => {
    expect(stripComments(read('app/redesign/portal-shell.css'))).toMatch(
      /\[data-shell='portal'\]\[data-window-controls-end\]\s+\[data-narrow-overlay-side='right'\]\s*\{\s*padding-block-start:\s*2\.125rem;/
    )
  })

  it('desktop: pads the right pane sheet to the 54px cluster bottom', () => {
    expect(stripComments(read('app/redesign/portal-shell.css'))).toMatch(
      /@media \(min-width: 640px\)[\s\S]*?\[data-window-controls-end\]\s+\[data-narrow-overlay-side='right'\]\s*\{\s*padding-block-start:\s*calc\(var\(--portal-workspace-inset-top\) \+ var\(--portal-chat-bar-height\)\);/
    )
  })

  it('keeps the overlay full height in the renderer markup', () => {
    const component = read('components/pane-shell/tree/renderer/narrow-overlays.tsx')

    expect(component).toContain("'absolute inset-y-0 z-40 flex flex-col overflow-hidden")
  })
})

describe('portal desktop caption symmetry', () => {
  const shell = stripComments(read('app/redesign/portal-shell.css'))

  it('seats the cluster inside the card top/end insets at the 48px header row', () => {
    const rule = shell.match(
      /:root\[data-shell='portal'\]\[data-window-controls-end\]\s+\[data-window-controls\]\s*\{([^}]*)\}/
    )?.[1]

    expect(rule).toBeDefined()
    expect(rule).toContain('top: calc(var(--portal-workspace-inset-top) + 1px);')
    expect(rule).toContain('right: calc(var(--portal-workspace-inset-end) + 1px);')
    expect(rule).toContain('height: var(--portal-chat-bar-height);')
    // 6px inset + 1px frame stroke + 48 / 2 = 31px, the header row's own centreline.
    expect(rule).toContain('border-top-right-radius: calc(var(--portal-radius-frame) - 1px);')
  })

  it('stops both desktop and compact top drag bands before the trailing window controls', () => {
    const matches = [...shell.matchAll(/:root\[data-shell='portal'\]\s+\[data-contrib-shell\]::before\s*\{([^}]*)\}/g)]

    expect(matches.length).toBeGreaterThanOrEqual(2)

    for (const match of matches) {
      expect(match[1]).toContain('right: var(--window-controls-right, 0px);')
    }
  })

  it('carves trailing window controls out of panel-header, simple-toggle, overview, and RTL nav drag bands', () => {
    const overview = stripComments(read('app/redesign/overview-pane.css'))

    expect(shell).toMatch(
      /\[data-tree-group\]\[data-window-top\]\[data-window-end\]\s*>\s*\[data-panel-header\]::before\s*\{[^}]*right:\s*var\(--window-controls-right,\s*0px\);/
    )
    expect(shell).toMatch(
      /\[data-tree-group\]\[data-window-top\]\[data-window-end\]\s*>\s*\.portal-simple-panel-toggle-wrap::before\s*\{[^}]*right:\s*var\(--window-controls-right,\s*0px\);/
    )
    expect(shell).toMatch(
      /:root\[dir='rtl'\]\[data-shell='portal'\]\[data-window-controls-end\]\s+\[data-slot='global-nav'\]::before\s*\{[^}]*right:\s*var\(--window-controls-right,\s*0px\);/
    )
    expect(overview).toMatch(
      /\[data-tree-group\]\[data-window-top\]\[data-window-end\]:not\(\[data-zone-header\]\)\s+\.portal-overview\[data-top-drag\]::before\s*\{[^}]*right:\s*var\(--window-controls-right,\s*0px\);/
    )
  })
})

describe('caption cluster paint order', () => {
  const globals = stripStyles()

  it('stays reachable above every sheet, modal and boot/blocking surface', () => {
    const controls = rung(globals, '--z-window-controls')

    for (const rungName of [
      '--z-modal',
      '--z-over-modal',
      '--z-over-modal-content',
      '--z-switcher',
      '--z-connecting',
      '--z-onboarding',
      '--z-onboarding-popover',
      '--z-setup',
      '--z-crash'
    ]) {
      expect(controls).toBeGreaterThan(rung(globals, rungName))
    }
  })
})

function stripStyles(): string {
  return stripComments(readFileSync(resolve(process.cwd(), 'src', 'styles.css'), 'utf8'))
}
