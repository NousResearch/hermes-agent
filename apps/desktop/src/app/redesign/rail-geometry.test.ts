import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

import { PORTAL_RAIL_WIDTH } from '../shell/titlebar'

const SPACE = readFileSync(resolve(process.cwd(), 'src/app/redesign/tokens/space.css'), 'utf8')
const SHELL = readFileSync(resolve(process.cwd(), 'src/app/redesign/portal-shell.css'), 'utf8')

const declaration = (css: string, name: string) => {
  const match = css.match(new RegExp(`${name}:\\s*([^;]+);`))

  return match?.[1].trim()
}

const rule = (css: string, selector: string) => {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const match = css.match(new RegExp(`${escaped}\\s*\\{([^}]*)\\}`))

  return match?.[1] ?? ''
}

it('gives the rail room for a 40px target around a 20px glyph, centred under the macOS lights', () => {
  expect(declaration(SPACE, '--portal-rail-width')).toBe('5rem')
  expect(declaration(SPACE, '--portal-rail-button')).toBe('2.5rem')
  expect(declaration(SPACE, '--portal-rail-glyph')).toBe('1.25rem')
  // The band and the developer rail keep the 20px chrome glyph.
  expect(declaration(SPACE, '--portal-chrome-glyph')).toBe('1.25rem')
  // The band's lead mirrors the token in px.
  expect(PORTAL_RAIL_WIDTH).toBe(80)
})

it('paints the selected destination as a rounded 10% tile with a keyboard ring', () => {
  const destination = rule(SHELL, ":root[data-shell='portal'] [data-slot='global-nav'] .portal-chrome-button")

  expect(destination).toContain('inline-size: var(--portal-rail-button)')
  expect(destination).toContain('block-size: var(--portal-rail-button)')
  expect(destination).toContain('border-radius: var(--portal-radius-surface)')
  expect(destination).toContain('color: var(--portal-rail-ink)')

  const selected = SHELL.match(
    /\[data-slot='global-nav'\]\s+\.portal-chrome-button:is\(\[aria-current='page'\], \[aria-pressed='true'\]\)\s*\{([^}]*)\}/
  )?.[1]

  expect(selected).toContain('background-color: var(--portal-rail-fill-selected)')
  expect(selected).toContain('color: var(--portal-rail-ink-selected)')

  const focus = rule(
    SHELL,
    ":root[data-shell='portal'] [data-slot='global-nav'] .portal-chrome-button:focus-visible"
  )

  expect(focus).toContain('outline: var(--portal-focus-ring-width) solid var(--portal-focus-ring-color)')
})

it('keeps the rail glyph larger than the chrome family', () => {
  expect(rule(SHELL, ":root[data-shell='portal'] .portal-chrome-button")).toContain(
    'font-size: var(--portal-chrome-glyph)'
  )
  expect(
    rule(SHELL, ":root[data-shell='portal'] [data-slot='global-nav'] .portal-chrome-button .codicon[class*='codicon-']")
  ).toContain('font-size: var(--portal-rail-glyph)')
})

it('anchors the rail alert dot to the icon box at every width (HADESK-326)', () => {
  // Chrome buttons outside the nav (band, developer rail) keep their own pinned dot.
  const collapsed = rule(
    SHELL,
    ":root[data-shell='portal'] .portal-chrome-button > [data-slot='rail-alert']"
  )

  expect(collapsed).toContain('position: absolute')
  expect(collapsed).toContain('inset-block-start: 0.1875rem')
  expect(collapsed).toContain('inset-inline-end: 0.1875rem')

  // The global nav has one row tree: its dot rides the icon box's top-right corner at every width.
  const rowDot = rule(SHELL, ":root[data-shell='portal'] .portal-nav-row-dot")

  expect(rowDot).toContain('position: absolute')
  expect(rowDot).toContain('inset-block-start: -0.125rem')
  expect(rowDot).toContain('inset-inline-end: -0.25rem')
  expect(rowDot).toContain('box-shadow: 0 0 0 2px var(--portal-surface-canvas)')

  const iconDot = rule(SHELL, ":root[data-shell='portal'] .portal-nav-row-icon > [data-slot='rail-alert']")

  expect(iconDot).toContain('position: absolute')
  expect(iconDot).toContain('inset-block-start: -0.125rem')
  expect(iconDot).toContain('inset-inline-end: -0.25rem')

  for (const match of SHELL.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const selector = match[1] ?? ''
    const declarations = match[2] ?? ''

    if (selector.includes("[data-slot='rail-alert']") && declarations.includes('position: absolute')) {
      expect(selector).toMatch(
        /\.portal-chrome-button > \[data-slot='rail-alert'\]|\.portal-nav-row-icon > \[data-slot='rail-alert'\]/
      )
    }
  }

  // The news tint serves both layouts, so its rule must stay unscoped.
  expect(rule(SHELL, ":root[data-shell='portal'] [data-slot='rail-alert'][data-tone='news']")).toContain(
    'background: var(--portal-surface-brand)'
  )
})
