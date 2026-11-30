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

it('gives the rail room for a 40px target around a 22px glyph, centred under the macOS lights', () => {
  expect(declaration(SPACE, '--portal-rail-width')).toBe('4.5rem')
  expect(declaration(SPACE, '--portal-rail-button')).toBe('2.5rem')
  expect(declaration(SPACE, '--portal-rail-glyph')).toBe('1.375rem')
  // The band and the developer rail keep the 20px chrome glyph.
  expect(declaration(SPACE, '--portal-chrome-glyph')).toBe('1.25rem')
  // The band's lead mirrors the token in px.
  expect(PORTAL_RAIL_WIDTH).toBe(72)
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
