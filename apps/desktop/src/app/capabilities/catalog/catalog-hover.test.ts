// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

import { syncCatalogArcs } from './catalog-arc'

/** jsdom applies no cascade, so the redesign's flat-card contract is asserted on the source.
 *  Only rules gated on `:root[data-shell='portal']` are the redesign's; Classic keeps its aura. */
const CSS = readFileSync(resolve(process.cwd(), 'src/app/capabilities/catalog/catalog.css'), 'utf8')

const rule = (selector: string) => {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

  return CSS.match(new RegExp(`${escaped}\\s*\\{([^}]*)\\}`))?.[1] ?? ''
}

it('paints portal catalog cards as borderless fill-only surfaces, not a radial aura', () => {
  const card = rule(":root[data-shell='portal'] [data-catalog-card]")

  expect(card).toContain('border: 0')
  expect(card).toContain('background: var(--ui-bg-card)')
  expect(card).not.toContain('radial-gradient')
})

it('lifts only the card fill on hover and focus without adding a border', () => {
  const hover = rule(":root[data-shell='portal'] [data-catalog-card]:is(:hover, :focus-within)")

  expect(hover).toContain('var(--portal-surface-row-hover)')
  expect(hover).not.toContain('border-color')
})

it('renders no hover arc pseudo-element in the redesign', () => {
  expect(rule(":root[data-shell='portal'] [data-catalog-card]::after")).toContain('content: none')
})

afterEach(() => {
  vi.restoreAllMocks()
})

it('adds no arc listeners when the redesign disables them', () => {
  const add = vi.spyOn(document, 'addEventListener')
  const remove = vi.spyOn(document, 'removeEventListener')
  const release = syncCatalogArcs(false)

  expect(add).not.toHaveBeenCalled()

  release()

  expect(remove).not.toHaveBeenCalled()
})

it('still runs the shared sweep in Classic', () => {
  const add = vi.spyOn(document, 'addEventListener')
  const remove = vi.spyOn(document, 'removeEventListener')
  const release = syncCatalogArcs(true)

  expect(add).toHaveBeenCalledWith('pointerover', expect.any(Function))
  expect(add).toHaveBeenCalledWith('focusin', expect.any(Function))

  release()

  expect(remove).toHaveBeenCalledWith('pointerover', expect.any(Function))
  expect(remove).toHaveBeenCalledWith('focusin', expect.any(Function))
})
