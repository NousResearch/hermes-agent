import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

/** Light/Dark is a layout input for "Make it yours": `artworksFor('light')` offers two artworks,
 *  `artworksFor('dark')` ten, so the stage-wide row gets wider and narrower under the column as the
 *  mode flips. None of that may reach the layout: the column is centred by auto margins, and a
 *  horizontal scroll range (the old implicit `overflow-x: auto` from `overflow-y: auto`) would let a
 *  focus/scroll offset ride it off-centre and off the right edge (HADESK-248). */
const CSS = readFileSync(resolve(process.cwd(), 'src/app/discovery/discovery.css'), 'utf8')

const rule = (selector: string) => {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

  return CSS.match(new RegExp(`${escaped}\\s*\\{([^}]*)\\}`))?.[1] ?? ''
}

it('keeps the splash a vertical-only scroller, with no horizontal offset to shift the column', () => {
  const splash = rule(":root[data-shell='portal'] .discovery-splash")

  expect(splash).toContain('overflow-y: auto')
  // The explicit clip must win over the auto the browser infers for the other axis.
  expect(splash).toContain('overflow-x: clip')
  expect(splash).not.toMatch(/overflow:\s*auto/)
})

it('clips the stage-wide artwork bleed at the splash layer instead of scrolling an ancestor', () => {
  expect(rule(":root[data-shell='portal'] .discovery-splash-layer")).toContain('overflow: clip')
})

it('centres the 640 column and keeps the mode-dependent artwork row out of its width', () => {
  const splash = rule(":root[data-shell='portal'] .discovery-splash")
  const welcome = rule(":root[data-shell='portal'] .discovery-welcome")

  expect(splash).toContain('display: flex')
  expect(splash).toContain('flex: 1')
  expect(splash).toContain('min-width: 0')
  expect(welcome).toContain('inline-size: min(var(--portal-column-landing), 100%)')
  expect(welcome).toContain('min-inline-size: 0')
  expect(welcome).toContain('margin-inline: auto')
})

it('keeps the artwork fieldset, shell, and track constrained so cards never push the column off-centre', () => {
  const fieldset = rule(":root[data-shell='portal'] .discovery-artworks")
  const shell = rule(":root[data-shell='portal'] .discovery-artworks-shell")
  const track = rule(":root[data-shell='portal'] .discovery-artworks-track")

  // Native <fieldset> defaults to min-inline-size: min-content; without min-inline-size: 0 on both
  // the fieldset and the shell wrapper, the 11-card track expands the 640 column off to the right.
  expect(fieldset).toContain('min-inline-size: 0')
  expect(shell).toContain('min-inline-size: 0')
  expect(track).toContain('overflow-x: auto')
  // A row that can be stage-wide must never feed its content width back into the column's layout.
  expect(track).toContain('margin-inline: calc(-1 * var(--discovery-bleed))')
})
it('measures the bleed against the splash scrollport, not the wider splash layer', () => {
  const welcome = rule(":root[data-shell='portal'] .discovery-welcome")

  // The layer is the container-query box; the scroller inside it is 0.5rem narrower for its
  // vertical scrollbar. Using the layer alone left the row wider than the scrollport, i.e. exactly
  // the horizontal range a mode switch could then scroll.
  expect(welcome).toContain('--discovery-stage: calc(100cqi - var(--portal-scrollbar-size))')
  expect(welcome).toContain(
    '--discovery-bleed: calc((var(--discovery-stage) - min(var(--portal-column-landing), var(--discovery-stage))) / 2)'
  )
})
