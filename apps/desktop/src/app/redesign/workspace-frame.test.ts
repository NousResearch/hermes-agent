import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

import { PORTAL_CHAT_BAR_HEIGHT, PORTAL_RAIL_TOP_DRAG, PORTAL_WORKSPACE_INSET_TOP } from '../shell/titlebar'

const SPACE = readFileSync(resolve(process.cwd(), 'src/app/redesign/tokens/space.css'), 'utf8')
const SHELL = readFileSync(resolve(process.cwd(), 'src/app/redesign/portal-shell.css'), 'utf8')

const declaration = (css: string, name: string) => css.match(new RegExp(`${name}:\\s*([^;]+);`))?.[1].trim()

const rule = (css: string, selector: string) => {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

  return css.match(new RegExp(`${escaped}\\s*\\{([^}]*)\\}`))?.[1] ?? ''
}

it('frames the workspace 6px from the window top, end and floor, flush at the rail', () => {
  expect(declaration(SPACE, '--portal-workspace-inset-top')).toBe('0.375rem')
  expect(declaration(SPACE, '--portal-workspace-inset-end')).toBe('0.375rem')
  expect(declaration(SPACE, '--portal-workspace-inset-bottom')).toBe('0.375rem')
  // The TS band reader mirrors the frame inset, and the chat bar is 48px.
  expect(PORTAL_WORKSPACE_INSET_TOP).toBe(6)
  expect(PORTAL_CHAT_BAR_HEIGHT).toBe(48)

  const frame = rule(SHELL, ":root[data-shell='portal'] [data-slot='layout-cover']")

  expect(frame).toContain('margin-block-start: var(--portal-workspace-inset-top)')
  expect(frame).toContain('margin-inline-end: var(--portal-workspace-inset-end)')
  expect(frame).toContain('margin-block-end: var(--portal-workspace-inset-bottom)')
  // No leading margin: the container is flush against the rail.
  expect(frame).not.toContain('margin-inline-start')
})

it('rounds only the outer frame and divides the columns with a 1px hairline', () => {
  const tree = rule(SHELL, ":root[data-shell='portal'] [data-slot='layout-tree']")

  expect(tree).toContain('overflow: clip')
  expect(tree).toContain('border-radius: var(--portal-radius-frame)')

  const divider = rule(SHELL, ":root[data-shell='portal'] [data-sash-overlap='trailing'] > span:first-child")

  expect(divider).toContain('background-color: var(--portal-stroke-divider)')
  expect(divider).toContain('opacity: 1')
})

it('insets a page card inside the same frame, with no window band above it', () => {
  const surface = rule(SHELL, ":root[data-shell='portal'] [data-overlay-surface][data-page-surface]")

  expect(surface).toContain('padding-block: var(--portal-workspace-inset-top) var(--portal-workspace-inset-bottom)')
  expect(surface).toContain('padding-inline-end: var(--portal-workspace-inset-end)')
})

it('keeps the pet clear of the global rail’s top drag strip', () => {
  // 4.9375rem at the 16px root; `windowTopDragInset` mirrors it for the pet clamp.
  expect(declaration(SPACE, '--portal-rail-top')).toBe('4.9375rem')
  expect(PORTAL_RAIL_TOP_DRAG).toBe(79)
  expect(rule(SHELL, ":root[data-shell='portal'] [data-slot='global-nav']::before")).toContain(
    'block-size: var(--portal-rail-top)'
  )
})
