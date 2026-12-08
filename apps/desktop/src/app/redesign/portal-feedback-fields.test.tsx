// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { cleanup, render } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeAll, describe, expect, it } from 'vitest'

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Kbd } from '@/components/ui/kbd'
import { Select, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Textarea } from '@/components/ui/textarea'

// The redesign restyles these primitives through their data slots (DESIGN.md "Still to unify" U9,
// U21–U23). jsdom runs the real cascade over the real stylesheets, so these read what a rule
// actually lands on the element: the selector has to match and out-rank the rules before it.
const STYLESHEETS = ['src/app/redesign/portal-controls.css', 'src/app/redesign/portal-pages.css']

// jsdom's CSSOM drops a var() given to the `border-color` shorthand (it keeps it on a longhand), so
// the sheets are read with that one shorthand spelled as its top longhand; `border-color` below reads
// `border-top-color`.
const jsdomReadable = (css: string) => css.replace(/([;{\s])border-color:/g, '$1border-top-color:')

const prop = (el: Element | null, name: string) =>
  el
    ? getComputedStyle(el)
        .getPropertyValue(name === 'border-color' ? 'border-top-color' : name)
        .trim()
    : ''

beforeAll(() => {
  for (const path of STYLESHEETS) {
    const style = window.document.createElement('style')
    style.textContent = jsdomReadable(readFileSync(resolve(process.cwd(), path), 'utf8'))
    window.document.head.appendChild(style)
  }
})

afterEach(() => {
  cleanup()
  delete window.document.documentElement.dataset.shell
})

function onPage(node: ReactNode, shell: 'portal' | 'classic' = 'portal') {
  if (shell === 'portal') {
    window.document.documentElement.dataset.shell = 'portal'
  }

  return render(<div data-page-surface="">{node}</div>).container
}

const FIELD_SIZES = ['xs', 'sm', 'default', 'lg'] as const

describe('U23 field sizes', () => {
  it('gives each Input size its own height on a redesign page', () => {
    const page = onPage(FIELD_SIZES.map(size => <Input aria-label={size} data-testid={size} key={size} size={size} />))

    const heights = FIELD_SIZES.map(size => prop(page.querySelector(`[data-testid='${size}']`), 'min-height'))

    expect(heights).toEqual(['1.5rem', '1.75rem', '2.25rem', '2.5rem'])
  })

  it('sizes an adorned Input by its group, the box the person sees', () => {
    const page = onPage(<Input aria-label="Budget" prefix="$" size="sm" />)

    expect(prop(page.querySelector("[data-slot='input-group']"), 'min-height')).toBe('1.75rem')
  })

  it('gives each SelectTrigger size its own height', () => {
    const page = onPage(
      FIELD_SIZES.map(size => (
        <Select key={size}>
          <SelectTrigger aria-label={size} data-testid={size} size={size}>
            <SelectValue />
          </SelectTrigger>
        </Select>
      ))
    )

    const heights = FIELD_SIZES.map(size => prop(page.querySelector(`[data-testid='${size}']`), 'min-height'))

    expect(new Set(heights).size).toBe(FIELD_SIZES.length)
    expect(heights[2]).toBe('2.25rem')
  })

  it('leaves the classic shell on its own sizing', () => {
    const page = onPage(<Input aria-label="xs" size="xs" />, 'classic')

    expect(prop(page.querySelector("[data-slot='input']"), 'min-height')).not.toMatch(/rem$/)
  })
})

describe('U23 invalid fields', () => {
  it('strokes an invalid Input, Textarea and SelectTrigger in danger', () => {
    const page = onPage(
      <>
        <Input aria-invalid aria-label="url" data-testid="input" />
        <Textarea aria-invalid aria-label="notes" data-testid="textarea" />
        <Select>
          <SelectTrigger aria-invalid aria-label="when" data-testid="select">
            <SelectValue />
          </SelectTrigger>
        </Select>
        <Input aria-label="ok" data-testid="valid" />
      </>
    )

    for (const id of ['input', 'textarea', 'select']) {
      expect(prop(page.querySelector(`[data-testid='${id}']`), 'border-color'), id).toBe('var(--portal-stroke-danger)')
    }

    expect(prop(page.querySelector("[data-testid='valid']"), 'border-color')).toBe('var(--portal-stroke-field)')
  })

  it('strokes an adorned Input group when the field inside it is invalid', () => {
    const page = onPage(<Input aria-invalid aria-label="Budget" prefix="$" />)

    expect(prop(page.querySelector("[data-slot='input-group']"), 'border-color')).toBe('var(--portal-stroke-danger)')
  })
})

describe('U21 badges', () => {
  it('paints status badges in the status inks and brand badges in the brand roles', () => {
    const page = onPage(
      (['default', 'solid', 'success', 'warn', 'destructive'] as const).map(variant => (
        <Badge data-testid={variant} key={variant} variant={variant}>
          {variant}
        </Badge>
      ))
    )

    const paint = (id: string) => {
      const el = page.querySelector(`[data-testid='${id}']`)

      return [prop(el, 'background-color'), prop(el, 'color')]
    }

    expect(paint('default')).toEqual(['var(--portal-surface-brand-card)', 'var(--portal-text-brand)'])
    expect(paint('solid')).toEqual(['var(--portal-surface-brand)', 'var(--portal-text-on-brand)'])
    expect(paint('success')).toEqual(['var(--portal-badge-online-fill)', 'var(--portal-status-online)'])
    expect(paint('warn')).toEqual(['var(--portal-badge-pending-fill)', 'var(--portal-status-pending)'])
    expect(paint('destructive')).toEqual(['var(--portal-surface-danger)', 'var(--portal-text-danger)'])
  })
})

describe('U22 alerts', () => {
  it('draws every Alert as the redesign card, with one status ink per variant', () => {
    const page = onPage(
      (['default', 'warning', 'success', 'destructive'] as const).map(variant => (
        <Alert data-testid={variant} key={variant} variant={variant}>
          <svg data-testid={`${variant}-icon`} />
          <AlertTitle>Title</AlertTitle>
          <AlertDescription>Body</AlertDescription>
        </Alert>
      ))
    )

    for (const variant of ['default', 'warning', 'success', 'destructive']) {
      const card = page.querySelector(`[data-testid='${variant}']`)

      expect(prop(card, 'background-color'), variant).toBe('var(--portal-surface-alert)')
      expect(prop(card, 'border-color'), variant).toBe('var(--portal-stroke-alert)')
      expect(prop(card, 'border-radius'), variant).toBe('var(--portal-radius-card)')
      expect(prop(card, 'box-shadow'), variant).toBe('none')
    }

    const inks = ['default', 'warning', 'success', 'destructive'].map(variant =>
      prop(page.querySelector(`[data-testid='${variant}-icon']`), 'color')
    )

    expect(inks).toEqual([
      'var(--portal-text-secondary)',
      'var(--portal-status-pending)',
      'var(--portal-status-online)',
      'var(--portal-text-danger)'
    ])
  })
})

describe('U9 keycaps', () => {
  const KEYCAP = {
    background: 'var(--portal-surface-keycap)',
    border: 'var(--portal-stroke-keycap)',
    radius: 'var(--portal-radius-control)',
    size: 'var(--portal-type-keycap-size)'
  }

  const keycap = (el: Element | null) => ({
    background: prop(el, 'background-color'),
    border: prop(el, 'border-color'),
    radius: prop(el, 'border-radius'),
    size: prop(el, 'font-size')
  })

  it('draws a page keycap as ink 4 under a 1px ink 14 rim, r3, at the keycap size', () => {
    const page = onPage(<Kbd>K</Kbd>)

    expect(keycap(page.querySelector("[data-slot='kbd']"))).toEqual(KEYCAP)
  })

  it('draws the New agent row keycaps the same way', () => {
    window.document.documentElement.dataset.shell = 'portal'
    const { container } = render(
      <div className="page-sidebar-panel">
        <button className="new-agent-row" type="button">
          <span className="portal-kbd">
            <Kbd size="sm">N</Kbd>
          </span>
        </button>
      </div>
    )

    const key = container.querySelector("[data-slot='kbd']")

    expect(keycap(key)).toEqual(KEYCAP)
    expect(prop(key, 'border-top-width')).toBe('1px')
  })
})
