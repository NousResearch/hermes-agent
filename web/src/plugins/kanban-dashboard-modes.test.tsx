// @vitest-environment jsdom
/**
 * Contract: the dashboard's dependency-lines modes and the `/config` key
 * `dashboard.kanban.dependency_lines` (off | hover | always, default hover).
 *
 * Runs the REAL `plugins/kanban/dashboard/dist/index.js` through the shared harness
 * (`kanban-dashboard-harness.ts`). The mode selector is expected to be a `<select>`
 * carrying `data-kanban-dependency-lines`, initialised from `/config`, session-only.
 */
import { resolve } from 'node:path'

import { act } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { LOCALE_META } from '../i18n'
import { installKanbanHarness } from './kanban-dashboard-harness'

const I18N_DIR = resolve(__dirname, '../i18n')

const modeSelect = () => document.querySelector<HTMLElement>('[data-kanban-dependency-lines]')

const currentMode = () => {
  const el = modeSelect()
  expect(el, 'the mode selector must carry data-kanban-dependency-lines').not.toBeNull()
  expect(el, 'the mode selector is assumed to be a <select> element').toBeInstanceOf(HTMLSelectElement)
  return (el as HTMLSelectElement).value
}

const chooseMode = (mode: string) => {
  const el = modeSelect() as HTMLSelectElement | null
  expect(el, 'the mode selector must carry data-kanban-dependency-lines').not.toBeNull()
  expect(el, 'the mode selector is assumed to be a <select> element').toBeInstanceOf(HTMLSelectElement)
  // Native setter so React's controlled <select> sees the change.
  const setValue = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!
  act(() => {
    setValue.call(el, mode)
    el!.dispatchEvent(new Event('change', { bubbles: true }))
  })
}

const expectMode = (mode: string) =>
  expect(currentMode(), `the selector must be initialised to '${mode}' from /config`).toBe(mode)

const cardRectReads = (rectCalls: { mock: { calls: unknown[][] } }) =>
  rectCalls.mock.calls.filter(([el]) => (el as Element).closest('[data-task-id]') !== null).length

describe('kanban dashboard plugin: dependency-lines modes', () => {
  const h = installKanbanHarness()

  it('"off": no edge, no dimming, and no card geometry read after hovering C for one frame', async () => {
    h.setConfig({ render_markdown: true, dependency_lines: 'off' })
    await h.renderPlugin()
    expectMode('off')

    h.hover('t_c')
    h.nextFrame()

    expect(h.pathPairs(), 'mode off: hovering C must draw no edge').toEqual([])
    expect(h.dimmedIds(), 'mode off: hovering C must dim no card').toEqual([])
    expect(cardRectReads(h.rectCalls), 'mode off: no getBoundingClientRect may be read on a card').toBe(0)
  })

  it('"always": the three edges are drawn without any hover and no card is dimmed', async () => {
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()
    await h.advance(50)
    expectMode('always')

    expect(h.pathPairs(), 'mode always: A>C, B>C and C>D must be drawn with no hover').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
    expect(h.dimmedIds(), 'mode always, no hover: no card may be dimmed').toEqual([])
  })

  it('"always" then hovering C for one frame: the three edges stay and only E is dimmed', async () => {
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()
    expectMode('always')

    h.hover('t_c')
    h.nextFrame()

    expect(h.pathPairs(), 'mode always + hover C: exactly A>C, B>C and C>D').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
    expect(h.dimmedIds(), 'mode always + hover C: E is the only card without a link to C').toEqual(['t_e'])
  })

  it('"always": three scroll events in one frame schedule a single requestAnimationFrame', async () => {
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()
    await h.advance(50)
    expectMode('always')

    const columns = document.querySelector<HTMLElement>('.hermes-kanban-columns')
    expect(columns, 'the scrollable columns container .hermes-kanban-columns must exist').not.toBeNull()
    const raf = vi.spyOn(window, 'requestAnimationFrame')
    raf.mockClear()

    act(() => {
      for (let i = 0; i < 3; i++) columns!.dispatchEvent(new Event('scroll'))
    })

    expect(raf.mock.calls.length, 'three scrolls in one frame must schedule exactly one rAF for the recalculation').toBe(1)
    raf.mockRestore()
  })

  it('switching the selector from hover to always draws the three edges without hover', async () => {
    h.setConfig({ render_markdown: true, dependency_lines: 'hover' })
    await h.renderPlugin()
    await h.advance(50)
    expectMode('hover')
    expect(h.pathPairs(), 'mode hover, no hover: no edge may be drawn').toEqual([])

    chooseMode('always')
    await h.advance(50)

    expect(currentMode(), 'the selector must now read always').toBe('always')
    expect(h.pathPairs(), 'after choosing always: A>C, B>C and C>D must be drawn with no hover').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
  })

  it('a backend without dependency_lines behaves as hover: selector reads hover, edges on the next frame of hover', async () => {
    h.setConfig({ render_markdown: true })
    await h.renderPlugin()
    await h.advance(50)
    expectMode('hover')

    h.hover('t_c')
    h.nextFrame()

    expect(h.pathPairs(), 'missing key must behave as hover: hovering C draws A>C, B>C and C>D').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
    expect(h.dimmedIds(), 'missing key must behave as hover: only E is dimmed').toEqual(['t_e'])
  })
})

describe('kanban dashboard plugin: dependency-lines labels', () => {
  const KEYS = ['dependencyLinesOff', 'dependencyLinesHover', 'dependencyLinesAlways'] as const

  const locales = Object.keys(LOCALE_META).map(id => `${id}.ts`)

  it('finds at least one locale file', () => {
    expect(locales.length, 'web/src/i18n must contain locale files').toBeGreaterThan(0)
  })

  for (const file of locales) {
    it(`${file} exports non-empty labels for the three dependency-lines modes`, async () => {
      const mod = (await import(/* @vite-ignore */ resolve(I18N_DIR, file))) as Record<string, unknown>
      const translations = Object.values(mod).find(v => typeof v === 'object' && v !== null) as
        | Record<string, unknown>
        | undefined
      expect(translations, `${file} must export a translations object`).toBeDefined()
      const kanban = (translations!.kanban ?? {}) as Record<string, unknown>
      for (const key of KEYS) {
        const label = kanban[key]
        expect(
          typeof label === 'string' && label.trim().length > 0,
          `${file}: kanban.${key} must be a non-empty string`
        ).toBe(true)
      }
    })
  }
})
