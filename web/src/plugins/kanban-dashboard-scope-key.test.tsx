// @vitest-environment jsdom
/**
 * The G key on the REAL dashboard kanban plugin (`plugins/kanban/dashboard/dist/index.js`, evaluated
 * as-is in jsdom). G toggles the edge scope between the direct links and the whole group, as on the
 * desktop, and does it with or without a hovered card. The scope is read from the scope button's
 * `aria-pressed`. Shared harness: the default fixture (t_a, t_b feed t_c; t_c feeds t_d; t_e alone).
 */
import { act } from 'react'
import { describe, expect, it } from 'vitest'

import { en } from '../i18n/en'
import { installKanbanHarness } from './kanban-dashboard-harness'

const h = installKanbanHarness()

// The hint also names the O key that returns to the source card.
const HINT =
  'Hover a card and press P to pin its lines; G shows the whole group; \u2191/\u2193 step through linked cards off screen; O returns to the source card; Esc releases the pin.'

const scopeButton = () => document.querySelector<HTMLButtonElement>('[data-kanban-edges-scope]')
const scopePressed = () => scopeButton()?.getAttribute('aria-pressed')
const legend = () => document.querySelector<HTMLElement>('[data-kanban-edges-legend]')

// Keyboard events are dispatched on `target` (the board by default) and bubble, as in a browser.
const press = (key: string, init: KeyboardEventInit = {}, target: EventTarget = document.body) => {
  act(() => {
    target.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init }))
  })
}

const openHover = async () => {
  h.setConfig({ render_markdown: true, dependency_lines: 'hover' })
  await h.renderPlugin()
}

describe('kanban dashboard plugin: G key toggles the whole group', () => {
  it('G1: with a card hovered, g turns the scope on and a second g turns it back off', async () => {
    await openHover()
    h.hover('t_c')
    expect(scopePressed(), 'precondition: the default scope is direct').toBe('false')

    press('g')
    expect(scopePressed(), 'g must switch the scope to the whole group').toBe('true')

    press('g')
    expect(scopePressed(), 'a second g must switch the scope back to direct').toBe('false')
  })

  it('G2: an uppercase G (Shift+g) toggles the scope too', async () => {
    await openHover()
    h.hover('t_c')

    press('G', { shiftKey: true })
    expect(scopePressed(), 'Shift+g (key "G") must switch the scope to the whole group').toBe('true')
  })

  it('G3: without any hovered card, g still toggles the scope, as on the desktop', async () => {
    await openHover()
    expect(scopePressed(), 'precondition: no card is hovered and the scope is direct').toBe('false')

    press('g')
    expect(scopePressed(), 'g with no hovered card must still switch the scope to the whole group').toBe('true')
  })

  it('G4: g with a card pinned by P toggles the scope and the card stays pinned', async () => {
    await openHover()
    h.hover('t_c')
    press('p')
    const pinnedBefore = document.querySelector('[data-pinned="true"]')?.closest('[data-task-id]')?.getAttribute('data-task-id')
    expect(pinnedBefore, 'precondition: P pins the hovered card t_c').toBe('t_c')

    press('g')
    expect(scopePressed(), 'g on a pinned card must switch the scope').toBe('true')
    const pinnedAfter = document.querySelector('[data-pinned="true"]')?.closest('[data-task-id]')?.getAttribute('data-task-id')
    expect(pinnedAfter, 'g must not release the pin: t_c stays pinned').toBe('t_c')
  })

  it('G5: in off mode the key has no effect: no scope button and no edge drawn', async () => {
    h.setConfig({ render_markdown: true, dependency_lines: 'off' })
    await h.renderPlugin()
    h.hover('t_c')

    press('g')
    expect(scopeButton(), 'off mode: the scope button must not be rendered, so g cannot change it').toBeNull()
    expect(
      document.querySelectorAll('path[data-parent][data-child]').length,
      'off mode: g must not draw any dependency line'
    ).toBe(0)
  })

  it('G6a: g typed in an input does not toggle the scope', async () => {
    await openHover()
    h.hover('t_c')
    const input = document.createElement('input')
    document.body.appendChild(input)
    try {
      press('g', {}, input)
      expect(scopePressed(), 'g inside an input must not toggle the scope').toBe('false')
    } finally {
      input.remove()
    }
  })

  it('G6b: Ctrl+g does not toggle the scope', async () => {
    await openHover()
    h.hover('t_c')

    press('g', { ctrlKey: true })
    expect(scopePressed(), 'Ctrl+g must not toggle the scope').toBe('false')
  })

  it('G6c: g does not toggle the scope while a dialog is open', async () => {
    await openHover()
    h.hover('t_c')
    const dialog = document.createElement('div')
    dialog.setAttribute('role', 'dialog')
    document.body.appendChild(dialog)
    try {
      press('g')
      expect(scopePressed(), 'g while a role="dialog" is open must not toggle the scope').toBe('false')
    } finally {
      dialog.remove()
    }
  })

  it('G7: the scope button announces the G key with aria-keyshortcuts', async () => {
    await openHover()

    expect(scopeButton()?.getAttribute('aria-keyshortcuts'), 'the scope button must announce the G key').toBe('G')
  })

  it('G8: the English hint names G, and the legend shows that text', async () => {
    const enKanban = en.kanban as unknown as Record<string, string>
    expect(enKanban.dependencyKeysHint, 'en: kanban.dependencyKeysHint must name P, G and Esc').toBe(HINT)

    await openHover()
    expect(legend()?.textContent ?? '', 'the legend must show the updated keyboard hint').toContain(HINT)
  })
})
