/**
 * Tooltips of the off-screen arrows and of their counter on the REAL desktop board, and their translations.
 *
 * Port of the "arrow and counter tooltips" and "i18n keys" cases of
 * web/src/plugins/kanban-dashboard-hints.test.tsx. The desktop tooltips are the SDK `Tip` (Radix), so a
 * tooltip is read from the open tooltip element after a pointer hover and the Tip delay, never from a
 * `title` attribute. The keyboard hint and the pin tooltip already exist on desktop and are not repeated here.
 * Only the kanban REST layer is mocked. The assertions read the DOM only.
 */
import { cleanup, fireEvent } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setRuntimeI18nLocale } from '@/i18n/runtime'

import type * as KanbanApi from './api'
import { ABOVE, BELOW, boardOf, installNavHarness, scope, UP } from './board-dependency-navigation-test-utils'
import { KANBAN_LOCALES } from './i18n'

const fixture = vi.hoisted(() => ({ board: null as unknown }))

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 4 }],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => fixture.board),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] })),
  fetchTask: vi.fn(async () => null)
}))

const h = installNavHarness(board => {
  fixture.board = board
})

// S (ready) is hovered. Three linked cards are off screen: X1 above and X2 below in column 1, Z above in column 0.
const offScreenBoard = () =>
  boardOf(
    [
      ['ready', ['t_z']],
      ['running', ['t_x1', 't_x2', 't_u']],
      ['review', ['t_s']]
    ],
    [
      ['t_z', 't_s'],
      ['t_x1', 't_s'],
      ['t_x2', 't_s']
    ]
  )

const OFF_SCREEN_TIPS = { t_z: ABOVE, t_x1: ABOVE, t_x2: BELOW }

const openOffScreen = (locale = 'en') => h.open(offScreenBoard(), OFF_SCREEN_TIPS, 'hover', locale)

// Radix opens a tooltip on a mouse pointer move, after its hover delay.
const showTip = async (el: Element) => {
  fireEvent.pointerMove(el, { pointerType: 'mouse' })
  await h.advance(300)
}

// The tooltip content is portalled to the document body: read the one that is open.
const openTipText = () => scope().querySelector('[role="tooltip"]')?.textContent ?? null

const counterOf = () => h.bandRoot()?.querySelector<HTMLElement>('[data-nav-count]') ?? null

afterEach(() => {
  setRuntimeI18nLocale('en')
})

describe('kanban desktop board: arrow and counter tooltips', () => {
  it('gives each off-screen arrow a tooltip equal to its accessible name', async () => {
    await openOffScreen()
    h.hoverAndDraw('t_s')

    const buttons = [...(h.bandRoot()?.querySelectorAll<HTMLButtonElement>('button') ?? [])]
    expect(buttons.length, 'the band must render its two arrows').toBe(2)
    for (const button of buttons) {
      const label = button.getAttribute('aria-label')
      expect(label, 'each arrow must keep its accessible name').toBeTruthy()
      await showTip(button)
      expect(openTipText(), `the arrow "${label}" must show the same text as its tooltip`).toBe(label)
      await h.advance(1000)
    }
  })

  it('gives the counter a tooltip with the total before any selection, then with the position', async () => {
    await openOffScreen()
    h.hoverAndDraw('t_s')

    const count = counterOf()
    expect(count, 'the counter must be rendered').not.toBeNull()
    await showTip(count!)
    expect(openTipText(), 'before any selection the counter tooltip gives the total').toBe(
      '3 linked cards off screen'
    )
    await h.advance(1000)

    // Every linked card sits above the source here, so up is the step that moves: from the source it reaches the last one.
    h.bandStep(UP)
    await showTip(counterOf()!)
    expect(openTipText(), 'after one step the counter tooltip gives the position and the total').toBe(
      '3 of 3 linked cards off screen'
    )
  })
})

describe('kanban desktop board: navigation texts in every locale', () => {
  // The non-English locales of the plugin, as the plugin registers them.
  const LOCALES = Object.keys(KANBAN_LOCALES).filter(id => id !== 'en')

  for (const locale of LOCALES) {
    it(`${locale}: the arrow and the counter tooltips are translated, not the English text`, async () => {
      await openOffScreen()
      h.hoverAndDraw('t_s')
      const englishArrow = h.bandRoot()?.querySelector('button')?.getAttribute('aria-label') ?? ''

      // Remount the board under the provider of this locale.
      cleanup()
      await openOffScreen(locale)
      h.hoverAndDraw('t_s')

      const button = h.bandRoot()?.querySelector<HTMLButtonElement>('button')
      expect(button, `${locale}: the band must render in this locale`).not.toBeUndefined()
      const label = button!.getAttribute('aria-label') ?? ''
      expect(label.trim().length > 0, `${locale}: the arrow must have a non-empty accessible name`).toBe(true)
      expect(label, `${locale}: the arrow name must be translated, not the English text`).not.toBe(englishArrow)

      await showTip(counterOf()!)
      const countTip = openTipText() ?? ''
      expect(countTip.trim().length > 0, `${locale}: the counter tooltip must be non-empty`).toBe(true)
      expect(countTip, `${locale}: the counter tooltip must be translated, not the English text`).not.toMatch(
        /linked cards off screen/
      )
      expect(countTip, `${locale}: the counter tooltip must keep the total`).toMatch(/3/)
    })
  }
})
