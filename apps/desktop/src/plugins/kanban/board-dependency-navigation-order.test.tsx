/**
 * One reading order for the linked cards off screen, on the REAL desktop kanban board.
 *
 * Reading order: linked cards sorted by column index, then by top. Down steps forward through that
 * list, up steps back, with no wrap at either end. One navigation band, on the right edge of its
 * carrier. Arrow keys do what the buttons do. Only the kanban REST layer is mocked.
 */
import { act, fireEvent } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { resetBinding, setBinding } from '@/store/keybinds'

import type * as KanbanApi from './api'
import { $dependencyLines } from './api'
import { ABOVE, BELOW, boardOf, DOWN, installNavHarness, scope, UP } from './board-dependency-navigation-test-utils'
import { KANBAN_LOCALES } from './i18n'

const fixture = vi.hoisted(() => ({ board: null as unknown }))

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 20 }],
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

// Source S in column 1, middle of the board. Linked cards: a (col 0, top), b (col 0, bottom),
// c (col 1, above S), d (col 1, below S), e (col 2, top), f (col 3, bottom).
// Reading order: L = [a, b, c, d, e, f], and the source sits at p = 3.
const readingBoard = () =>
  boardOf(
    [
      ['ready', ['t_a', 't_b']],
      ['running', ['t_s', 't_c', 't_d']],
      ['review', ['t_e']],
      ['done', ['t_f']]
    ],
    [
      ['t_a', 't_s'],
      ['t_b', 't_s'],
      ['t_s', 't_c'],
      ['t_s', 't_d'],
      ['t_e', 't_s'],
      ['t_s', 't_f']
    ]
  )

// The same board without e (in review): the removed card is the one a test selects with two down steps.
const boardWithoutE = () =>
  boardOf(
    [
      ['ready', ['t_a', 't_b']],
      ['running', ['t_s', 't_c', 't_d']],
      ['review', []],
      ['done', ['t_f']]
    ],
    [
      ['t_a', 't_s'],
      ['t_b', 't_s'],
      ['t_s', 't_c'],
      ['t_s', 't_d'],
      ['t_s', 't_f']
    ]
  )

const READING_TOPS = { t_s: 300, t_a: ABOVE, t_b: BELOW, t_c: ABOVE, t_d: BELOW, t_e: ABOVE, t_f: BELOW }

afterEach(() => {
  resetBinding('kanban.nextLinkedCard')
  resetBinding('kanban.returnToDependencySource')
})

const openReading = () => h.open(readingBoard(), READING_TOPS)

// Column index of each card in readingBoard(): the band's right edge is 200 * col + 82.
const COLUMN: Record<string, number> = { t_a: 0, t_b: 0, t_s: 1, t_c: 1, t_d: 1, t_e: 2, t_f: 3 }
const rightEdgeX = (id: string) => 200 * COLUMN[id] + 82

// The band of the page (the single-band rule has its own case below).
const band = (): HTMLElement => {
  const bands = scope().querySelectorAll<HTMLElement>('[data-kanban-edges-nav]')

  expect(bands.length, 'a navigation band must be shown').toBeGreaterThan(0)

  return bands[0]!
}

const bandCount = () => scope().querySelectorAll('[data-kanban-edges-nav]').length

const stepButton = (arrow: string) =>
  [...band().querySelectorAll<HTMLButtonElement>('button')].find(b => b.textContent?.trim() === arrow) ?? null

const counter = () => (band().textContent ?? '').match(/\d+(?:\/\d+)?/g) ?? []

const step = (arrow: string) => {
  const button = stepButton(arrow)

  expect(button, `the ${arrow} step button must be rendered`).not.toBeNull()
  fireEvent.click(button!)
}

// Used by the single-band case only: every read checks that exactly one band is shown.
const bandX = () => {
  expect(bandCount(), 'exactly one navigation band must be shown, never one per side').toBe(1)

  return Number(band().parentElement?.getAttribute('x'))
}

const lastCardId = () => h.lastScroll()?.el.getAttribute('data-task-id') ?? null

describe('desktop board: linked cards off screen follow one reading order', () => {
  // The order, the end of each direction and the counter.
  it('down from the source visits d, e, f in reading order, then stops with no wrap', async () => {
    await openReading()
    h.hoverAndDraw('t_s')

    expect(counter(), 'on the source the counter shows the total of the reading order').toEqual(['6'])

    for (const [id, position] of [
      ['t_d', '4/6'],
      ['t_e', '5/6'],
      ['t_f', '6/6']
    ] as const) {
      step(DOWN)
      expect(lastCardId(), `the down step must select ${id}`).toBe(id)
      expect(counter(), `the counter must read ${position} on ${id}`).toEqual([position])
    }

    const before = h.scrolls().length
    expect(stepButton(DOWN)?.disabled, 'the down step is disabled on the last card: no wrap').toBe(true)
    fireEvent.click(stepButton(DOWN)!)
    expect(h.scrolls().length, 'a press on the disabled down step scrolls nothing').toBe(before)
  })

  it('up from the source visits c, b, a in reading order, then stops at the first card', async () => {
    await openReading()
    h.hoverAndDraw('t_s')

    for (const [id, position] of [
      ['t_c', '3/6'],
      ['t_b', '2/6'],
      ['t_a', '1/6']
    ] as const) {
      step(UP)
      expect(lastCardId(), `the up step must select ${id}`).toBe(id)
      expect(counter(), `the counter must read ${position} on ${id}`).toEqual([position])
    }

    const before = h.scrolls().length
    expect(stepButton(UP)?.disabled, 'the up step is disabled on the first card: no wrap').toBe(true)
    fireEvent.click(stepButton(UP)!)
    expect(h.scrolls().length, 'a press on the disabled up step scrolls nothing').toBe(before)
  })

  // Up from d goes to c, the card before d in the reading order, not back to the source.
  it('up from d goes to c, the card before d in the reading order, not back to the source', async () => {
    await openReading()
    h.hoverAndDraw('t_s')

    step(DOWN)
    expect(lastCardId(), 'precondition: down from the source selects d').toBe('t_d')

    step(UP)

    expect(lastCardId(), 'up from d must select c, the previous card of the reading order').toBe('t_c')
    expect(counter(), 'the counter must read 3/6 on c').toEqual(['3/6'])
  })

  // Down, down, then up: from e the up step goes back to d, the card before e in the reading order.
  it('down, down, up from the source visits d, e, then d again', async () => {
    await openReading()
    h.hoverAndDraw('t_s')

    step(DOWN)
    expect(lastCardId(), 'precondition: the first down step selects d').toBe('t_d')
    step(DOWN)
    expect(lastCardId(), 'precondition: the second down step selects e').toBe('t_e')

    step(UP)

    expect(lastCardId(), 'up from e must select d, the card before e in the reading order').toBe('t_d')
    expect(counter(), 'the counter must read 4/6 on d').toEqual(['4/6'])
  })

  // Back to the source by the counter, then down goes to d (not c).
  it('clicking the counter after two up steps returns to the source, and the next down goes to d', async () => {
    await openReading()
    h.hoverAndDraw('t_s')
    step(UP)
    step(UP)
    expect(lastCardId(), 'precondition: two up steps reach b').toBe('t_b')

    const back = band().querySelector<HTMLButtonElement>('button[data-nav-count]')
    expect(back, 'on a target the counter is the way back to the source').not.toBeNull()
    fireEvent.click(back!)

    expect(counter(), 'back on the source the counter shows the total again').toEqual(['6'])
    expect(lastCardId(), 'the return scrolls the source into view').toBe('t_s')

    step(DOWN)
    expect(lastCardId(), 'after the return the next down step goes to d, not to c').toBe('t_d')
  })

  it('the O key returns to the source, and the next down step goes to d', async () => {
    await openReading()
    h.hoverAndDraw('t_s')
    step(UP)
    step(UP)

    h.pressKey('o')
    h.nextFrame()

    expect(counter(), 'the O key puts the counter back on the total').toEqual(['6'])
    step(DOWN)
    expect(lastCardId(), 'after O the next down step goes to d, not to c').toBe('t_d')
  })

  // One band, on the right edge of the carrier, on the source and on every target.
  it('keeps one band on the right edge of its carrier, on the source and on every target', async () => {
    await openReading()
    h.hoverAndDraw('t_s')

    expect(bandCount(), 'on the source there is one band, not one per side').toBe(1)
    expect(bandX(), 'on the source the band sits on the right edge of S').toBe(rightEdgeX('t_s'))

    for (const id of ['t_d', 't_e', 't_f']) {
      step(DOWN)
      expect(lastCardId(), `precondition: down steps reach ${id}`).toBe(id)
      expect(bandX(), `the single band sits on the right edge of ${id}`).toBe(rightEdgeX(id))
    }

    // Going up from f: e, d, then c. The source is reached by counter, not by up.
    step(UP)
    expect(bandX(), 'after up from f the band sits on the right edge of e').toBe(rightEdgeX('t_e'))
    step(UP)
    expect(bandX(), 'after up the band sits on the right edge of d').toBe(rightEdgeX('t_d'))
    step(UP)
    expect(lastCardId(), 'precondition: the third up step reaches c').toBe('t_c')
    expect(bandX(), 'on c the single band sits on the right edge of c').toBe(rightEdgeX('t_c'))
    step(UP)
    expect(bandX(), 'on b the single band sits on the right edge of b').toBe(rightEdgeX('t_b'))
    step(UP)
    expect(bandX(), 'on a the single band sits on the right edge of a').toBe(rightEdgeX('t_a'))
  })

  // A selected card that leaves the board: the held place stays, so down goes to the card that followed it.
  it('after its card leaves the board, down goes to the card that followed it', async () => {
    await openReading()
    h.hoverAndDraw('t_s')
    step(DOWN)
    step(DOWN)
    expect(lastCardId(), 'precondition: two down steps select e').toBe('t_e')

    fixture.board = boardWithoutE()
    await h.refresh()

    step(DOWN)
    expect(lastCardId(), 'the down step after the removal selects f, the card that followed e').toBe('t_f')
  })

  // The same removal, the other way: up goes to the card that preceded it.
  it('after its card leaves the board, up goes to the card that preceded it', async () => {
    await openReading()
    h.hoverAndDraw('t_s')
    step(DOWN)
    step(DOWN)
    expect(lastCardId(), 'precondition: two down steps select e').toBe('t_e')

    fixture.board = boardWithoutE()
    await h.refresh()

    step(UP)
    expect(lastCardId(), 'the up step after the removal selects d, the card that preceded e').toBe('t_d')
  })

  // Arrow keys do what the buttons do; the first press pins the hovered card.
  it('down on the hovered card pins the source, steps to d, and marks the key as handled', async () => {
    await openReading()
    h.hoverAndDraw('t_s')

    const notPrevented = h.pressKey('ArrowDown')

    expect(notPrevented, 'the handled arrow key must call preventDefault').toBe(false)
    expect(h.pinnedIds(), 'the first arrow step pins the hovered source').toEqual(['t_s'])
    expect(lastCardId(), 'the down arrow goes to d, as the down button does').toBe('t_d')
    expect(counter(), 'the counter reads 4/6 on d').toEqual(['4/6'])
  })

  it('up on the hovered card selects c, the card before the source', async () => {
    await openReading()
    h.hoverAndDraw('t_s')

    const notPrevented = h.pressKey('ArrowUp')

    expect(notPrevented, 'the handled arrow key must call preventDefault').toBe(false)
    expect(lastCardId(), 'the up arrow goes to c, as the up button does').toBe('t_c')
    expect(counter(), 'the counter reads 3/6 on c').toEqual(['3/6'])
  })

  it('an arrow key with no card hovered or pinned is not handled: defaultPrevented stays false', async () => {
    await openReading()

    const notPrevented = h.pressKey('ArrowDown')

    expect(notPrevented, 'with no card hovered the arrow key must not be prevented').toBe(true)
    expect(h.scrolls().length, 'with no card hovered nothing scrolls').toBe(0)
  })

  it('an arrow key on a hovered card with no off-screen linked card is not handled', async () => {
    await h.open(readingBoard(), {
      t_s: 300,
      t_a: 10,
      t_b: 90,
      t_c: 10,
      t_d: 90,
      t_e: 10,
      t_f: 90
    })
    h.hoverAndDraw('t_s')

    expect(scope().querySelectorAll('[data-kanban-edges-nav]').length, 'precondition: nothing is off screen').toBe(0)
    expect(h.pressKey('ArrowDown'), 'with an empty list the arrow key must not be prevented').toBe(true)
  })

  it('an arrow key typed in a text field is left alone', async () => {
    await openReading()
    h.hoverAndDraw('t_s')
    const input = scope().ownerDocument.createElement('input')
    scope().appendChild(input)

    const notPrevented = h.pressKeyOn(input, 'ArrowDown')

    input.remove()
    expect(notPrevented, 'an arrow key in a text field must not be prevented').toBe(true)
    expect(h.scrolls().length, 'an arrow key in a text field scrolls nothing').toBe(0)
  })

  it('an arrow key with a dialog open is left alone', async () => {
    await openReading()
    h.hoverAndDraw('t_s')
    const dialog = scope().ownerDocument.createElement('div')
    dialog.setAttribute('role', 'dialog')
    scope().appendChild(dialog)

    const notPrevented = h.pressKey('ArrowDown')

    dialog.remove()
    expect(notPrevented, 'with a dialog open the arrow key must not be prevented').toBe(true)
    expect(h.scrolls().length, 'with a dialog open nothing scrolls').toBe(0)
  })

  it('an arrow key with the lines switched off is left alone', async () => {
    await openReading()
    h.hoverAndDraw('t_s')
    act(() => {
      $dependencyLines.set('off')
    })
    h.nextFrame()

    expect(h.pressKey('ArrowDown'), 'with the lines off the arrow key must not be prevented').toBe(true)
    expect(h.scrolls().length, 'with the lines off nothing scrolls').toBe(0)
  })

  // English labels, named by position, without a side.
  it('names the band and the step buttons in English, with the position', async () => {
    await openReading()
    h.hoverAndDraw('t_s')
    expect(band().getAttribute('aria-label'), 'the band group is named in English, without a side').toBe(
      'Linked cards'
    )

    step(DOWN)

    expect(stepButton(DOWN)?.getAttribute('aria-label'), 'the next button names its position').toBe(
      'Next linked card (5 of 6)'
    )
    expect(stepButton(UP)?.getAttribute('aria-label'), 'the previous button names its position').toBe(
      'Previous linked card (3 of 6)'
    )
  })

  it('gives the previous and next buttons their own target position from the source', async () => {
    await openReading()
    h.hoverAndDraw('t_s')

    expect(stepButton(UP)?.getAttribute('aria-label'), 'the previous button names its own target').toBe(
      'Previous linked card (3 of 6)'
    )
    expect(stepButton(DOWN)?.getAttribute('aria-label'), 'the next button names its own target').toBe(
      'Next linked card (4 of 6)'
    )
  })

  // The keys declared to assistive tech and shown by the buttons.
  it('declares ArrowUp, ArrowDown and O on the buttons and the counter', async () => {
    await openReading()
    h.hoverAndDraw('t_s')

    step(DOWN)

    expect(stepButton(UP)?.getAttribute('aria-keyshortcuts'), 'the up button declares ArrowUp').toBe('ArrowUp')
    expect(stepButton(DOWN)?.getAttribute('aria-keyshortcuts'), 'the down button declares ArrowDown').toBe('ArrowDown')
    expect(
      band().querySelector('button[data-nav-count]')?.getAttribute('aria-keyshortcuts'),
      'on a target the counter declares the O key'
    ).toBe('O')
  })

  // A new key on down is shown in capitals by the down button, and the key steps like the arrow.
  it('after down is bound to j, the down button declares J and the j key steps down', async () => {
    setBinding('kanban.nextLinkedCard', ['j'])
    await openReading()
    h.hoverAndDraw('t_s')

    h.pressKey('j')
    h.nextFrame()

    expect(lastCardId(), 'the j key must select d, as the down step does').toBe('t_d')
    expect(stepButton(DOWN)?.getAttribute('aria-keyshortcuts'), 'the down button declares the key in capitals').toBe(
      'J'
    )
  })

  it('after return is bound to u, the counter declares U', async () => {
    setBinding('kanban.returnToDependencySource', ['u'])
    await openReading()
    h.hoverAndDraw('t_s')

    step(DOWN)

    expect(
      band().querySelector('button[data-nav-count]')?.getAttribute('aria-keyshortcuts'),
      'the counter must follow the return key rebinding'
    ).toBe('U')
  })

  it('the legend states the step keys in one line', async () => {
    await openReading()

    const legend = scope().textContent ?? ''
    expect(legend, 'the legend has the step keys followed by the English hint').toMatch(
      /\S+\/\S+: step through linked cards/
    )
    expect(legend, 'the band lists the whole scope, so the legend must not claim a visibility').not.toContain('off screen')
  })

  it('no locale keeps the retired side keys', () => {
    const serialized = JSON.stringify(KANBAN_LOCALES)

    expect(serialized, 'the left-side label key must be gone from every locale').not.toContain('dependencyNavSideLeft')
    expect(serialized, 'the right-side label key must be gone from every locale').not.toContain(
      'dependencyNavSideRight'
    )
  })
})

// Guards: behaviour the reading order must keep. Every case below already holds on the previous code.
describe('desktop board: the announce, the focused arrow and the held list are unchanged', () => {
  const oneSideBoard = () =>
    boardOf(
      [
        ['ready', ['t_s', 't_c', 't_d']],
        ['running', ['t_e', 't_f']]
      ],
      [
        ['t_s', 't_c'],
        ['t_s', 't_d'],
        ['t_s', 't_e'],
        ['t_s', 't_f']
      ]
    )

  const openOneSide = () => h.open(oneSideBoard(), { t_s: 300, t_c: ABOVE, t_d: BELOW, t_e: ABOVE, t_f: BELOW })

  const liveTexts = () => [...scope().querySelectorAll<HTMLElement>('[aria-live="polite"]')].map(el => el.textContent)

  it('the live region announces the position and the title of the card a step selects', async () => {
    await openOneSide()
    h.hoverAndDraw('t_s')

    step(DOWN)

    const id = lastCardId()
    const [position] = counter()
    expect(id, 'a down step selects one of the four targets').not.toBeNull()
    expect(liveTexts(), 'the live region names the selected card with its position').toContain(
      `${position!.split('/')[0]} of 4: ${id}`
    )
  })

  it('the arrow of the selected card is focused, and only that one', async () => {
    await openOneSide()
    h.hoverAndDraw('t_s')

    step(DOWN)

    expect(h.focusedPaths(), 'exactly the edge to the selected card is focused').toEqual([`t_s>${lastCardId()}`])
  })

  it('releasing the pin with Escape resets the held list to the total', async () => {
    await openOneSide()
    h.hoverAndDraw('t_s')
    step(DOWN)

    h.pressKey('Escape')
    h.nextFrame()

    expect(h.pinnedIds(), 'Escape releases the pin').toEqual([])
    expect(counter(), 'after the release the counter reads the total alone').toEqual(['4'])
    expect(h.focusedPaths(), 'after the release no arrow is focused').toEqual([])
  })

  it('a board reload starts the held list again', async () => {
    await openOneSide()
    h.hoverAndDraw('t_s')
    step(DOWN)

    await h.refresh()
    h.nextFrame()

    expect(counter(), 'after a reload the counter reads the total alone').toEqual(['4'])
    expect(h.focusedPaths(), 'after a reload no arrow is focused').toEqual([])
  })
})

// An arrow key at either end of the reading order is consumed, and it moves nothing.
describe('desktop board: an arrow key at either end of the reading order is consumed', () => {
  it('down on the last card of the reading order is consumed and scrolls nothing', async () => {
    await openReading()
    h.hoverAndDraw('t_s')
    for (const id of ['t_d', 't_e', 't_f']) {
      expect(h.pressKey('ArrowDown'), `precondition: the down key reaches ${id}`).toBe(false)
    }
    expect(lastCardId(), 'precondition: the held list ends on f').toBe('t_f')

    const before = h.scrolls().length
    const notPrevented = h.pressKey('ArrowDown')

    expect(notPrevented, 'a down key on the last card must call preventDefault').toBe(false)
    expect(h.scrolls().length, 'a down key on the last card must scroll nothing').toBe(before)
    expect(lastCardId(), 'the selected card stays f').toBe('t_f')
    expect(counter(), 'the counter stays 6/6 on f').toEqual(['6/6'])
  })

  it('up on the first card of the reading order is consumed and scrolls nothing', async () => {
    await openReading()
    h.hoverAndDraw('t_s')
    for (const id of ['t_c', 't_b', 't_a']) {
      expect(h.pressKey('ArrowUp'), `precondition: the up key reaches ${id}`).toBe(false)
    }
    expect(lastCardId(), 'precondition: the held list starts at a').toBe('t_a')

    const before = h.scrolls().length
    const notPrevented = h.pressKey('ArrowUp')

    expect(notPrevented, 'an up key on the first card must call preventDefault').toBe(false)
    expect(h.scrolls().length, 'an up key on the first card must scroll nothing').toBe(before)
    expect(lastCardId(), 'the selected card stays a').toBe('t_a')
    expect(counter(), 'the counter stays 1/6 on a').toEqual(['1/6'])
  })

  it('down on a source with no linked card after it is consumed and moves nothing', async () => {
    const before = boardOf(
      [
        ['ready', ['t_a', 't_b']],
        ['running', ['t_s']]
      ],
      [
        ['t_a', 't_s'],
        ['t_b', 't_s']
      ]
    )
    await h.open(before, { t_s: 300, t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_s')

    expect(bandCount(), 'precondition: the two linked cards off screen show the band').toBe(1)
    const scrollsBefore = h.scrolls().length
    const counterBefore = counter()

    const notPrevented = h.pressKey('ArrowDown')

    expect(notPrevented, 'a down key on the source with nothing after it must call preventDefault').toBe(false)
    expect(h.scrolls().length, 'the down key on that source must scroll nothing').toBe(scrollsBefore)
    expect(counter(), 'the down key on that source must not change the counter').toEqual(counterBefore)
  })
})
