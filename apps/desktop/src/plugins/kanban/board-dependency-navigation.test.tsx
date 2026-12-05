/**
 * Navigation to off-screen linked cards on the REAL desktop kanban board.
 *
 * Port of the dashboard contract (web/src/plugins/kanban-dashboard-navigation*.test.tsx) to the desktop
 * board. Adaptations: the pin key is the registered action on P (kanban.toggleDependencyPin), with the
 * real keyboard dispatcher mounted; the counter and the step buttons are read from the DOM; the rest of
 * the layout is simulated by ./board-dependency-navigation-harness.
 *
 * Only the kanban REST layer is mocked. The assertions read the DOM only.
 */
import { act, fireEvent } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type * as KanbanApi from './api'
import { $dependencyLines, fetchTask } from './api'
import { ABOVE, BELOW, boardOf, DOWN, installNavHarness, scope, UP } from './board-dependency-navigation-test-utils'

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

// Base board: C (running) has parents A and B (ready, left) and child D (review, right). E is unlinked.
const baseBoard = () =>
  boardOf(
    [
      ['ready', ['t_a', 't_b', 't_e']],
      ['running', ['t_c']],
      ['review', ['t_d']]
    ],
    [
      ['t_a', 't_c'],
      ['t_b', 't_c'],
      ['t_c', 't_d']
    ]
  )

// Side board: S (ready) has four children: P and O in its own column, N one column right, F two columns right.
const sideBoard = () =>
  boardOf(
    [
      ['ready', ['t_s', 't_p', 't_o']],
      ['running', ['t_n']],
      ['review', ['t_f']]
    ],
    [
      ['t_s', 't_p'],
      ['t_s', 't_o'],
      ['t_s', 't_n'],
      ['t_s', 't_f']
    ]
  )

const counter = h.counter
const controlRoot = h.controlRoot
const stepButton = h.stepButton

const openBase = (over: Record<string, number> = {}, mode: 'off' | 'hover' | 'always' = 'hover') =>
  h.open(baseBoard(), over, mode)

// ---- Observer of the DOM mutations, to count the redraws of the cards and of their pin buttons.

const elementOf = (node: Node): Element | null => (node instanceof Element ? node : node.parentElement)
const PIN = '[data-kanban-edges-pin]'
const inLayer = (r: MutationRecord) => elementOf(r.target)?.closest('svg[data-kanban-edges]') != null
const isPinRecord = (r: MutationRecord) =>
  elementOf(r.target)?.closest(PIN) != null ||
  [...r.addedNodes, ...r.removedNodes].some(
    n => n instanceof Element && (n.matches(PIN) || n.querySelector(PIN) !== null)
  )
const cardOfRecord = (r: MutationRecord) =>
  elementOf(r.target)?.closest('[data-task-id]')?.getAttribute('data-task-id') ?? null

// A card changes only for its own dimming and its own pin flag; anything else is a re-render.
const unexpectedCardRecords = (records: MutationRecord[]) =>
  records.filter(
    r =>
      !inLayer(r) &&
      !isPinRecord(r) &&
      cardOfRecord(r) !== null &&
      !(r.type === 'attributes' && (r.attributeName === 'data-dimmed' || r.attributeName === 'data-pinned'))
  )

const watchBoard = () => {
  const observer = new MutationObserver(() => undefined)

  observer.observe(scope(), { attributes: true, childList: true, subtree: true, characterData: true })

  return observer
}

describe('kanban desktop board: navigation to off-screen linked cards', () => {
  // Targets are the cards at the other end of a drawn arrow; the side follows their column.
  it('lists the linked cards that are off screen on the left side of the hovered card', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })

    h.hoverAndDraw('t_c')

    expect(
      controlRoot('left'),
      'two linked cards on the left are off screen: the left control must appear'
    ).not.toBeNull()
    expect(controlRoot('right'), 'no linked card on the right is off screen: no right control').toBeNull()
    expect(counter('left'), 'the left control counts both off-screen cards').toEqual(['2'])
  })

  it('lists a linked card on the right side when it is beyond the lane window', async () => {
    await openBase()
    h.setLaneWindow(350)

    h.hoverAndDraw('t_c')

    expect(
      controlRoot('right'),
      'the right card is outside the lane window: the right control must appear'
    ).not.toBeNull()
    expect(controlRoot('left'), 'the left cards are inside the window: no left control').toBeNull()
    expect(counter('right'), 'one right card is off screen').toEqual(['1'])
  })

  it('puts a card in the same column as the hovered card on the right side', async () => {
    await h.open(
      boardOf(
        [
          ['ready', ['t_a', 't_b']],
          ['running', ['t_c']]
        ],
        [['t_a', 't_b']]
      ),
      { t_b: BELOW }
    )

    h.hoverAndDraw('t_a')

    expect(controlRoot('right'), 'a card in the same column is listed on the right').not.toBeNull()
    expect(controlRoot('left'), 'no card is to the left of the hovered card').toBeNull()
    expect(counter('right'), 'one card in the same column is off screen').toEqual(['1'])
  })

  // Off screen is judged on the middle of the card, against the band and the lane window.
  it('counts a linked card above the visible band as off screen', async () => {
    await openBase({ t_a: ABOVE })

    h.hoverAndDraw('t_c')

    expect(counter('left'), 'only the card above the band is off screen, the card below is on screen').toEqual(['1'])
  })

  it('counts a linked card below the visible band as off screen', async () => {
    await openBase({ t_b: BELOW })

    h.hoverAndDraw('t_c')

    expect(counter('left'), 'only the card below the band is off screen').toEqual(['1'])
  })

  it('keeps a card on screen while its middle is inside the band, even if its top edge is above it', async () => {
    // A: top at -20, height 50, so its middle is at 5, inside the band that starts at 0. B is really below the band.
    await openBase({ t_a: -20, t_b: BELOW })

    h.hoverAndDraw('t_c')

    expect(counter('left'), 'only B is off screen: A, whose middle is inside the band, is not counted').toEqual(['1'])
  })

  it('uses the lane scroll window: a card left of the window is off screen, a card inside it is not', async () => {
    // The lane is scrolled by 400px: the window is 400..750 in content coordinates.
    // A and B sit in the first column (content 10..110): off to the left. D sits in the third column (content 410..510): inside.
    await openBase()
    h.setLaneWindow(350, 400)

    h.hoverAndDraw('t_c')

    expect(counter('left'), 'both left cards are outside the scrolled window').toEqual(['2'])
    expect(controlRoot('right'), 'the right card is inside the scrolled window: no right control').toBeNull()
  })

  // The control itself.
  it('shows one control per side that has an off-screen target, with two step buttons and a counter', async () => {
    await openBase({ t_a: ABOVE })
    h.setLaneWindow(350)

    h.hoverAndDraw('t_c')

    for (const side of ['left', 'right'] as const) {
      expect(controlRoot(side), `the ${side} control must appear`).not.toBeNull()
      expect(stepButton(side, UP), `the ${side} control must have an up step button`).not.toBeNull()
      expect(stepButton(side, DOWN), `the ${side} control must have a down step button`).not.toBeNull()
      expect(stepButton(side, UP)?.type, `the ${side} up step must be type="button"`).toBe('button')
      expect(stepButton(side, DOWN)?.type, `the ${side} down step must be type="button"`).toBe('button')
    }
    expect(counter('left'), 'the left counter shows one card').toEqual(['1'])
    expect(counter('right'), 'the right counter shows one card').toEqual(['1'])
  })

  it('shows no control when every linked card is on screen', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')
    expect(controlRoot('left'), 'precondition: with A off screen, hovering C shows its left control').not.toBeNull()

    h.setTops({ t_a: 10 })
    h.scrollLane()
    h.nextFrame()

    expect(
      scope().querySelectorAll('[data-kanban-edges-nav]').length,
      'no linked card is off screen: no control at all'
    ).toBe(0)
  })

  it('shows no control on a card without links, even when another card has an off-screen link', async () => {
    await openBase({ t_a: ABOVE, t_d: BELOW })
    h.hoverAndDraw('t_c')
    expect(controlRoot('left'), 'precondition: hovering C, which has links, shows its left control').not.toBeNull()

    h.hoverAndDraw('t_e')

    expect(scope().querySelectorAll('[data-kanban-edges-nav]').length, 'the unlinked card shows no control').toBe(0)
  })

  it('shows no control in dependency lines off mode', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')
    expect(controlRoot('left'), 'precondition: in hover mode, hovering C shows its left control').not.toBeNull()

    act(() => {
      $dependencyLines.set('off')
    })
    h.nextFrame()

    expect(
      scope().querySelectorAll('[data-kanban-edges-nav]').length,
      'with lines off there is no navigation control'
    ).toBe(0)
  })

  it('shows no control while a card is being dragged', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')
    expect(controlRoot('left'), 'precondition: hovering C shows its left control').not.toBeNull()

    h.dragStart('t_c')

    expect(
      scope().querySelectorAll('[data-kanban-edges-nav]').length,
      'a drag in progress shows no navigation control'
    ).toBe(0)
  })

  // Order on a side, and the cycle at both ends.
  it('steps down through the right side: same column first, then the nearer columns, top to bottom', async () => {
    await h.open(sideBoard(), { t_s: 300, t_p: ABOVE, t_o: BELOW, t_n: ABOVE, t_f: BELOW })
    h.hoverAndDraw('t_s')

    const expected: [string, string][] = [
      ['t_p', '1/4'],
      ['t_o', '2/4'],
      ['t_n', '3/4'],
      ['t_f', '4/4'],
      ['t_p', '1/4']
    ]
    for (const [id, position] of expected) {
      h.step('right', DOWN)
      expect(h.lastScroll()?.el, `the down step must select the card ${id}`).toBe(h.card(id))
      expect(counter('right'), `the counter must read ${position} after selecting ${id}`).toEqual([position])
    }
  })

  it('steps up from the first position to the last card of the order', async () => {
    await h.open(sideBoard(), { t_s: 300, t_p: ABOVE, t_o: BELOW, t_n: ABOVE, t_f: BELOW })
    h.hoverAndDraw('t_s')

    h.step('right', UP)
    expect(h.lastScroll()?.el, 'the first up step selects the last card of the order').toBe(h.card('t_f'))
    expect(counter('right'), 'the counter reads 4/4 on the last card').toEqual(['4/4'])

    h.step('right', UP)
    expect(h.lastScroll()?.el, 'the second up step selects the card before the last').toBe(h.card('t_n'))
  })

  it('steps down on the left side from the upper card of the column to the lower one', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    h.step('left', DOWN)
    expect(h.lastScroll()?.el, 'the first down step selects the upper card A').toBe(h.card('t_a'))
    h.step('left', DOWN)
    expect(h.lastScroll()?.el, 'the second down step selects the lower card B').toBe(h.card('t_b'))
  })

  it('orders the left side nearest column first, then top to bottom inside the column', async () => {
    // Z is in column 0, X1 and X2 in column 1 (nearer to S in column 2). X1 is above the band, X2 below it.
    await h.open(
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
      ),
      { t_z: ABOVE, t_x1: ABOVE, t_x2: BELOW }
    )
    h.hoverAndDraw('t_s')

    const expected: [string, string][] = [
      ['t_x1', '1/3'],
      ['t_x2', '2/3'],
      ['t_z', '3/3'],
      ['t_x1', '1/3']
    ]
    for (const [id, position] of expected) {
      h.step('left', DOWN)
      expect(h.lastScroll()?.el, `the down step must select ${id}`).toBe(h.card(id))
      expect(counter('left'), `the counter must read ${position} after selecting ${id}`).toEqual([position])
    }
  })

  it('keeps one target selected by both arrows when it is the only one', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')

    h.step('left', DOWN)
    h.step('left', DOWN)
    h.step('left', UP)

    expect(
      h.scrolls().every(s => s.el === h.card('t_a')),
      'with one target, every step must select that same card, both arrows wrapping onto it'
    ).toBe(true)
    expect(counter('left'), 'the counter stays 1/1 with a single target').toEqual(['1/1'])
  })

  it('wraps at both ends of a cycle of three targets', async () => {
    // t_f is now on screen: the right side holds t_p, t_o and t_n.
    await h.open(sideBoard(), { t_s: 300, t_p: ABOVE, t_o: BELOW, t_n: ABOVE, t_f: 300 })
    h.hoverAndDraw('t_s')

    expect(counter('right'), 'three targets are off screen before any press').toEqual(['3'])
    h.step('right', UP)
    expect(h.lastScroll()?.el, 'an up step from no selection selects the last of the three').toBe(h.card('t_n'))
    h.step('right', DOWN)
    expect(h.lastScroll()?.el, 'the down step wraps to the first of the three').toBe(h.card('t_p'))
    h.step('right', DOWN)
    h.step('right', DOWN)
    h.step('right', DOWN)
    expect(h.lastScroll()?.el, 'the down step after the last one wraps to the first of the three').toBe(h.card('t_p'))
  })

  // A press pins the hovered card, selects the target and scrolls to it, without opening the card.
  it('pins the hovered card and scrolls the first target into view, centred and smooth', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    h.step('left', DOWN)

    expect(h.pinnedIds(), 'a press pins the hovered card, so it stays shown while the control is used').toEqual(['t_c'])
    expect(h.lastScroll()?.el, 'the first target must be scrolled into view').toBe(h.card('t_a'))
    expect(
      h.lastScroll()?.options,
      'the scroll must be centred on the block axis and nearest on the inline axis, smooth by default'
    ).toEqual({
      block: 'center',
      inline: 'nearest',
      behavior: 'smooth'
    })
  })

  it('does not open the detail of the card when a step button is pressed', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    h.step('left', DOWN)

    expect(
      scope().querySelector('[role="dialog"]'),
      'a press on a step button must not open the card detail'
    ).toBeNull()
    expect(vi.mocked(fetchTask), 'a press on a step button must not request a task detail').not.toHaveBeenCalled()
  })

  it('scrolls instantly when the user prefers reduced motion', async () => {
    h.setReducedMotion(true)
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    h.step('left', DOWN)

    expect(h.lastScroll()?.options, 'with prefers-reduced-motion the scroll must not be smooth').toEqual({
      block: 'center',
      inline: 'nearest',
      behavior: 'auto'
    })
  })

  // The list is frozen after the first press, until the pin is released or the board changes.
  it('keeps the list and its count when the targets come back on screen after the first press', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')
    h.step('left', DOWN)
    expect(counter('left'), 'after the first press the counter reads 1/2').toEqual(['1/2'])

    h.setTops({ t_a: 10, t_b: 90 })
    h.scrollLane()
    h.nextFrame()

    expect(controlRoot('left'), 'the control must stay shown though no target is off screen now').not.toBeNull()
    expect(counter('left'), 'the list keeps its two cards: the count stays 1/2').toEqual(['1/2'])
  })

  it('resets the list to the cards off screen now when the pin is released', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')
    h.step('left', DOWN)

    h.setTops({ t_a: 10 })
    h.scrollLane()
    h.nextFrame()
    expect(counter('left'), 'the count keeps 1/2 after the first card is back on screen').toEqual(['1/2'])

    h.pressKey('Escape')
    h.nextFrame()

    expect(h.pinnedIds(), 'Escape releases the pin').toEqual([])
    expect(counter('left'), 'released: only B is off screen, so the list resets to one card').toEqual(['1'])
    expect(h.focusedPaths(), 'the list reset clears the focused arrow').toEqual([])
  })

  it('resets the list when the board data is reloaded', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')
    h.step('left', DOWN)

    fixture.board = baseBoard()
    h.setTops({ t_a: 10 })
    await h.refresh()

    expect(counter('left'), 'after a reload only B is off screen, so the list resets to one card').toEqual(['1'])
  })

  // Counter and labels.
  it('shows the total alone until a card is selected, then the position over the total', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    expect(counter('left'), 'before any press the counter shows the total alone').toEqual(['2'])
    h.step('left', DOWN)
    expect(counter('left'), 'after the first down press the counter reads 1/2').toEqual(['1/2'])
  })

  it('gives each step button a label with the side and the position', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    h.step('left', DOWN)
    expect(
      stepButton('left', DOWN)?.getAttribute('aria-label') ?? '',
      'the down label must name the left side and position 1 of 2'
    ).toMatch(/left[\s\S]*\(1 of 2\)|\(1 of 2\)[\s\S]*left/i)

    h.step('left', UP)
    expect(
      stepButton('left', UP)?.getAttribute('aria-label') ?? '',
      'the up label must name the left side and position 2 of 2 after wrapping'
    ).toMatch(/left[\s\S]*\(2 of 2\)|\(2 of 2\)[\s\S]*left/i)
  })

  // A single focused arrow, across both sides.
  it('marks only the arrow to the selected card as focused, across both sides', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.setLaneWindow(350)
    h.hoverAndDraw('t_c')

    h.step('left', DOWN)
    expect(h.focusedPaths(), 'the arrow from the hovered card to the selected left card is the focused one').toEqual([
      't_a>t_c'
    ])

    h.step('right', DOWN)
    expect(h.focusedPaths(), 'selecting on the right moves the single focus to the right arrow').toEqual(['t_c>t_d'])
  })

  it('removes the focused mark when the pin is released', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')
    h.step('left', DOWN)
    expect(h.focusedPaths(), 'a press focuses the arrow of the selected card').toEqual(['t_a>t_c'])

    h.pressKey('Escape')
    h.nextFrame()

    expect(h.focusedPaths(), 'releasing the pin resets the cycle and removes the focused mark').toEqual([])
  })

  // A live board.
  it('no longer counts or selects a card removed from the board between two presses', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')
    h.step('left', DOWN)

    fixture.board = boardOf(
      [
        ['ready', ['t_a', 't_e']],
        ['running', ['t_c']],
        ['review', ['t_d']]
      ],
      [
        ['t_a', 't_c'],
        ['t_c', 't_d']
      ]
    )
    await h.refresh()

    expect(scope().querySelector('[data-task-id="t_b"]'), 'the removed card must no longer be rendered').toBeNull()
    expect(counter('left'), 'the removed card is no longer counted').toEqual(['1'])
    h.step('left', DOWN)
    expect(h.lastScroll()?.el, 'the next press selects the card that is still there').toBe(h.card('t_a'))
    expect(counter('left'), 'the counter reads 1/1 for the single remaining card').toEqual(['1/1'])
  })

  it('hides the control when the last off-screen card is removed from the board', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')
    h.step('left', DOWN)

    fixture.board = boardOf(
      [
        ['ready', ['t_b', 't_e']],
        ['running', ['t_c']],
        ['review', ['t_d']]
      ],
      [
        ['t_b', 't_c'],
        ['t_c', 't_d']
      ]
    )
    await h.refresh()

    expect(controlRoot('left'), 'no off-screen card is left on that side, so the control must go').toBeNull()
  })

  // Keyboard.
  it('makes the step buttons native buttons that Tab reaches', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')

    for (const arrow of [UP, DOWN]) {
      const button = stepButton('left', arrow)
      expect(button?.tagName, `the ${arrow} step must be a button element`).toBe('BUTTON')
      expect(button?.type, `the ${arrow} step must be type="button"`).toBe('button')
      expect(button?.disabled, `the ${arrow} step must not be disabled`).toBe(false)
      expect(button?.tabIndex, `the ${arrow} step must be in the tab order`).toBeGreaterThanOrEqual(0)
    }
  })

  it('pins no other card when P is pressed on a step button', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')
    const button = stepButton('left', DOWN)
    expect(button, 'the down step button must be rendered').not.toBeNull()

    h.pressKeyOn(button!, 'p')

    expect(
      h.pinnedIds().filter(id => id !== 't_c'),
      'P on a step button must not pin a card other than the shown one'
    ).toEqual([])
  })

  // A hover without press reads the geometry of its cluster on the frame, and nothing before it.
  it('reads the rectangles of the hovered cluster on the frame only, with off-screen targets present', async () => {
    await openBase({ t_a: ABOVE })
    h.setLaneWindow(350)
    h.resetRectReads()

    fireEvent.mouseEnter(h.card('t_c'))
    const readsBeforeFrame = h.rectReads().filter(el => el.closest('[data-task-id]') !== null)
    expect(readsBeforeFrame.length, 'a hover reads no card rectangle before its animation frame').toBe(0)

    h.nextFrame()
    expect(
      controlRoot('left'),
      'precondition: the frame draws the control, so off-screen targets are present'
    ).not.toBeNull()
    const readIds = [
      ...new Set(
        h
          .rectReads()
          .map(el => el.closest('[data-task-id]')?.getAttribute('data-task-id'))
          .filter((id): id is string => Boolean(id))
      )
    ].sort()
    expect(
      readIds,
      'the frame reads the cards of the hovered cluster only, with no extra card for the controls'
    ).toEqual(['t_a', 't_b', 't_c', 't_d'])
  })
})

describe('kanban desktop board: pin of the navigation and its reset', () => {
  // Two cards with their own off-screen targets: pinning B replaces the pinned A and restarts the list.
  it('resets the cycle and the counter when another card is pinned', async () => {
    await h.open(
      boardOf(
        [
          ['ready', ['t_a', 't_b']],
          ['running', ['t_c']],
          ['review', ['t_d', 't_e', 't_f']]
        ],
        [
          ['t_a', 't_c'],
          ['t_a', 't_d'],
          ['t_b', 't_e'],
          ['t_b', 't_f']
        ]
      ),
      { t_a: 300, t_b: 500, t_c: ABOVE, t_d: BELOW, t_e: ABOVE, t_f: BELOW }
    )
    h.hoverAndDraw('t_a')
    h.step('right', DOWN)
    expect(counter('right'), 'precondition: A has its cycle started, the counter reads 1/2').toEqual(['1/2'])

    h.hover('t_b')
    h.pressKey('p')
    h.nextFrame()

    expect(h.pinnedIds(), 'the pinned card is now B').toContain('t_b')
    expect(
      counter('right'),
      'B shows its own two targets with no selection: the counter reads the total alone'
    ).toEqual(['2'])
    expect(h.focusedPaths(), 'no arrow is focused after the card changed').toEqual([])
  })

  it('keeps the pin on the hovered card when a down step is pressed on it', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    h.step('left', DOWN)
    expect(h.pinnedIds(), 'the first press pins C').toEqual(['t_c'])
    h.step('left', DOWN)

    expect(h.pinnedIds(), 'a second down press keeps the pin on C').toEqual(['t_c'])
  })
})

describe('kanban desktop board: pointer bridge between a card and its navigation control', () => {
  // C is linked to A (off screen, left) and D (right). G and H form another group, on screen.
  const bridgeBoard = () =>
    boardOf(
      [
        ['ready', ['t_a', 't_g']],
        ['running', ['t_c']],
        ['review', ['t_d', 't_h']]
      ],
      [
        ['t_a', 't_c'],
        ['t_c', 't_d'],
        ['t_g', 't_h']
      ]
    )

  const openBridge = async () => {
    await h.open(bridgeBoard(), { t_a: ABOVE, t_g: 150, t_h: 150 })
    h.hoverAndDraw('t_c')
    expect(controlRoot('left'), 'precondition: hovering C shows its left control').not.toBeNull()
    expect(h.pathPairs(), 'precondition: hovering C draws its two edges').toEqual(['t_a>t_c', 't_c>t_d'])
  }

  const downButton = () => {
    const button = stepButton('left', DOWN)
    expect(button, 'the left control must show its down step button').not.toBeNull()

    return button!
  }

  const bridgeSnapshot = () => ({
    traits: h.pathPairs(),
    control: controlRoot('left') !== null,
    counter: counter('left'),
    pinned: h.pinnedIds(),
    focused: h.focusedPaths()
  })

  it('keeps the card lines and its control when the pointer moves from the card to its control', async () => {
    await openBridge()

    h.moveBetween(h.card('t_c'), downButton())
    h.nextFrame()

    expect(h.pathPairs(), 'moving onto the control keeps the lines of C').toEqual(['t_a>t_c', 't_c>t_d'])
    expect(controlRoot('left'), 'moving onto the control keeps the control shown').not.toBeNull()
    expect(counter('left'), 'moving onto the control keeps the count and does not reset it').toEqual(['1'])
  })

  it('changes nothing when the pointer moves from the control back onto its card', async () => {
    await openBridge()
    h.moveBetween(h.card('t_c'), downButton())
    h.nextFrame()
    const before = bridgeSnapshot()

    h.moveBetween(downButton(), h.card('t_c'))
    h.nextFrame()

    expect(bridgeSnapshot(), 'moving from the control back onto C must change nothing').toEqual(before)
  })

  it('shows the group of another card when the pointer moves from the control to it', async () => {
    await openBridge()
    h.moveBetween(h.card('t_c'), downButton())
    h.nextFrame()

    h.moveBetween(downButton(), h.card('t_g'))
    h.nextFrame()

    expect(h.pathPairs(), 'leaving the control for G is an ordinary move: only the group of G is drawn').toEqual([
      't_g>t_h'
    ])
  })

  it('drops the lines of the card when the pointer leaves the control for empty space, if the card is not pinned', async () => {
    await openBridge()
    h.moveBetween(h.card('t_c'), downButton())
    h.nextFrame()

    h.moveBetween(downButton(), null)
    h.nextFrame()

    expect(h.pathPairs(), 'leaving the control for empty space: no line remains, since C is not pinned').toEqual([])
    expect(h.pinnedIds(), 'the card was never pinned, so it stays unpinned').toEqual([])
  })

  it('places the control outside any card and outside the hidden edge layer', async () => {
    await openBridge()

    const control = controlRoot('left')
    expect(control?.closest('[data-task-id]'), 'the control must not be a descendant of a card').toBeNull()
    expect(
      control?.closest('[aria-hidden="true"]'),
      'the control must not sit inside an aria-hidden layer, or assistive tech cannot reach it'
    ).toBeNull()
  })
})

describe('kanban desktop board: redraw budget of the navigation', () => {
  it('a hover and a leave of five cards redraw no pin button and no card', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')
    expect(
      controlRoot('left'),
      'precondition: hovering C shows its control, so the hovers below do change the navigation'
    ).not.toBeNull()
    h.leave('t_c')
    h.nextFrame()
    const observer = watchBoard()
    observer.takeRecords()

    for (const id of ['t_a', 't_b', 't_c', 't_d', 't_e']) {
      h.hoverAndDraw(id)
      h.leave(id)
    }

    const records = observer.takeRecords()
    observer.disconnect()

    expect(
      records.length,
      'precondition: the hovers must change the board, or the count proves nothing'
    ).toBeGreaterThan(0)
    expect(
      records.filter(isPinRecord).map(cardOfRecord),
      'no pin button may be inserted, removed or changed by a hover'
    ).toEqual([])
    expect(
      unexpectedCardRecords(records).map(cardOfRecord),
      'no card may be re-rendered by a hover or a leave, only its dimming may change'
    ).toEqual([])
  })

  it('a navigation control appearing and disappearing re-renders no card', async () => {
    await openBase({ t_a: ABOVE })
    const observer = watchBoard()
    observer.takeRecords()

    h.hoverAndDraw('t_c')
    expect(controlRoot('left'), 'precondition: the control appeared').not.toBeNull()
    h.leave('t_c')
    h.nextFrame()
    const records = observer.takeRecords()
    observer.disconnect()

    expect(controlRoot('left'), 'precondition: the control went away').toBeNull()
    expect(
      unexpectedCardRecords(records).map(cardOfRecord),
      'a control appearing or disappearing must not re-render any card'
    ).toEqual([])
  })

  it('a step redraws at most the pin buttons of the two cards whose pin changes', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')
    const observer = watchBoard()
    observer.takeRecords()

    h.step('left', DOWN)

    const records = observer.takeRecords()
    observer.disconnect()
    const pinnedCards = [...new Set(records.filter(isPinRecord).map(cardOfRecord))]

    expect(pinnedCards.length, 'a step pins one card: at most two pin buttons may redraw').toBeLessThanOrEqual(2)
    expect(
      pinnedCards.every(id => id === 't_c'),
      'only the pin button of the shown card may redraw on a step'
    ).toBe(true)
    expect(unexpectedCardRecords(records).map(cardOfRecord), 'a step must not re-render any card').toEqual([])
  })
})

// The pin key flips the state of the card the pointer is on: the reference of the pin contract on desktop.
describe('kanban desktop board: pin key', () => {
  it('pins the hovered card with P and releases it with P again', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')

    h.pressKey('p')
    h.nextFrame()
    expect(h.pinnedIds(), 'P pins the hovered card').toEqual(['t_c'])

    h.pressKey('p')
    h.nextFrame()
    expect(h.pinnedIds(), 'P again releases the pin').toEqual([])
  })
})
