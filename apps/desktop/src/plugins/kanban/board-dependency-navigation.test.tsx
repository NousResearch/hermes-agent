/**
 * Navigation to off-screen linked cards on the REAL desktop kanban board.
 *
 * Port of the dashboard tests (web/src/plugins/kanban-dashboard-navigation*.test.tsx) to the desktop
 * board. Adaptations: the pin key is the registered action on P (kanban.toggleDependencyPin), with the
 * real keyboard dispatcher mounted; the counter and the step buttons are read from the DOM; the rest of
 * the layout is simulated by ./board-dependency-navigation-test-utils.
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

// Base board: C (running) has parents A and B (ready column) and child D (review column). E is unlinked.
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

// Order board: S (ready) has four children: P and O in its own column, N one column right, F two columns right.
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

const bandRoot = h.bandRoot
const bandButton = h.bandButton
const bandCounter = h.bandCounter
const bandStep = h.bandStep

const openBase = (over: Record<string, number> = {}, mode: 'off' | 'hover' | 'always' = 'hover') =>
  h.open(baseBoard(), over, mode)

// ---- Observer of the DOM mutations, to count the redraws of the cards and of their pin buttons.

const elementOf = (node: Node): Element | null => (node instanceof Element ? node : node.parentElement)
const PIN = '[data-kanban-edges-pin]'
const inLayer = (r: MutationRecord) => elementOf(r.target)?.closest('svg[data-kanban-edges]') != null
const isPinRecord = (r: MutationRecord) =>
  elementOf(r.target)?.closest(PIN) != null ||
  [...r.addedNodes, ...r.removedNodes].some(n => n instanceof Element && (n.matches(PIN) || n.querySelector(PIN) !== null))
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
  // Targets are the cards at the other end of a drawn arrow; their column sets the reading order.
  it('lists every member of the direct scope in one band on the hovered card', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })

    h.hoverAndDraw('t_c')

    expect(bandRoot(), 'two linked cards are off screen: the band must appear').not.toBeNull()
    expect(scope().querySelectorAll('[data-kanban-edges-nav]').length, 'exactly one band is shown').toBe(1)
    expect(
      bandCounter(),
      'the band lists the three linked cards of the direct scope: A above, B below, D on screen'
    ).toEqual(['3'])
  })

  it('lists a linked card beyond the lane window in the band', async () => {
    await openBase()
    h.setLaneWindow(350)

    h.hoverAndDraw('t_c')

    expect(bandRoot(), 'the right card is outside the lane window: the band must appear').not.toBeNull()
    expect(bandCounter(), 'the three linked cards are listed, D beyond the window included').toEqual(['3'])
  })

  it('lists a card in the same column as the hovered card in the band', async () => {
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

    expect(bandRoot(), 'a card in the same column is listed in the band').not.toBeNull()
    expect(bandCounter(), 'one card in the same column is off screen').toEqual(['1'])
  })

  // Off screen is judged on the middle of the card, against the band and the lane window.
  it('counts a linked card above the visible band as off screen', async () => {
    await openBase({ t_a: ABOVE })

    h.hoverAndDraw('t_c')

    expect(
      bandCounter(),
      'the card above the band opens the list, which holds all three linked cards'
    ).toEqual(['3'])
  })

  it('counts a linked card below the visible band as off screen', async () => {
    await openBase({ t_b: BELOW })

    h.hoverAndDraw('t_c')

    expect(
      bandCounter(),
      'the card below the band opens the list, which holds all three linked cards'
    ).toEqual(['3'])
  })

  it('opens the band for the card below it and counts the whole scope, even with a top edge above the band', async () => {
    // A: top at -20, height 50, so its middle is at 5, inside the band that starts at 0. B is really below the band.
    await openBase({ t_a: -20, t_b: BELOW })

    h.hoverAndDraw('t_c')

    expect(
      bandCounter(),
      'B, below the band, opens the list, which holds all three linked cards'
    ).toEqual(['3'])
  })

  it('uses the lane scroll window: a card left of the window is off screen, a card inside it is not', async () => {
    // The lane is scrolled by 400px: the window is 400..750 in content coordinates.
    // A and B sit in the first column (content 10..110): off to the left. D sits in the third column (content 410..510): inside.
    await openBase()
    h.setLaneWindow(350, 400)

    h.hoverAndDraw('t_c')

    expect(bandCounter(), 'the left cards outside the window open the list, D inside it is listed too').toEqual(['3'])
  })

  // The band itself.
  it('shows one band with two step buttons and a counter when a card is off screen', async () => {
    await openBase({ t_a: ABOVE })
    h.setLaneWindow(350)

    h.hoverAndDraw('t_c')

    expect(scope().querySelectorAll('[data-kanban-edges-nav]').length, 'one band, not one per side').toBe(1)
    expect(bandButton(UP), 'the band must have an up step button').not.toBeNull()
    expect(bandButton(DOWN), 'the band must have a down step button').not.toBeNull()
    expect(bandButton(UP)?.type, 'the up step must be type="button"').toBe('button')
    expect(bandButton(DOWN)?.type, 'the down step must be type="button"').toBe('button')
    expect(
      bandCounter(),
      'the band lists the three linked cards: A above, B and D on screen'
    ).toEqual(['3'])
  })

  it('shows no control when every linked card is on screen', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')
    expect(bandRoot(), 'precondition: with A off screen, hovering C shows the band').not.toBeNull()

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
    expect(bandRoot(), 'precondition: hovering C, which has links, shows the band').not.toBeNull()

    h.hoverAndDraw('t_e')

    expect(scope().querySelectorAll('[data-kanban-edges-nav]').length, 'the unlinked card shows no control').toBe(0)
  })

  it('shows no control in dependency lines off mode', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')
    expect(bandRoot(), 'precondition: in hover mode, hovering C shows the band').not.toBeNull()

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
    expect(bandRoot(), 'precondition: hovering C shows the band').not.toBeNull()

    h.dragStart('t_c')

    expect(
      scope().querySelectorAll('[data-kanban-edges-nav]').length,
      'a drag in progress shows no navigation control'
    ).toBe(0)
  })

  // Reading order from a source, and the end of each direction.
  it('steps down from the source in reading order: the card after it, then the next ones, and stops with no wrap', async () => {
    await h.open(sideBoard(), { t_s: 300, t_p: ABOVE, t_o: BELOW, t_n: ABOVE, t_f: BELOW })
    h.hoverAndDraw('t_s')

    // Reading order: P (column 0, above S), O (column 0, below S), N (column 1), F (column 2).
    // P is read before S, so the first down step goes to O.
    const expected: [string, string][] = [
      ['t_o', '2/4'],
      ['t_n', '3/4'],
      ['t_f', '4/4']
    ]
    for (const [id, position] of expected) {
      bandStep(DOWN)
      expect(h.lastScroll()?.el, `the down step must select the card ${id}`).toBe(h.card(id))
      expect(bandCounter(), `the counter must read ${position} after selecting ${id}`).toEqual([position])
    }

    const before = h.scrolls().length
    expect(bandButton(DOWN)?.disabled, 'the down step is disabled on the last card: no wrap').toBe(true)
    fireEvent.click(bandButton(DOWN)!)
    expect(h.scrolls().length, 'a press on the disabled down step scrolls nothing').toBe(before)
  })

  it('steps up from the source to the card before it, then stops at the first card with no wrap', async () => {
    await h.open(sideBoard(), { t_s: 300, t_p: ABOVE, t_o: BELOW, t_n: ABOVE, t_f: BELOW })
    h.hoverAndDraw('t_s')

    bandStep(UP)
    expect(h.lastScroll()?.el, 'the up step selects P, the card before the source').toBe(h.card('t_p'))
    expect(bandCounter(), 'the counter reads 1/4 on P').toEqual(['1/4'])

    const before = h.scrolls().length
    expect(bandButton(UP)?.disabled, 'the up step is disabled on the first card: no wrap').toBe(true)
    fireEvent.click(bandButton(UP)!)
    expect(h.scrolls().length, 'a press on the disabled up step scrolls nothing').toBe(before)
  })

  it('steps up from the source through the cards on its left, the lower one of the column first', async () => {
    // C has two parents and no child: nothing follows it in the reading order.
    await h.open(
      boardOf(
        [
          ['ready', ['t_a', 't_b']],
          ['running', ['t_c']]
        ],
        [
          ['t_a', 't_c'],
          ['t_b', 't_c']
        ]
      ),
      { t_a: ABOVE, t_b: BELOW }
    )
    h.hoverAndDraw('t_c')

    // A and B are both read before C, so the down step has nothing after the source.
    expect(bandButton(DOWN)?.disabled, 'from the source the down step is disabled: no card follows it').toBe(true)

    bandStep(UP)
    expect(h.lastScroll()?.el, 'the first up step selects B, the lower card of the column').toBe(h.card('t_b'))
    expect(bandCounter(), 'the counter reads 2/2 on B').toEqual(['2/2'])

    bandStep(UP)
    expect(h.lastScroll()?.el, 'the second up step selects A, the upper card of the column').toBe(h.card('t_a'))
    expect(bandCounter(), 'the counter reads 1/2 on A').toEqual(['1/2'])
  })

  it('walks the reading order from the source back to the first column, nearest card first', async () => {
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

    // Reading order: Z (column 0), X1 (column 1, above), X2 (column 1, below). S comes after all three.
    const expected: [string, string][] = [
      ['t_x2', '3/3'],
      ['t_x1', '2/3'],
      ['t_z', '1/3']
    ]
    for (const [id, position] of expected) {
      bandStep(UP)
      expect(h.lastScroll()?.el, `the up step must select ${id}`).toBe(h.card(id))
      expect(bandCounter(), `the counter must read ${position} after selecting ${id}`).toEqual([position])
    }
    expect(bandButton(UP)?.disabled, 'the up step is disabled on the first card of the reading order').toBe(true)
  })

  it('with one target, up selects it and both arrows then stop on it, with no wrap', async () => {
    // A feeds C, and C feeds nobody: one linked card.
    await h.open(
      boardOf(
        [
          ['ready', ['t_a']],
          ['running', ['t_c']]
        ],
        [['t_a', 't_c']]
      ),
      { t_a: ABOVE }
    )
    h.hoverAndDraw('t_c')

    bandStep(UP)

    expect(h.lastScroll()?.el, 'the up step selects A, the only target').toBe(h.card('t_a'))
    expect(bandCounter(), 'the counter reads 1/1 with a single target').toEqual(['1/1'])
    expect(bandButton(UP)?.disabled, 'the up step is disabled on the only target: no wrap').toBe(true)
    expect(bandButton(DOWN)?.disabled, 'the down step is disabled on the only target: no wrap').toBe(true)
  })

  it('stops at both ends of the list, with no wrap', async () => {
    // t_f is on screen: the band still holds it, with t_p, t_o and t_n.
    await h.open(sideBoard(), { t_s: 300, t_p: ABOVE, t_o: BELOW, t_n: ABOVE, t_f: 300 })
    h.hoverAndDraw('t_s')

    expect(bandCounter(), 'four targets are listed before any press').toEqual(['4'])
    bandStep(UP)
    expect(h.lastScroll()?.el, 'the up step from the source selects the first of the four').toBe(h.card('t_p'))
    bandStep(DOWN)
    expect(h.lastScroll()?.el, 'the down step selects the second of the four').toBe(h.card('t_o'))
    bandStep(DOWN)
    expect(h.lastScroll()?.el, 'the down step selects the third of the four').toBe(h.card('t_n'))
    bandStep(DOWN)
    expect(h.lastScroll()?.el, 'the down step selects the last of the four').toBe(h.card('t_f'))

    const before = h.scrolls().length
    expect(bandButton(DOWN)?.disabled, 'the down step is disabled after the last of the four: no wrap').toBe(true)
    fireEvent.click(bandButton(DOWN)!)
    expect(h.scrolls().length, 'a press on the disabled down step scrolls nothing').toBe(before)
  })

  // A press pins the hovered card, selects the target and scrolls to it, without opening the card.
  it('pins the hovered card and scrolls the first target into view, centred and smooth', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    bandStep(UP)

    expect(h.pinnedIds(), 'a press pins the hovered card, so it stays shown while the control is used').toEqual(['t_c'])
    expect(h.lastScroll()?.el, 'the first target must be scrolled into view').toBe(h.card('t_b'))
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

    bandStep(UP)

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

    bandStep(UP)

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
    bandStep(UP)
    expect(bandCounter(), 'after the first press the counter reads 2/3 on B').toEqual(['2/3'])

    h.setTops({ t_a: 10, t_b: 90 })
    h.scrollLane()
    h.nextFrame()

    expect(bandRoot(), 'the band must stay shown though no target is off screen now').not.toBeNull()
    expect(bandCounter(), 'the list keeps its three cards: the count stays 2/3').toEqual(['2/3'])
  })

  it('resets the list to the whole scope when the pin is released', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')
    bandStep(UP)

    h.setTops({ t_a: 10 })
    h.scrollLane()
    h.nextFrame()
    expect(bandCounter(), 'the count keeps 2/3 after A is back on screen').toEqual(['2/3'])

    h.pressKey('Escape')
    h.nextFrame()

    expect(h.pinnedIds(), 'Escape releases the pin').toEqual([])
    expect(bandCounter(), 'released: the list resets to every member of the scope').toEqual(['3'])
    expect(h.focusedPaths(), 'the list reset clears the focused arrow').toEqual([])
  })

  it('resets the list when the board data is reloaded', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')
    bandStep(UP)

    fixture.board = baseBoard()
    h.setTops({ t_a: 10 })
    await h.refresh()

    expect(bandCounter(), 'after a reload the list resets to the three members of the scope').toEqual(['3'])
  })

  // Counter and labels.
  it('shows the total alone until a card is selected, then the position over the total', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    expect(bandCounter(), 'before any press the counter shows the total alone').toEqual(['3'])
    bandStep(UP)
    expect(bandCounter(), 'after the first up press the counter reads 2/3').toEqual(['2/3'])
  })

  it('names each step button with its position, in English, without a side', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    bandStep(UP)

    expect(bandButton(UP)?.getAttribute('aria-label'), 'the previous button names its own target').toBe(
      'Previous linked card (1 of 3)'
    )
    expect(bandButton(DOWN)?.getAttribute('aria-label'), 'the next button names its own target').toBe(
      'Next linked card (3 of 3)'
    )
    expect(bandButton(UP)?.getAttribute('title'), 'the previous button explains its action on hover').toBe(
      'Previous linked card (1 of 3)'
    )
    expect(bandButton(DOWN)?.getAttribute('title'), 'the next button explains its action on hover').toBe(
      'Next linked card (3 of 3)'
    )
    expect(
      h.bandRoot()?.querySelector('button[data-nav-count]')?.getAttribute('title'),
      'the counter explains its return action on hover'
    ).toContain('Back to the source card')
  })

  // A single focused arrow, along the reading order.
  it('marks only the arrow to the selected card as focused, and moves the mark along the order', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.setLaneWindow(350)
    h.hoverAndDraw('t_c')

    bandStep(UP)
    expect(h.focusedPaths(), 'the arrow from the hovered card to the selected card B is the focused one').toEqual([
      't_b>t_c'
    ])

    bandStep(DOWN)
    expect(h.focusedPaths(), 'the next step moves the single focus to the arrow of D').toEqual(['t_c>t_d'])
  })

  it('removes the focused mark when the pin is released', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')
    bandStep(UP)
    expect(h.focusedPaths(), 'a press focuses the arrow of the selected card').toEqual(['t_b>t_c'])

    h.pressKey('Escape')
    h.nextFrame()

    expect(h.focusedPaths(), 'releasing the pin resets the cycle and removes the focused mark').toEqual([])
  })

  // A live board.
  it('no longer counts or selects a card removed from the board between two presses', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')
    bandStep(UP)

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
    expect(bandCounter(), 'the removed card is no longer counted').toEqual(['2'])
    bandStep(UP)
    expect(h.lastScroll()?.el, 'the next press selects the card that is still there').toBe(h.card('t_a'))
    expect(bandCounter(), 'the counter reads 1/2 for the two remaining cards').toEqual(['1/2'])
  })

  it('hides the control when the last off-screen card is removed from the board', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')
    bandStep(UP)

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

    expect(bandRoot(), 'no off-screen card is left, so the band must go').toBeNull()
  })

  // Keyboard.
  it('makes the step buttons native buttons that Tab reaches, and disables the step with no card in that direction', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')

    for (const arrow of [UP, DOWN]) {
      const button = bandButton(arrow)
      expect(button?.tagName, `the ${arrow} step must be a button element`).toBe('BUTTON')
      expect(button?.type, `the ${arrow} step must be type="button"`).toBe('button')
      expect(button?.tabIndex, `the ${arrow} step must be in the tab order`).toBeGreaterThanOrEqual(0)
    }
    expect(bandButton(UP)?.disabled, 'the up step is enabled: A is read before the source').toBe(false)
    expect(bandButton(DOWN)?.disabled, 'the down step is enabled: D is read after the source').toBe(false)
  })

  it('pins no other card when P is pressed on a step button', async () => {
    await openBase({ t_a: ABOVE })
    h.hoverAndDraw('t_c')
    const button = bandButton(UP)
    expect(button, 'the up step button must be rendered').not.toBeNull()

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
    expect(bandRoot(), 'precondition: the frame draws the band, so off-screen targets are present').not.toBeNull()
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
    bandStep(DOWN)
    expect(bandCounter(), 'precondition: A has its cycle started, the counter reads 1/2').toEqual(['1/2'])

    h.hover('t_b')
    h.pressKey('p')
    h.nextFrame()

    expect(h.pinnedIds(), 'the pinned card is now B').toContain('t_b')
    expect(
      bandCounter(),
      'B shows its own two targets with no selection: the counter reads the total alone'
    ).toEqual(['2'])
    expect(h.focusedPaths(), 'no arrow is focused after the card changed').toEqual([])
  })

  it('keeps the pin on the hovered card when an up step is pressed on it again', async () => {
    await openBase({ t_a: ABOVE, t_b: BELOW })
    h.hoverAndDraw('t_c')

    bandStep(UP)
    expect(h.pinnedIds(), 'the first press pins C').toEqual(['t_c'])
    bandStep(UP)

    expect(h.pinnedIds(), 'a second up press keeps the pin on C').toEqual(['t_c'])
  })
})

describe('kanban desktop board: pointer bridge between a card and its navigation control', () => {
  // C is linked to A (off screen, column 0) and D (column 2). G and H form another group, on screen.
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
    expect(bandRoot(), 'precondition: hovering C shows the band').not.toBeNull()
    expect(h.pathPairs(), 'precondition: hovering C draws its two edges').toEqual(['t_a>t_c', 't_c>t_d'])
  }

  const upButton = () => {
    const button = bandButton(UP)
    expect(button, 'the band must show its up step button').not.toBeNull()

    return button!
  }

  const bridgeSnapshot = () => ({
    traits: h.pathPairs(),
    control: bandRoot() !== null,
    counter: bandCounter(),
    pinned: h.pinnedIds(),
    focused: h.focusedPaths()
  })

  it('keeps the card lines and its control when the pointer moves from the card to its control', async () => {
    await openBridge()

    h.moveBetween(h.card('t_c'), upButton())
    h.nextFrame()

    expect(h.pathPairs(), 'moving onto the control keeps the lines of C').toEqual(['t_a>t_c', 't_c>t_d'])
    expect(bandRoot(), 'moving onto the control keeps the band shown').not.toBeNull()
    expect(bandCounter(), 'moving onto the control keeps the count and does not reset it').toEqual(['2'])
  })

  it('changes nothing when the pointer moves from the control back onto its card', async () => {
    await openBridge()
    h.moveBetween(h.card('t_c'), upButton())
    h.nextFrame()
    const before = bridgeSnapshot()

    h.moveBetween(upButton(), h.card('t_c'))
    h.nextFrame()

    expect(bridgeSnapshot(), 'moving from the control back onto C must change nothing').toEqual(before)
  })

  it('shows the group of another card when the pointer moves from the control to it', async () => {
    await openBridge()
    h.moveBetween(h.card('t_c'), upButton())
    h.nextFrame()

    h.moveBetween(upButton(), h.card('t_g'))
    h.nextFrame()

    expect(h.pathPairs(), 'leaving the control for G is an ordinary move: only the group of G is drawn').toEqual([
      't_g>t_h'
    ])
  })

  it('drops the lines of the card when the pointer leaves the control for empty space, if the card is not pinned', async () => {
    await openBridge()
    h.moveBetween(h.card('t_c'), upButton())
    h.nextFrame()

    h.moveBetween(upButton(), null)
    h.nextFrame()

    expect(h.pathPairs(), 'leaving the control for empty space: no line remains, since C is not pinned').toEqual([])
    expect(h.pinnedIds(), 'the card was never pinned, so it stays unpinned').toEqual([])
  })

  it('places the control outside any card and outside the hidden edge layer', async () => {
    await openBridge()

    const control = bandRoot()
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
      bandRoot(),
      'precondition: hovering C shows the band, so the hovers below do change the navigation'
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
    expect(bandRoot(), 'precondition: the band appeared').not.toBeNull()
    h.leave('t_c')
    h.nextFrame()
    const records = observer.takeRecords()
    observer.disconnect()

    expect(bandRoot(), 'precondition: the band went away').toBeNull()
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

    bandStep(UP)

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

// The pin key flips the state of the card the pointer is on: the reference behaviour of the pin on desktop.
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
