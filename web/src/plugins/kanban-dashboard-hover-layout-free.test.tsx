// @vitest-environment jsdom
/**
 * Contract (dashboard): a hover changes only the dimming, the pin button is always mounted, plus the non-regression
 * of edges on the next frame and no computed style during a hover.
 *
 * Runs the REAL `plugins/kanban/dashboard/dist/index.js` through the shared harness, on a board of 21 cards.
 * Mechanisms: the renders of `EdgePinButton` are counted per card id by the harness wrapper (`renders.pins`); the mutations of the card
 * band are read with a `MutationObserver` (`takeRecords`, synchronous); the frame is simulated (`nextFrame`).
 */
import { act } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { boardFixture, installKanbanHarness, renders, resetRenders } from './kanban-dashboard-harness'

const h = installKanbanHarness()
const { nextFrame } = h

// --- Board: the A–E fixture (A>C, B>C, C>D, E alone) plus 16 unlinked cards: 21 cards. ---
const crowdedBoard = () => {
  const base = boardFixture()
  const template = base.columns[0].tasks[0]
  const extra = Array.from({ length: 16 }, (_, i) => ({ ...template, id: `t_x${i}`, title: `Extra ${i}` }))
  return { ...base, columns: base.columns.map((c, i) => (i === 0 ? { ...c, tasks: [...c.tasks, ...extra] } : c)) }
}
const CARD_COUNT = 21

const cardOf = (id: string) => document.querySelector<HTMLElement>(`[data-task-id="${id}"]`)
const pinCount = () => document.querySelectorAll('[data-kanban-edges-pin]').length
const pinnedId = () => document.querySelector<HTMLElement>('[data-pinned="true"]')?.getAttribute('data-task-id') ?? null
const pathPairs = () => h.pathPairs()
const pinRenders = () => Object.values(renders.pins).reduce((sum, n) => sum + n, 0)
const click = (el: Element | null) => {
  expect(el, 'the element to click must be rendered').not.toBeNull()
  act(() => {
    el!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
  })
}


// --- Mutation check of the card band. Allowed: an attribute data-dimmed on a card, or any change inside [data-kanban-edges]. ---
const describeNode = (node: Node) =>
  node instanceof Element ? `<${node.tagName.toLowerCase()} class="${node.getAttribute('class') ?? ''}">` : String(node)
const allowed = (rec: MutationRecord) => {
  if (rec.type === 'attributes' && rec.attributeName === 'data-dimmed') {
    return (rec.target as Element).classList.contains('hermes-kanban-card')
  }
  return rec.target instanceof Element && rec.target.closest('[data-kanban-edges]') !== null
}
const offending = (records: MutationRecord[]) =>
  records
    .filter(rec => !allowed(rec))
    .map(rec => `${rec.type}${rec.attributeName ? ` ${rec.attributeName}` : ''} on ${describeNode(rec.target)}`)
// Lowest common ancestor of a card of the first column (t_a) and a card of the last one (t_d): the band of all cards.
const bandOf = () => {
  const last = cardOf('t_d')!
  let el = cardOf('t_a')!.parentElement
  while (el && !el.contains(last)) el = el.parentElement
  expect(el, 'the cards must share a common ancestor, the band').not.toBeNull()
  return el!
}

describe('kanban dashboard plugin: pin button always mounted', () => {
  it('hover mode without hover: one pin button per card, and the same count after a hover and a leave', async () => {
    h.setConfig({ render_markdown: true, dependency_lines: 'hover' })
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    expect(document.querySelectorAll('[data-task-id]').length, 'precondition: the board renders 21 cards').toBe(CARD_COUNT)

    expect(pinCount(), 'hover mode without hover: every card renders its pin button').toBe(CARD_COUNT)

    h.hover('t_c')
    nextFrame()
    h.leave('t_c')
    nextFrame()

    expect(pinCount(), 'after a hover of C then a leave, the pin buttons are still one per card').toBe(CARD_COUNT)
  })

  it('hovering and leaving five cards renders no EdgePinButton', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    resetRenders()

    for (const id of ['t_a', 't_b', 't_c', 't_d', 't_e']) {
      h.hover(id)
      nextFrame()
      h.leave(id)
      nextFrame()
    }

    expect(pinRenders(), 'hover then leave on five cards: no EdgePinButton may re-render').toBe(0)
  })

  it('toggling the pin with P re-renders at most two pin buttons, and pins the hovered C', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    h.hover('t_c')
    nextFrame()
    resetRenders()

    h.pressKey('p')
    nextFrame()

    expect(pinnedId(), 'precondition: P pins the hovered C').toBe('t_c')
    expect(pinRenders(), 'pinning C re-renders at most two pin buttons: the previous pin and the new one').toBeLessThanOrEqual(2)
  })
})

describe('kanban dashboard plugin: a hover changes only the dimming', () => {
  // Every mutation of the band between the hover and the end of the frame is allowed; anything else is not.
  const watchBand = () => {
    const observer = new MutationObserver(() => {})
    observer.observe(bandOf(), { subtree: true, childList: true, attributes: true })
    return observer
  }

  it('entering a linked card changes only data-dimmed on cards, or the edge layer, until the next frame', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    const observer = watchBand()

    h.hover('t_c')
    nextFrame()
    const records = observer.takeRecords()

    expect(
      records.some(r => r.type === 'attributes' && r.attributeName === 'data-dimmed'),
      'sanity: entering C dims the cards outside its cluster, so data-dimmed records exist'
    ).toBe(true)
    expect(offending(records), 'entering a linked card: only data-dimmed and [data-kanban-edges] may mutate').toEqual([])
  })

  it('leaving a linked card changes only data-dimmed on cards, or the edge layer', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    h.hover('t_c')
    nextFrame()
    const observer = watchBand()

    h.leave('t_c')
    nextFrame()
    const records = observer.takeRecords()

    expect(records.length, 'sanity: leaving C lifts the dimming, so records exist').toBeGreaterThan(0)
    expect(offending(records), 'leaving a linked card: only data-dimmed and [data-kanban-edges] may mutate').toEqual([])
  })

  it('passing directly from card A to card C changes only data-dimmed on cards, or the edge layer', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    h.hover('t_a')
    nextFrame()
    const observer = watchBand()

    h.leave('t_a')
    h.hover('t_c')
    nextFrame()
    const records = observer.takeRecords()

    expect(pathPairs(), 'sanity: the frame draws the cluster of C').toEqual(['t_a>t_c', 't_b>t_c', 't_c>t_d'])
    expect(offending(records), 'passing from A to C: only data-dimmed and [data-kanban-edges] may mutate').toEqual([])
  })

  it('no card gets a child node added or removed during a hover (zero childList in a card)', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    const observer = watchBand()

    h.hover('t_c')
    nextFrame()
    h.leave('t_c')
    nextFrame()
    const inCard = observer
      .takeRecords()
      .filter(r => r.type === 'childList' && r.target instanceof Element && r.target.closest('[data-task-id]'))

    expect(inCard.length, 'a hover and its leave must not add or remove a node inside any card').toBe(0)
  })
})

describe('kanban dashboard plugin non-regression', () => {
  it('hovering C draws no edge before the next frame, then its three direct edges on that frame', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()

    h.hover('t_c')
    expect(pathPairs(), 'before the next frame no edge may be drawn').toEqual([])
    nextFrame()

    expect(pathPairs(), 'on the next frame: A>C, B>C and C>D are drawn').toEqual(['t_a>t_c', 't_b>t_c', 't_c>t_d'])
  })

  it('pin by click: clicking the pin button of C, the pointer not on it, pins C', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()

    click(cardOf('t_c')!.querySelector<HTMLElement>('[data-kanban-edges-pin]'))

    expect(pinnedId(), 'a click on the pin button of C must pin C, as the P key does').toBe('t_c')
  })

  it('pin by P: the hovered C is pinned by the P key, and its pin button is the one that is pressed', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    h.hover('t_c')
    nextFrame()

    h.pressKey('p')

    expect(pinnedId(), 'P on the hovered C pins it').toBe('t_c')
    expect(
      cardOf('t_c')!.querySelector('[data-kanban-edges-pin]')?.getAttribute('aria-pressed'),
      'the pin button of the pinned C reports aria-pressed="true"'
    ).toBe('true')
  })

  it('a hover and its frame call no getComputedStyle, with every pin button mounted', async () => {
    h.setBoard(crowdedBoard())
    await h.renderPlugin()
    const spy = vi.spyOn(globalThis, 'getComputedStyle')
    try {
      globalThis.getComputedStyle(document.documentElement)
      expect(spy, 'sanity: the spy observes a direct call, so the check below is meaningful').toHaveBeenCalledTimes(1)
      spy.mockClear()

      h.hover('t_c')
      nextFrame()
      expect(pathPairs(), 'sanity: the frame of the hover draws the three edges').toHaveLength(3)
      h.leave('t_c')
      nextFrame()

      expect(spy, 'a hover and its frame must not read the computed style').not.toHaveBeenCalled()
    } finally {
      spy.mockRestore()
    }
  })
})
