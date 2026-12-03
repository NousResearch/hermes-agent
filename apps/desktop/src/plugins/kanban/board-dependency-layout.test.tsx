/**
 * Contract on the real desktop board:
 * a hover changes only the dimming and the edge layer; the pin button stays mounted.
 *
 * Fixture: the board (X>A, A>C, B>C, C>D, D>G, B>F, E alone) with 12 unlinked fillers, so N = 20 cards.
 * Only the kanban REST layer is mocked. Layout reads go through a live stub, as in board-dependency-frames.test.tsx.
 * requestAnimationFrame is simulated: a callback waits until nextFrame() runs the callbacks queued so far.
 *
 * Decisions of this file (the contract, not the implementation):
 * - Criterion 4 counting: a pin-button redraw is a DOM mutation that inserts, removes or changes a node of
 *   `[data-kanban-edges-pin]`, observed with a MutationObserver on document.body and attributed to its card (`data-task-id`).
 * - Criterion 5 band: the `.overflow-x-auto` lane of the cards (board.tsx). The layer is `svg[data-kanban-edges]`.
 */

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, renderHook, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useKeybinds } from '@/app/hooks/use-keybinds'
import { createPluginContext } from '@/contrib/plugin'
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug, $dependencyLines } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'
import plugin from './plugin'
import type { KanbanEdge } from './types'

let root: HTMLElement
const disposers: Array<() => void> = []

const fixture = vi.hoisted(() => ({ board: null as unknown }))

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 20 }],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => fixture.board),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] }))
}))

const FILLERS = Array.from({ length: 12 }, (_, i) => `t_p${String(i + 1).padStart(2, '0')}`)

const TITLES: Record<string, string> = {
  t_a: 'Alpha shipping',
  t_b: 'Bravo shipping',
  t_c: 'Charlie shipping',
  t_d: 'Delta release',
  t_e: 'Echo drafts',
  t_f: 'Foxtrot drafts',
  t_g: 'Golf release',
  t_h: 'Hotel drafts',
  t_x: 'Xray backlog',
  ...Object.fromEntries(FILLERS.map((id, i) => [id, `Filler ${i + 1}`]))
}

const EDGES: KanbanEdge[] = [
  { parent: 't_x', child: 't_a' },
  { parent: 't_a', child: 't_c' },
  { parent: 't_b', child: 't_c' },
  { parent: 't_c', child: 't_d' },
  { parent: 't_d', child: 't_g' },
  { parent: 't_b', child: 't_f' }
]

const BASE_STATUS: Record<string, string> = { t_c: 'running', t_d: 'review' }
const ALL_IDS = ['t_x', 't_a', 't_b', 't_c', 't_d', 't_e', 't_f', 't_g', ...FILLERS]
const CARD_COUNT = 20

// Direct relatives of C are A, B, D: in the default scope, every other card is dimmed.
const OTHERS_OF_C = ALL_IDS.filter(id => !['t_a', 't_b', 't_c', 't_d'].includes(id)).sort()
const DIRECT_OF_C = ['t_a>t_c', 't_b>t_c', 't_c>t_d']

const boardOf = () => {
  const statusOf = (id: string) => BASE_STATUS[id] ?? 'ready'
  const task = (id: string) => ({ id, status: statusOf(id), tenant: null, title: TITLES[id] })

  return {
    assignees: [],
    columns: ['ready', 'running', 'review'].map(name => ({
      name,
      tasks: ALL_IDS.filter(id => statusOf(id) === name).map(task)
    })),
    edges: EDGES,
    latest_event_id: 0,
    now: 0,
    tenants: []
  }
}

type Rect = { left: number; top: number; right: number; bottom: number }

const LANE: Rect = { left: 0, top: 0, right: 2000, bottom: 2000 }

// A card's rect follows its place in the DOM: its column gives x, its row gives y.
const rectOfElement = (el: Element): Rect => {
  const card = el.closest('[data-task-id]')
  const lane = card?.closest('.overflow-x-auto')

  if (!card || !lane) {
    return LANE
  }

  const columns = Array.from(lane.children)
  const column = columns.find(col => col.contains(card))!
  const cards = Array.from(column.getElementsByTagName('*')).filter(node => node.hasAttribute('data-task-id'))
  const left = 200 * columns.indexOf(column) + 10
  const top = 80 * cards.indexOf(card) + 10

  return { left, top, right: left + 100, bottom: top + 50 }
}

const originalRect = Element.prototype.getBoundingClientRect
let disposeLocales: () => void = () => undefined

// requestAnimationFrame is simulated: callbacks wait until nextFrame() runs those queued so far.
const frames = new Map<number, FrameRequestCallback>()

const stubFrames = () => {
  frames.clear()
  let lastId = 0

  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frames.set(++lastId, callback)

    return lastId
  })
  vi.stubGlobal('cancelAnimationFrame', (id: number) => {
    frames.delete(id)
  })
}

const nextFrame = () =>
  act(() => {
    const due = [...frames.values()]

    frames.clear()

    for (const callback of due) {
      callback(0)
    }
  })

beforeEach(() => {
  vi.useFakeTimers()
  fixture.board = boardOf()
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  // The pin key is a registered action; it exists only once the plugin is registered.
  plugin.register(createPluginContext('kanban', dispose => disposers.push(dispose)))
  $dependencyLines.set('hover')
  stubFrames()

  Element.prototype.getBoundingClientRect = function (this: Element) {
    const r = rectOfElement(this)

    return { ...r, x: r.left, y: r.top, width: r.right - r.left, height: r.bottom - r.top, toJSON: () => r } as DOMRect
  }
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  Element.prototype.getBoundingClientRect = originalRect
  disposeLocales()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  $boardSlug.set('')
  $dependencyLines.set('hover')
})

const advance = (ms: number) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })

const mount = async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  root = render(
    <QueryClientProvider client={client}>
      <KanbanBoardPage />
    </QueryClientProvider>
  ).baseElement

  for (let i = 0; i < 50 && !screen.queryByText(TITLES.t_e); i++) {
    await advance(0)
  }

  expect(screen.queryByText(TITLES.t_e), 'the board must render its cards before the test acts').not.toBeNull()
}

const cardOf = (id: string) => screen.getByText(TITLES[id]).closest<HTMLElement>('[draggable="true"]')!
const hover = (id: string) => fireEvent.mouseEnter(cardOf(id))
const leave = (id: string) => fireEvent.mouseLeave(cardOf(id))
const pressKey = (key: string) => fireEvent.keyDown(root, { key })
const pinButtonOf = (id: string) => cardOf(id).querySelector<HTMLButtonElement>('[data-kanban-edges-pin]')

const pathPairs = () =>
  [...root.querySelectorAll<SVGPathElement>('path[data-parent]')]
    .map(path => `${path.dataset.parent}>${path.dataset.child}`)
    .sort()

const dimmedCards = () =>
  [...root.querySelectorAll<HTMLElement>('[data-task-id][data-dimmed="true"]')].map(el => el.dataset.taskId ?? '').sort()

const pinnedIds = () =>
  [...root.querySelectorAll<HTMLElement>('[data-pinned="true"]')].map(el => el.dataset.taskId ?? '').sort()

const pinCount = () => root.querySelectorAll('[data-kanban-edges-pin]').length

const PIN_SELECTOR = '[data-kanban-edges-pin]'

// ---- Pin-button redraw, observed as DOM mutations (criterion 4) ----

const elementOf = (node: Node): Element | null => (node instanceof Element ? node : node.parentElement)

const isPinRecord = (record: MutationRecord) => {
  const nodes = [...record.addedNodes, ...record.removedNodes]

  return (
    elementOf(record.target)?.closest(PIN_SELECTOR) != null ||
    nodes.some(node => node instanceof Element && (node.matches(PIN_SELECTOR) || node.querySelector(PIN_SELECTOR) !== null))
  )
}

const cardOfRecord = (record: MutationRecord) => elementOf(record.target)?.closest('[data-task-id]')?.getAttribute('data-task-id') ?? '?'

const watchBody = () => {
  const observer = new MutationObserver(() => undefined)

  observer.observe(root, { attributes: true, characterData: true, childList: true, subtree: true })

  return observer
}

// ---- Layer and dimming only (criterion 5) ----

const watchBand = () => {
  const band = cardOf('t_a').closest<HTMLElement>('.overflow-x-auto')

  expect(band, 'precondition: the card band (.overflow-x-auto) must exist').not.toBeNull()

  const observer = new MutationObserver(() => undefined)

  observer.observe(band!, { attributes: true, childList: true, subtree: true })

  return observer
}

const inLayer = (record: MutationRecord) => elementOf(record.target)?.closest('svg[data-kanban-edges]') != null

const inCard = (record: MutationRecord) => elementOf(record.target)?.closest('[data-task-id]') != null

// Allowed after a hover: a data-dimmed write on a card root, or any mutation inside the SVG layer.
const isDimmingOrLayer = (record: MutationRecord) =>
  inLayer(record) || (record.type === 'attributes' && record.attributeName === 'data-dimmed' && elementOf(record.target)?.hasAttribute('data-task-id') === true)

const describeRecord = (record: MutationRecord) => {
  const target = elementOf(record.target)
  const where = `<${target?.tagName.toLowerCase()} data-task-id="${target?.closest('[data-task-id]')?.getAttribute('data-task-id') ?? ''}">`

  return record.type === 'attributes' ? `attribute ${record.attributeName} on ${where}` : `childList on ${where}`
}

// ---- Criterion 2: the pin button stays mounted ----

describe('criterion 2: the pin button is mounted on every card, hover or not', () => {
  it('mounted: in hover mode and without any hover, each of the 20 cards renders one pin button; a hover and a leave change nothing', async () => {
    await mount()

    expect(root.querySelectorAll('[data-task-id]').length, 'precondition: the board holds N = 20 cards').toBe(CARD_COUNT)
    expect(pinCount(), 'hover mode, no hover: one pin button per card').toBe(CARD_COUNT)

    hover('t_c')
    nextFrame()

    expect(pinCount(), 'hover mode, C hovered: still one pin button per card').toBe(CARD_COUNT)

    leave('t_c')
    nextFrame()

    expect(pinCount(), 'after the leave of C: the number of pin buttons must not change').toBe(CARD_COUNT)
  })
})

// ---- Criterion 4: no subscription to the hover ----

describe('criterion 4: a hover or a pin redraws no pin button', () => {
  it('hover: hovering then leaving 5 cards redraws no pin button (0 redraw)', async () => {
    await mount()

    const observer = watchBody()

    observer.takeRecords()

    for (const id of ['t_a', 't_b', 't_c', 't_d', 't_e']) {
      hover(id)
      nextFrame()
      leave(id)
    }

    const records = observer.takeRecords()

    observer.disconnect()

    expect(records.length, 'precondition: the hovers must change the board, or the count proves nothing').toBeGreaterThan(0)
    expect(
      records.filter(isPinRecord).map(describeRecord),
      'hover then leave of 5 cards: no pin button may be inserted, removed or changed'
    ).toEqual([])
  })

  it('toggle: pinning the hovered C with L redraws at most two pin buttons', async () => {
    await mount()
    hover('t_c')
    nextFrame()

    const observer = watchBody()

    observer.takeRecords()
    fireEvent.click(pinButtonOf('t_c')!)

    const records = observer.takeRecords()

    observer.disconnect()

    expect(pinnedIds(), 'precondition: the pin button of the hovered C must pin C').toEqual(['t_c'])

    const redrawn = [...new Set(records.filter(isPinRecord).map(cardOfRecord))].sort()

    expect(redrawn, 'precondition: the pin of C must redraw the pin button of C').toContain('t_c')
    expect(redrawn.length, `pinning C may redraw at most two pin buttons, got [${redrawn.join(', ')}]`).toBeLessThanOrEqual(2)
  })
})

// ---- Criterion 5: a hover changes only the dimming and the layer ----

describe('criterion 5: a hover changes only data-dimmed and the edge layer', () => {
  it('entering: from the hover of C to the end of the next frame, only data-dimmed on card roots and the SVG layer change', async () => {
    await mount()

    const observer = watchBand()

    observer.takeRecords()
    hover('t_c')
    nextFrame()

    const records = observer.takeRecords()

    observer.disconnect()

    expect(pathPairs(), 'precondition: the frame must have drawn the direct edges of C').toEqual(DIRECT_OF_C)
    expect(dimmedCards(), 'precondition: the frame must have written the dimming').toEqual(OTHERS_OF_C)

    const cardChildList = records.filter(record => record.type === 'childList' && inCard(record) && !inLayer(record))

    expect(cardChildList.map(describeRecord), 'zero childList inside a card on a hover').toEqual([])
    expect(
      records.filter(record => !isDimmingOrLayer(record)).map(describeRecord),
      'hover C: every mutation must be a data-dimmed write on a card root or a mutation inside the SVG layer'
    ).toEqual([])
  })

  it('leaving: from the leave of C to the end of the next frame, only data-dimmed and the SVG layer change', async () => {
    await mount()
    hover('t_c')
    nextFrame()

    const observer = watchBand()

    observer.takeRecords()
    leave('t_c')
    nextFrame()

    const records = observer.takeRecords()

    observer.disconnect()

    expect(dimmedCards(), 'precondition: the leave must clear the dimming').toEqual([])
    expect(pathPairs(), 'precondition: the frame after the leave must clear the edges').toEqual([])
    expect(
      records.filter(record => !isDimmingOrLayer(record)).map(describeRecord),
      'leave C: every mutation must be a data-dimmed write on a card root or a mutation inside the SVG layer'
    ).toEqual([])
  })

  it('direct pass: from C to A (leave, then enter) to the end of the next frame, only data-dimmed and the SVG layer change', async () => {
    await mount()
    hover('t_c')
    nextFrame()

    const observer = watchBand()

    observer.takeRecords()
    leave('t_c')
    hover('t_a')
    nextFrame()

    const records = observer.takeRecords()

    observer.disconnect()

    expect(pathPairs(), 'precondition: the frame must have drawn the edge A>C of A').toContain('t_a>t_c')
    expect(
      records.filter(record => !isDimmingOrLayer(record)).map(describeRecord),
      'C to A in one frame: every mutation must be a data-dimmed write on a card root or a mutation inside the SVG layer'
    ).toEqual([])
  })
})

// ---- Criterion 6: non-regression of the edges and of the pin ----

describe('criterion 6: the edges and the pin keep working (non-regression)', () => {
  it('next frame: after a hover of C, no edge before the next frame, the three direct edges after it', async () => {
    await mount()

    hover('t_c')

    expect(pathPairs(), 'before the frame no edge may be drawn').toEqual([])

    nextFrame()

    expect(pathPairs(), 'on the next frame C draws its three direct edges').toEqual(DIRECT_OF_C)
  })

  it('pin au clic: clicking the pin button of the hovered C pins it, and its three direct edges stay drawn', async () => {
    await mount()
    hover('t_c')
    nextFrame()

    fireEvent.click(pinButtonOf('t_c')!)
    nextFrame()

    expect(pinnedIds(), 'the click on the pin button of C must pin C').toEqual(['t_c'])
    expect(pinButtonOf('t_c')?.getAttribute('aria-pressed'), 'the pinned button reports aria-pressed "true"').toBe('true')
    expect(pathPairs(), 'pinned C keeps its three direct edges').toEqual(DIRECT_OF_C)
  })

  it('pin à la touche L: L pins the hovered C, and its three direct edges stay drawn', async () => {
    await mount()
    // The app mounts the shortcut dispatcher above the board; the pin key only works through it.
    renderHook(
      () =>
        useKeybinds({
          archiveSelectedSession: vi.fn(),
          openNewSessionTab: vi.fn(),
          requestGateway: vi.fn(),
          startFreshSession: vi.fn(),
          toggleCommandCenter: vi.fn(),
          toggleSelectedPin: vi.fn()
        }),
      { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
    )
    hover('t_c')
    nextFrame()

    pressKey('p')
    nextFrame()

    expect(pinnedIds(), 'the pin key P must pin the hovered C').toEqual(['t_c'])
    expect(pinButtonOf('t_c')?.getAttribute('aria-pressed'), 'the pinned button reports aria-pressed "true"').toBe('true')
    expect(pathPairs(), 'pinned C keeps its three direct edges').toEqual(DIRECT_OF_C)
  })
})
