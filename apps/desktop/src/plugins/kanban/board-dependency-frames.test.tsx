import type * as Sdk from '@hermes/plugin-sdk'
/**
 * Contract on the real desktop board: a hover shows on
 * the next animation frame, a hover renders no card, the dimming is written in the DOM, the edges are
 * measured in one pass per frame, the graph follows live data, and no CSS transition fades the
 * dimming. The fixture is the board (X>A, A>C, B>C, C>D, D>G, B>F, E alone) with 12 unlinked
 * filler cards, so the board holds N = 20 cards. Only the kanban REST layer is mocked. Layout reads
 * go through a live stub: a card's rect follows its column and its row in the DOM.
 *
 * Counting: each card renders the plugin SDK's `ContextMenuTrigger` around its own element, once
 * per render of the card. A passthrough wrapper counts those renders per `data-task-id`. The counter
 * is checked against the 20 cards at mount, so a later zero means "no card rendered", not "not counted".
 *
 * Index: `buildEdgeIndex(edges)`, exported by `dependency-edges.ts`, builds the adjacency of one
 * version of `edges`. The name is fixed by this file. The layer's layout is counted through the
 * passthrough spy on `layoutDependencyEdges`.
 *
 * Frames: requestAnimationFrame is simulated. A callback waits in `frames` until `nextFrame()` runs the
 * callbacks queued so far. No timer is involved, so a zero-delay timer cannot pass for a frame.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { type ComponentProps, createElement, type ReactElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug, $dependencyLines } from './api'
import { KanbanBoardPage } from './board'
import type * as DependencyEdges from './dependency-edges'
import { buildEdgeIndex, layoutDependencyEdges } from './dependency-edges'
import { KANBAN_LOCALES } from './i18n'
import type { KanbanEdge } from './types'

let root: HTMLElement

const fixture = vi.hoisted(() => ({ board: null as unknown }))
const cardRenders = vi.hoisted(() => new Map<string, number>())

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

// Passthrough spies: the behaviour is the real one, only the calls are counted.
vi.mock('./dependency-edges', async importOriginal => {
  const mod = await importOriginal<typeof DependencyEdges>()

  return {
    ...mod,
    buildEdgeIndex: mod.buildEdgeIndex && vi.fn(mod.buildEdgeIndex),
    layoutDependencyEdges: vi.fn(mod.layoutDependencyEdges)
  }
})

// counts the renders of each card (its own ContextMenuTrigger), keyed by data-task-id.
vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof Sdk>()

  const CountedContextMenuTrigger = (props: ComponentProps<typeof sdk.ContextMenuTrigger>) => {
    const id = (props.children as ReactElement<{ 'data-task-id'?: string }>).props['data-task-id'] ?? '?'

    cardRenders.set(id, (cardRenders.get(id) ?? 0) + 1)

    return createElement(sdk.ContextMenuTrigger, props)
  }

  return { ...sdk, ContextMenuTrigger: CountedContextMenuTrigger }
})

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

// Direct relatives of C are A, B, D: in the default scope, every other card is dimmed.
const OTHERS_OF_C = ALL_IDS.filter(id => !['t_a', 't_b', 't_c', 't_d'].includes(id)).sort()
const DIRECT_OF_C = ['t_a>t_c', 't_b>t_c', 't_c>t_d']
// The group of C: every card linked to it, directly or not. E and the fillers are outside it.
const CLUSTER_OF_C = ['t_a', 't_b', 't_c', 't_d', 't_f', 't_g', 't_x']

const boardOf = ({
  added = [],
  edges = EDGES,
  status = {}
}: { added?: string[]; edges?: KanbanEdge[]; status?: Record<string, string> } = {}) => {
  const ids = [...ALL_IDS, ...added]
  const statusOf = (id: string) => status[id] ?? BASE_STATUS[id] ?? 'ready'
  const task = (id: string) => ({ id, status: statusOf(id), tenant: null, title: TITLES[id] })

  return {
    assignees: [],
    columns: ['ready', 'running', 'review'].map(name => ({
      name,
      tasks: ids.filter(id => statusOf(id) === name).map(task)
    })),
    edges,
    latest_event_id: 0,
    now: 0,
    tenants: []
  }
}

type Rect = { left: number; top: number; right: number; bottom: number }

const LANE: Rect = { left: 0, top: 0, right: 2000, bottom: 2000 }

// A card's rect follows its place in the DOM: its column gives x, its row gives y.
// A card moved to another column therefore gets a new rect. No query of the board is used here.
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

const rectCalls = vi.fn<(el: Element) => void>()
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
  $dependencyLines.set('hover')
  stubFrames()
  rectCalls.mockClear()
  cardRenders.clear()
  vi.mocked(layoutDependencyEdges).mockClear()

  Element.prototype.getBoundingClientRect = function (this: Element) {
    rectCalls(this)
    const r = rectOfElement(this)

    return { ...r, x: r.left, y: r.top, width: r.right - r.left, height: r.bottom - r.top, toJSON: () => r } as DOMRect
  }
})

afterEach(() => {
  cleanup()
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

const boardReady = async () => {
  for (let i = 0; i < 50 && !screen.queryByText(TITLES.t_e); i++) {
    await advance(0)
  }

  expect(screen.queryByText(TITLES.t_e), 'the board must render its cards before the test acts').not.toBeNull()
}

const mount = async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  root = render(
    <QueryClientProvider client={client}>
      <KanbanBoardPage />
    </QueryClientProvider>
  ).baseElement
  await boardReady()

  return client
}

// a new edges array (and a new board) reaches the page through a query invalidation.
const reload = async (client: QueryClient, board: unknown) => {
  fixture.board = board

  await act(async () => {
    await client.invalidateQueries()
  })
  await advance(0)
}

const cardOf = (id: string) => screen.getByText(TITLES[id]).closest<HTMLElement>('[draggable="true"]')!
const hover = (id: string) => fireEvent.mouseEnter(cardOf(id))
const pressKey = (key: string, init: KeyboardEventInit = {}) => fireEvent.keyDown(root, { key, ...init })
// Pins go through the card's own pin button: this file mounts no shortcut layer, so a bare key cannot pin.
const pinButtonOf = (id: string) => cardOf(id).querySelector<HTMLButtonElement>('[data-kanban-edges-pin]')
const clickScope = () => fireEvent.click(root.querySelector<HTMLButtonElement>('[data-kanban-edges-scope]')!)

const pathPairs = () =>
  [...root.querySelectorAll<SVGPathElement>('path[data-parent]')]
    .map(path => `${path.dataset.parent}>${path.dataset.child}`)
    .sort()

const pathOf = (parent: string, child: string) =>
  root.querySelector<SVGPathElement>(`path[data-parent="${parent}"][data-child="${child}"]`)

const dimmedCards = () =>
  [...root.querySelectorAll<HTMLElement>('[data-task-id][data-dimmed="true"]')].map(el => el.dataset.taskId ?? '').sort()

const pinnedIds = () =>
  [...root.querySelectorAll<HTMLElement>('[data-pinned="true"]')].map(el => el.dataset.taskId ?? '').sort()

const pinnedRow = () => root.querySelector<HTMLElement>('[data-kanban-edges-legend] [data-kanban-edges-pinned]')

const layoutCalls = () => vi.mocked(layoutDependencyEdges).mock.calls.length

const cardsRendered = () => [...cardRenders.keys()].sort()

describe('the hover shows on the next animation frame, with no delay', () => {
  it('next frame: after hovering C and no time advance, no edge; after one frame, the three direct edges and the dimming', async () => {
    await mount()

    hover('t_c')

    expect(pathPairs(), 'before the frame no edge may be drawn: the hover waits for the next animation frame').toEqual([])
    expect(dimmedCards(), 'before the frame no card may be dimmed').toEqual([])

    nextFrame()

    expect(pathPairs(), 'on the next frame C must draw its three direct edges').toEqual(DIRECT_OF_C)
    expect(dimmedCards(), 'direct scope: every card but A, B, C and D is dimmed').toEqual(OTHERS_OF_C)
  })

  it('grouping: enter A, leave, enter C in one frame: after the frame only the group of C is drawn, in one layer update', async () => {
    await mount()

    hover('t_a')
    fireEvent.mouseLeave(cardOf('t_a'))
    hover('t_c')

    expect(pathPairs(), 'before the frame nothing is drawn, whatever the events of the frame').toEqual([])
    expect(layoutCalls(), 'before the frame the layer is not updated at all').toBe(0)

    nextFrame()

    expect(pathPairs(), 'after the frame only the group of C is drawn: A, B, C and D, no edge of A alone').toEqual(DIRECT_OF_C)
    expect(layoutCalls(), 'three events in one frame must give exactly one update of the layer').toBe(1)
  })

  it('leave then enter the same card in one frame: the edges stay, with no return to zero at the frame', async () => {
    await mount()

    hover('t_c')
    nextFrame()
    expect(pathPairs(), 'precondition: C must be drawn after its first frame').toEqual(DIRECT_OF_C)

    fireEvent.mouseLeave(cardOf('t_c'))
    hover('t_c')
    nextFrame()

    expect(pathPairs(), 'leave then enter C in one frame: the three direct edges stay drawn').toEqual(DIRECT_OF_C)
    expect(dimmedCards(), 'leave then enter C in one frame: the dimming stays the one').toEqual(OTHERS_OF_C)
  })
})

describe('a hover, a leave or a scope switch renders no card', () => {
  it('isolated render: hover C, leave, hover A, scope switch on a 20-card board: no card renders', async () => {
    await mount()

    expect(cardRenders.size, 'precondition: the counter must see each of the 20 cards at mount').toBe(20)
    cardRenders.clear()

    hover('t_c')
    nextFrame()
    fireEvent.mouseLeave(cardOf('t_c'))
    hover('t_a')
    nextFrame()
    clickScope()

    expect(cardsRendered(), 'a hover, a leave, a hover and a scope switch must render no card').toEqual([])
  })

  it('pin: pinning the hovered C with L redraws at most two cards', async () => {
    await mount()

    hover('t_c')
    nextFrame()
    cardRenders.clear()

    fireEvent.click(pinButtonOf('t_c')!)

    expect(pinnedIds(), 'the pin button of the hovered C must pin C').toEqual(['t_c'])
    expect(cardsRendered().length, `pinning C may redraw at most two cards, got [${cardsRendered().join(', ')}]`).toBeLessThanOrEqual(2)
  })
})

describe('the dimming is written in the DOM, only where it changes', () => {
  it('attributes: data-dimmed is on exactly the cards outside the group of C after a frame, and on none after the leave', async () => {
    await mount()

    hover('t_c')
    nextFrame()

    expect(dimmedCards(), 'after the frame data-dimmed="true" must sit exactly on the cards outside C, A, B and D').toEqual(OTHERS_OF_C)

    fireEvent.mouseLeave(cardOf('t_c'))

    expect(dimmedCards(), 'after the leave no card may carry data-dimmed').toEqual([])
  })

  it('writes: the dimming attribute is written only on the cards whose state changes', async () => {
    await mount()

    const observer = new MutationObserver(() => undefined)

    observer.observe(root, { attributes: true, attributeFilter: ['data-dimmed'], subtree: true })

    hover('t_c')
    nextFrame()

    const written = observer.takeRecords().map(record => (record.target as HTMLElement).dataset.taskId ?? '?')

    observer.disconnect()

    expect([...new Set(written)].sort(), 'only the cards whose dimming changes may have data-dimmed written').toEqual(OTHERS_OF_C)
  })
})

describe('one measure pass per frame, the cards of the group only', () => {
  it('measure: during a hover, no query scans the cards of the board and only the group of C is measured', async () => {
    await mount()
    rectCalls.mockClear()

    const scans = vi.spyOn(Element.prototype, 'querySelectorAll')

    hover('t_c')
    nextFrame()

    const boardScans = scans.mock.calls.map(([selector]) => String(selector)).filter(sel => sel.includes('data-task-id'))

    scans.mockRestore()

    // Without these preconditions the scan check passes vacuously when the hover never reaches its frame.
    expect(pathPairs(), 'precondition: the frame must have drawn the group of C, so the scan check means something').toEqual(DIRECT_OF_C)

    const measured = new Set(
      rectCalls.mock.calls
        .map(([el]) => el.closest('[data-task-id]')?.getAttribute('data-task-id'))
        .filter((id): id is string => Boolean(id))
    )

    expect(measured.size, 'precondition: the hover must have read the layout of some cards').toBeGreaterThan(0)
    expect(boardScans, 'between the hover and the end of its frame no query may scan the board for data-task-id').toEqual([])
    expect([...measured].sort(), 'only the cards of the group of C may have their layout read').toEqual(
      CLUSTER_OF_C.filter(id => measured.has(id)).sort()
    )
    expect(measured.has('t_e'), 'E is linked to nothing: its layout must not be read by a hover of C').toBe(false)
  })
})

describe('the graph follows live data, nothing is cached at load', () => {
  it('Q5a: an edge added by a reload is drawn on the next hover', async () => {
    const client = await mount()

    await reload(client, boardOf({ edges: [...EDGES, { parent: 't_e', child: 't_g' }] }))
    hover('t_e')
    nextFrame()

    expect(pathPairs(), 'the added edge E>G must be drawn when E is hovered').toEqual(['t_e>t_g'])
  })

  it('Q5b: an edge removed by a reload is no longer drawn', async () => {
    const client = await mount()

    await reload(client, boardOf({ edges: EDGES.filter(edge => !(edge.parent === 't_c' && edge.child === 't_d')) }))
    hover('t_c')
    nextFrame()

    expect(pathPairs(), 'C>D was removed: hovering C must draw only A>C and B>C').toEqual(['t_a>t_c', 't_b>t_c'])
  })

  it('Q5c: a new linked card is added by a reload, and its edge is drawn on the next hover', async () => {
    const client = await mount()

    await reload(client, boardOf({ added: ['t_h'], edges: [...EDGES, { parent: 't_h', child: 't_c' }] }))

    expect(screen.queryByText(TITLES.t_h), 'precondition: the new card H must be on the board').not.toBeNull()

    hover('t_c')
    nextFrame()

    expect(pathPairs(), 'the new edge H>C must be drawn with the direct edges of C').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d',
      't_h>t_c'
    ])
  })

  it('Q5d: a card that changes column gets its edge from its new position', async () => {
    const client = await mount()

    await reload(client, boardOf({ status: { t_a: 'review' } }))

    const moved = rectOfElement(cardOf('t_a'))

    expect(moved.left, 'precondition: A must have moved to the review column, not stay in ready').not.toBe(10)

    hover('t_c')
    nextFrame()

    const d = pathOf('t_a', 't_c')?.getAttribute('d') ?? ''
    const start = `M ${moved.left} ${(moved.top + moved.bottom) / 2}`

    expect(d.startsWith(start), `A>C must start at A's new place (${start}), got "${d.slice(0, 30)}"`).toBe(true)
  })

  it('Q5e: a pinned card whose state changes stays pinned, with its three direct edges', async () => {
    const client = await mount()

    hover('t_c')
    nextFrame()
    fireEvent.click(pinButtonOf('t_c')!)

    await reload(client, boardOf({ status: { t_c: 'review' } }))
    nextFrame()

    expect(pinnedIds(), 'the pin must hold while C changes column').toEqual(['t_c'])
    expect(pinnedRow()?.textContent ?? '', 'the legend must still name the pinned C').toContain(TITLES.t_c)
    expect(pathPairs(), 'pinned C keeps its three direct edges after its state changed').toEqual(DIRECT_OF_C)
  })

  it('Q5f index: buildEdgeIndex runs once for ten hovers at constant edges, and once more for a new edges array', async () => {
    // Contract (this file): dependency-edges.ts exports buildEdgeIndex(edges), the adjacency of one version of edges.
    expect(vi.isMockFunction(buildEdgeIndex), 'dependency-edges.ts must export buildEdgeIndex(edges)').toBe(true)

    const buildSpy = vi.mocked(buildEdgeIndex)
    buildSpy.mockClear()

    const client = await mount()

    for (const id of ['t_a', 't_c', 't_d', 't_b', 't_c', 't_a', 't_d', 't_c', 't_b', 't_a']) {
      hover(id)
      nextFrame()
      fireEvent.mouseLeave(cardOf(id))
    }

    expect(buildSpy.mock.calls.length, 'ten hovers at constant edges: the index is built once for this version').toBe(1)

    await reload(client, boardOf({ edges: [...EDGES, { parent: 't_e', child: 't_g' }] }))
    hover('t_c')
    nextFrame()

    expect(buildSpy.mock.calls.length, 'a new edges array must rebuild the index once: two builds in all').toBe(2)
  })
})
