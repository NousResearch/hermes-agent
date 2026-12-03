/**
 * Hover dependency edges on the REAL desktop board: hovering a card for one animation frame
 * draws its direct links and dims every unrelated card. Only the kanban REST
 * layer is mocked; layout reads go through a stubbed getBoundingClientRect.
 * Hover mode is fixed to `hover` for this contract.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'

let root: HTMLElement

const fixture = vi.hoisted(() => ({ board: null as unknown }))

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 5 }],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => fixture.board),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] }))
}))

// Board: A and B feed C (running); C feeds D (review); E is linked to nothing.
const TITLES: Record<string, string> = {
  t_a: 'Alpha shipping',
  t_b: 'Bravo shipping',
  t_c: 'Charlie shipping',
  t_d: 'Delta release',
  t_e: 'Echo drafts'
}

const EDGES = [
  { parent: 't_a', child: 't_c' },
  { parent: 't_b', child: 't_c' },
  { parent: 't_c', child: 't_d' }
]

const boardFixture = (withEdges: boolean) => {
  const task = (id: string, status: string) => ({ id, status, tenant: null, title: TITLES[id] })

  return {
    assignees: [],
    columns: [
      { name: 'ready', tasks: [task('t_a', 'ready'), task('t_b', 'ready'), task('t_e', 'ready')] },
      { name: 'running', tasks: [task('t_c', 'running')] },
      { name: 'review', tasks: [task('t_d', 'review')] }
    ],
    latest_event_id: 0,
    now: 0,
    tenants: [],
    ...(withEdges ? { edges: EDGES } : {})
  }
}

// Stubbed layout: each card has a fixed rectangle, the lane is a large box at (0,0).
const RECTS: Record<string, { left: number; top: number; right: number; bottom: number }> = {
  t_a: { left: 10, top: 10, right: 110, bottom: 60 },
  t_b: { left: 10, top: 80, right: 110, bottom: 130 },
  t_c: { left: 200, top: 10, right: 300, bottom: 60 },
  t_d: { left: 400, top: 10, right: 500, bottom: 60 },
  t_e: { left: 10, top: 150, right: 110, bottom: 200 }
}
const LANE = { left: 0, top: 0, right: 2000, bottom: 2000 }

const rectCalls = vi.fn<(el: Element) => void>()
const originalRect = Element.prototype.getBoundingClientRect
let disposeLocales: () => void = () => undefined

beforeEach(() => {
  vi.useFakeTimers()
  stubFrames()
  fixture.board = boardFixture(true)
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)

  Element.prototype.getBoundingClientRect = function (this: Element) {
    rectCalls(this)
    const id = this.closest('[data-task-id]')?.getAttribute('data-task-id')
    const r = (id && RECTS[id]) || LANE

    return { ...r, x: r.left, y: r.top, width: r.right - r.left, height: r.bottom - r.top, toJSON: () => r } as DOMRect
  }
})

afterEach(() => {
  cleanup()
  Element.prototype.getBoundingClientRect = originalRect
  disposeLocales()
  rectCalls.mockClear()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  $boardSlug.set('')
})

const renderBoard = () => {
  root = render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <KanbanBoardPage />
    </QueryClientProvider>
  ).baseElement
}

const advance = (ms: number) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })

// a hover shows on the next animation frame, with no intent delay.
// requestAnimationFrame is simulated: callbacks wait in `frames` until nextFrame() runs those queued so far.
// Updated: assertions changed from the 50 ms intent to one frame:
//   - "does not draw edges 49 ms after hovering C" -> "draws no edge before the animation frame": advance(0), 0 path;
//   - every "advance(50)" after a hover -> nextFrame(): the edges and the dimming are checked on that frame;
//   - message "hover intent is 50 ms" -> "hover shows on the next animation frame".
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

const boardReady = async () => {
  for (let i = 0; i < 50 && !screen.queryByText(TITLES.t_e); i++) {
    await advance(0)
  }

  expect(screen.queryByText(TITLES.t_e), 'the board must render its cards before the test acts').not.toBeNull()
}

const cardOf = (id: string) => screen.getByText(TITLES[id]).closest<HTMLElement>('[draggable="true"]')!

const pathPairs = () =>
  [...root.querySelectorAll<SVGPathElement>('path[data-parent]')]
    .map(path => `${path.dataset.parent}>${path.dataset.child}`)
    .sort()

const dimmedCount = () => root.querySelectorAll('[data-dimmed="true"]').length

const hover = (id: string) => fireEvent.mouseEnter(cardOf(id))

describe('kanban board: hover dependency edges', () => {
  it('renders every card with its task id on data-task-id', async () => {
    renderBoard()
    await boardReady()

    for (const [id, title] of Object.entries(TITLES)) {
      expect(cardOf(id).getAttribute('data-task-id'), `card "${title}" must carry data-task-id="${id}"`).toBe(id)
    }
  })

  it('draws no edge and dims no card before any hover', async () => {
    renderBoard()
    await boardReady()

    expect(pathPairs(), 'no edge path must exist without a hover').toEqual([])
    expect(dimmedCount(), 'no card may be dimmed without a hover').toBe(0)
  })

  it('draws no edge before the animation frame after hovering C', async () => {
    renderBoard()
    await boardReady()

    hover('t_c')
    await advance(0)

    expect(pathPairs(), 'hover shows on the next animation frame: before it no edge may be drawn').toEqual([])
  })

  it('draws the direct edges of C and dims only E on the next frame of hover', async () => {
    renderBoard()
    await boardReady()

    hover('t_c')
    await nextFrame()

    expect(pathPairs(), 'hovering C must draw exactly A>C, B>C and C>D').toEqual(['t_a>t_c', 't_b>t_c', 't_c>t_d'])
    expect(cardOf('t_e').getAttribute('data-dimmed'), 'E has no link to C, so E must be dimmed').toBe('true')
    expect(dimmedCount(), 'E must be the only dimmed card').toBe(1)
  })

  it('removes the edges and the dimming at once on mouse leave, without advancing timers', async () => {
    renderBoard()
    await boardReady()

    hover('t_c')
    await nextFrame()
    fireEvent.mouseLeave(cardOf('t_c'))

    expect(pathPairs(), 'leaving C must remove every edge immediately').toEqual([])
    expect(dimmedCount(), 'leaving C must remove the dimming immediately').toBe(0)
  })

  it('shows nothing when hovering a card with no link, on the next frame', async () => {
    renderBoard()
    await boardReady()

    hover('t_e')
    await nextFrame()

    expect(pathPairs(), 'E has no link: hovering it must draw no edge').toEqual([])
    expect(dimmedCount(), 'E has no link: hovering it must dim no card').toBe(0)
  })

  it('clears the edges when a drag starts from a linked card', async () => {
    renderBoard()
    await boardReady()

    hover('t_c')
    await nextFrame()
    expect(pathPairs(), 'precondition: hovering C must first draw its three edges').toHaveLength(3)

    fireEvent.dragStart(cardOf('t_a'), {
      dataTransfer: { setData: vi.fn(), setDragImage: vi.fn(), effectAllowed: 'uninitialized' }
    })

    expect(pathPairs(), 'a drag in progress must clear the hover edges').toEqual([])
    expect(dimmedCount(), 'a drag in progress must clear the dimming').toBe(0)
  })

  it('stays silent and draws nothing when the board payload has no edges field', async () => {
    fixture.board = boardFixture(false)
    const errorSpy = vi.spyOn(console, 'error')

    renderBoard()
    await boardReady()

    hover('t_c')
    await nextFrame()

    expect(pathPairs(), 'a board without `edges` must draw no edge').toEqual([])
    expect(dimmedCount(), 'a board without `edges` must dim no card').toBe(0)
    expect(errorSpy, 'a board without `edges` must not log a console error').not.toHaveBeenCalled()
  })

  it('draws only the edges whose both ends survive a search filter', async () => {
    renderBoard()
    await boardReady()

    fireEvent.change(screen.getByPlaceholderText('Filter cards…'), { target: { value: 'shipping' } })
    await advance(0)

    expect(screen.queryByText(TITLES.t_d), 'precondition: the filter must remove D from the DOM').toBeNull()

    hover('t_c')
    await nextFrame()

    expect(pathPairs(), 'with D filtered out, only A>C and B>C may be drawn').toEqual(['t_a>t_c', 't_b>t_c'])
  })

  it('starts the edge path at the right-middle of the parent card', async () => {
    renderBoard()
    await boardReady()

    hover('t_c')
    await nextFrame()

    const path = root.querySelector<SVGPathElement>('path[data-parent="t_a"][data-child="t_c"]')
    expect(path, 'the A>C path must exist after the hover intent').not.toBeNull()

    // A: right = 110, midY = (10 + 60) / 2 = 35.
    const nums = (path!.getAttribute('d') ?? '').match(/-?\d+(?:\.\d+)?/g)?.map(Number) ?? []

    expect(nums.slice(0, 2), 'the A>C path must start at (A.right, midY(A)) = (110, 35)').toEqual([110, 35])
  })

  it('never reads the layout of a card when nothing is hovered, even after scrolling the lanes', async () => {
    renderBoard()
    await boardReady()
    rectCalls.mockClear()

    const lane = cardOf('t_a').closest<HTMLElement>('.overflow-x-auto')
    expect(lane, 'the cards must sit in the horizontally scrolling lane band').not.toBeNull()

    fireEvent.scroll(lane!)
    await advance(0)

    const cardReads = rectCalls.mock.calls.map(([el]) => el).filter(el => el.closest('[data-task-id]') !== null)

    expect(cardReads.length, 'without a hover, no card may have its layout read').toBe(0)
  })
})
