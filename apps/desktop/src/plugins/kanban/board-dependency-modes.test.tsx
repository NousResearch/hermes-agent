/**
 * Dependency-lines display modes (off / hover / always) on the REAL desktop
 * board, and the persisted preference behind them. Only the kanban REST layer
 * is mocked; layout reads go through a stubbed getBoundingClientRect.
 * Board fixture and layout stubs are the same as board-dependency-edges.test.tsx.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug, $dependencyLines, bindApi } from './api'
import { KanbanBoardPage } from './board'
import { parseDependencyLinesMode } from './dependency-edges'
import { en, KANBAN_LOCALES } from './i18n'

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

const boardFixture = () => {
  const task = (id: string, status: string) => ({ id, status, tenant: null, title: TITLES[id] })

  return {
    assignees: [],
    columns: [
      { name: 'ready', tasks: [task('t_a', 'ready'), task('t_b', 'ready'), task('t_e', 'ready')] },
      { name: 'running', tasks: [task('t_c', 'running')] },
      { name: 'review', tasks: [task('t_d', 'review')] }
    ],
    edges: EDGES,
    latest_event_id: 0,
    now: 0,
    tenants: []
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
  fixture.board = boardFixture()
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  stubFrames()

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
  $dependencyLines.set('hover')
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
//   - "off: hovering C for 50 ms" -> "for one frame": every "advance(50)" after a hover -> nextFrame(), the checks are unchanged.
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

const renderIn = async (mode: 'off' | 'hover' | 'always') => {
  $dependencyLines.set(mode)
  renderBoard()
  await boardReady()
  await advance(0)
}

describe('parseDependencyLinesMode', () => {
  it('returns each admitted mode unchanged', () => {
    for (const mode of ['off', 'hover', 'always'] as const) {
      expect(parseDependencyLinesMode(mode), `the stored mode "${mode}" must be kept as is`).toBe(mode)
    }
  })

  it('falls back to hover for any value outside the three admitted modes', () => {
    for (const value of ['bogus', undefined, null, 42, '']) {
      expect(parseDependencyLinesMode(value), `${JSON.stringify(value)} is not a mode and must read as hover`).toBe(
        'hover'
      )
    }
  })
})

describe('dependency-lines preference persistence', () => {
  const socket = () => () => () => undefined

  it('hydrates the stored mode "always" into $dependencyLines', () => {
    const storage = {
      get: <T,>(key: string, fallback: T) => (key === 'dependencyLines' ? ('always' as T) : fallback),
      set: vi.fn(),
      remove: vi.fn()
    }
    const dispose = bindApi((async () => ({ current: 'main', latest_event_id: 0 })) as never, storage, socket() as never)

    expect($dependencyLines.get(), 'a stored "always" must hydrate the atom').toBe('always')
    dispose()
  })

  it('hydrates a stored value outside the admitted modes as hover', () => {
    const storage = {
      get: <T,>(key: string, fallback: T) => (key === 'dependencyLines' ? ('bogus' as T) : fallback),
      set: vi.fn(),
      remove: vi.fn()
    }
    const dispose = bindApi((async () => ({ current: 'main', latest_event_id: 0 })) as never, storage, socket() as never)

    expect($dependencyLines.get(), 'a corrupt stored value must hydrate as hover').toBe('hover')
    dispose()
  })

  it('writes the new mode to storage under the dependencyLines key', () => {
    const storage = { get: <T,>(_key: string, fallback: T) => fallback, set: vi.fn(), remove: vi.fn() }
    const dispose = bindApi((async () => ({ current: 'main', latest_event_id: 0 })) as never, storage, socket() as never)

    $dependencyLines.set('off')

    expect(storage.set, 'changing the mode must persist it under "dependencyLines"').toHaveBeenCalledWith(
      'dependencyLines',
      'off'
    )
    dispose()
  })
})

describe('kanban board: dependency-lines modes', () => {
  it('off: hovering C for one frame draws no edge, dims no card, and reads no card layout', async () => {
    await renderIn('off')
    rectCalls.mockClear()

    hover('t_c')
    await nextFrame()

    expect(pathPairs(), 'in off mode no edge may be drawn, even when hovering a linked card').toEqual([])
    expect(dimmedCount(), 'in off mode no card may be dimmed').toBe(0)

    const cardReads = rectCalls.mock.calls.map(([el]) => el).filter(el => el.closest('[data-task-id]') !== null)
    expect(cardReads.length, 'in off mode no card layout may be read').toBe(0)
  })

  it('always, without hover: draws exactly the three edges and dims no card', async () => {
    await renderIn('always')

    expect(pathPairs(), 'always mode must draw every edge without any hover').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
    expect(dimmedCount(), 'always mode without hover must dim no card').toBe(0)
  })

  it('always: hovering E, which has no link, keeps the three edges and dims no card', async () => {
    await renderIn('always')

    hover('t_e')
    await nextFrame()

    expect(pathPairs(), 'hovering an unlinked card must not remove the always-on edges').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
    expect(dimmedCount(), 'hovering an unlinked card must dim no card').toBe(0)
  })

  it('always: hovering C keeps the three edges and dims only E', async () => {
    await renderIn('always')

    hover('t_c')
    await nextFrame()

    expect(pathPairs(), 'always mode with C hovered must keep the three edges').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
    expect(cardOf('t_e').getAttribute('data-dimmed'), 'E has no link to C: it must be dimmed on hover').toBe('true')
    expect(dimmedCount(), 'E must be the only dimmed card while C is hovered').toBe(1)
  })

  it('always: a drag starting from A clears every edge', async () => {
    await renderIn('always')
    expect(pathPairs(), 'precondition: always mode must first draw its three edges').toHaveLength(3)

    fireEvent.dragStart(cardOf('t_a'), {
      dataTransfer: { setData: vi.fn(), setDragImage: vi.fn(), effectAllowed: 'uninitialized' }
    })

    expect(pathPairs(), 'a drag in progress must clear the edges even in always mode').toEqual([])
  })

  it('always: three scroll events in one frame schedule exactly one recalculation', async () => {
    await renderIn('always')

    const frames: FrameRequestCallback[] = []
    const raf = vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation(callback => {
      frames.push(callback)

      return frames.length
    })

    const lane = cardOf('t_a').closest<HTMLElement>('.overflow-x-auto')
    expect(lane, 'the cards must sit in the horizontally scrolling lane band').not.toBeNull()

    fireEvent.scroll(lane!)
    fireEvent.scroll(lane!)
    fireEvent.scroll(lane!)

    expect(raf.mock.calls.length, 'three scrolls in one frame must schedule exactly one animation frame').toBe(1)
  })

  it('menu: choosing "always" in the filter menu sets the mode and draws three edges without hover', async () => {
    renderBoard()
    await boardReady()

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Filters' }), { button: 0, ctrlKey: false })
    // getByRole, not findByRole: findBy polls on timers, which the fake clock stops.
    fireEvent.click(screen.getByRole('menuitem', { name: en.dependencyLinesAlways }))
    await advance(0)

    expect($dependencyLines.get(), 'choosing the always entry must set the mode to always').toBe('always')
    expect(pathPairs(), 'after choosing always, the three edges must be visible without hover').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
  })
})

describe('kanban i18n: dependency-lines labels', () => {
  it('defines a non-empty label for each mode in every exported locale', () => {
    const locales = Object.entries(KANBAN_LOCALES)

    expect(locales.length, 'at least one locale must be exported').toBeGreaterThan(0)

    for (const [locale, messages] of locales) {
      for (const key of ['dependencyLinesOff', 'dependencyLinesHover', 'dependencyLinesAlways']) {
        const value = (messages as Record<string, unknown>)[key]

        expect(
          typeof value === 'string' && value.trim() !== '',
          `locale "${locale}" must define a non-empty "${key}" label`
        ).toBe(true)
      }
    }
  })
})
