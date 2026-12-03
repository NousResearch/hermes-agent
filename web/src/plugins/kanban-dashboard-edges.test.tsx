// @vitest-environment jsdom
/**
 * Hover dependency edges on the REAL dashboard kanban plugin
 * (`plugins/kanban/dashboard/dist/index.js`, evaluated as-is in jsdom).
 *
 * Only the network boundary is mocked (`fetch`, `WebSocket`) and the layout
 * boundary (`getBoundingClientRect`). Any unplanned REST URL fails the test by
 * name. Hover mode is fixed to `hover`.
 */
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { exposePluginSDK, getPluginComponent } from '@/plugins/registry'
import { installFrameClock } from './kanban-dashboard-frames'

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

const task = (id: string, status: string) => ({
  id,
  title: TITLES[id],
  status,
  assignee: null,
  tenant: null,
  priority: 0,
  created_at: 0
})

const boardFixture = (withEdges: boolean) => ({
  columns: [
    { name: 'ready', tasks: [task('t_a', 'ready'), task('t_b', 'ready'), task('t_e', 'ready')] },
    { name: 'running', tasks: [task('t_c', 'running')] },
    { name: 'review', tasks: [task('t_d', 'review')] }
  ],
  assignees: [],
  tenants: [],
  latest_event_id: 0,
  now: 0,
  ...(withEdges ? { edges: EDGES } : {})
})

// Stubbed layout: each card has a fixed rectangle, everything else is a box at (0,0).
const RECTS: Record<string, { left: number; top: number; right: number; bottom: number }> = {
  t_a: { left: 10, top: 10, right: 110, bottom: 60 },
  t_b: { left: 10, top: 80, right: 110, bottom: 130 },
  t_c: { left: 200, top: 10, right: 300, bottom: 60 },
  t_d: { left: 400, top: 10, right: 500, bottom: 60 },
  t_e: { left: 10, top: 150, right: 110, bottom: 200 }
}
const LANE = { left: 0, top: 0, right: 2000, bottom: 2000 }

const PLUGIN_PATH = resolve(__dirname, '../../../plugins/kanban/dashboard/dist/index.js')

const state = vi.hoisted(() => ({
  board: null as unknown,
  unexpectedUrls: [] as string[]
}))

const json = (body: unknown) =>
  new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } })

// Only the URLs the plugin calls on mount (dist/index.js: /config, /board, /boards, /orchestration, /profiles).
// Anything else is recorded and fails the test by name in afterEach.
const fetchRouter = async (input: RequestInfo | URL) => {
  const url = new URL(String(input), 'http://localhost')
  const route = `${url.pathname}${url.search}`
  if (url.pathname === '/api/plugins/kanban/board') return json(state.board)
  if (url.pathname === '/api/plugins/kanban/config') return json({ render_markdown: true })
  if (url.pathname === '/api/plugins/kanban/orchestration') return json({ default_assignee: '' })
  if (url.pathname === '/api/plugins/kanban/profiles') return json({ profiles: [] })
  if (url.pathname === '/api/plugins/kanban/boards') {
    return json({ boards: [{ slug: 'default', name: 'Default', total: 5 }], current: 'default' })
  }
  state.unexpectedUrls.push(route)
  throw new Error(`unexpected fetch in kanban harness: ${route}`)
}

class InertWebSocket {
  onopen: unknown = null
  onmessage: unknown = null
  onclose: unknown = null
  constructor() {}
  send() {}
  close() {}
}

let container: HTMLDivElement
let root: Root | null = null
const rectCalls = vi.fn<(el: Element) => void>()
const originalRect = Element.prototype.getBoundingClientRect

beforeAll(() => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  exposePluginSDK()
  // The real plugin bundle, evaluated as-is in the global (jsdom) scope.
  // runs the shipped plugin bundle, it is not a source-text check
  const source = readFileSync(PLUGIN_PATH, 'utf8')
  ;(0, eval)(source)
})

beforeEach(() => {
  vi.useFakeTimers()
  state.board = boardFixture(true)
  state.unexpectedUrls = []
  vi.stubGlobal('fetch', vi.fn(fetchRouter))
  vi.stubGlobal('WebSocket', InertWebSocket)
  Element.prototype.getBoundingClientRect = function (this: Element) {
    rectCalls(this)
    const id = this.closest('[data-task-id]')?.getAttribute('data-task-id')
    const r = (id && RECTS[id]) || LANE
    return { ...r, x: r.left, y: r.top, width: r.right - r.left, height: r.bottom - r.top, toJSON: () => r } as DOMRect
  }
  container = document.createElement('div')
  document.body.appendChild(container)
})

afterEach(() => {
  act(() => root?.unmount())
  root = null
  container.remove()
  Element.prototype.getBoundingClientRect = originalRect
  rectCalls.mockClear()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  expect(state.unexpectedUrls, 'the plugin called REST URLs the harness does not plan for').toEqual([])
})

// After the hooks above: the frame clock stubs rAF after vi.useFakeTimers() (which also fakes rAF).
const nextFrame = installFrameClock()

const advance = (ms: number) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })

const renderPlugin = async () => {
  const Page = getPluginComponent('kanban')
  expect(Page, 'the kanban plugin must register itself under "kanban" via window.__HERMES_PLUGINS__').toBeDefined()
  root = createRoot(container)
  act(() => root!.render(createElement(Page!)))
  for (let i = 0; i < 50 && !document.querySelector('[data-task-id="t_e"]'); i++) {
    await advance(0)
  }
}

const cardOf = (id: string) => document.querySelector<HTMLElement>(`[data-task-id="${id}"]`)

const fire = (el: Element | null, type: string, init: EventInit = {}) => {
  expect(el, `event ${type}: target card is missing from the DOM`).not.toBeNull()
  act(() => {
    el!.dispatchEvent(new MouseEvent(type, { bubbles: true, ...init }))
  })
}

const focusIn = (id: string) => {
  const el = cardOf(id)
  expect(el, `focus target ${id} is missing`).not.toBeNull()
  act(() => {
    el!.dispatchEvent(new FocusEvent('focusin', { bubbles: true }))
  })
}

const focusOut = (id: string) => {
  const el = cardOf(id)
  expect(el, `blur target ${id} is missing`).not.toBeNull()
  act(() => {
    el!.dispatchEvent(new FocusEvent('focusout', { bubbles: true }))
  })
}

const dragStart = (id: string) => {
  const el = cardOf(id)
  expect(el, `drag source ${id} is missing`).not.toBeNull()
  const ev = new Event('dragstart', { bubbles: true })
  Object.defineProperty(ev, 'dataTransfer', {
    value: { setData: () => undefined, effectAllowed: 'move', types: [] }
  })
  act(() => {
    el!.dispatchEvent(ev)
  })
}

const hover = (id: string) => fire(cardOf(id), 'mouseover')
const leave = (id: string) => fire(cardOf(id), 'mouseout')

const pathPairs = () =>
  [...document.querySelectorAll<SVGPathElement>('path[data-parent][data-child]')]
    .map(p => `${p.dataset.parent}>${p.dataset.child}`)
    .sort()

const pathFor = (parent: string, child: string) =>
  document.querySelector<SVGPathElement>(`path[data-parent="${parent}"][data-child="${child}"]`)

const dimmedIds = () =>
  [...document.querySelectorAll<HTMLElement>('[data-dimmed="true"]')].map(el => el.getAttribute('data-task-id'))

describe('kanban dashboard plugin: harness', () => {
  it('renders the real plugin board with every card carrying its data-task-id', async () => {
    await renderPlugin()

    for (const id of Object.keys(TITLES)) {
      expect(cardOf(id), `card "${TITLES[id]}" must carry data-task-id="${id}"`).not.toBeNull()
    }
  })
})

describe('kanban dashboard plugin: hover dependency edges', () => {
  it('draws no edge and dims no card before any hover', async () => {
    await renderPlugin()

    expect(pathPairs(), 'no edge path must exist without a hover').toEqual([])
    expect(dimmedIds(), 'no card may be dimmed without a hover').toEqual([])
  })

  it('does not draw edges before the next animation frame after hovering C', async () => {
    await renderPlugin()

    hover('t_c')

    expect(pathPairs(), 'hover draws on the next animation frame: before it no edge may be drawn').toEqual([])
  })

  it('draws the direct edges of C and dims only E on the next frame of hover', async () => {
    await renderPlugin()

    hover('t_c')
    nextFrame()

    expect(pathPairs(), 'hovering C must draw exactly A>C, B>C and C>D').toEqual(['t_a>t_c', 't_b>t_c', 't_c>t_d'])
    expect(dimmedIds(), 'E has no link to C: E must be the only dimmed card').toEqual(['t_e'])
  })

  it('removes the edges and the dimming at once on mouse leave, without advancing timers', async () => {
    await renderPlugin()

    hover('t_c')
    nextFrame()
    leave('t_c')

    expect(pathPairs(), 'leaving C must remove every edge immediately').toEqual([])
    expect(dimmedIds(), 'leaving C must remove the dimming immediately').toEqual([])
  })

  it('keyboard focus on C behaves like hover, then Tab to E clears it, then blur clears it', async () => {
    await renderPlugin()

    focusIn('t_c')
    nextFrame()
    expect(pathPairs(), 'focusing C for one frame must draw exactly A>C, B>C and C>D').toEqual([
      't_a>t_c',
      't_b>t_c',
      't_c>t_d'
    ])
    expect(dimmedIds(), 'focusing C: E must be the only dimmed card').toEqual(['t_e'])

    focusOut('t_c')
    focusIn('t_e')
    nextFrame()
    expect(pathPairs(), 'focus moved to E (no link): no edge may remain from C').toEqual([])
    expect(dimmedIds(), 'focus moved to E (no link): no card may be dimmed').toEqual([])

    focusOut('t_e')
    expect(pathPairs(), 'blur must leave no edge').toEqual([])
  })

  it('shows nothing when hovering a card with no link, on the next frame', async () => {
    await renderPlugin()

    hover('t_e')
    nextFrame()

    expect(pathPairs(), 'E has no link: hovering it must draw no edge').toEqual([])
    expect(dimmedIds(), 'E has no link: hovering it must dim no card').toEqual([])
  })

  it('clears the edges when a drag starts from a linked card', async () => {
    await renderPlugin()

    hover('t_c')
    nextFrame()
    dragStart('t_a')

    expect(pathPairs(), 'dragging A while C is hovered must remove every edge').toEqual([])
    expect(dimmedIds(), 'dragging A while C is hovered must remove the dimming').toEqual([])
  })

  it('draws no edge and logs no console error when the board has no edges field', async () => {
    state.board = boardFixture(false)
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    await renderPlugin()

    hover('t_c')
    nextFrame()

    expect(pathPairs(), 'without an edges field, hovering C must draw no edge').toEqual([])
    expect(consoleError, 'a board without edges must not log a console.error').not.toHaveBeenCalled()
    consoleError.mockRestore()
  })

  it('starts the A>C edge at the right-middle of A and the C>D edge at the right-middle of C', async () => {
    await renderPlugin()

    hover('t_c')
    nextFrame()

    // G1: the edge leaves the parent's right edge at its vertical middle.
    // A: right=110, midY=(10+60)/2=35. C: right=300, midY=(10+60)/2=35.
    expect(pathFor('t_a', 't_c')?.getAttribute('d') ?? '', 'the A>C path must start at A.right, midY(A)').toMatch(
      /^M\s*110[ ,]+35\b/
    )
    expect(pathFor('t_c', 't_d')?.getAttribute('d') ?? '', 'the C>D path must start at C.right, midY(C)').toMatch(
      /^M\s*300[ ,]+35\b/
    )
  })

  it('never reads card geometry without a hover', async () => {
    await renderPlugin()
    await advance(500)

    const cardReads = rectCalls.mock.calls.filter(([el]) => el.closest('[data-task-id]') !== null)
    expect(cardReads.length, 'no getBoundingClientRect may be read on a card before any hover').toBe(0)
  })
})
