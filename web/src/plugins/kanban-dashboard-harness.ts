/**
 * Shared jsdom harness for the REAL dashboard kanban plugin bundle
 * (`plugins/kanban/dashboard/dist/index.js`, evaluated as-is).
 *
 * Extracted from `kanban-dashboard-edges.test.tsx`, which is not edited.
 * Only the network boundary (`fetch`, `WebSocket`) and the layout boundary
 * (`getBoundingClientRect`) are stubbed. `/config` is driven by `setConfig`.
 */
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeAll, beforeEach, expect, vi } from 'vitest'

import { exposePluginSDK, getPluginComponent } from '@/plugins/registry'

import { installFrameClock } from './kanban-dashboard-frames'

export const TITLES: Record<string, string> = {
  t_a: 'Alpha shipping',
  t_b: 'Bravo shipping',
  t_c: 'Charlie shipping',
  t_d: 'Delta release',
  t_e: 'Echo drafts'
}

// A and B feed C (running); C feeds D (review); E is linked to nothing.
export const EDGES = [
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

export const boardFixture = () => ({
  columns: [
    { name: 'ready', tasks: [task('t_a', 'ready'), task('t_b', 'ready'), task('t_e', 'ready')] },
    { name: 'running', tasks: [task('t_c', 'running')] },
    { name: 'review', tasks: [task('t_d', 'review')] }
  ],
  assignees: [],
  tenants: [],
  latest_event_id: 0,
  now: 0,
  edges: EDGES
})

// Stubbed layout: each card has a fixed rectangle, everything else is a box at (0,0).
export const RECTS: Record<string, { left: number; top: number; right: number; bottom: number }> = {
  t_a: { left: 10, top: 10, right: 110, bottom: 60 },
  t_b: { left: 10, top: 80, right: 110, bottom: 130 },
  t_c: { left: 200, top: 10, right: 300, bottom: 60 },
  t_d: { left: 400, top: 10, right: 500, bottom: 60 },
  t_e: { left: 10, top: 150, right: 110, bottom: 200 }
}
const LANE = { left: 0, top: 0, right: 2000, bottom: 2000 }

const PLUGIN_PATH = resolve(__dirname, '../../../plugins/kanban/dashboard/dist/index.js')

type Rect = { left: number; top: number; right: number; bottom: number }

const state = vi.hoisted(() => ({
  config: { render_markdown: true } as Record<string, unknown>,
  board: null as unknown,
  rects: null as Record<string, Rect> | null,
  unexpectedUrls: [] as string[]
}))

/**
 * Renders of the plugin's own components. Mechanism: `React.createElement` is wrapped in the
 * SDK object before the bundle is evaluated, and the components the bundle names `TaskCard` and
 * `DependencyEdgesLayer` are replaced by a wrapper with the same identity for each type. Each call
 * of the wrapper is one render of the component it wraps; the plugin's code is not changed.
 */
export const renders = { cards: {} as Record<string, number>, layer: 0, pins: {} as Record<string, number> }

export const resetRenders = () => {
  renders.cards = {}
  renders.layer = 0
  renders.pins = {}
}

type Component = (props: Record<string, unknown>) => unknown
type CreateElement = (type: unknown, props: unknown, ...children: unknown[]) => unknown

const wrappers = new WeakMap<Component, Component>()

const countingReact = (react: Record<string, unknown>) => {
  const createElement = react.createElement as CreateElement
  return {
    ...react,
    createElement: (type: unknown, props: unknown, ...children: unknown[]) => {
      let target = type
      if (
        typeof type === 'function' &&
        (type.name === 'TaskCard' || type.name === 'DependencyEdgesLayer' || type.name === 'EdgePinButton')
      ) {
        const component = type as Component
        let wrapper = wrappers.get(component)
        if (!wrapper) {
          wrapper = (componentProps: Record<string, unknown>) => {
            if (component.name === 'TaskCard') {
              const id = (componentProps.task as { id: string }).id
              renders.cards[id] = (renders.cards[id] ?? 0) + 1
            } else if (component.name === 'EdgePinButton') {
              // the pin button counts its renders per card id, as TaskCard does.
              const id = componentProps.id as string
              renders.pins[id] = (renders.pins[id] ?? 0) + 1
            } else {
              renders.layer += 1
            }
            return component(componentProps)
          }
          wrappers.set(component, wrapper)
        }
        target = wrapper
      }
      return createElement(target, props, ...children)
    }
  }
}

const json = (body: unknown) =>
  new Response(JSON.stringify(body), { status: 200, headers: { 'content-type': 'application/json' } })

const fetchRouter = async (input: RequestInfo | URL) => {
  const url = new URL(String(input), 'http://localhost')
  const route = `${url.pathname}${url.search}`
  if (url.pathname === '/api/plugins/kanban/board') return json(state.board)
  if (url.pathname === '/api/plugins/kanban/config') return json(state.config)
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

export interface KanbanHarness {
  /** Next `/config` answer (read on mount). */
  setConfig: (config: Record<string, unknown>) => void
  /** Next `/board` answer (read on mount). Defaults to the A–E fixture. */
  setBoard: (board: unknown) => void
  /** Stubbed rectangles by `data-task-id`, replacing the default ones. */
  setRects: (rects: Record<string, Rect>) => void
  renderPlugin: () => Promise<void>
  /** Unmounts the plugin, as closing and reopening the board does. */
  unmountPlugin: () => void
  advance: (ms: number) => Promise<void>
  /** Runs the animation frame queued before this call (simulated rAF, no clock read). */
  nextFrame: () => void
  hover: (id: string) => void
  cardOf: (id: string) => HTMLElement | null
  pathPairs: () => string[]
  dimmedIds: () => (string | null)[]
  /** Mouse leaves the card (`mouseout`, which React turns into onMouseLeave). */
  leave: (id: string) => void
  /** Keydown on the board (bubbles to the document listeners, as in a browser). */
  pressKey: (key: string) => void
  /** Clicks the board toolbar's Refresh button, which reloads the board, then flushes the fetch. */
  refresh: () => Promise<void>
  /** Every `getBoundingClientRect` call made since the test started. */
  rectCalls: ReturnType<typeof vi.fn<(el: Element) => void>>
}

/** Registers the beforeAll/beforeEach/afterEach hooks in the calling describe block. */
export function installKanbanHarness(): KanbanHarness {
  let container: HTMLDivElement
  let root: Root | null = null
  const rectCalls = vi.fn<(el: Element) => void>()
  const originalRect = Element.prototype.getBoundingClientRect

  beforeAll(() => {
    ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    exposePluginSDK()
    const sdk = window as unknown as { __HERMES_PLUGIN_SDK__: { React: Record<string, unknown> } }
    sdk.__HERMES_PLUGIN_SDK__.React = countingReact(sdk.__HERMES_PLUGIN_SDK__.React)
    // runs the shipped plugin bundle, it is not a source-text check
    ;(0, eval)(readFileSync(PLUGIN_PATH, 'utf8'))
  })

  beforeEach(() => {
    resetRenders()
    vi.useFakeTimers()
    state.config = { render_markdown: true }
    state.board = boardFixture()
    state.rects = null
    state.unexpectedUrls = []
    vi.stubGlobal('fetch', vi.fn(fetchRouter))
    vi.stubGlobal('WebSocket', InertWebSocket)
    Element.prototype.getBoundingClientRect = function (this: Element) {
      rectCalls(this)
      const id = this.closest('[data-task-id]')?.getAttribute('data-task-id')
      const r = (id && (state.rects ?? RECTS)[id]) || LANE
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

  const unmountPlugin = () => {
    act(() => root?.unmount())
    root = null
  }

  const cardOf = (id: string) => document.querySelector<HTMLElement>(`[data-task-id="${id}"]`)

  const hover = (id: string) => {
    const el = cardOf(id)
    expect(el, `hover target ${id} is missing from the DOM`).not.toBeNull()
    act(() => {
      el!.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }))
    })
  }

  const leave = (id: string) => {
    const el = cardOf(id)
    expect(el, `leave target ${id} is missing from the DOM`).not.toBeNull()
    act(() => {
      el!.dispatchEvent(new MouseEvent('mouseout', { bubbles: true }))
    })
  }

  const pressKey = (key: string) => {
    act(() => {
      document.body.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }))
    })
  }

  const refresh = async () => {
    const button = [...document.querySelectorAll<HTMLButtonElement>('button')].find(b => b.textContent?.trim() === 'Refresh')
    expect(button, 'the board toolbar must expose a Refresh button').toBeDefined()
    act(() => {
      button!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))
    })
    await advance(0)
  }

  const pathPairs = () =>
    [...document.querySelectorAll<SVGPathElement>('path[data-parent][data-child]')]
      .map(p => `${p.dataset.parent}>${p.dataset.child}`)
      .sort()

  const dimmedIds = () =>
    [...document.querySelectorAll<HTMLElement>('[data-task-id][data-dimmed="true"]')].map(el => el.getAttribute('data-task-id'))

  // After the hooks above: the frame clock must stub requestAnimationFrame after vi.useFakeTimers() in beforeEach,
  // since fake timers also fake rAF and would otherwise overwrite the stub.
  const nextFrame = installFrameClock()

  return {
    setConfig: config => {
      state.config = config
    },
    setBoard: board => {
      state.board = board
    },
    setRects: rects => {
      state.rects = rects
    },
    renderPlugin,
    unmountPlugin,
    advance,
    nextFrame,
    hover,
    leave,
    pressKey,
    refresh,
    cardOf,
    pathPairs,
    dimmedIds,
    rectCalls
  }
}
