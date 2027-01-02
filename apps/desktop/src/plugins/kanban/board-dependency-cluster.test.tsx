/**
 * Dependency cluster on the real desktop board:
 * hovering a card draws its whole group on the next animation frame, each edge
 * classified by relation and direction, the clamped ends marked, and a legend
 * shown in hover and always modes. Only the kanban REST layer is mocked; layout
 * reads go through a stubbed getBoundingClientRect. Pure geometry lives in
 * dependency-cluster.test.ts.
 */

import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, renderHook, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useKeybinds } from '@/app/hooks/use-keybinds'
import { createPluginContext } from '@/contrib/plugin'
import { registerPluginLocales } from '@/i18n/plugin-i18n'
import { setRuntimeI18nLocale } from '@/i18n/runtime'
import { allKeybindActions, contributedKeybindHandler } from '@/lib/keybinds/actions'
import { resetBinding, setBinding } from '@/store/keybinds'

import type * as KanbanApi from './api'
import { $boardSlug, $dependencyLines } from './api'
import { KanbanBoardPage } from './board'
import { en, KANBAN_LOCALES } from './i18n'
import plugin from './plugin'
import type { KanbanEdge } from './types'

let root: HTMLElement

const fixture = vi.hoisted(() => ({ board: null as unknown }))
const disposers: Array<() => void> = []

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() })
}))

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  bindApi: () => () => {},
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 9 }],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => fixture.board),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] }))
}))

// Board of this test: X→A, A→C, B→C, C→D, D→G, B→F. E is linked to nothing. H is added by one test.
const TITLES: Record<string, string> = {
  t_x: 'Xray backlog',
  t_a: 'Alpha shipping',
  t_b: 'Bravo shipping',
  t_c: 'Charlie shipping',
  t_d: 'Delta release',
  t_e: 'Echo drafts',
  t_f: 'Foxtrot drafts',
  t_g: 'Golf release',
  t_h: 'Hotel drafts'
}

const EDGES: KanbanEdge[] = [
  { parent: 't_x', child: 't_a' },
  { parent: 't_a', child: 't_c' },
  { parent: 't_b', child: 't_c' },
  { parent: 't_c', child: 't_d' },
  { parent: 't_d', child: 't_g' },
  { parent: 't_b', child: 't_f' }
]

const boardFixture = (extra: { edges?: KanbanEdge[]; withH?: boolean } = {}) => {
  const task = (id: string, status: string) => ({ id, status, tenant: null, title: TITLES[id] })

  return {
    assignees: [],
    columns: [
      {
        name: 'ready',
        tasks: [
          task('t_x', 'ready'),
          task('t_a', 'ready'),
          task('t_b', 'ready'),
          task('t_e', 'ready'),
          task('t_f', 'ready'),
          task('t_g', 'ready'),
          ...(extra.withH ? [task('t_h', 'ready')] : [])
        ]
      },
      { name: 'running', tasks: [task('t_c', 'running')] },
      { name: 'review', tasks: [task('t_d', 'review')] }
    ],
    edges: [...EDGES, ...(extra.edges ?? [])],
    latest_event_id: 0,
    now: 0,
    tenants: []
  }
}

type Rect = { left: number; top: number; right: number; bottom: number }

const RECTS: Record<string, Rect> = {
  t_x: { left: 10, top: 10, right: 110, bottom: 60 },
  t_a: { left: 10, top: 80, right: 110, bottom: 130 },
  t_b: { left: 10, top: 150, right: 110, bottom: 200 },
  t_e: { left: 10, top: 220, right: 110, bottom: 270 },
  t_f: { left: 10, top: 290, right: 110, bottom: 340 },
  t_g: { left: 10, top: 360, right: 110, bottom: 410 },
  t_h: { left: 10, top: 430, right: 110, bottom: 480 },
  t_c: { left: 200, top: 10, right: 300, bottom: 60 },
  t_d: { left: 400, top: 10, right: 500, bottom: 60 }
}
const LANE: Rect = { left: 0, top: 0, right: 2000, bottom: 2000 }

const rectOf = (r: Rect) =>
  ({ ...r, x: r.left, y: r.top, width: r.right - r.left, height: r.bottom - r.top, toJSON: () => r }) as DOMRect

// Set by the clamp test: crops the review column above the middle of D.
let reviewBodyBottom: number | null = null
const originalRect = Element.prototype.getBoundingClientRect
let disposeLocales: () => void = () => undefined

// Counts the layout reads: a scope switch must reuse the measure of the hover.
let rectCalls = 0

beforeEach(() => {
  vi.useFakeTimers()
  fixture.board = boardFixture()
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  plugin.register(createPluginContext('kanban', dispose => disposers.push(dispose)))
  rectCalls = 0
  stubFrames()

  Element.prototype.getBoundingClientRect = function (this: Element) {
    rectCalls++

    if (
      reviewBodyBottom !== null &&
      this.classList.contains('overflow-y-auto') &&
      this.querySelector('[data-task-id="t_d"]')
    ) {
      return rectOf({ left: 400, top: 0, right: 500, bottom: reviewBodyBottom })
    }

    const id = this.closest('[data-task-id]')?.getAttribute('data-task-id')

    return rectOf((id && RECTS[id]) || LANE)
  }
})

afterEach(() => {
  cleanup()
  // Reset the key before the plugin is disposed: once disposed, the store no longer
  // knows the action, so a reset that runs later silently does nothing and the key leaks.
  resetBinding('kanban.toggleDependencyPin')
  resetBinding('kanban.toggleDependencyScope')
  disposers.splice(0).forEach(dispose => dispose())
  setRuntimeI18nLocale('en')
  Element.prototype.getBoundingClientRect = originalRect
  disposeLocales()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  reviewBodyBottom = null
  $boardSlug.set('')
  $dependencyLines.set('hover')
})

// The app mounts the shortcut dispatcher above the board; keys reach the pin action through it.
const mountShortcuts = () =>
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

const renderBoard = (shortcuts = true) => {
  root = render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <KanbanBoardPage />
    </QueryClientProvider>
  ).baseElement

  if (shortcuts) {
    mountShortcuts()
  }
}

const advance = (ms: number) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })

// a hover shows on the next animation frame, with no intent delay.
// requestAnimationFrame is simulated: callbacks wait in `frames` until nextFrame() runs those queued so far.
// Updated: assertions changed from the 50 ms intent to one frame:
//   - "draws nothing 49 ms after hovering C, then ... at 50 ms" -> "draws nothing before the next animation frame, then ... on that frame": advance(0), 0 path, then nextFrame();
//   - hoverAndWait() and every "advance(50)" after a hover or a mouseLeave -> nextFrame();
//   - "hovering F for 100 ms" -> "for one frame": advance(100) -> nextFrame();
//   - messages "hover intent is 50 ms" -> "hover shows on the next animation frame".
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

const renderIn = async (mode: 'off' | 'hover' | 'always', shortcuts = true) => {
  $dependencyLines.set(mode)
  renderBoard(shortcuts)
  await boardReady()
  await advance(0)
}

const cardOf = (id: string) => screen.getByText(TITLES[id]).closest<HTMLElement>('[draggable="true"]')!

const hover = (id: string) => fireEvent.mouseEnter(cardOf(id))

const pathOf = (parent: string, child: string) =>
  root.querySelector<SVGPathElement>(`path[data-parent="${parent}"][data-child="${child}"]`)

const pathPairs = () =>
  [...root.querySelectorAll<SVGPathElement>('path[data-parent]')]
    .map(p => `${p.dataset.parent}>${p.dataset.child}`)
    .sort()

// Each drawn edge as `parent>child:relation:direction`, with the attributes read as they are rendered.
const classified = () =>
  [...root.querySelectorAll<SVGPathElement>('path[data-parent]')]
    .map(
      p =>
        `${p.dataset.parent}>${p.dataset.child}:${p.getAttribute('data-relation')}:${p.getAttribute('data-direction')}`
    )
    .sort()

const dimmedCards = () =>
  [...root.querySelectorAll<HTMLElement>('[data-task-id][data-dimmed="true"]')]
    .map(el => el.dataset.taskId ?? '')
    .sort()

const ALL_SIX = ['t_a>t_c', 't_b>t_c', 't_b>t_f', 't_c>t_d', 't_d>t_g', 't_x>t_a']

// The six edges of the group of C, as the classification states them.
const CLUSTER_OF_C = [
  't_a>t_c:direct:upstream',
  't_b>t_c:direct:upstream',
  't_b>t_f:indirect:lateral',
  't_c>t_d:direct:downstream',
  't_d>t_g:indirect:downstream',
  't_x>t_a:indirect:upstream'
].sort()

// default scope `direct`: only the three edges that touch C, classified as on hover.
const DIRECT_OF_C = ['t_a>t_c', 't_b>t_c', 't_c>t_d']
const DIRECT_CLASSIFIED_OF_C = [
  't_a>t_c:direct:upstream',
  't_b>t_c:direct:upstream',
  't_c>t_d:direct:downstream'
].sort()

// Always mode, C hovered: the three direct edges classified, the three others drawn without relation or direction.
const ALWAYS_HOVER_OF_C = [
  ...DIRECT_CLASSIFIED_OF_C,
  't_b>t_f:null:null',
  't_d>t_g:null:null',
  't_x>t_a:null:null'
].sort()

// Cards outside C, A, B and D (the direct relatives of C): X, F, G and E.
const DIRECT_DIMMED_OF_C = ['t_e', 't_f', 't_g', 't_x']

const legendOf = () => root.querySelector<HTMLElement>('[data-kanban-edges-legend]')

describe('kanban board: the group of the hovered card', () => {
  it('draws nothing before the next animation frame after hovering C, then the three direct edges on that frame, classified', async () => {
    await renderIn('hover')

    hover('t_c')
    await advance(0)

    expect(pathPairs(), 'hover shows on the next animation frame: before it no edge may be drawn').toEqual([])

    await nextFrame()

    expect(
      classified(),
      'on the next frame C must draw its three direct edges, each with its relation and direction'
    ).toEqual(DIRECT_CLASSIFIED_OF_C)
    expect(dimmedCards(), 'direct scope: X, F, G and E lie outside C, A, B and D, so they must be dimmed').toEqual(
      DIRECT_DIMMED_OF_C
    )
  })

  it('hovering E, which has no link, on the next frame draws no edge and dims no card (guard)', async () => {
    await renderIn('hover')

    hover('t_c')
    await nextFrame()
    expect(pathPairs(), 'precondition: hovering C must first draw its three direct edges').toEqual(DIRECT_OF_C)

    fireEvent.mouseLeave(cardOf('t_c'))
    hover('t_e')
    await nextFrame()

    expect(pathPairs(), 'E has no link: hovering it must draw no edge').toEqual([])
    expect(dimmedCards(), 'E has no link: hovering it must dim no card').toEqual([])
  })

  it('always, without hover: draws the six edges with neither data-relation nor data-direction', async () => {
    await renderIn('always')

    expect(pathPairs(), 'always mode must draw every edge without any hover').toEqual(ALL_SIX)

    for (const path of root.querySelectorAll<SVGPathElement>('path[data-parent]')) {
      const name = `${path.dataset.parent}>${path.dataset.child}`

      expect(path.hasAttribute('data-relation'), `${name} must carry no data-relation without hover`).toBe(false)
      expect(path.hasAttribute('data-direction'), `${name} must carry no data-direction without hover`).toBe(false)
    }
  })

  it('always, hovering C: the three direct edges gain their relation and direction, and X, F, G, E are dimmed', async () => {
    await renderIn('always')

    hover('t_c')
    await nextFrame()

    expect(
      classified(),
      'with C hovered in always mode, the three direct edges carry their relation and direction, the others none'
    ).toEqual(ALWAYS_HOVER_OF_C)
    expect(dimmedCards(), 'direct scope: X, F, G and E lie outside C, A, B and D').toEqual(DIRECT_DIMMED_OF_C)
  })

  it('always: an edge outside the group of C is drawn dimmed, and is not classified', async () => {
    fixture.board = boardFixture({ edges: [{ parent: 't_e', child: 't_h' }], withH: true })
    await renderIn('always')

    hover('t_c')
    await nextFrame()

    const outside = pathOf('t_e', 't_h')

    expect(outside, 'always mode must keep drawing the E>H edge').not.toBeNull()
    expect(outside!.getAttribute('data-dimmed'), 'E>H lies outside the group of C: it must be dimmed').toBe('true')
    expect(outside!.hasAttribute('data-relation'), 'E>H lies outside the group of C: it must not be classified').toBe(
      false
    )
  })

  it('marks the end that is out of view with data-clamped="to" and draws no dash for it', async () => {
    reviewBodyBottom = 20
    await renderIn('hover')

    hover('t_c')
    await nextFrame()

    const clamped = pathOf('t_c', 't_d')

    expect(clamped, 'the C>D path must exist after the hover intent').not.toBeNull()
    expect(
      clamped!.getAttribute('data-clamped'),
      'only the child end D is out of view: data-clamped must be "to"'
    ).toBe('to')
    expect(
      clamped!.getAttribute('stroke-dasharray'),
      'an out-of-view end is no longer dashed: C>D is direct, so no dash'
    ).toBeNull()
  })

  it('carries no data-clamped when both ends are in view', async () => {
    await renderIn('hover')

    hover('t_c')
    await nextFrame()

    expect(
      pathPairs(),
      'precondition: the direct edges of C must be drawn, so the absence check means something'
    ).toEqual(DIRECT_OF_C)
    expect(
      root.querySelectorAll('path[data-clamped]').length,
      'with every card in view, no edge may carry data-clamped'
    ).toBe(0)
  })
})

describe('kanban board: the legend', () => {
  it('is shown in hover mode', async () => {
    await renderIn('hover')

    expect(legendOf(), 'the legend must be visible in hover mode').not.toBeNull()
  })

  it('is shown in always mode', async () => {
    await renderIn('always')

    expect(legendOf(), 'the legend must be visible in always mode').not.toBeNull()
  })

  it('is absent in off mode (guard, green on HEAD)', async () => {
    await renderIn('off')

    expect(legendOf(), 'the legend must not be rendered in off mode').toBeNull()
  })

  it('lists four non-empty entries and is named by dependencyLegendTitle', async () => {
    await renderIn('hover')

    const legend = legendOf()!

    expect(legend, 'the legend must be rendered before its entries are read').not.toBeNull()

    const entries = [...legend.querySelectorAll<HTMLElement>('li, [role="listitem"]')]

    expect(
      entries.length,
      'the legend must have four entries: upstream, downstream, other link of the group, end out of view'
    ).toBe(4)

    for (const entry of entries) {
      expect(entry.textContent?.trim(), 'every legend entry must carry non-empty text').not.toBe('')
    }

    expect(
      screen.queryAllByLabelText(en.dependencyLegendTitle),
      `the legend's accessible name must be dependencyLegendTitle ("${en.dependencyLegendTitle}")`
    ).toContain(legend)
  })

  it('gives every legend entry and the legend group a native title', async () => {
    await renderIn('hover')

    const legend = legendOf()!
    const entries = [...legend.querySelectorAll<HTMLElement>('li')]

    expect(legend.getAttribute('title'), 'the legend group names itself on hover').toBe(en.dependencyLegendTitle)
    expect(entries.length, 'the legend must expose its four entries').toBe(4)
    for (const entry of entries) {
      expect(entry.getAttribute('title'), 'each legend entry explains itself on hover').toBe(entry.textContent?.trim())
    }
  })

  it('lists the four fixed English labels in order, without the retired ones', async () => {
    await renderIn('hover')

    const labels = legendSignals().map(s => s.label)

    expect(labels, `the four entries must read in order: ${LEGEND_LABELS.join(', ')}`).toEqual(LEGEND_LABELS)

    const retired = legendOf()!.textContent ?? ''
    expect(retired, 'the retired labels must not appear anywhere in the legend').not.toMatch(
      /Direct link|Indirect link of the group/
    )
  })

  it('draws four entries with pairwise-distinct samples', async () => {
    await renderIn('hover')

    const signals = legendSignals()

    expect(signals.length, 'the distinctness check needs the four legend entries').toBe(4)

    const [upstream, downstream, other, endOutOfView] = signals

    expect(upstream, 'the upstream entry must be a solid upstream-coloured line with an arrow').toMatchObject({
      color: EDGE_VARS.upstream,
      dashed: null,
      arrow: true,
      circle: false
    })
    expect(downstream, 'the downstream entry must be a solid downstream-coloured line with an arrow').toMatchObject({
      color: EDGE_VARS.downstream,
      dashed: null,
      arrow: true,
      circle: false
    })
    expect(
      other,
      'the "other link of the group" entry must be a dashed neutral line with no arrow and no circle'
    ).toMatchObject({ color: EDGE_VARS.neutral, dashed: '4 3', arrow: false, circle: false })
    expect(endOutOfView, 'the "end out of view" entry must be a solid neutral line with a circle').toMatchObject({
      color: EDGE_VARS.neutral,
      dashed: null,
      arrow: false,
      circle: true
    })

    const distinct = new Set(signatures(signals))

    expect(distinct.size, 'no two legend entries may share the same stroke (colour, dash, arrow, circle)').toBe(
      signals.length
    )
  })

  it('always mode: the legend lists the four hover labels in order, then "Link not highlighted"', async () => {
    await renderIn('always')

    const labels = legendSignals().map(s => s.label)

    expect(
      labels,
      `the always-mode legend must read, in order: ${[...LEGEND_LABELS, 'Link not highlighted'].join(', ')}`
    ).toEqual([...LEGEND_LABELS, 'Link not highlighted'])
  })

  it('always mode: the four hover samples are unchanged, and the fifth is a solid neutral line with no arrow or circle', async () => {
    await renderIn('always')

    const signals = legendSignals()

    expect(signals.length, 'the always-mode legend must have five entries').toBe(5)
    expect(signatures(signals.slice(0, 4)), 'the first four always-mode samples must match the hover samples').toEqual([
      `${EDGE_VARS.upstream}|-|true|false`,
      `${EDGE_VARS.downstream}|-|true|false`,
      `${EDGE_VARS.neutral}|4 3|false|false`,
      `${EDGE_VARS.neutral}|-|false|true`
    ])
    expect(
      signals[4],
      'the "Link not highlighted" sample must be a solid neutral line with no arrow and no circle'
    ).toMatchObject({
      color: EDGE_VARS.neutral,
      dashed: null,
      arrow: false,
      circle: false
    })
    expect(new Set(signatures(signals)).size, 'the five always-mode samples must be pairwise distinct').toBe(5)
  })
})

// Each legend entry as (label, sample stroke) so the tests can pin the four
// labels and prove no two entries share the same drawing.
type LegendSignal = {
  label: string
  color: string
  dashed: string | null
  arrow: boolean
  circle: boolean
}

const EDGE_VARS = {
  upstream: 'var(--kanban-edge-upstream)',
  downstream: 'var(--kanban-edge-downstream)',
  neutral: 'var(--kanban-edge-neutral)'
}

const legendSignals = (): LegendSignal[] => {
  const legend = legendOf()!
  const entries = [...legend.querySelectorAll<HTMLElement>('li, [role="listitem"]')]

  return entries.map(entry => {
    const line = entry.querySelector('line')
    const style = line?.getAttribute('style') ?? ''
    const color = (style.match(/stroke:\s*([^;]+)/)?.[1] ?? '').trim()

    return {
      label: entry.querySelector('span')?.textContent?.trim() ?? '',
      color,
      dashed: line?.getAttribute('stroke-dasharray') ?? null,
      arrow: entry.querySelector('path') !== null,
      circle: entry.querySelector('circle') !== null
    }
  })
}

const signatures = (signals: LegendSignal[]) => signals.map(s => `${s.color}|${s.dashed ?? '-'}|${s.arrow}|${s.circle}`)

const LEGEND_LABELS = [
  'Upstream: blocks the hovered card (dashed: through another card)',
  'Downstream: depends on the hovered card (dashed: through another card)',
  'Other link of the group',
  'End out of view'
]

// ---- Scope of the edges and pin of a group ----

const scopeButton = () => root.querySelector<HTMLButtonElement>('[data-kanban-edges-scope]')
const clickScope = () => {
  expect(scopeButton(), 'the legend must expose the scope switch before it is clicked').not.toBeNull()
  fireEvent.click(scopeButton()!)
}
const pinButtonOf = (id: string) => cardOf(id).querySelector<HTMLButtonElement>('[data-kanban-edges-pin]')
const pinnedIds = () =>
  [...root.querySelectorAll<HTMLElement>('[data-pinned="true"]')].map(el => el.dataset.taskId ?? '').sort()
const pinnedRow = () => root.querySelector<HTMLElement>('[data-kanban-edges-legend] [data-kanban-edges-pinned]')
const pressKey = (key: string, init: KeyboardEventInit = {}) => fireEvent.keyDown(root, { key, ...init })
const hoverAndWait = async (id: string) => {
  hover(id)
  await nextFrame()
}
const selectionBar = () => screen.queryByText(en.nSelected(1))

// Pinned A: its direct relatives are X (parent) and C (child); B, D, E, F, G lie outside them.
const DIRECT_DIMMED_OF_A = ['t_b', 't_d', 't_e', 't_f', 't_g']

describe('kanban board: scope of the edges', () => {
  it('hovering C in the default scope draws exactly its three direct edges and dims X, F, G, E', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')

    expect(classified(), 'default scope: C draws its three direct edges, each direct, none lateral').toEqual(
      DIRECT_CLASSIFIED_OF_C
    )
    expect(root.querySelectorAll('path[data-direction="lateral"]').length, 'default scope: no lateral edge').toBe(0)
    expect(dimmedCards(), "default scope: X, F, G, E are dimmed; A, B, C and D (C's direct relatives) are not").toEqual(
      DIRECT_DIMMED_OF_C
    )
  })

  it('the scope switch is in the legend, off by default; a click draws the six group edges without a new measure', async () => {
    await renderIn('hover')

    expect(scopeButton(), 'hover mode: the legend must expose the scope switch').not.toBeNull()
    expect(
      scopeButton()!.getAttribute('aria-pressed'),
      'the default scope is direct: aria-pressed must be "false"'
    ).toBe('false')

    await hoverAndWait('t_c')

    const measuresBefore = rectCalls

    clickScope()

    expect(
      scopeButton()!.getAttribute('aria-pressed'),
      'after one click the scope is the cluster: aria-pressed "true"'
    ).toBe('true')
    expect(pathPairs(), 'cluster scope: the six group edges are drawn in the same frame, with no timer').toEqual(
      ALL_SIX
    )
    expect(rectCalls, 'the scope switch must reuse the measure of the hover: no getBoundingClientRect call').toBe(
      measuresBefore
    )
    expect(dimmedCards(), 'cluster scope: E is the only card outside the group of C').toEqual(['t_e'])
  })

  it('a second click returns to the direct scope, three edges', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')

    clickScope()
    clickScope()

    expect(
      scopeButton()!.getAttribute('aria-pressed'),
      'two clicks bring the scope back to direct: aria-pressed "false"'
    ).toBe('false')
    expect(pathPairs(), 'back in the direct scope: exactly the three direct edges of C').toEqual(DIRECT_OF_C)
    expect(dimmedCards(), 'back in the direct scope: X, F, G, E are dimmed').toEqual(DIRECT_DIMMED_OF_C)
  })

  it('in off mode the scope switch is absent', async () => {
    await renderIn('off')

    expect(scopeButton(), 'off mode: the scope switch must not be rendered').toBeNull()
  })

  it('in the cluster scope, hovering the unlinked E draws no edge and dims no card', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    clickScope()

    expect(pathPairs(), 'precondition: the cluster scope must draw the six edges of C').toEqual(ALL_SIX)

    fireEvent.mouseLeave(cardOf('t_c'))
    hover('t_e')
    await nextFrame()

    expect(pathPairs(), 'E has no link: no edge may be drawn in the cluster scope').toEqual([])
    expect(dimmedCards(), 'E has no link: no card may be dimmed in the cluster scope').toEqual([])
  })

  it('the scope is not persisted: after a remount the board starts in the direct scope', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    clickScope()

    expect(pathPairs(), 'precondition: the cluster scope must be on before the remount').toHaveLength(6)

    cleanup()
    await renderIn('hover')
    await hoverAndWait('t_c')

    expect(scopeButton()!.getAttribute('aria-pressed'), 'a remount must start in the direct scope').toBe('false')
    expect(pathPairs(), 'a remount must draw the three direct edges of C').toEqual(DIRECT_OF_C)
  })
})

describe('kanban board: pin of a group', () => {
  it('l while hovering C pins it; once the pointer leaves, its three direct edges stay and C carries data-pinned', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('p')
    fireEvent.mouseLeave(cardOf('t_c'))
    await nextFrame()

    expect(pathPairs(), 'pinned C: its three direct edges stay after the pointer leaves').toEqual(DIRECT_OF_C)
    expect(dimmedCards(), 'pinned C: X, F, G, E are dimmed; A, B, C are not').toEqual(DIRECT_DIMMED_OF_C)
    expect(pinnedIds(), 'C must carry data-pinned="true"').toEqual(['t_c'])
  })

  it('L (capital) pins the hovered card the same way', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('P')
    fireEvent.mouseLeave(cardOf('t_c'))
    await nextFrame()

    expect(pinnedIds(), 'P must pin the hovered C').toEqual(['t_c'])
    expect(pathPairs(), 'P pinned C: its three direct edges stay').toEqual(DIRECT_OF_C)
  })

  it('l on the pinned C releases it; once the pointer leaves, nothing is drawn or dimmed', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('p')
    pressKey('P')

    expect(pinnedIds(), 'a second p on the pinned C must release it: no data-pinned').toEqual([])

    fireEvent.mouseLeave(cardOf('t_c'))
    await nextFrame()

    expect(pathPairs(), 'released, and the pointer gone: no edge').toEqual([])
    expect(dimmedCards(), 'released, and the pointer gone: no card dimmed').toEqual([])
  })

  it('with C pinned, l while hovering A moves the pin to A', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('p')
    fireEvent.mouseLeave(cardOf('t_c'))
    hover('t_a')
    await nextFrame()
    pressKey('P')
    fireEvent.mouseLeave(cardOf('t_a'))
    await nextFrame()

    expect(pinnedIds(), 'the pin must move to A: only A carries data-pinned').toEqual(['t_a'])
    expect(pathPairs(), 'pinned A: its direct edges are X>A and A>C').toEqual(['t_a>t_c', 't_x>t_a'])
    expect(dimmedCards(), 'pinned A: X, A, C are lit; B, D, E, F, G are dimmed').toEqual(DIRECT_DIMMED_OF_A)
  })

  it('with C pinned, hovering F for one frame leaves the drawn edges unchanged', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('p')
    fireEvent.mouseLeave(cardOf('t_c'))
    hover('t_f')
    await nextFrame()

    expect(pathPairs(), 'a pin holds against a hover of F: the three direct edges of C stay').toEqual(DIRECT_OF_C)
    expect(pinnedIds(), 'the pin stays on C while F is hovered').toEqual(['t_c'])
  })

  it('Escape releases a pin and nothing else; without a pin Escape clears the selection', async () => {
    await renderIn('hover')
    fireEvent.click(cardOf('t_a'), { ctrlKey: true })

    expect(selectionBar(), 'precondition: A must be selected (the selection bar is shown)').not.toBeNull()

    await hoverAndWait('t_c')
    pressKey('p')
    pressKey('Escape')

    expect(pinnedIds(), 'Escape with C pinned must release the pin').toEqual([])
    expect(selectionBar(), 'Escape with a pin must do nothing else: the selection stays').not.toBeNull()

    pressKey('Escape')

    expect(selectionBar(), 'Escape without a pin clears the selection as before').toBeNull()
  })

  it('l typed in an input of the board pins nothing and is not intercepted', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')

    const input = root.ownerDocument.createElement('input')

    root.append(input)

    try {
      input.focus()
      const notPrevented = fireEvent.keyDown(input, { key: 'p' })

      expect(notPrevented, 'an input keeps its p key: the event must not be prevented').toBe(true)
      expect(pinnedIds(), 'p inside a text field must pin nothing').toEqual([])
    } finally {
      input.remove()
    }
  })

  it('with a dialog open, L pins nothing', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')

    const dialog = root.ownerDocument.createElement('div')

    dialog.setAttribute('role', 'dialog')
    root.append(dialog)

    try {
      pressKey('P')

      expect(pinnedIds(), 'with a dialog open, P must pin nothing').toEqual([])
    } finally {
      dialog.remove()
    }
  })

  it('with a menu open, P, G and Escape leave the dependency state to the menu', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('p')
    expect(pinnedIds(), 'precondition: C is pinned before the menu opens').toEqual(['t_c'])

    const menu = root.ownerDocument.createElement('div')

    menu.setAttribute('role', 'menu')
    root.append(menu)

    try {
      const pNotPrevented = fireEvent.keyDown(root, { key: 'p' })

      expect(pNotPrevented, 'P over a menu must not be consumed by the board').toBe(true)
      expect(pinnedIds(), 'P over a menu must not release the pin').toEqual(['t_c'])

      const gNotPrevented = fireEvent.keyDown(root, { key: 'g' })

      expect(gNotPrevented, 'G over a menu must not be consumed by the board').toBe(true)
      expect(scopeButton()?.getAttribute('aria-pressed'), 'G over a menu must not switch the scope').toBe('false')

      const escapeNotPrevented = fireEvent.keyDown(root, { key: 'Escape' })

      expect(escapeNotPrevented, 'Escape over a menu must reach the menu').toBe(true)
      expect(pinnedIds(), 'Escape over a menu must not release the pin').toEqual(['t_c'])
    } finally {
      menu.remove()
    }

    pressKey('Escape')
    expect(pinnedIds(), 'once the menu is gone, Escape releases the pin again').toEqual([])
  })

  it('P, G and O decline the chord when the board has nothing to act on', async () => {
    await renderIn('hover')

    expect(contributedKeybindHandler('kanban.toggleDependencyPin')!(), 'P declines without a hovered card').toBe(false)
    expect(contributedKeybindHandler('kanban.toggleDependencyScope')!(), 'G declines without a shown card').toBe(false)
    expect(
      contributedKeybindHandler('kanban.returnToDependencySource')!(),
      'O declines without a held navigation step'
    ).toBe(false)
    expect(fireEvent.keyDown(root, { key: 'p' }), 'a declined P must leave the key unconsumed').toBe(true)
  })

  it('Escape clears the selection, but not while a dialog owns the keyboard', async () => {
    await renderIn('hover')
    fireEvent.click(cardOf('t_a'), { ctrlKey: true })

    expect(selectionBar(), 'precondition: A is selected').not.toBeNull()

    const dialog = root.ownerDocument.createElement('div')

    dialog.setAttribute('role', 'dialog')
    root.append(dialog)

    try {
      pressKey('Escape')

      expect(
        selectionBar(),
        'Escape with a dialog open must close the dialog only: the board selection stays',
      ).not.toBeNull()
    } finally {
      dialog.remove()
    }

    pressKey('Escape')

    expect(selectionBar(), 'with the dialog closed, Escape clears the selection again').toBeNull()
  })

  it('hovering C shows the pin button; a click pins without opening the detail; the button stays on the pinned card', async () => {
    await renderIn('hover')
    hover('t_c')

    expect(pinButtonOf('t_c'), 'hovering C must show its pin button').not.toBeNull()
    expect(pinButtonOf('t_c')!.getAttribute('aria-pressed'), 'the unpinned button reports aria-pressed "false"').toBe(
      'false'
    )

    fireEvent.click(pinButtonOf('t_c')!)

    expect(pinButtonOf('t_c')!.getAttribute('aria-pressed'), 'after the click C is pinned: aria-pressed "true"').toBe(
      'true'
    )
    expect(pinnedIds(), 'the click must pin C: data-pinned on C').toEqual(['t_c'])
    expect(root.querySelector('[role="dialog"]'), 'the pin click must not open the card detail').toBeNull()

    fireEvent.mouseLeave(cardOf('t_c'))
    await nextFrame()

    expect(pinButtonOf('t_c'), 'the pin button stays visible on the pinned card once the pointer leaves').not.toBeNull()
    expect(pinButtonOf('t_c')!.getAttribute('aria-pressed'), 'the pinned card keeps aria-pressed "true"').toBe('true')
  })

  it('the legend names the pinned card by its title, with an unpin control; without a pin the row is absent', async () => {
    await renderIn('hover')

    expect(pinnedRow(), 'precondition: without a pin the pinned row must be absent').toBeNull()

    await hoverAndWait('t_c')
    pressKey('p')
    fireEvent.mouseLeave(cardOf('t_c'))
    await nextFrame()

    const row = pinnedRow()

    expect(row, 'a pinned C must show a pinned row in the legend').not.toBeNull()
    expect(row!.textContent, 'the pinned row must name C by its title').toContain(TITLES.t_c)
    expect(row!.textContent, 'the pinned row must name C by its title, not by its id').not.toContain('t_c')

    const unpin = row!.querySelector<HTMLButtonElement>('[data-kanban-edges-unpin]')

    expect(unpin, 'the pinned row must offer an unpin control').not.toBeNull()

    fireEvent.click(unpin!)

    expect(pinnedRow(), 'the unpin control must remove the pinned row').toBeNull()
    expect(pinnedIds(), 'the unpin control must release the pin').toEqual([])
  })

  it('switching to off releases the pin; back in hover nothing stays pinned', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('p')
    fireEvent.mouseLeave(cardOf('t_c'))
    await nextFrame()

    expect(pinnedIds(), 'precondition: C is pinned').toEqual(['t_c'])

    $dependencyLines.set('off')
    await advance(0)
    $dependencyLines.set('hover')
    await advance(0)

    expect(pinnedIds(), 'off mode must release the pin').toEqual([])
    expect(pinnedRow(), 'off mode must release the pin: no pinned row').toBeNull()
    expect(pathPairs(), 'after off and back in hover, no edge is drawn').toEqual([])
  })

  it('a reload of the board without C releases the pin, with no error', async () => {
    const errors = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    $dependencyLines.set('hover')
    root = render(
      <QueryClientProvider client={client}>
        <KanbanBoardPage />
      </QueryClientProvider>
    ).baseElement
    mountShortcuts()
    await boardReady()
    await advance(0)
    await hoverAndWait('t_c')
    pressKey('p')
    fireEvent.mouseLeave(cardOf('t_c'))
    await nextFrame()

    expect(pinnedIds(), 'precondition: C is pinned before the reload').toEqual(['t_c'])

    const board = boardFixture()

    fixture.board = {
      ...board,
      columns: board.columns.map(col => ({ ...col, tasks: col.tasks.filter(task => task.id !== 't_c') })),
      edges: board.edges.filter(edge => edge.parent !== 't_c' && edge.child !== 't_c')
    }

    await act(async () => {
      await client.invalidateQueries()
    })
    await advance(0)

    expect(screen.queryByText(TITLES.t_c), 'the reload must remove C from the board').toBeNull()
    expect(pinnedIds(), 'a reload without C must release the pin').toEqual([])
    expect(pinnedRow(), 'a reload without C must remove the pinned row').toBeNull()
    expect(errors, 'a reload without the pinned card must not log any error').not.toHaveBeenCalled()

    errors.mockRestore()
  })

  it('with C pinned in the direct scope, the scope switch draws the six edges and keeps the pin without a new hover', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('p')
    fireEvent.mouseLeave(cardOf('t_c'))
    await nextFrame()

    clickScope()

    expect(pathPairs(), 'pinned C plus the cluster scope: the six group edges').toEqual(ALL_SIX)
    expect(pinnedIds(), 'the scope switch must keep the pin without a new hover').toEqual(['t_c'])
  })

  it('l with Ctrl, Meta or Alt pins nothing', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')

    for (const modifier of [{ ctrlKey: true }, { metaKey: true }, { altKey: true }] as const) {
      pressKey('p', modifier)

      expect(pinnedIds(), `p with ${Object.keys(modifier)[0]} must pin nothing`).toEqual([])
    }
  })

  // Updated, was: "no pin button without hover or pin, in hover and always modes".
  // Changed assertion: in hover and always modes EVERY card renders its pin button;
  // the off mode still renders none.
  it('every card mounts its pin button in hover and always modes, none in off', async () => {
    for (const mode of ['hover', 'always'] as const) {
      await renderIn(mode)

      const cards = root.querySelectorAll('[data-task-id]').length

      expect(cards, `${mode} mode: precondition, the board must hold cards`).toBeGreaterThan(0)
      expect(
        root.querySelectorAll('[data-kanban-edges-pin]').length,
        `${mode} mode, no hover: every card renders its pin button`
      ).toBe(cards)

      cleanup()
    }

    await renderIn('off')

    expect(root.querySelectorAll('[data-kanban-edges-pin]').length, 'off mode: no pin button at all').toBe(0)
  })

  // Updated, was: "the pin button sits on the hovered card only" (exactly one button).
  // Changed assertions: one pin button per card in always mode; each button sits inside its own card; the
  // hovered card C keeps its button. The pin button is mounted on every card; its visibility is not asserted here.
  // Scoped to .kanban-card: the check reads the DOM, not the stylesheet text
  it('always mode, one pin button inside each card, the hovered card keeps its button', async () => {
    await renderIn('always')
    hover('t_c')

    const cards = [...root.querySelectorAll<HTMLElement>('[data-task-id]')]
    const buttons = [...root.querySelectorAll<HTMLElement>('[data-kanban-edges-pin]')]

    expect(buttons.length, 'always mode: one pin button per card, the hovered one included').toBe(cards.length)
    expect(pinButtonOf('t_c'), 'the pin button of the hovered card C must be mounted inside C').not.toBeNull()
    expect(
      buttons.every(button => button.closest('[data-task-id]') !== null),
      'every pin button must sit inside a card'
    ).toBe(true)
  })
})

// ---- Pin glyph: the pinned card shows a filled pin, the others an outline (WCAG 1.4.1) ----

const pinGlyphOf = (id: string) => pinButtonOf(id)?.getAttribute('data-pin-glyph') ?? null
// The drawn glyph, read as rendered: the codicon names and the text of the pin button, not its colour class.
const drawnGlyphOf = (id: string) => {
  const button = pinButtonOf(id)

  expect(button, `the pin button of ${id} must be rendered to read its glyph`).not.toBeNull()

  const icons = [...button!.querySelectorAll('i')].map(i =>
    [...i.classList].filter(c => c.startsWith('codicon-') && !c.startsWith('codicon-modifier')).join(' ')
  )

  return `${icons.join('|')}#${button!.textContent ?? ''}`
}

describe('kanban board: pin glyph', () => {
  it('hovering C with nothing pinned, its pin button is drawn as an outline', async () => {
    await renderIn('hover')
    hover('t_c')

    expect(pinButtonOf('t_c'), 'precondition: hovering C shows its pin button').not.toBeNull()
    expect(pinGlyphOf('t_c'), 'an unpinned card must show an outline pin: data-pin-glyph "outline"').toBe('outline')
  })

  it('pinning C with L draws a filled pin on C while data-pinned stays on C', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('P')

    expect(pinnedIds(), 'precondition: P pins C').toEqual(['t_c'])
    expect(pinGlyphOf('t_c'), 'the pinned card must show a filled pin: data-pin-glyph "filled"').toBe('filled')
  })

  it('pinning C with a click on its pin button also draws a filled pin', async () => {
    await renderIn('hover')
    hover('t_c')
    fireEvent.click(pinButtonOf('t_c')!)

    expect(pinnedIds(), 'precondition: the click pins C').toEqual(['t_c'])
    expect(pinGlyphOf('t_c'), 'a click-pinned card must show a filled pin: data-pin-glyph "filled"').toBe('filled')
  })

  it('releasing C with Escape while still hovered brings back the outline pin', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('P')
    pressKey('Escape')

    expect(pinnedIds(), 'precondition: Escape releases the pin').toEqual([])
    expect(pinButtonOf('t_c'), 'C is still hovered: its pin button stays rendered').not.toBeNull()
    expect(pinGlyphOf('t_c'), 'a released card must show an outline pin again: data-pin-glyph "outline"').toBe(
      'outline'
    )
  })

  it('the filled glyph drawn on a pinned card differs from the outline glyph drawn on an unpinned one', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    const outline = drawnGlyphOf('t_c')

    pressKey('P')
    const filled = drawnGlyphOf('t_c')

    expect(
      filled,
      'the filled pin must draw a different icon or text than the outline pin, not only another colour class'
    ).not.toBe(outline)
  })
})

// ---- Pin shortcut: a registered action, rebindable, with its key shown ----

const PIN_ACTION = 'kanban.toggleDependencyPin'
const ENGLISH_PIN_LABEL = "Pin or release the hovered card's dependency lines"

const runPinAction = () => {
  const run = contributedKeybindHandler(PIN_ACTION)

  expect(run, 'the pin action must be declared in the keybinds area').toBeTypeOf('function')
  act(() => run!())
}
const legendText = () => root.querySelector<HTMLElement>('[data-kanban-edges-legend]')?.textContent ?? ''
const pinButtonText = (id: string) => {
  const button = pinButtonOf(id)

  expect(button, `the pin button of ${id} must be mounted in hover mode`).not.toBeNull()

  const described = (button!.getAttribute('aria-describedby') ?? '').split(' ').filter(Boolean)

  return [
    button!.getAttribute('aria-label') ?? '',
    ...described.map(refId => root.ownerDocument.getElementById(refId)?.textContent ?? '')
  ].join(' ')
}

describe('kanban board: pin shortcut is a registered action', () => {
  it('is declared as a view action bound to P, labelled in every locale', () => {
    setRuntimeI18nLocale('en')

    const action = allKeybindActions().find(a => a.id === PIN_ACTION)

    expect(action, 'the pin action must be in the shortcut catalog').toBeDefined()
    expect(action?.category, 'the pin action belongs to the view category').toBe('view')
    expect(action?.defaults, 'the default combo of the pin action is bare P').toEqual(['p'])
    expect(action?.label, 'the English label of the pin action').toBe(ENGLISH_PIN_LABEL)

    for (const locale of Object.keys(KANBAN_LOCALES)) {
      setRuntimeI18nLocale(locale)

      const label = allKeybindActions().find(a => a.id === PIN_ACTION)?.label ?? ''

      expect(label.trim(), `the pin action needs a label in locale "${locale}"`).not.toBe('')

      if (locale !== 'en') {
        expect(label, `the pin action label must be translated in locale "${locale}"`).not.toBe(ENGLISH_PIN_LABEL)
      }
    }
  })

  it('pins the hovered card when its action runs, and a second run releases the pin', async () => {
    await renderIn('hover', false)
    await hoverAndWait('t_c')

    runPinAction()
    expect(pinnedIds(), 'running the pin action on hovered C must pin it').toEqual(['t_c'])

    runPinAction()
    expect(pinnedIds(), 'a second run of the pin action must release the pin').toEqual([])
  })

  it('does nothing when no card is hovered', async () => {
    await renderIn('hover', false)

    runPinAction()

    expect(pinnedIds(), 'the pin action without a hovered card must pin nothing').toEqual([])
  })

  it('does nothing when the dependency lines are off', async () => {
    await renderIn('off', false)
    await hoverAndWait('t_c')

    runPinAction()

    expect(pinnedIds(), 'with the lines off, the pin action must pin nothing').toEqual([])
    expect(pathPairs(), 'with the lines off, no edge is drawn').toEqual([])
  })

  it('L pins nothing without the shortcut layer, and Escape still releases a pin', async () => {
    await renderIn('hover', false)
    await hoverAndWait('t_c')

    pressKey('p')
    expect(pinnedIds(), 'a raw P key with no shortcut layer must not pin the hovered card').toEqual([])

    runPinAction()
    expect(pinnedIds(), 'precondition: the pin action pins C').toEqual(['t_c'])

    pressKey('Escape')
    expect(pinnedIds(), 'Escape still releases a pin without the shortcut layer').toEqual([])
  })

  it('a rebinding moves the pin key: the new key pins and the old L key does not', async () => {
    setBinding(PIN_ACTION, ['k'])
    await renderIn('hover')
    await hoverAndWait('t_c')

    pressKey('p')
    expect(pinnedIds(), 'after rebinding to K, the old P key must not pin').toEqual([])

    pressKey('k')
    expect(pinnedIds(), 'after rebinding to K, the K key must pin the hovered card').toEqual(['t_c'])
  })

  it('the legend names the current key and Escape', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')

    expect(legendText(), 'the legend must explain that Escape releases a pin').toMatch(/\bEsc\b/)
    expect(legendText(), 'the legend must name the default pin key P').toMatch(/\bP\b/)
  })

  it('the pin button names the current key in its label and native title', async () => {
    await renderIn('hover')

    const label = pinButtonOf('t_c')!.getAttribute('aria-label') ?? ''

    expect(pinButtonOf('t_c')!.getAttribute('title'), 'the pin button must expose its action on hover').toBe(label)
    expect(pinButtonText('t_c'), 'the pin button must name the default key P').toMatch(/\bP\b/)
  })

  it('the legend and the pin button follow a rebinding to P', async () => {
    setBinding(PIN_ACTION, ['k'])
    await renderIn('hover')
    await hoverAndWait('t_c')

    expect(legendText(), 'after rebinding to K, the legend must name K').toMatch(/\bK\b/)
    expect(legendText(), 'after rebinding to K, the legend must no longer name P').not.toMatch(/\bP\b/)
    expect(pinButtonText('t_c'), 'after rebinding to K, the pin button must name K').toMatch(/\bK\b/)
  })
})

// ---- Whole-group shortcut G: a registered, rebindable action, a readable switch, a stable legend ----

const SCOPE_ACTION = 'kanban.toggleDependencyScope'
const ENGLISH_SCOPE_SHORTCUT_LABEL = 'Show or hide the whole dependency group'

const runScopeAction = () => {
  const run = contributedKeybindHandler(SCOPE_ACTION)

  expect(run, 'the whole-group action must be declared in the keybinds area').toBeTypeOf('function')
  act(() => run!())
}

const scopeAccessibleText = () => {
  const button = scopeButton()

  expect(button, 'the whole-group switch must be mounted in hover mode').not.toBeNull()

  const described = (button!.getAttribute('aria-describedby') ?? '').split(' ').filter(Boolean)

  return [
    button!.getAttribute('aria-label') ?? '',
    ...described.map(refId => root.ownerDocument.getElementById(refId)?.textContent ?? '')
  ].join(' ')
}

// A key named as a standalone letter, so that "G" inside another word does not count.
const namesKey = (text: string, key: string) => new RegExp(`(^|[^A-Za-z])${key}([^A-Za-z]|$)`).test(text)

describe('kanban board: whole-group shortcut is a registered action', () => {
  it('is declared as a view action bound to G, labelled in every locale', () => {
    setRuntimeI18nLocale('en')

    const action = allKeybindActions().find(a => a.id === SCOPE_ACTION)

    expect(action, 'the whole-group action must be in the shortcut catalog').toBeDefined()
    expect(action?.category, 'the whole-group action belongs to the view category').toBe('view')
    expect(action?.defaults, 'the default combo of the whole-group action is bare G').toEqual(['g'])
    expect(action?.label, 'the English label of the whole-group action').toBe(ENGLISH_SCOPE_SHORTCUT_LABEL)

    for (const locale of Object.keys(KANBAN_LOCALES)) {
      setRuntimeI18nLocale(locale)

      const label = allKeybindActions().find(a => a.id === SCOPE_ACTION)?.label ?? ''

      expect(label.trim(), `the whole-group action needs a label in locale "${locale}"`).not.toBe('')

      if (locale !== 'en') {
        expect(label, `the whole-group action label must be translated in locale "${locale}"`).not.toBe(
          ENGLISH_SCOPE_SHORTCUT_LABEL
        )
      }
    }
  })

  it('switches to the whole group of the hovered card at once, and a second press goes back, the pointer not moving', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')

    expect(pathPairs(), 'precondition: hovering C draws its three direct edges').toEqual(DIRECT_OF_C)

    pressKey('g')
    expect(pathPairs(), 'G with C hovered must draw the six edges of the group of C in the same frame').toEqual(ALL_SIX)

    pressKey('g')
    expect(pathPairs(), 'a second G must return to the three direct edges of C').toEqual(DIRECT_OF_C)
  })

  it('running the action draws the same switch as the key', async () => {
    await renderIn('hover', false)
    await hoverAndWait('t_c')

    runScopeAction()

    expect(pathPairs(), 'running the whole-group action with C hovered must draw the six group edges').toEqual(ALL_SIX)
  })

  it('switches the group of a pinned card that is not hovered', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    pressKey('p')
    fireEvent.mouseLeave(cardOf('t_c'))
    await nextFrame()

    expect(pathPairs(), 'precondition: pinned C with nothing hovered draws its three direct edges').toEqual(DIRECT_OF_C)

    pressKey('g')

    expect(pathPairs(), 'G with pinned C and no hover must draw the six group edges').toEqual(ALL_SIX)
    expect(pinnedIds(), 'the switch must keep the pin').toEqual(['t_c'])
  })

  it('does nothing with the dependency lines off', async () => {
    await renderIn('off')
    await hoverAndWait('t_c')

    pressKey('g')

    expect(pathPairs(), 'with the lines off, G must draw no edge').toEqual([])
    expect(scopeButton(), 'with the lines off, no whole-group switch is rendered').toBeNull()
  })

  it('does nothing when G is typed in a text field', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')

    const field = root.ownerDocument.createElement('input')

    root.append(field)

    try {
      fireEvent.keyDown(field, { key: 'g' })

      expect(pathPairs(), 'G typed in a text field must not switch the group').toEqual(DIRECT_OF_C)
    } finally {
      field.remove()
    }
  })

  it('a rebinding moves the switch: the new key switches and the old G key does nothing', async () => {
    setBinding(SCOPE_ACTION, ['h'])
    await renderIn('hover')
    await hoverAndWait('t_c')

    pressKey('g')
    expect(pathPairs(), 'after rebinding to H, the old G key must not switch the group').toEqual(DIRECT_OF_C)

    pressKey('h')
    expect(pathPairs(), 'after rebinding to H, the H key must switch to the whole group').toEqual(ALL_SIX)
  })
})

describe('kanban board: whole-group switch shows its state and its key', () => {
  it('shows its state in its visible text, not only in weight or colour, as a framed button with a native title', async () => {
    setRuntimeI18nLocale('en')
    await renderIn('hover')
    await hoverAndWait('t_c')

    const button = scopeButton()!
    const offText = button.textContent ?? ''

    expect(button.getAttribute('aria-pressed'), 'the direct scope is off: aria-pressed must be "false"').toBe('false')
    expect(
      button.getAttribute('title'),
      'the switch must explain its action and key on hover without waiting for state styling'
    ).toBe('Show or hide the whole dependency group (G)')
    expect(button.classList.contains('border'), 'the switch must carry the desktop light frame').toBe(true)
    expect(button.classList.contains('cursor-pointer'), 'the switch must read as clickable without hovering').toBe(true)
    expect(button.classList.contains('bg-(--ui-bg-elevated)'), 'the switch must have the light button fill').toBe(true)

    pressKey('g')

    const onText = scopeButton()?.textContent ?? ''

    expect(scopeButton()?.getAttribute('aria-pressed'), 'the whole group is on: aria-pressed must be "true"').toBe(
      'true'
    )
    expect(onText, 'the visible text must change with the state, so the state is readable without colour').not.toBe(
      offText
    )
    expect(offText.toLowerCase(), 'the English text of the off state must name the group').toContain('group')
    expect(onText.toLowerCase(), 'the English text of the on state must name the group').toContain('group')
  })

  it('its accessible name names the current key G', async () => {
    setRuntimeI18nLocale('en')
    await renderIn('hover')
    await hoverAndWait('t_c')

    expect(
      namesKey(scopeAccessibleText(), 'G'),
      `the accessible name must name key G, got "${scopeAccessibleText()}"`
    ).toBe(true)
  })

  it('after a rebinding to H, its accessible name names H and no longer G', async () => {
    setRuntimeI18nLocale('en')
    setBinding(SCOPE_ACTION, ['h'])
    await renderIn('hover')
    await hoverAndWait('t_c')

    const name = scopeAccessibleText()

    expect(namesKey(name, 'H'), `the accessible name must name the current key H, got "${name}"`).toBe(true)
    expect(namesKey(name, 'G'), `the accessible name must no longer name G, got "${name}"`).toBe(false)
  })

  it('the legend help line names the current key of the switch', async () => {
    setRuntimeI18nLocale('en')
    await renderIn('hover')
    await hoverAndWait('t_c')

    expect(namesKey(legendText(), 'G'), `the legend help must name key G, got "${legendText()}"`).toBe(true)
  })
})

describe('kanban board: whole-group switch keeps its place when a card is pinned', () => {
  it('the switch precedes the pin area, which sits in its own container and is always rendered', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')

    const button = scopeButton()!
    const live = root.querySelector<HTMLElement>('[data-kanban-edges-legend] [aria-live]')

    expect(
      live,
      'the pin area must be an aria-live region of the legend, rendered even with nothing pinned'
    ).not.toBeNull()
    expect(
      button.compareDocumentPosition(live!) & Node.DOCUMENT_POSITION_FOLLOWING,
      'the switch must come before the pin area in the DOM'
    ).toBeTruthy()
    expect(live!.parentElement, 'the pin area must sit in its own container, not beside the switch').not.toBe(
      button.parentElement
    )
  })

  it('pinning and releasing keeps the same switch element and the pin area', async () => {
    await renderIn('hover')
    await hoverAndWait('t_c')
    const button = scopeButton()!

    pressKey('p')

    expect(pinnedRow(), 'precondition: pinning C shows the pinned row').not.toBeNull()
    expect(scopeButton(), 'pinning must keep the same switch element in the legend').toBe(button)
    expect(
      button.compareDocumentPosition(pinnedRow()!) & Node.DOCUMENT_POSITION_FOLLOWING,
      'the pinned row must come after the switch'
    ).toBeTruthy()

    pressKey('Escape')

    expect(pinnedRow(), 'precondition: Escape releases the pin').toBeNull()
    expect(scopeButton(), 'releasing the pin must keep the same switch element in the legend').toBe(button)
    expect(
      root.querySelector('[data-kanban-edges-legend] [aria-live]'),
      'the pin area stays rendered after a release'
    ).not.toBeNull()
  })
})

describe('kanban i18n: pin and scope labels', () => {
  it('defines a non-empty label for the pin, unpin, pinned and scope keys in every exported locale', () => {
    const keys = ['dependencyPinLabel', 'dependencyUnpinLabel', 'dependencyPinnedLabel', 'dependencyScopeLabel']

    for (const [locale, messages] of Object.entries(KANBAN_LOCALES)) {
      for (const key of keys) {
        const value = (messages as Record<string, unknown>)[key]

        expect(
          typeof value === 'string' && value.trim() !== '',
          `locale "${locale}" must define a non-empty "${key}" label`
        ).toBe(true)
      }
    }
  })
})

describe('kanban i18n: cluster legend labels', () => {
  it('defines a non-empty label for each legend key in every exported locale', () => {
    const locales = Object.entries(KANBAN_LOCALES)
    const keys = [
      'dependencyLegendTitle',
      'dependencyLegendUpstream',
      'dependencyLegendDownstream',
      'dependencyLegendLateral',
      'dependencyLegendClamped',
      'dependencyLegendNotHighlighted'
    ]

    expect(locales.length, 'at least one locale must be exported').toBeGreaterThan(0)

    for (const [locale, messages] of locales) {
      for (const key of keys) {
        const value = (messages as Record<string, unknown>)[key]

        expect(
          typeof value === 'string' && value.trim() !== '',
          `locale "${locale}" must define a non-empty "${key}" label`
        ).toBe(true)
      }
    }
  })
})
