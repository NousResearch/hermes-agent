// @vitest-environment jsdom
/**
 * Contract (dashboard): the dependency cluster, the upstream/downstream
 * classification, the hover drawn on the next animation frame, the legend and its i18n keys.
 *
 * `dependencyCluster` lives inside the plugin IIFE and is not exported, so it is
 * tested through the rendered board: the observable contract is the drawn paths
 * and their `data-relation` / `data-direction` / `data-dimmed` / `data-clamped`
 * attributes. Runs the REAL `plugins/kanban/dashboard/dist/index.js`
 * through the shared harness (`kanban-dashboard-harness.ts`).
 */
import { resolve } from 'node:path'

import { act } from 'react'
import { describe, expect, it } from 'vitest'

import { LOCALE_META } from '../i18n'
import { en } from '../i18n/en'
import { installKanbanHarness } from './kanban-dashboard-harness'

const I18N_DIR = resolve(__dirname, '../i18n')

type Status = 'ready' | 'running' | 'review'

// Board builder: cards are [id, status], edges are [parent, child], in the order given.
const boardOf = (cards: [string, Status][], edges: [string, string][]) => ({
  columns: (['ready', 'running', 'review'] as Status[]).map(name => ({
    name,
    tasks: cards
      .filter(([, status]) => status === name)
      .map(([id, status]) => ({ id, title: id, status, assignee: null, tenant: null, priority: 0, created_at: 0 }))
  })),
  assignees: [],
  tenants: [],
  latest_event_id: 0,
  now: 0,
  edges: edges.map(([parent, child]) => ({ parent, child }))
})

// Cluster fixture: X→A, A→C, B→C, C→D, D→G, B→F. E is linked to nothing.
const CLUSTER_CARDS: [string, Status][] = [
  ['t_x', 'ready'],
  ['t_a', 'ready'],
  ['t_b', 'ready'],
  ['t_c', 'running'],
  ['t_d', 'review'],
  ['t_f', 'ready'],
  ['t_g', 'ready'],
  ['t_e', 'ready']
]
const CLUSTER_EDGES: [string, string][] = [
  ['t_x', 't_a'],
  ['t_a', 't_c'],
  ['t_b', 't_c'],
  ['t_c', 't_d'],
  ['t_d', 't_g'],
  ['t_b', 't_f']
]
type Rect = { left: number; top: number; right: number; bottom: number }
const CLUSTER_RECTS: Record<string, Rect> = {
  t_x: { left: 10, top: 10, right: 110, bottom: 60 },
  t_a: { left: 10, top: 80, right: 110, bottom: 130 },
  t_b: { left: 10, top: 150, right: 110, bottom: 200 },
  t_f: { left: 10, top: 220, right: 110, bottom: 270 },
  t_g: { left: 10, top: 290, right: 110, bottom: 340 },
  t_e: { left: 10, top: 360, right: 110, bottom: 410 },
  t_h: { left: 10, top: 430, right: 110, bottom: 480 },
  t_c: { left: 200, top: 10, right: 300, bottom: 60 },
  t_d: { left: 400, top: 10, right: 500, bottom: 60 }
}

const CLUSTER_PAIRS = ['t_a>t_c', 't_b>t_c', 't_b>t_f', 't_c>t_d', 't_d>t_g', 't_x>t_a']

// default scope `direct`: only the three edges that touch C are drawn when C is hovered.
const DIRECT_PAIRS = ['t_a>t_c', 't_b>t_c', 't_c>t_d']
const DIRECT_RELATIONS: Record<string, { relation: string | null; direction: string | null }> = {
  't_a>t_c': { relation: 'direct', direction: 'upstream' },
  't_b>t_c': { relation: 'direct', direction: 'upstream' },
  't_c>t_d': { relation: 'direct', direction: 'downstream' }
}
// Cards dimmed in direct scope when C is hovered: neither C, its parents (A, B) nor its child (D).
const DIRECT_DIMMED = ['t_e', 't_f', 't_g', 't_x']

const h = installKanbanHarness()

const useBoard = (cards: [string, Status][], edges: [string, string][], rects: Record<string, Rect>) => {
  h.setBoard(boardOf(cards, edges))
  h.setRects(rects)
}
const useCluster = () => useBoard(CLUSTER_CARDS, CLUSTER_EDGES, CLUSTER_RECTS)

const paths = () => [...document.querySelectorAll<SVGPathElement>('path[data-parent][data-child]')]
const pairOf = (p: SVGPathElement) => `${p.dataset.parent}>${p.dataset.child}`
const pathFor = (pair: string) => paths().find(p => pairOf(p) === pair) ?? null

// Each drawn path, with its relation and direction attributes (null when absent).
const relationsOf = () =>
  Object.fromEntries(
    paths().map(p => [
      pairOf(p),
      { relation: p.getAttribute('data-relation'), direction: p.getAttribute('data-direction') }
    ])
  )

const legend = () => document.querySelector<HTMLElement>('[data-kanban-edges-legend]')

const accessibleName = (el: HTMLElement) => {
  const label = el.getAttribute('aria-label')?.trim()
  if (label) return label
  const ids = (el.getAttribute('aria-labelledby') ?? '').split(/\s+/).filter(Boolean)
  return ids
    .map(id => document.getElementById(id)?.textContent?.trim() ?? '')
    .join(' ')
    .trim()
}

describe('kanban dashboard plugin: dependency cluster and classification', () => {
  it('hovering C, after one frame (default direct scope) classifies its three direct edges by relation and direction', async () => {
    useCluster()
    await h.renderPlugin()

    h.hover('t_c')
    h.nextFrame()

    expect(
      relationsOf(),
      'hovering C in direct scope: only its three direct edges are drawn, each with its relation and direction'
    ).toEqual(DIRECT_RELATIONS)
  })

  it('a card linked to nothing draws no edge and dims no card, even in always mode', async () => {
    useCluster()
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()

    h.hover('t_e')
    h.nextFrame()

    expect(
      relationsOf(),
      'hovering the unlinked E in always mode: no cluster, so no edge may carry a relation or direction'
    ).toEqual(Object.fromEntries(CLUSTER_PAIRS.map(p => [p, { relation: null, direction: null }])))
    expect(h.dimmedIds(), 'hovering the unlinked E: the cluster is {E}, no card may be dimmed').toEqual([])
  })

  it('a cycle P>Q, Q>P terminates and both edges form the cluster of P', async () => {
    useBoard(
      [
        ['t_p', 'ready'],
        ['t_q', 'ready']
      ],
      [
        ['t_p', 't_q'],
        ['t_q', 't_p']
      ],
      {
        t_p: { left: 10, top: 10, right: 110, bottom: 60 },
        t_q: { left: 10, top: 80, right: 110, bottom: 130 }
      }
    )
    await h.renderPlugin()

    h.hover('t_p')
    h.nextFrame()

    expect(
      paths().map(pairOf).sort(),
      'hovering P in the cycle P>Q, Q>P must draw both edges and the render must finish'
    ).toEqual(['t_p>t_q', 't_q>t_p'])
    for (const pair of ['t_p>t_q', 't_q>t_p']) {
      expect(pathFor(pair)?.getAttribute('data-relation'), `${pair} is a direct edge of P`).toBe('direct')
    }
    expect(h.dimmedIds(), 'the cycle is the whole cluster of P: no card may be dimmed').toEqual([])
  })

  it('an edge with no end in the hovered cluster carries no relation attribute', async () => {
    useBoard([...CLUSTER_CARDS, ['t_h', 'ready']], [...CLUSTER_EDGES, ['t_e', 't_h']], CLUSTER_RECTS)
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()

    h.hover('t_c')
    h.nextFrame()

    expect(pathFor('t_e>t_h'), 'always mode must still draw the out-of-cluster edge E>H').not.toBeNull()
    expect(
      pathFor('t_e>t_h')?.getAttribute('data-relation'),
      'E>H is outside the cluster of C: no data-relation'
    ).toBeNull()
    expect(
      pathFor('t_e>t_h')?.getAttribute('data-direction'),
      'E>H is outside the cluster of C: no data-direction'
    ).toBeNull()
    expect(
      pathFor('t_a>t_c')?.getAttribute('data-relation'),
      'A>C is in the cluster of C: it must carry data-relation'
    ).toBe('direct')
  })
})

describe('kanban dashboard plugin: hover on the next animation frame and rendering', () => {
  it('draws no edge before the next frame after hovering C, then exactly the three direct paths on that frame, dimming the cards outside C, A, B, D', async () => {
    useCluster()
    await h.renderPlugin()

    h.hover('t_c')
    expect(paths().map(pairOf), 'before the next frame no edge may be drawn').toEqual([])
    expect(h.dimmedIds(), 'before the next frame no card may be dimmed').toEqual([])

    h.nextFrame()
    expect(
      paths().map(pairOf).sort(),
      'on the next frame of hover, in direct scope, C has exactly three drawn edges'
    ).toEqual(DIRECT_PAIRS)
    expect(h.dimmedIds().sort(), 'direct scope: X, F, G, E are outside C, A, B, D and must be dimmed').toEqual(
      [...DIRECT_DIMMED].sort()
    )
  })

  it('hovering the unlinked E, on the next frame, draws no edge and dims no card', async () => {
    useCluster()
    await h.renderPlugin()

    h.hover('t_e')
    h.nextFrame()

    expect(paths().map(pairOf), 'E has no link: hovering it must draw no edge').toEqual([])
    expect(h.dimmedIds(), 'E has no link: hovering it must dim no card').toEqual([])
  })

  it('always mode without hover draws the six edges with no relation or direction attribute', async () => {
    useCluster()
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()
    await h.advance(50)

    expect(paths().map(pairOf).sort(), 'always mode without hover: the six cluster edges must be drawn').toEqual(
      CLUSTER_PAIRS
    )
    expect(relationsOf(), 'always mode without hover: no edge may carry data-relation or data-direction').toEqual(
      Object.fromEntries(CLUSTER_PAIRS.map(p => [p, { relation: null, direction: null }]))
    )
    expect(h.dimmedIds(), 'always mode without hover: no card may be dimmed').toEqual([])
  })

  it('always mode then hovering C (direct scope): the three direct edges carry their relation and direction, the others none, and X, F, G, E are dimmed', async () => {
    useCluster()
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()

    h.hover('t_c')
    h.nextFrame()

    expect(
      relationsOf(),
      'always mode + hover C in direct scope: only the direct edges carry a relation and direction'
    ).toEqual({
      ...DIRECT_RELATIONS,
      't_x>t_a': { relation: null, direction: null },
      't_d>t_g': { relation: null, direction: null },
      't_b>t_f': { relation: null, direction: null }
    })
    expect(h.dimmedIds().sort(), 'always mode + hover C in direct scope: X, F, G, E are outside C, A, B, D').toEqual(
      [...DIRECT_DIMMED].sort()
    )
  })

  it('always mode + hover C: an out-of-cluster edge is drawn with data-dimmed="true", cluster edges are not', async () => {
    useBoard([...CLUSTER_CARDS, ['t_h', 'ready']], [...CLUSTER_EDGES, ['t_e', 't_h']], CLUSTER_RECTS)
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()

    h.hover('t_c')
    h.nextFrame()

    expect(pathFor('t_e>t_h')?.getAttribute('data-dimmed'), 'E>H is outside the cluster of C: it must be dimmed').toBe(
      'true'
    )
    expect(
      pathFor('t_a>t_c')?.getAttribute('data-dimmed'),
      'A>C is in the cluster of C: it must not be dimmed'
    ).toBeNull()
  })

  it('an end scrolled out of view marks the edge data-clamped="to" and adds no stroke-dasharray for it', async () => {
    useBoard(CLUSTER_CARDS, CLUSTER_EDGES, {
      ...CLUSTER_RECTS,
      t_d: { left: 400, top: 2100, right: 500, bottom: 2150 }
    })
    await h.renderPlugin()

    h.hover('t_c')
    h.nextFrame()

    expect(
      pathFor('t_c>t_d')?.getAttribute('data-clamped'),
      'D is below the column bottom: C>D must be data-clamped="to"'
    ).toBe('to')
    expect(
      pathFor('t_c>t_d')?.getAttribute('stroke-dasharray'),
      'a clamped end is not dashed: C>D is direct, so it must carry no stroke-dasharray'
    ).toBeNull()
  })

  it('no edge carries data-clamped when every end is in view', async () => {
    useCluster()
    await h.renderPlugin()

    h.hover('t_c')
    h.nextFrame()

    expect(
      paths()
        .filter(p => p.hasAttribute('data-clamped'))
        .map(pairOf),
      'every end is in view: no path may carry data-clamped'
    ).toEqual([])
  })
})

const LEGEND_LABELS = [
  'Upstream: blocks the hovered card (dashed: through another card)',
  'Downstream: depends on the hovered card (dashed: through another card)',
  'Other link of the group',
  'End out of view'
]

// Each legend entry as (label, sample) so the tests can pin the labels and prove no two entries share the same stroke.
type Sample = { relation: string | null; direction: string | null; arrow: boolean; circle: boolean }

const entryLabels = (root: HTMLElement) =>
  [...root.querySelectorAll('li')].map(li => li.querySelector('span')?.textContent?.trim() ?? '')

const samples = (root: HTMLElement): Sample[] =>
  [...root.querySelectorAll('li')].map(li => {
    const stroke = li.querySelector('svg path')
    return {
      relation: stroke?.getAttribute('data-relation') ?? null,
      direction: stroke?.getAttribute('data-direction') ?? null,
      arrow: stroke?.hasAttribute('marker-end') ?? false,
      circle: li.querySelector('svg circle') !== null
    }
  })

const signatures = (xs: Sample[]) => xs.map(s => `${s.relation}|${s.direction}|${s.arrow}|${s.circle}`)

describe('kanban dashboard plugin: legend', () => {
  it('is present in hover mode', async () => {
    useCluster()
    await h.renderPlugin()

    expect(legend(), 'the edges legend must be rendered in hover mode').not.toBeNull()
  })

  it('is present in always mode', async () => {
    useCluster()
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()

    expect(legend(), 'the edges legend must be rendered in always mode').not.toBeNull()
  })

  it('is absent in off mode', async () => {
    useCluster()
    h.setConfig({ render_markdown: true, dependency_lines: 'off' })
    await h.renderPlugin()

    expect(legend(), 'the edges legend must not be rendered in off mode').toBeNull()
  })

  it('lists four non-empty entries and takes its accessible name from dependencyLegendTitle', async () => {
    useCluster()
    await h.renderPlugin()

    const el = legend()
    expect(el, 'the edges legend must be rendered in hover mode').not.toBeNull()
    const entries = [...el!.querySelectorAll('li')]
    expect(entries.length, 'the legend must have four entries').toBe(4)
    for (const entry of entries) {
      expect(entry.textContent?.trim().length ?? 0, 'every legend entry must carry non-empty text').toBeGreaterThan(0)
    }
    expect(
      accessibleName(el!),
      'the legend accessible name must be kanban.dependencyLegendTitle (en, the default locale)'
    ).toBe((en.kanban as unknown as Record<string, string>).dependencyLegendTitle)
  })

  it('hover mode: the four entries read, in order, the fixed English labels', async () => {
    useCluster()
    await h.renderPlugin()

    const labels = entryLabels(legend()!)

    expect(labels, `the four entries must read in order: ${LEGEND_LABELS.join(', ')}`).toEqual(LEGEND_LABELS)
  })

  it('always mode: the five entries read the four hover labels in order, then "Link not highlighted"', async () => {
    useCluster()
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()

    const labels = entryLabels(legend()!)

    expect(
      labels,
      `the five entries must read in order: ${[...LEGEND_LABELS, 'Link not highlighted'].join(', ')}`
    ).toEqual([...LEGEND_LABELS, 'Link not highlighted'])
  })

  it('hover and always modes never list the retired entries', async () => {
    useCluster()
    await h.renderPlugin()

    expect(
      legend()!.textContent ?? '',
      'hover mode: the retired entries must not appear anywhere in the legend'
    ).not.toMatch(/Direct link|Indirect link in the cluster|Indirect link of the group/)

    setMode('always')

    expect(
      legend()!.textContent ?? '',
      'always mode: the retired entries must not appear anywhere in the legend'
    ).not.toMatch(/Direct link|Indirect link in the cluster|Indirect link of the group/)
  })

  it('hover mode: the four samples are pairwise distinct, with their fixed relation and direction', async () => {
    useCluster()
    await h.renderPlugin()

    const [upstream, downstream, other, endOutOfView] = samples(legend()!)

    expect(upstream, 'the upstream sample must be a direct upstream stroke with an arrow').toEqual({
      relation: 'direct',
      direction: 'upstream',
      arrow: true,
      circle: false
    })
    expect(downstream, 'the downstream sample must be a direct downstream stroke with an arrow').toEqual({
      relation: 'direct',
      direction: 'downstream',
      arrow: true,
      circle: false
    })
    expect(
      other,
      'the "other link of the group" sample must be an indirect lateral stroke without a circle'
    ).toMatchObject({ relation: 'indirect', direction: 'lateral', circle: false })
    expect(endOutOfView, 'the "end out of view" sample must be a hollow circle').toEqual({
      relation: null,
      direction: null,
      arrow: false,
      circle: true
    })
    expect(new Set(signatures(samples(legend()!))).size, 'no two legend samples may look the same').toBe(4)
  })

  it('always mode: the fifth sample is a plain direct stroke, and the five samples are pairwise distinct', async () => {
    useCluster()
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()

    const all = samples(legend()!)

    expect(all.length, 'the always-mode legend must have five samples').toBe(5)
    expect(
      all[4],
      'the "link not highlighted" sample must be a plain direct stroke: arrow, no direction, no circle'
    ).toEqual({
      relation: 'direct',
      direction: null,
      arrow: true,
      circle: false
    })
    expect(new Set(signatures(all)).size, 'no two legend samples may look the same').toBe(5)
  })
})

describe('kanban dashboard plugin: legend i18n keys', () => {
  const KEYS = [
    'dependencyLegendTitle',
    'dependencyLegendUpstream',
    'dependencyLegendDownstream',
    'dependencyLegendLateral',
    'dependencyLegendClamped',
    'dependencyLegendNotHighlighted'
  ] as const

  const locales = Object.keys(LOCALE_META).map(id => `${id}.ts`)

  it('finds at least one locale file', () => {
    expect(locales.length, 'web/src/i18n must contain locale files').toBeGreaterThan(0)
  })

  for (const file of locales) {
    it(`${file} exports non-empty values for the six legend keys`, async () => {
      const mod = (await import(/* @vite-ignore */ resolve(I18N_DIR, file))) as Record<string, unknown>
      const translations = Object.values(mod).find(v => typeof v === 'object' && v !== null) as
        Record<string, unknown> | undefined
      expect(translations, `${file} must export a translations object`).toBeDefined()
      const kanban = (translations!.kanban ?? {}) as Record<string, unknown>
      for (const key of KEYS) {
        const label = kanban[key]
        expect(
          typeof label === 'string' && label.trim().length > 0,
          `${file}: kanban.${key} must be a non-empty string`
        ).toBe(true)
      }
    })
  }
})

// --- Edge scope and cluster pin. Helpers are local so each test starts from a fresh board. ---

const enKanban = en.kanban as unknown as Record<string, string>
const sorted = (xs: string[]) => [...xs].sort()
const dimmedCards = () => h.dimmedIds().sort()
const scopeButton = () => document.querySelector<HTMLButtonElement>('[data-kanban-edges-scope]')
const pinButton = (id: string) => h.cardOf(id)?.querySelector<HTMLButtonElement>('[data-kanban-edges-pin]') ?? null
const pinnedCard = () => document.querySelector<HTMLElement>('[data-pinned="true"]')
const pinnedLine = () => legend()?.querySelector<HTMLElement>('[data-kanban-edges-pinned]') ?? null
const unpinButton = () => legend()?.querySelector<HTMLButtonElement>('[data-kanban-edges-unpin]') ?? null
const modeSelect = () => document.querySelector<HTMLSelectElement>('select[data-kanban-dependency-lines]')

// Keyboard events are dispatched on `target` (the board by default) and bubble, as in a browser.
const press = (key: string, target: EventTarget = document.body): boolean => {
  let notPrevented = true
  act(() => {
    notPrevented = target.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }))
  })
  return notPrevented
}
const click = (el: Element | null, init: MouseEventInit = {}) => {
  expect(el, 'the element to click must be rendered').not.toBeNull()
  act(() => {
    el!.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, ...init }))
  })
}
// Pointer leaves the card: React turns this mouseout into onMouseLeave.
const leave = (id: string) => {
  act(() => {
    h.cardOf(id)!.dispatchEvent(new MouseEvent('mouseout', { bubbles: true }))
  })
}
const setMode = (mode: string) => {
  const select = modeSelect()!
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(select, mode)
    select.dispatchEvent(new Event('change', { bubbles: true }))
  })
}
const refresh = () => {
  const button = [...document.querySelectorAll<HTMLButtonElement>('button')].find(
    b => b.textContent?.trim() === 'Refresh'
  )
  expect(button, 'the board toolbar must expose a Refresh button').toBeDefined()
  click(button!)
}
const hoverAndWait = async (id: string) => {
  h.hover(id)
  h.nextFrame()
}

// --- Complementary checks: modifier keys, no pin button outside hover, title rather than id. ---

const pressWith = (key: string, init: KeyboardEventInit) => {
  act(() => {
    document.body.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init }))
  })
}
// Ids of the cards that render an edge pin button, sorted.
const pinnedButtonIds = () =>
  [...document.querySelectorAll<HTMLElement>('[data-kanban-edges-pin]')]
    .map(b => b.closest('[data-task-id]')?.getAttribute('data-task-id') ?? '')
    .sort()
// Cluster board where the title of `id` is `title` (the other cards keep title = id).
const boardWithTitle = (id: string, title: string) => {
  const board = boardOf(CLUSTER_CARDS, CLUSTER_EDGES)
  for (const col of board.columns) for (const task of col.tasks) if (task.id === id) task.title = title
  return board
}

// the pin button is mounted on every card whenever the mode is not off;
// its visibility is set by the stylesheet alone. Changed from the assertions, which pinned its absence:
// "no card renders [data-kanban-edges-pin]" -> "every card renders one".
// "only C renders [data-kanban-edges-pin]"  -> "every card renders one, hovering C changes nothing".
// "only C renders [data-kanban-edges-pin]"  -> "every card renders one, C pinned or not".
// "no card renders [data-kanban-edges-pin]" -> "every card renders one".
// Added: unchanged behaviour in off mode, no card renders one.
const EVERY_CARD = CLUSTER_CARDS.map(([id]) => id).sort()

describe('kanban dashboard plugin: pin button visibility', () => {
  it('hover mode, no card hovered or pinned: every card renders its edge pin button', async () => {
    useCluster()
    h.setConfig({ render_markdown: true, dependency_lines: 'hover' })
    await h.renderPlugin()

    expect(
      pinnedButtonIds(),
      'hover mode without hover or pin: every card must render [data-kanban-edges-pin]'
    ).toEqual(EVERY_CARD)
  })

  it('after hovering C, every card renders its pin button, visibility is left to the stylesheet', async () => {
    useCluster()
    await h.renderPlugin()

    await hoverAndWait('t_c')

    expect(pinnedButtonIds(), 'hovering C: every card renders [data-kanban-edges-pin]').toEqual(EVERY_CARD)
  })

  it('C pinned then hover lifted: every card still renders its pin button', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')

    leave('t_c')

    expect(pinnedButtonIds(), 'C pinned, pointer gone: every card renders [data-kanban-edges-pin]').toEqual(EVERY_CARD)
  })

  it('always mode without hover or pin: every card renders its edge pin button', async () => {
    useCluster()
    h.setConfig({ render_markdown: true, dependency_lines: 'always' })
    await h.renderPlugin()
    await h.advance(50)

    expect(
      pinnedButtonIds(),
      'always mode without hover or pin: every card must render [data-kanban-edges-pin]'
    ).toEqual(EVERY_CARD)
  })

  it('off mode: no card renders an edge pin button', async () => {
    useCluster()
    h.setConfig({ render_markdown: true, dependency_lines: 'off' })
    await h.renderPlugin()

    expect(document.querySelector('[data-task-id="t_c"]'), 'precondition: the board is rendered').not.toBeNull()
    expect(pinnedButtonIds(), 'off mode: no card may render [data-kanban-edges-pin]').toEqual([])
  })
})

describe('kanban dashboard plugin: pinned line shows the title', () => {
  it('after pinning C whose title is "Carte C", the pinned line names "Carte C" and not the id t_c', async () => {
    h.setBoard(boardWithTitle('t_c', 'Carte C'))
    h.setRects(CLUSTER_RECTS)
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')
    leave('t_c')

    expect(pinnedLine(), 'C pinned: the legend must hold the pinned line').not.toBeNull()
    const line = pinnedLine()!.textContent ?? ''
    expect(line, 'the pinned line must show the card title "Carte C"').toContain('Carte C')
    expect(line, 'the pinned line must not show the card id t_c').not.toContain('t_c')
  })
})

describe('kanban dashboard plugin: pin shortcut ignores modifiers', () => {
  it.each(['ctrlKey', 'metaKey', 'altKey'] as const)(
    'hovering C then p with %s held pins nothing, and a plain p still pins C afterwards',
    async modifier => {
      useCluster()
      await h.renderPlugin()
      await hoverAndWait('t_c')

      pressWith('p', { [modifier]: true })

      expect(document.querySelector('[data-pinned]'), `p with ${modifier} must not pin any card`).toBeNull()
      expect(pinnedLine(), `p with ${modifier} must not add a pinned line`).toBeNull()
      press('p')
      expect(pinnedCard()?.getAttribute('data-task-id'), 'guard check: a plain p still pins the hovered C').toBe('t_c')
    }
  )
})

describe('kanban dashboard plugin: edge scope', () => {
  it('at the default scope, hovering C draws exactly its three direct edges and dims X, F, G, E, not C, A, B or its child D', async () => {
    useCluster()
    await h.renderPlugin()

    await hoverAndWait('t_c')

    expect(h.pathPairs(), 'default scope: exactly the three edges A>C, B>C, C>D are drawn').toEqual(DIRECT_PAIRS)
    expect(
      paths().some(p => p.getAttribute('data-direction') === 'lateral'),
      'default scope: no lateral edge may be drawn'
    ).toBe(false)
    expect(dimmedCards(), 'default scope: X, F, G, E are outside C and its direct neighbours').toEqual(
      sorted(DIRECT_DIMMED)
    )
  })

  it('the legend holds a scope toggle, unpressed by default; a click draws the six cluster edges in the same frame, with no new measure', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')

    expect(scopeButton(), 'hover mode: the legend must hold the scope toggle').not.toBeNull()
    expect(scopeButton()!.getAttribute('aria-pressed'), 'the default scope is direct: the toggle is not pressed').toBe(
      'false'
    )
    expect(accessibleName(scopeButton()!), 'the toggle accessible name is kanban.dependencyScopeLabel').toBe(
      enKanban.dependencyScopeLabel
    )

    const measuresBefore = h.rectCalls.mock.calls.length
    click(scopeButton()!)

    expect(scopeButton()!.getAttribute('aria-pressed'), 'after one click the cluster scope is pressed').toBe('true')
    expect(h.pathPairs(), 'cluster scope with C hovered: the six cluster edges are drawn in the same frame').toEqual(
      sorted(CLUSTER_PAIRS)
    )
    expect(dimmedCards(), 'cluster scope with C hovered: E is the only card outside the cluster').toEqual(['t_e'])
    expect(
      h.rectCalls.mock.calls.length - measuresBefore,
      'changing the scope must not call getBoundingClientRect again'
    ).toBe(0)
  })

  it('a second click returns to the direct scope, three edges again', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')

    click(scopeButton()!)
    click(scopeButton()!)

    expect(scopeButton()!.getAttribute('aria-pressed'), 'after two clicks the toggle is back to direct').toBe('false')
    expect(h.pathPairs(), 'back to direct scope: three direct edges').toEqual(DIRECT_PAIRS)
  })

  it('switching the mode to off removes the scope toggle', async () => {
    useCluster()
    await h.renderPlugin()
    expect(scopeButton(), 'precondition: hover mode renders the scope toggle').not.toBeNull()

    setMode('off')

    expect(scopeButton(), 'off mode: the scope toggle must not be rendered').toBeNull()
  })

  it('cluster scope, hovering the unlinked E, draws no edge and dims no card', async () => {
    useCluster()
    await h.renderPlugin()
    click(scopeButton()!)

    await hoverAndWait('t_e')

    expect(h.pathPairs(), 'E has no link: cluster scope must draw no edge for it').toEqual([])
    expect(dimmedCards(), 'E has no link: no card may be dimmed').toEqual([])
  })

  it('the scope is not persisted: after a remount it is back to direct', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    click(scopeButton()!)

    h.unmountPlugin()
    await h.renderPlugin()
    await hoverAndWait('t_c')

    expect(scopeButton()!.getAttribute('aria-pressed'), 'a fresh mount starts in direct scope').toBe('false')
    expect(h.pathPairs(), 'a fresh mount hovering C draws the three direct edges').toEqual(DIRECT_PAIRS)
  })
})

describe('kanban dashboard plugin: cluster pin', () => {
  it('hovering C, press p, then leave C: C stays pinned in direct scope, its direct neighbours are kept, C carries data-pinned', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')

    leave('t_c')

    expect(h.pathPairs(), 'pinned C: its three direct edges stay after the pointer leaves').toEqual(DIRECT_PAIRS)
    expect(dimmedCards(), 'pinned C: X, F, G, E are dimmed, C, A, B and D are not').toEqual(sorted(DIRECT_DIMMED))
    expect(h.cardOf('t_c')?.getAttribute('data-pinned'), 'the pinned card carries data-pinned="true"').toBe('true')
  })

  it('an uppercase P pins the hovered card the same way', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')

    press('P')
    leave('t_c')

    expect(h.pathPairs(), 'uppercase P: C is pinned, its three direct edges stay').toEqual(DIRECT_PAIRS)
    expect(h.cardOf('t_c')?.getAttribute('data-pinned'), 'uppercase P: C carries data-pinned="true"').toBe('true')
  })

  it('l no longer pins: hovering C and pressing l leaves no pin, and no edge once the pointer is gone', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')

    press('l')
    leave('t_c')

    expect(pinnedCard(), 'l is not a pin key: no card may carry data-pinned').toBeNull()
    expect(h.pathPairs(), 'l did not pin C: with the pointer gone no edge may be drawn').toEqual([])
  })

  it('P on the already pinned C releases the pin: no edge, no dimmed card, no data-pinned left', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')
    expect(h.cardOf('t_c')?.getAttribute('data-pinned'), 'precondition: P pins C').toBe('true')

    press('p')
    leave('t_c')

    expect(h.pathPairs(), 'released pin with the pointer gone: no edge may be drawn').toEqual([])
    expect(dimmedCards(), 'released pin with the pointer gone: no card may be dimmed').toEqual([])
    expect(pinnedCard(), 'released pin: no card may carry data-pinned').toBeNull()
  })

  it('P on A while C is pinned moves the pin to A: A carries data-pinned, C does not, A’s direct edges are drawn', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')
    leave('t_c')
    await hoverAndWait('t_a')

    press('p')
    leave('t_a')

    expect(h.pathPairs(), 'pin moved to A: A’s direct edges X>A and A>C are drawn').toEqual(['t_a>t_c', 't_x>t_a'])
    expect(h.cardOf('t_a')?.getAttribute('data-pinned'), 'the pin moved: A carries data-pinned="true"').toBe('true')
    expect(h.cardOf('t_c')?.hasAttribute('data-pinned'), 'the pin moved away from C').toBe(false)
  })

  it('with C pinned, hovering F for one animation frame changes neither the edges nor the dimmed cards', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')
    leave('t_c')

    h.hover('t_f')
    h.nextFrame()

    expect(h.pathPairs(), 'a hover on F while C is pinned must not change the drawn edges').toEqual(DIRECT_PAIRS)
    expect(dimmedCards(), 'a hover on F while C is pinned must not change the dimmed cards').toEqual(
      sorted(DIRECT_DIMMED)
    )
  })

  it('Escape with a pin releases the pin and nothing else: the selection of C is kept', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')
    click(h.cardOf('t_c')!, { ctrlKey: true })
    leave('t_c')

    press('Escape', h.cardOf('t_c')!)

    expect(pinnedCard(), 'Escape with a pin: the pin is released').toBeNull()
    expect(h.pathPairs(), 'Escape released the pin and the pointer is gone: no edge may be drawn').toEqual([])
    expect(
      h.cardOf('t_c')!.classList.contains('hermes-kanban-card--selected'),
      'Escape with a pin must keep the selection'
    ).toBe(true)
  })

  it('without a pin, Escape on a selected card still clears its selection', async () => {
    useCluster()
    await h.renderPlugin()
    click(h.cardOf('t_c')!, { ctrlKey: true })
    expect(h.cardOf('t_c')!.classList.contains('hermes-kanban-card--selected'), 'precondition: C is selected').toBe(
      true
    )

    press('Escape', h.cardOf('t_c')!)

    expect(
      h.cardOf('t_c')!.classList.contains('hermes-kanban-card--selected'),
      'without a pin, Escape clears the selection as before'
    ).toBe(false)
  })

  it('p typed in a text input neither pins a card nor is intercepted', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')
    expect(pinnedCard()?.getAttribute('data-task-id'), 'precondition: on the board, P pins the hovered C').toBe('t_c')
    press('p')
    const input = document.createElement('input')
    document.body.appendChild(input)
    try {
      input.focus()

      const notPrevented = press('p', input)

      expect(pinnedCard(), 'p in a text input must not pin a card').toBeNull()
      expect(notPrevented, 'p in a text input must not be prevented').toBe(true)
    } finally {
      input.remove()
    }
  })

  it('with a dialog open, P neither pins nor moves the pin', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')
    leave('t_c')
    expect(pinnedCard()?.getAttribute('data-task-id'), 'precondition: P pins C').toBe('t_c')
    const dialog = document.createElement('div')
    dialog.setAttribute('role', 'dialog')
    document.body.appendChild(dialog)
    try {
      await hoverAndWait('t_a')

      press('P')

      expect(
        pinnedCard()?.getAttribute('data-task-id'),
        'with a dialog open, P must not move the pin to the hovered A'
      ).toBe('t_c')
    } finally {
      dialog.remove()
    }
  })

  it('hovering C shows the pin button, unpressed; a click pins C without opening the detail; the button stays on the pinned card', async () => {
    useCluster()
    await h.renderPlugin()
    h.hover('t_c')
    expect(pinButton('t_c'), 'hovering C must show the pin button').not.toBeNull()
    expect(pinButton('t_c')!.getAttribute('aria-pressed'), 'the pin button starts unpressed').toBe('false')

    click(pinButton('t_c')!)

    expect(pinButton('t_c')!.getAttribute('aria-pressed'), 'after the click the pin button is pressed').toBe('true')
    expect(h.cardOf('t_c')!.getAttribute('data-pinned'), 'the click pins C').toBe('true')
    expect(document.querySelector('.hermes-kanban-drawer'), 'the pin click must not open the task detail').toBeNull()
    leave('t_c')
    expect(
      pinButton('t_c')?.getAttribute('aria-pressed'),
      'the pin button stays on the pinned card after the pointer leaves'
    ).toBe('true')
  })

  it('with C pinned, the legend lists it with an unpin button; unpin releases; without a pin the line is absent', async () => {
    useCluster()
    await h.renderPlugin()
    expect(pinnedLine(), 'no pin: the pinned line must be absent from the legend').toBeNull()
    await hoverAndWait('t_c')
    press('p')
    leave('t_c')

    expect(pinnedLine(), 'C pinned: the legend must hold the pinned line').not.toBeNull()
    expect(pinnedLine()!.textContent ?? '', 'the pinned line names C').toContain('t_c')

    click(unpinButton()!)

    expect(pinnedLine(), 'unpin: the pinned line is removed').toBeNull()
    expect(pinnedCard(), 'unpin: no card keeps data-pinned').toBeNull()
    expect(h.pathPairs(), 'unpin with the pointer gone: no edge may be drawn').toEqual([])
  })

  it('switching the mode to off lifts the pin', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')
    leave('t_c')
    expect(pinnedCard()?.getAttribute('data-task-id'), 'precondition: P pins C').toBe('t_c')

    setMode('off')
    setMode('hover')

    expect(pinnedCard(), 'the mode off lifted the pin, and back in hover nothing is pinned').toBeNull()
    expect(h.pathPairs(), 'after the mode round-trip no edge may be drawn').toEqual([])
  })

  it('with C pinned, reloading the board without C lifts the pin and keeps the board', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')
    leave('t_c')
    expect(pinnedCard()?.getAttribute('data-task-id'), 'precondition: P pins C').toBe('t_c')

    h.setBoard(
      boardOf(
        CLUSTER_CARDS.filter(([id]) => id !== 't_c'),
        CLUSTER_EDGES.filter(([parent, child]) => parent !== 't_c' && child !== 't_c')
      )
    )
    refresh()
    await h.advance(0)

    expect(pinnedCard(), 'C left the board: the pin is lifted').toBeNull()
    expect(pinnedLine(), 'C left the board: the pinned line is gone').toBeNull()
    expect(h.cardOf('t_a'), 'the board itself still renders after the reload').not.toBeNull()
  })

  it('with C pinned in direct scope, the scope toggle draws the six cluster edges and keeps the pin with no new hover', async () => {
    useCluster()
    await h.renderPlugin()
    await hoverAndWait('t_c')
    press('p')
    leave('t_c')

    click(scopeButton()!)

    expect(h.pathPairs(), 'pinned C in cluster scope: the six cluster edges are drawn').toEqual(sorted(CLUSTER_PAIRS))
    expect(h.cardOf('t_c')?.getAttribute('data-pinned'), 'the scope change keeps the pin without a new hover').toBe(
      'true'
    )
  })
})

describe('kanban dashboard plugin: pin and scope i18n keys', () => {
  const KEYS = ['dependencyPinLabel', 'dependencyUnpinLabel', 'dependencyPinnedLabel', 'dependencyScopeLabel'] as const

  const locales = Object.keys(LOCALE_META).map(id => `${id}.ts`)

  it('finds at least one locale file', () => {
    expect(locales.length, 'web/src/i18n must contain locale files').toBeGreaterThan(0)
  })

  for (const file of locales) {
    it(`${file} exports non-empty values for the four pin and scope keys`, async () => {
      const mod = (await import(/* @vite-ignore */ resolve(I18N_DIR, file))) as Record<string, unknown>
      const translations = Object.values(mod).find(v => typeof v === 'object' && v !== null) as
        Record<string, unknown> | undefined
      expect(translations, `${file} must export a translations object`).toBeDefined()
      const kanban = (translations!.kanban ?? {}) as Record<string, unknown>
      for (const key of KEYS) {
        const label = kanban[key]
        expect(
          typeof label === 'string' && label.trim().length > 0,
          `${file}: kanban.${key} must be a non-empty string`
        ).toBe(true)
      }
    })
  }
})
