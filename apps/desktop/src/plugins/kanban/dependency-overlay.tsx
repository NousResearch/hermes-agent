/**
 * Hover dependency edges for the board: the hover state (outside the page), the
 * measurement of the drawn group, and the SVG layer that draws it inside the scrolling lane
 * band, plus the legend of its marks, its scope switch and its pinned group.
 */
import { atom, Tip, useKeybindHint, useValue } from '@hermes/plugin-sdk'
import { Fragment, type ReactNode, type RefObject, useEffect, useMemo, useState, useSyncExternalStore } from 'react'

import { $dependencyLines, type DependencyLinesMode } from './api'
import {
  classifyClusterEdge,
  type DependencyCluster,
  dependencyCluster,
  type EdgeDirection,
  type EdgeRelation
} from './dependency-cluster'
import {
  buildEdgeIndex,
  type EdgeCardBox,
  type EdgeIndex,
  type EdgePath,
  type EdgeScope,
  layoutDependencyEdges
} from './dependency-edges'
import type { KanbanText } from './i18n'
import type { KanbanBoard, KanbanEdge } from './types'

/** A drawn edge, classified against the shown group; `null` where no hover classifies it. */
export interface DrawnEdge extends EdgePath {
  relation: EdgeRelation | null
  direction: EdgeDirection | null
  dimmed: boolean
}

export interface DependencyLayout {
  paths: DrawnEdge[]
  width: number
  height: number
}

/** Measured rects of the cards of a group, in the lane content's coordinates. */
interface CardGeometry {
  cards: Map<string, EdgeCardBox>
  width: number
  height: number
}

/** What the last frame applied: the group it measured and drew. */
interface Applied {
  shown: string | null
  geometry: CardGeometry | null
}

const EMPTY_LAYOUT: DependencyLayout = { paths: [], width: 0, height: 0 }
const NOTHING: Applied = { shown: null, geometry: null }
const NO_CARDS: ReadonlyMap<string, HTMLElement> = new Map()
const NO_EDGES: readonly KanbanEdge[] = []

const edgeKey = (edge: { parent: string; child: string }) => `${edge.parent}>${edge.child}`

/**
 * The hover state of the board, outside the page. The page never re-renders on a hover or a
 * pin: only the layer, the legend, and the card whose own state flips subscribe to it.
 */
export function createDependencyHover() {
  const hovered = atom<string | null>(null)
  const dragging = atom(false)
  const pinned = atom<string | null>(null)
  const scope = atom<EdgeScope>('direct')

  return {
    hovered,
    dragging,
    pinned,
    scope,
    enter: (id: string) => {
      if (!dragging.get()) {
        hovered.set(id)
      }
    },
    leave: () => hovered.set(null),
    dragStart: () => {
      dragging.set(true)
      hovered.set(null)
    },
    dragEnd: () => dragging.set(false),
    togglePin: (id: string) => pinned.set(pinned.get() === id ? null : id),
    toggleScope: () => scope.set(scope.get() === 'direct' ? 'cluster' : 'direct')
  }
}

export type DependencyHover = ReturnType<typeof createDependencyHover>

/** The rebindable whole-group action's id, declared in the keyboard registry (plugin.tsx). */
export const DEPENDENCY_SCOPE_ACTION = 'kanban.toggleDependencyScope'

/** The rebindable pin action's id, declared in the keyboard registry (plugin.tsx). */
export const DEPENDENCY_PIN_ACTION = 'kanban.toggleDependencyPin'

// The action runs outside React: it reaches the hover of the mounted board through this.
let mountedHover: DependencyHover | null = null

/** Pins or releases the hovered card; nothing with the lines off, a dialog open or no card hovered. */
export function togglePinOfHovered() {
  const id = mountedHover?.hovered.get()

  if (mountedHover && id && $dependencyLines.get() !== 'off' && !document.querySelector('[role="dialog"]')) {
    mountedHover.togglePin(id)
  }
}

/** Shows or hides the whole group of the hovered or pinned card; nothing with the lines off or a dialog open. */
export function toggleScopeOfHovered() {
  if (mountedHover && $dependencyLines.get() !== 'off' && !document.querySelector('[role="dialog"]')) {
    mountedHover.toggleScope()
  }
}

// A card's own flag, read from one store: the card re-renders only when its flag flips.
const useAtomIs = (store: DependencyHover['hovered'], id: string) =>
  useSyncExternalStore(
    listener => store.listen(listener),
    () => store.get() === id
  )

export const useHoveredIs = (hover: DependencyHover, id: string) => useAtomIs(hover.hovered, id)
export const usePinnedIs = (hover: DependencyHover, id: string) => useAtomIs(hover.pinned, id)

/**
 * Cards to measure for the group. `always` measures every edge's ends and `hover` the whole group of
 * the shown card, so a scope switch reuses the measure.
 */
function measuredIds(
  mode: DependencyLinesMode,
  links: readonly KanbanEdge[],
  index: EdgeIndex,
  shown: string | null,
  dragging: boolean
): Set<string> | null {
  if (mode === 'off' || dragging) {
    return null
  }

  if (mode === 'always') {
    return new Set(links.flatMap(edge => [edge.parent, edge.child]))
  }

  return shown ? dependencyCluster(links, shown, index).members : null
}

/** `direct` keeps the edges that touch `id`; `cluster` every edge whose two ends lie in its group. */
function scopedEdges(
  links: readonly KanbanEdge[],
  id: string,
  cluster: DependencyCluster,
  scope: EdgeScope
): readonly KanbanEdge[] {
  return scope === 'cluster'
    ? links.filter(edge => cluster.members.has(edge.parent) && cluster.members.has(edge.child))
    : links.filter(edge => edge.parent === id || edge.child === id)
}

/** Cards lit for `id` in `scope`: its group, or itself with its direct relatives. */
function litCards(
  links: readonly KanbanEdge[],
  id: string,
  cluster: DependencyCluster,
  scope: EdgeScope
): ReadonlySet<string> {
  if (scope === 'cluster') {
    return cluster.members
  }

  return new Set([id, ...scopedEdges(links, id, cluster, 'direct').flatMap(edge => [edge.parent, edge.child])])
}

/** The cards outside the lit group of `shown`: the ones the layer dims. */
function dimmedOf(
  shown: string,
  links: readonly KanbanEdge[],
  index: EdgeIndex,
  scope: EdgeScope,
  elements: ReadonlyMap<string, HTMLElement>
): Set<string> {
  const lit = litCards(links, shown, dependencyCluster(links, shown, index), scope)

  return new Set([...elements.keys()].filter(id => !lit.has(id)))
}

/** Rects of the measured cards, converted to the lane content's coordinates. */
function measureCards(
  lane: HTMLElement,
  elements: ReadonlyMap<string, HTMLElement>,
  involved: ReadonlySet<string>
): CardGeometry {
  const origin = lane.getBoundingClientRect()
  const columns = Array.from(lane.children)

  const toContent = (rect: DOMRect) => ({
    left: rect.left - origin.left + lane.scrollLeft,
    top: rect.top - origin.top + lane.scrollTop,
    right: rect.right - origin.left + lane.scrollLeft,
    bottom: rect.bottom - origin.top + lane.scrollTop
  })

  const cards = new Map<string, EdgeCardBox>()

  for (const id of involved) {
    const el = elements.get(id)

    if (!el) {
      continue
    }

    const body = el.closest<HTMLElement>('.overflow-y-auto') ?? lane
    const clip = toContent(body.getBoundingClientRect())

    cards.set(id, {
      rect: toContent(el.getBoundingClientRect()),
      column: columns.findIndex(col => col.contains(el)),
      clip: { top: clip.top, bottom: clip.bottom }
    })
  }

  return { cards, width: lane.scrollWidth, height: lane.scrollHeight }
}

/** An edge outside the shown group is dimmed; inside it, only a scoped edge is classified. */
function drawnEdge(
  path: EdgePath,
  shown: string | null,
  cluster: DependencyCluster | null,
  scoped: boolean
): DrawnEdge {
  if (!shown || !cluster) {
    return { ...path, relation: null, direction: null, dimmed: false }
  }

  if (!cluster.members.has(path.parent) || !cluster.members.has(path.child)) {
    return { ...path, relation: null, direction: null, dimmed: true }
  }

  if (!scoped) {
    return { ...path, relation: null, direction: null, dimmed: false }
  }

  return { ...path, ...classifyClusterEdge(path, shown, cluster), dimmed: false }
}

/** Pure: paths from the measured geometry, no DOM read, so a scope switch costs no measure. */
function layoutOf(
  geometry: CardGeometry,
  links: readonly KanbanEdge[],
  shown: string | null,
  cluster: DependencyCluster | null,
  scope: EdgeScope,
  mode: DependencyLinesMode
): DependencyLayout {
  const scoped = shown && cluster ? scopedEdges(links, shown, cluster, scope) : NO_EDGES
  const scopedKeys = new Set(scoped.map(edgeKey))
  const drawn = mode === 'always' ? links : scoped

  const paths = layoutDependencyEdges(drawn, geometry.cards).map(path =>
    drawnEdge(path, shown, cluster, scopedKeys.has(edgeKey(path)))
  )

  return { paths, width: geometry.width, height: geometry.height }
}

// Keys the pin shortcut must leave alone: modified keys, a text field, a dialog open.
function pinKeysBlocked(event: KeyboardEvent): boolean {
  if (event.ctrlKey || event.metaKey || event.altKey) {
    return true
  }

  const target = event.target

  if (
    target instanceof Element &&
    target.closest('input, textarea, select, [contenteditable]:not([contenteditable="false"])')
  ) {
    return true
  }

  return document.querySelector('[role="dialog"]') !== null
}

/**
 * The layer's group is the pinned card's, else a hovered card's when it has edges. The pin key
 * runs `togglePinOfHovered`; `Escape` releases a pin and stops there. A hover is applied on the next
 * animation frame, with the last state only.
 */
export function DependencyEdgesLayer({
  edges,
  hover,
  laneRef,
  rendered
}: {
  edges: readonly KanbanEdge[] | undefined
  hover: DependencyHover
  laneRef: RefObject<HTMLDivElement | null>
  // Changes when the rendered cards change (data, filter, lane collapse): re-index and re-measure.
  rendered: unknown
}) {
  const mode = useValue($dependencyLines)
  const scope = useValue(hover.scope)
  const hovered = useValue(hover.hovered)
  const pinned = useValue(hover.pinned)
  const dragging = useValue(hover.dragging)
  const links = edges ?? NO_EDGES
  // Built once per version of `edges`, not once per hover.
  const index = useMemo(() => buildEdgeIndex(links), [links])
  const [applied, setApplied] = useState<Applied>(NOTHING)
  // The card elements by id, read when the rendered cards change, never during a hover.
  const [cards, setCards] = useState<ReadonlyMap<string, HTMLElement>>(NO_CARDS)

  const linked = hovered !== null && dependencyCluster(links, hovered, index).members.size > 1
  const shown = mode === 'off' || dragging ? null : (pinned ?? (linked ? hovered : null))

  const involved = useMemo(
    () => measuredIds(mode, links, index, shown, dragging),
    [dragging, index, links, mode, shown]
  )

  // A passive effect: the band's ref is set only once its children's effects have run.
  useEffect(() => {
    const lane = laneRef.current
    const found = lane ? Array.from(lane.querySelectorAll<HTMLElement>('[data-task-id]')) : []

    setCards(new Map(found.map((el): [string, HTMLElement] => [el.dataset.taskId ?? '', el])))
  }, [laneRef, rendered])

  // A group that shows waits for one frame, which applies the last request. A group that goes
  // (a leave, a drag, the mode off), the cards and the mount apply at once.
  useEffect(() => {
    const lane = laneRef.current

    if (!lane) {
      return undefined
    }

    let frame = 0

    const apply = () => {
      frame = 0
      setApplied({ shown, geometry: involved ? measureCards(lane, cards, involved) : null })
    }

    const schedule = () => {
      if (!frame) {
        frame = requestAnimationFrame(apply)
      }
    }

    if (shown === null) {
      apply()
    } else {
      schedule()
    }

    if (!involved) {
      return () => cancelAnimationFrame(frame)
    }

    lane.addEventListener('scroll', schedule, { capture: true, passive: true })
    const observer = new ResizeObserver(schedule)
    observer.observe(lane)

    return () => {
      cancelAnimationFrame(frame)
      lane.removeEventListener('scroll', schedule, { capture: true })
      observer.disconnect()
    }
  }, [cards, involved, laneRef, rendered, shown])

  // The dimming follows the drawn group; a leave clears it at once, the drawn edges at the frame.
  // Only the cards whose dimming differs are written.
  useEffect(() => {
    const next = shown && applied.shown ? dimmedOf(applied.shown, links, index, scope, cards) : new Set<string>()

    for (const [id, el] of cards) {
      if (next.has(id) !== el.hasAttribute('data-dimmed')) {
        if (next.has(id)) {
          el.setAttribute('data-dimmed', 'true')
        } else {
          el.removeAttribute('data-dimmed')
        }
      }
    }
  }, [applied, cards, index, links, scope, shown])

  const cluster = useMemo(
    () => (applied.shown ? dependencyCluster(links, applied.shown, index) : null),
    [applied.shown, index, links]
  )

  const layout = useMemo(
    () =>
      applied.geometry && mode !== 'off' && !dragging
        ? layoutOf(applied.geometry, links, applied.shown, cluster, scope, mode)
        : EMPTY_LAYOUT,
    [applied, cluster, dragging, links, mode, scope]
  )

  useEffect(() => {
    mountedHover = hover

    return () => {
      if (mountedHover === hover) {
        mountedHover = null
      }
    }
  }, [hover])

  useEffect(() => {
    if (mode === 'off') {
      return undefined
    }

    // Escape stays fixed here; the pin key is the registered action (togglePinOfHovered).
    const onKeyDown = (event: KeyboardEvent) => {
      if (pinKeysBlocked(event)) {
        return
      }

      if (event.key.toLowerCase() === 'escape' && hover.pinned.get()) {
        event.stopPropagation()
        hover.pinned.set(null)
      }
    }

    document.addEventListener('keydown', onKeyDown, true)

    return () => document.removeEventListener('keydown', onKeyDown, true)
  }, [hover, mode])

  // Mounted with an empty layer while the mode is on, so a hover never inserts or removes it.
  return mode === 'off' ? null : <DependencyEdgesSvg layout={layout} />
}

// One tone per arrow marker and per stroke: a CSS variable each (kanban.css). Lateral shares neutral.
const TONES = ['upstream', 'downstream', 'neutral'] as const
type Tone = (typeof TONES)[number]

const toneOf = (direction: EdgeDirection | null): Tone =>
  direction === 'upstream' || direction === 'downstream' ? direction : 'neutral'

/** Which end lies outside the lane's visible band: read by the layer and by its tests. */
const clampedOf = ({ fromClamped, toClamped }: EdgePath) =>
  fromClamped && toClamped ? 'both' : fromClamped ? 'from' : toClamped ? 'to' : undefined

/** The layer of edges. Sits inside the lane band; invisible to pointer and to assistive tech. */
function DependencyEdgesSvg({ layout }: { layout: DependencyLayout }) {
  return (
    <svg
      aria-hidden="true"
      className="pointer-events-none absolute top-0 left-0 overflow-visible"
      data-kanban-edges=""
      height={layout.height}
      width={layout.width}
    >
      <defs>
        {TONES.map(tone => (
          <marker
            id={`kanban-edge-arrow-${tone}`}
            key={tone}
            markerHeight="7"
            markerWidth="7"
            orient="auto"
            refX="6"
            refY="3.5"
            viewBox="0 0 7 7"
          >
            <path d="M0,0 L7,3.5 L0,7 z" style={{ fill: `var(--kanban-edge-${tone})` }} />
          </marker>
        ))}
      </defs>
      {layout.paths.map(path => {
        const tone = toneOf(path.direction)

        // The dash marks an indirect link; an out-of-view end is a hollow circle, never a dash.
        return (
          <Fragment key={`${path.parent}>${path.child}`}>
            <path
              className="kanban-edge"
              d={path.d}
              data-child={path.child}
              data-clamped={clampedOf(path)}
              data-dimmed={path.dimmed ? 'true' : undefined}
              data-direction={path.direction ?? undefined}
              data-parent={path.parent}
              data-relation={path.relation ?? undefined}
              fill="none"
              markerEnd={`url(#kanban-edge-arrow-${tone})`}
              strokeDasharray={path.relation === 'indirect' ? '4 3' : undefined}
              strokeWidth={1.5}
              style={{ stroke: `var(--kanban-edge-${tone})` }}
            />
            {path.fromClamped && (
              <circle
                cx={path.from.x}
                cy={path.from.y}
                fill="none"
                r={3}
                strokeWidth={1.5}
                style={{ stroke: `var(--kanban-edge-${tone})` }}
              />
            )}
            {path.toClamped && (
              <circle
                cx={path.to.x}
                cy={path.to.y}
                fill="none"
                r={3}
                strokeWidth={1.5}
                style={{ stroke: `var(--kanban-edge-${tone})` }}
              />
            )}
          </Fragment>
        )
      })}
    </svg>
  )
}

const sample = (children: ReactNode) => (
  <svg aria-hidden="true" className="shrink-0" height="10" viewBox="0 0 22 10" width="22">
    {children}
  </svg>
)

const LINE = { x1: 1, x2: 19, y1: 5, y2: 5, strokeWidth: 1.5 }
const ARROW = 'M15,2 L20,5 L15,8 z'
const NEUTRAL = { stroke: 'var(--kanban-edge-neutral)' }

/**
 * Compact legend of the four marks, the scope switch and the pinned group's row (in a
 * polite live region). In `always` mode a fifth entry names the neutral solid link.
 * The samples are decorative; the text is the label.
 */
export function DependencyLegend({
  board,
  hover,
  k
}: {
  board: KanbanBoard | undefined
  hover: DependencyHover
  k: KanbanText
}) {
  const mode = useValue($dependencyLines)
  const scope = useValue(hover.scope)
  const pinnedId = useValue(hover.pinned)
  const pinKey = useKeybindHint(DEPENDENCY_PIN_ACTION)
  const scopeKey = useKeybindHint(DEPENDENCY_SCOPE_ACTION)

  if (mode === 'off') {
    return null
  }

  const scopeText = `${k.dependencyScopeLabel}: ${scope === 'cluster' ? k.dependencyScopeOn : k.dependencyScopeOff}`

  const pinnedTask = board?.columns.flatMap(col => col.tasks).find(task => task.id === pinnedId)
  const pinnedTitle = pinnedTask ? pinnedTask.title || pinnedTask.id : null

  const entries = [
    {
      label: k.dependencyLegendUpstream,
      icon: sample(
        <>
          <line {...LINE} style={{ stroke: 'var(--kanban-edge-upstream)' }} />
          <path d={ARROW} style={{ fill: 'var(--kanban-edge-upstream)' }} />
        </>
      )
    },
    {
      label: k.dependencyLegendDownstream,
      icon: sample(
        <>
          <line {...LINE} style={{ stroke: 'var(--kanban-edge-downstream)' }} />
          <path d={ARROW} style={{ fill: 'var(--kanban-edge-downstream)' }} />
        </>
      )
    },
    { label: k.dependencyLegendLateral, icon: sample(<line {...LINE} strokeDasharray="4 3" style={NEUTRAL} />) },
    {
      label: k.dependencyLegendClamped,
      icon: sample(
        <>
          <line {...LINE} style={NEUTRAL} x2={14} />
          <circle cx={18} cy={5} fill="none" r={3} strokeWidth={1.5} style={NEUTRAL} />
        </>
      )
    }
  ]
  if (mode === 'always') {
    entries.push({
      label: k.dependencyLegendNotHighlighted,
      icon: sample(<line {...LINE} style={NEUTRAL} />)
    })
  }

  return (
    <div
      aria-label={k.dependencyLegendTitle}
      className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[0.6875rem] text-(--ui-text-tertiary)"
      data-kanban-edges-legend=""
      role="group"
    >
      <ul className="flex flex-wrap items-center gap-x-3 gap-y-1">
        {entries.map(({ label, icon }) => (
          <li className="flex items-center gap-1.5" key={label}>
            {icon}
            <span>{label}</span>
          </li>
        ))}
      </ul>
      <div className="inline-flex flex-wrap items-center gap-x-3 gap-y-1">
        <button
          aria-label={scopeKey ? `${scopeText} (${scopeKey})` : scopeText}
          aria-pressed={scope === 'cluster'}
          className="rounded px-1 hover:text-foreground aria-pressed:font-semibold aria-pressed:text-foreground"
          data-kanban-edges-scope=""
          onClick={hover.toggleScope}
          type="button"
        >
          {scopeText}
        </button>{' '}
        <span>{k.dependencyScopeKeysHelp(scopeKey ?? '')}</span> <span>{k.dependencyPinKeysHelp(pinKey ?? '')}</span>
      </div>
      {/* Fixed box, always rendered: a pinned title must not resize the legend (and so the header). */}
      <div aria-live="polite" className="flex h-6 w-60 min-w-0 max-w-full items-center">
        {pinnedTitle !== null && (
          <span className="flex min-w-0 items-center gap-1 font-semibold" data-kanban-edges-pinned="">
            <Tip label={pinnedTitle}>
              <span className="min-w-0 truncate">{`${k.dependencyPinnedLabel} ${pinnedTitle}`}</span>
            </Tip>
            <button
              className="inline-flex min-h-6 shrink-0 items-center underline"
              data-kanban-edges-unpin=""
              onClick={() => hover.pinned.set(null)}
              type="button"
            >
              {k.dependencyUnpinLabel}
            </button>
          </span>
        )}
      </div>
    </div>
  )
}
