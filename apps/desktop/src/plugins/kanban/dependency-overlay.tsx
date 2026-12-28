/**
 * Hover dependency edges for the board: the hover state (outside the page), the
 * measurement of the drawn group, and the SVG layer that draws it inside the scrolling lane
 * band, plus the legend of its marks, its scope switch and its pinned group.
 */
import { atom, OVERLAY_SURFACE_SELECTOR, Tip, useKeybindHint, useValue } from '@hermes/plugin-sdk'
import { Fragment, type ReactNode, type RefObject, useEffect, useMemo, useState, useSyncExternalStore } from 'react'
import { flushSync } from 'react-dom'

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
import { type KanbanText, useKanban } from './i18n'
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

/** The visible part of the lane, in the lane content's coordinates: a navigation zone stays inside it. */
interface LaneWindow {
  left: number
  width: number
}

/** Measured rects of the cards of a group, in the lane content's coordinates. */
interface CardGeometry {
  cards: Map<string, EdgeCardBox>
  width: number
  height: number
  visible: LaneWindow
}

/** The linked cards of the shown card's drawn scope in reading order (column, then top), and the source's place
 * among them. Empty when every member is on screen: no band. */
interface NavList {
  ids: string[]
  place: number
}
/** Width of the navigation band, inside the card's right edge (or pulled into the visible lane). */
const NAV_W = 28

/**
 * The held navigation: kept until the pin is released, another card is pinned, or the board reloads.
 * Its list is frozen at the first press. `at` is the index of the selected target, or on the source the
 * gap before the entry at that index.
 */
interface HeldNav {
  id: string
  ids: string[]
  /** The card the band sits on: the target of the last step, null back on the source. */
  focus: string | null
  at: number
}

/** What the last frame applied: the group it measured and drew. The lists are derived from it. */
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
  const heldNav = atom<HeldNav | null>(null)

  return {
    hovered,
    dragging,
    pinned,
    scope,
    heldNav,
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
    togglePin: (id: string) => {
      heldNav.set(null)
      pinned.set(pinned.get() === id ? null : id)
    },
    unpin: () => {
      heldNav.set(null)
      pinned.set(null)
    },
    toggleScope: () => scope.set(scope.get() === 'direct' ? 'cluster' : 'direct')
  }
}

export type DependencyHover = ReturnType<typeof createDependencyHover>

/** The rebindable whole-group action's id, declared in the keyboard registry (plugin.tsx). */
export const DEPENDENCY_SCOPE_ACTION = 'kanban.toggleDependencyScope'

/** The rebindable pin action's id, declared in the keyboard registry (plugin.tsx). */
export const DEPENDENCY_PIN_ACTION = 'kanban.toggleDependencyPin'

/** The rebindable return action's id (back to the source of a step), declared in plugin.tsx. */
export const DEPENDENCY_RETURN_ACTION = 'kanban.returnToDependencySource'

/** The rebindable step actions' ids (up, down through the reading order), declared in plugin.tsx. */
export const DEPENDENCY_PREVIOUS_ACTION = 'kanban.previousLinkedCard'
export const DEPENDENCY_NEXT_ACTION = 'kanban.nextLinkedCard'

// The action runs outside React: it reaches the hover of the mounted board through this.
let mountedHover: DependencyHover | null = null

/** Pins or releases the hovered card; declines when the lines are off, an overlay is open or no card is hovered. */
export function togglePinOfHovered(): boolean {
  const id = mountedHover?.hovered.get()

  if (mountedHover && id && $dependencyLines.get() !== 'off' && !document.querySelector(OVERLAY_SURFACE_SELECTOR)) {
    mountedHover.togglePin(id)
    return true
  }

  return false
}

/** Back to the source card of the held list (the O key, and the band's counter); declines without a step or over an overlay. */
export function returnToDependencySource(): boolean {
  const held = mountedHover?.heldNav.get()

  if (
    mountedHover &&
    held &&
    held.focus !== null &&
    $dependencyLines.get() !== 'off' &&
    !document.querySelector(OVERLAY_SURFACE_SELECTOR)
  ) {
    mountedHover.heldNav.set(null)
    scrollToCard(cardOnPage(held.id))
    return true
  }

  return false
}

// The arrow keys step outside React: they reach the mounted layer's band through this.
let mountedStep: ((down: boolean) => boolean) | null = null

/** One step of the band of the shown card, from the arrow keys; false (not handled) over an overlay or without a band, else consumed even when the step is off the list. */
export function stepOfHovered(down: boolean): boolean {
  return !document.querySelector(OVERLAY_SURFACE_SELECTOR) && (mountedStep?.(down) ?? false)
}

/** Shows or hides the whole group of the hovered or pinned card; declines with the lines off, over an overlay or without a shown card. */
export function toggleScopeOfHovered(): boolean {
  const shown = mountedHover?.hovered.get() || mountedHover?.pinned.get()

  if (mountedHover && shown && $dependencyLines.get() !== 'off' && !document.querySelector(OVERLAY_SURFACE_SELECTOR)) {
    mountedHover.toggleScope()
    return true
  }

  return false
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

  return {
    cards,
    width: lane.scrollWidth,
    height: lane.scrollHeight,
    visible: { left: lane.scrollLeft, width: lane.clientWidth }
  }
}

interface ReadingPlace {
  column: number
  top: number
}

/** The reading order: column index, then top. Negative when `a` comes before `b`. */
const readsBefore = (a: ReadingPlace, b: ReadingPlace) => a.column - b.column || a.top - b.top

/**
 * The cards of the drawn scope of `id`, source excluded, in reading order, and the place of `id` among
 * them. The list is empty when every member is on screen (middle inside the band and the lane window):
 * a member off screen is what shows the band, and the band then lists the whole scope. Derived from the
 * measured geometry alone, so a scope switch costs no measure.
 */
function offScreenList(
  id: string,
  links: readonly KanbanEdge[],
  cluster: DependencyCluster,
  scope: EdgeScope,
  geometry: CardGeometry
): NavList {
  const me = geometry.cards.get(id)

  if (!me) {
    return { ids: [], place: 0 }
  }

  const from = geometry.visible.left
  const to = from + geometry.visible.width
  const here = { column: me.column, top: me.rect.top }
  const found: (ReadingPlace & { id: string })[] = []
  let offScreen = false
  let place = 0

  for (const other of litCards(links, id, cluster, scope)) {
    // The source is always lit: it is never its own target.
    if (other === id) {
      continue
    }

    const box = geometry.cards.get(other)

    if (!box) {
      continue
    }

    const middle = (box.rect.top + box.rect.bottom) / 2
    const x = (box.rect.left + box.rect.right) / 2
    const at = { column: box.column, top: box.rect.top }

    if (!(middle >= box.clip.top && middle <= box.clip.bottom && x >= from && x <= to)) {
      offScreen = true
    }

    if (readsBefore(at, here) < 0) {
      place += 1
    }

    found.push({ id: other, ...at })
  }

  found.sort(readsBefore)

  return {
    ids: offScreen ? found.map(item => item.id) : [],
    place
  }
}

/**
 * Ends the hover of card `id`, unless the pointer moves onto that card or onto its navigation zone:
 * the zone sits beside the card, so the pointer can cross the gap without losing the lines.
 */
export function leaveHover(hover: DependencyHover, id: string, next: EventTarget | null) {
  if (next instanceof Element) {
    const zone = next.closest<HTMLElement>('[data-kanban-edges-nav]')
    const card = next.closest<HTMLElement>('[data-task-id]')

    if (zone?.dataset.navCard === id || card?.dataset.taskId === id) {
      return
    }
  }

  hover.leave()
}

/** The group's geometry, measured now: the one place a frame and a board load share. */
function measureApplied(
  lane: HTMLElement,
  shown: string | null,
  involved: ReadonlySet<string> | null,
  cards: ReadonlyMap<string, HTMLElement>
): Applied {
  return { shown, geometry: involved ? measureCards(lane, cards, involved) : null }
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

// Keys the pin shortcut must leave alone: modified keys, a text field, a dialog or menu open.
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

  return document.querySelector(OVERLAY_SURFACE_SELECTOR) !== null
}

/**
 * The navigation of the shown card: its held list when a press froze one, else the live list of the frame.
 * A zone is shown only for the card the last frame measured: a card that goes leaves at once, with its zones.
 */
function navViewOf(applied: Applied, held: HeldNav | null, shown: string | null, live: NavList | null): NavView | null {
  const heldHere = held && held.id === applied.shown ? held : null
  // A held list stays as it was pressed: its targets back on screen stay in it.
  const list: NavList | null = heldHere ? { ids: heldHere.ids, place: live?.place ?? 0 } : live
  const geometry = applied.geometry
  // The band sits on the target of the last step, else on the shown card: its box is the one measured.
  const focus = heldHere?.focus ?? null
  const box = applied.shown && geometry ? geometry.cards.get(focus ?? applied.shown) : undefined

  return applied.shown === shown && applied.shown && box && geometry && list && list.ids.length > 0
    ? {
        id: applied.shown,
        box,
        visible: geometry.visible,
        list,
        at: heldHere?.at ?? list.place,
        focus
      }
    : null
}

/** X of the navigation band: inside its card's right edge, pulled back inside the visible lane. */
function navZoneX(rect: EdgeCardBox['rect'], visible: LaneWindow): number {
  const left = visible.left
  const rightmost = Math.max(left, left + visible.width - NAV_W)

  return Math.min(Math.max(rect.right - NAV_W, left), rightmost)
}

/**
 * The index a step goes to, or -1 where there is none (no wrap). Down from the source takes the entry
 * at the gap; up from the source takes the one before it.
 */
function stepIndex(nav: NavView, down: boolean): number {
  const index = down && nav.focus !== null ? nav.at + 1 : down ? nav.at : nav.at - 1

  return index >= 0 && index < nav.list.ids.length ? index : -1
}

const cardOnPage = (id: string) => document.querySelector<HTMLElement>(`[data-task-id="${id}"]`)

function scrollToCard(el: HTMLElement | null | undefined) {
  el?.scrollIntoView({
    behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
    block: 'center',
    inline: 'nearest'
  })
}

/** Title of a card on the board, its id when it has none. */
function cardTitleOf(board: KanbanBoard | undefined, id: string): string {
  const task = board?.columns.flatMap(col => col.tasks).find(t => t.id === id)

  return task ? task.title || task.id : id
}

/** A step pins the shown card and selects the next (or previous) card of the reading order; off the list it changes nothing. */
function stepNav(nav: NavView, down: boolean, hover: DependencyHover, cards: ReadonlyMap<string, HTMLElement>) {
  const index = stepIndex(nav, down)

  if (index < 0) {
    return
  }

  const target = nav.list.ids[index]!

  hover.pinned.set(nav.id)
  hover.heldNav.set({ id: nav.id, ids: nav.list.ids, focus: target, at: index })
  scrollToCard(cards.get(target))
}

/**
 * A reload starts the held navigation again, unless its selected card is still on the board: the cards
 * that left are dropped from the list, and a selected card that left leaves its place, the gap it held.
 */
function heldAfterLoad(held: HeldNav | null): HeldNav | null {
  if (held === null || (held.focus !== null && cardOnPage(held.focus))) {
    return null
  }

  return {
    ...held,
    ids: held.ids.filter(cardOnPage),
    at: held.ids.slice(0, held.at).filter(cardOnPage).length,
    focus: null
  }
}

/**
 * The layer's group is the pinned card's, else a hovered card's when it has edges. The pin key
 * runs `togglePinOfHovered`; `Escape` releases a pin and stops there. A hover is applied on the next
 * animation frame, with the last state only.
 */
export function DependencyEdgesLayer({
  board,
  edges,
  hover,
  laneRef,
  loadedAt,
  rendered
}: {
  board?: KanbanBoard
  edges: readonly KanbanEdge[] | undefined
  hover: DependencyHover
  laneRef: RefObject<HTMLDivElement | null>
  // Changes when the rendered cards change (data, filter, lane collapse): re-index and re-measure.
  rendered: unknown
  // Changes on each board load, even when the data is unchanged: re-collect the cards, re-measure and
  // start a list held by a press again.
  loadedAt: number
}) {
  const mode = useValue($dependencyLines)
  const scope = useValue(hover.scope)
  const hovered = useValue(hover.hovered)
  const pinned = useValue(hover.pinned)
  const dragging = useValue(hover.dragging)
  const held = useValue(hover.heldNav)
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
  }, [laneRef, loadedAt, rendered])

  // The group is measured at once when its inputs change (a hover, a board load, the cards re-rendered).
  // A scroll or a resize coalesces to one frame.
  useEffect(() => {
    const lane = laneRef.current

    if (!lane) {
      return undefined
    }

    let frame = 0

    const apply = () => {
      frame = 0
      setApplied(measureApplied(lane, shown, involved, cards))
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

  // A new set of cards (a board load, a re-render of the cards) is measured at once. A hover waits for
  // its frame, in the effect above, which this one leaves alone.
  useEffect(() => {
    const lane = laneRef.current

    if (lane) {
      setApplied(measureApplied(lane, shown, involved, cards))
    }
    // Deliberately keyed on the cards only: a hover change must not measure here.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cards])

  // A reload of the board starts a held navigation again, unless its selected card has left the board.
  useEffect(() => {
    hover.heldNav.set(heldAfterLoad(hover.heldNav.get()))
  }, [hover, loadedAt])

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

  // The list follows the scope without a measure: it is derived from the geometry of the frame.
  const live = applied.shown && applied.geometry && cluster
    ? offScreenList(applied.shown, links, cluster, scope, applied.geometry)
    : null
  const nav = navViewOf(applied, held, shown, live)

  useEffect(() => {
    mountedHover = hover
    mountedStep = down => {
      if (!nav) {
        return false
      }

      stepNav(nav, down, hover, cards)

      return true
    }

    return () => {
      if (mountedHover === hover) {
        mountedHover = null
        mountedStep = null
      }
    }
  }, [cards, hover, nav])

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
        hover.unpin()
      }
    }

    document.addEventListener('keydown', onKeyDown, true)

    return () => document.removeEventListener('keydown', onKeyDown, true)
  }, [hover, mode])

  // Mounted with an empty layer while the mode is on, so a hover never inserts or removes it.
  return mode === 'off' ? null : (
    <>
      <DependencyEdgesSvg focus={nav?.focus ? { shown: nav.id, target: nav.focus } : null} layout={layout}>
        {nav && <EdgeNavBand cards={cards} hover={hover} nav={nav} sourceTitle={cardTitleOf(board, nav.id)} />}
      </DependencyEdgesSvg>
      <NavAnnounce board={board} nav={nav} />
    </>
  )
}

interface NavView {
  id: string
  box: EdgeCardBox
  visible: LaneWindow
  list: NavList
  /** The index of the selected target, or the gap of the source (see HeldNav). */
  at: number
  focus: string | null
}

/** The one live region of the band: the position and the title of the card it sits on, after a step. */
function NavAnnounce({ board, nav }: { board: KanbanBoard | undefined; nav: NavView | null }) {
  const k = useKanban()
  const focus = nav?.focus ?? null
  const text =
    nav && focus ? k.dependencyNavAnnounce(nav.at + 1, nav.list.ids.length, cardTitleOf(board, focus)) : ''

  return (
    <span aria-live="polite" className="sr-only">
      {text}
    </span>
  )
}

// The key a step is declared with: the arrows by name, a letter in capitals.
const ARROW_KEY_NAMES: Record<string, string> = { '↑': 'ArrowUp', '↓': 'ArrowDown' }
const shortcutOf = (hint: string | null) => (hint === null ? undefined : (ARROW_KEY_NAMES[hint] ?? hint.toUpperCase()))

/**
 * The one band of the shown card, on its right edge: the up step, the counter and the down step, inside
 * the card of the band. The band takes the pointer as soon as it is shown (data-reach); on a target its
 * counter is the way back to the source. A step with no card in its direction is disabled.
 */
function EdgeNavBand({
  cards,
  hover,
  nav,
  sourceTitle
}: {
  cards: ReadonlyMap<string, HTMLElement>
  hover: DependencyHover
  nav: NavView
  sourceTitle: string
}) {
  // Read here, not passed down: the band re-renders on a locale change of its own.
  const k = useKanban()
  const upKey = shortcutOf(useKeybindHint(DEPENDENCY_PREVIOUS_ACTION))
  const downKey = shortcutOf(useKeybindHint(DEPENDENCY_NEXT_ACTION))
  const returnKey = shortcutOf(useKeybindHint(DEPENDENCY_RETURN_ACTION))
  const { box, focus, id, list, at } = nav
  // The band is carried by its target after a step, else by the shown card.
  const carrier = focus ?? id
  const total = list.ids.length
  const pos = at + 1
  const countTip = focus !== null ? k.dependencyNavPositionTip(pos, total) : k.dependencyNavTotalTip(total)
  const count = focus !== null ? `${pos}/${total}` : total
  const backLabel = k.dependencyNavBackLabel(sourceTitle, pos, total)

  const stepButton = (down: boolean) => {
    const index = stepIndex(nav, down)
    const targetPos = index >= 0 ? index + 1 : pos
    const label = down
      ? k.dependencyNavNextLabel(targetPos, total)
      : k.dependencyNavPrevLabel(targetPos, total)

    return (
      <Tip label={label}>
        <button
          aria-keyshortcuts={down ? downKey : upKey}
          aria-label={label}
          className="flex size-6 items-center justify-center rounded border border-(--ui-stroke-tertiary) bg-(--ui-bg-elevated) text-(--ui-text-tertiary) hover:text-foreground disabled:opacity-40"
          disabled={index < 0}
          onClick={() => stepNav(nav, down, hover, cards)}
          title={label}
          type="button"
        >
          {down ? '\u2193' : '\u2191'}
        </button>
      </Tip>
    )
  }

  return (
    <foreignObject height={box.rect.bottom - box.rect.top} width={NAV_W} x={navZoneX(box.rect, nav.visible)} y={box.rect.top}>
      <div
        aria-label={k.dependencyNavGroupLabel()}
        className="kanban-edges-nav flex h-full flex-col items-center justify-center gap-1"
        data-kanban-edges-nav=""
        data-nav-card={carrier}
        data-reach="hover"
        onMouseLeave={event => leaveHover(hover, id, event.relatedTarget)}
        role="group"
      >
        {stepButton(false)}
        <Tip label={countTip}>
          {focus === null ? (
            <span
              className="text-[0.6875rem] text-(--ui-text-tertiary) tabular-nums"
              data-nav-count=""
              title={countTip}
            >
              {count}
            </span>
          ) : (
            // flushSync: the band is back on the source when the click returns, not on the next frame.
            <button
              aria-keyshortcuts={returnKey}
              aria-label={backLabel}
              className="text-[0.6875rem] text-(--ui-text-tertiary) tabular-nums hover:text-foreground"
              data-nav-count=""
              onClick={() => flushSync(returnToDependencySource)}
              title={backLabel}
              type="button"
            >
              {count}
            </button>
          )}
        </Tip>
        {stepButton(true)}
      </div>
    </foreignObject>
  )
}

// One tone per arrow marker and per stroke: a CSS variable each (kanban.css). Lateral shares neutral.
const TONES = ['upstream', 'downstream', 'neutral'] as const
type Tone = (typeof TONES)[number]

const toneOf = (direction: EdgeDirection | null): Tone =>
  direction === 'upstream' || direction === 'downstream' ? direction : 'neutral'

/** Which end lies outside the lane's visible band: read by the layer and by its tests. */
const clampedOf = ({ fromClamped, toClamped }: EdgePath) =>
  fromClamped && toClamped ? 'both' : fromClamped ? 'from' : toClamped ? 'to' : undefined

/**
 * The layer of edges. Sits inside the lane band and takes no pointer itself; the traits are hidden from
 * assistive tech, the navigation zones (children, in a foreignObject) are not.
 */
function DependencyEdgesSvg({
  children,
  focus,
  layout
}: {
  children?: ReactNode
  focus: { shown: string; target: string } | null
  layout: DependencyLayout
}) {
  return (
    <svg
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
      <g aria-hidden="true">
        {layout.paths.map(path => {
          const tone = toneOf(path.direction)
          // The arrow to the selected off-screen card, between the shown card and it, in either direction.
          const focused =
            focus !== null &&
            ((path.parent === focus.shown && path.child === focus.target) ||
              (path.parent === focus.target && path.child === focus.shown))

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
                data-focused={focused ? 'true' : undefined}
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
      </g>
      {children}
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
  const returnKey = useKeybindHint(DEPENDENCY_RETURN_ACTION)
  const previousKey = useKeybindHint(DEPENDENCY_PREVIOUS_ACTION)
  const nextKey = useKeybindHint(DEPENDENCY_NEXT_ACTION)

  if (mode === 'off') {
    return null
  }

  const scopeText = `${k.dependencyScopeLabel}: ${scope === 'cluster' ? k.dependencyScopeOn : k.dependencyScopeOff}`
  const scopeTitle = scopeKey ? `${k.dependencyScopeShortcutLabel} (${scopeKey})` : k.dependencyScopeShortcutLabel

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
      title={k.dependencyLegendTitle}
    >
      <ul className="flex flex-wrap items-center gap-x-3 gap-y-1">
        {entries.map(({ label, icon }) => (
          <li className="flex items-center gap-1.5" key={label} title={label}>
            {icon}
            <span>{label}</span>
          </li>
        ))}
      </ul>
      <div className="inline-flex flex-wrap items-center gap-x-3 gap-y-1">
        <button
          aria-label={scopeKey ? `${scopeText} (${scopeKey})` : scopeText}
          aria-pressed={scope === 'cluster'}
          className="inline-flex min-h-6 cursor-pointer items-center rounded-[2.5px] border border-(--ui-stroke-tertiary) bg-(--ui-bg-elevated) px-1.5 py-0.5 text-[0.6875rem] leading-4 text-(--ui-text-secondary) transition-colors duration-100 hover:border-(--ui-stroke-secondary) hover:bg-(--chrome-action-hover) hover:text-(--ui-text-primary) focus-visible:border-ring focus-visible:ring-[0.1875rem] focus-visible:ring-ring/50 focus-visible:outline-hidden aria-pressed:border-(--dt-composer-ring) aria-pressed:bg-(--ui-control-active-background) aria-pressed:font-semibold aria-pressed:text-foreground"
          data-kanban-edges-scope=""
          onClick={hover.toggleScope}
          title={scopeTitle}
          type="button"
        >
          {scopeText}
        </button>{' '}
        <span>{k.dependencyScopeKeysHelp(scopeKey ?? '')}</span> <span>{k.dependencyPinKeysHelp(pinKey ?? '')}</span>{' '}
        <span>{k.dependencyReturnKeysHelp(returnKey ?? '')}</span>{' '}
        <span>{k.dependencyStepKeysHelp(previousKey ?? '', nextKey ?? '')}</span>
      </div>
      {/* Fixed box, always rendered: a pinned title must not resize the legend (and so the header). */}
      <div aria-live="polite" className="flex h-6 w-60 min-w-0 max-w-full items-center">
        {pinnedTitle !== null && (
          <span className="flex min-w-0 items-center gap-1 font-semibold" data-kanban-edges-pinned="">
            <Tip label={pinnedTitle}>
              <span
                className="min-w-0 truncate"
                title={pinnedTitle}
              >{`${k.dependencyPinnedLabel} ${pinnedTitle}`}</span>
            </Tip>
            <button
              className="inline-flex min-h-6 shrink-0 items-center underline"
              data-kanban-edges-unpin=""
              onClick={hover.unpin}
              title={k.dependencyUnpinLabel}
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
