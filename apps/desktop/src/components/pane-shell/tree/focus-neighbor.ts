/**
 * Directional pane focus (`view.focusPaneLeft` / `Right` / `Up` / `Down`): move keyboard focus to the
 * pane next to the one in use, by where the panes sit on screen. Reading rects rather than the layout
 * tree is what lets it reach the global nav, which lives outside the tree, and keeps it right when the
 * sidebars are swapped or a zone is split.
 */

import { claimFloatingComposer } from '@/app/chat/composer/floating-target'
import { requestComposerFocus, yieldComposerFocus } from '@/app/chat/composer/focus'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import { TERMINAL_FOCUS_SCOPE, TERMINAL_INPUT } from '@/app/right-sidebar/terminal/reveal-focus'
import { isChoiceInput, isEditableTarget } from '@/lib/keybinds/combo'
import { $composerPopout } from '@/store/composer-popout'

import { isElementInHiddenPane, queryAllVisible, queryVisible } from '../pane-visibility'

import { holdKeyboardPane, keyboardPane, movingByKeyboard, PAGE_SURFACE } from './keyboard-pane'
import { $activeTreeGroup, noteActiveTreeGroup } from './store'

export type PaneDirection = 'down' | 'left' | 'right' | 'up'

type Box = Pick<DOMRect, 'bottom' | 'left' | 'right' | 'top'>

/** Every surface the keys can land on: the global nav, the layout's zones, and the full page
 *  (Settings, Agents, …) that covers those zones in the redesign. A zone's kept-alive panes and its
 *  composer render in hosts that repeat its `data-tree-group`; only the zone itself is a region. */
const REGION = `[data-slot="global-nav"],[data-tree-group]:not([data-pane-host],[data-composer-owner]),${PAGE_SURFACE}`

const TERMINAL_SLOT = '[data-terminal-slot]'

/** Surfaces that hold focus until they are dismissed. Classic's overlays float over the panes as
 *  cards, so they count; the redesign's pages are regions of their own. */
const HOLDS_FOCUS =
  '[role="dialog"][data-state="open"],[role="alertdialog"][data-state="open"],[role="menu"][data-state="open"],[aria-modal="true"],[data-overlay-surface]:not([data-page-surface],[data-in-tile])'

const FOCUSABLE =
  'a[href],button:not([disabled]),input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[contenteditable="true"],[tabindex]'

/** Neighbouring panes may overlap by a rounded pixel at a fractional zoom. */
const SEAM_PX = 2

function isShown(el: Element): boolean {
  return (
    !el.closest('[inert],[hidden]') &&
    !isElementInHiddenPane(el) &&
    // jsdom has no layout, so no checkVisibility either.
    (el.checkVisibility?.({ visibilityProperty: true }) ?? true)
  )
}

/** How far `to` lies beyond `from` in `direction`, and how much of the shared edge they face each
 *  other along. Null when `to` is not on that side, or only diagonally. */
function facing(from: Box, to: Box, direction: PaneDirection): { gap: number; overlap: number } | null {
  const gap = {
    down: to.top - from.bottom,
    left: from.left - to.right,
    right: to.left - from.right,
    up: from.top - to.bottom
  }[direction]

  const overlap =
    direction === 'left' || direction === 'right'
      ? Math.min(from.bottom, to.bottom) - Math.max(from.top, to.top)
      : Math.min(from.right, to.right) - Math.max(from.left, to.left)

  return gap >= -SEAM_PX && overlap > SEAM_PX ? { gap: Math.max(0, Math.round(gap)), overlap } : null
}

/** The index of the box next to `from`: the nearest one facing it, and of equally near ones (a chat
 *  over a terminal, seen from the sidebar) the one sharing the longest edge. -1 at the window's edge. */
export function neighborIndex(from: Box, boxes: readonly Box[], direction: PaneDirection): number {
  let best: { gap: number; index: number; overlap: number } | null = null

  boxes.forEach((box, index) => {
    const next = facing(from, box, direction)

    if (next && (!best || next.gap < best.gap || (next.gap === best.gap && next.overlap > best.overlap))) {
      best = { ...next, index }
    }
  })

  return (best as { index: number } | null)?.index ?? -1
}

const zoneIdOf = (el: Element | null | undefined) =>
  el?.closest<HTMLElement>('[data-tree-group]')?.dataset.treeGroup

/** Every element a region's content lives in: itself, and for a zone the hosts that repeat its id. */
function surfacesOf(region: HTMLElement): HTMLElement[] {
  const zone = region.dataset.treeGroup

  return zone
    ? [...document.querySelectorAll<HTMLElement>('[data-tree-group]')].filter(el => el.dataset.treeGroup === zone)
    : [region]
}

/** The region in use: the one holding focus, else the zone last worked in (focus often rests on the
 *  body after a click on plain text), else the main one. */
function currentRegion(regions: readonly HTMLElement[]): HTMLElement | undefined {
  const active = document.activeElement
  // The terminals float over the layout from outside it; their slot is what sits in a zone.
  const focused = active?.closest(TERMINAL_FOCUS_SCOPE) ? queryVisible(TERMINAL_SLOT) : active
  const inZone = (zone: null | string | undefined) => regions.find(region => zone && region.dataset.treeGroup === zone)

  return (
    regions.find(region => region.contains(focused)) ??
    inZone(zoneIdOf(focused)) ??
    inZone($activeTreeGroup.get()) ??
    regions.find(region => region.querySelector('[data-composer-target]')) ??
    regions.find(region => region.dataset.slot !== 'global-nav')
  )
}

/** The controls Tab reaches in a region, in document order. Splitters are chrome, not content. */
function stopsIn(region: HTMLElement): HTMLElement[] {
  return surfacesOf(region)
    .flatMap(surface => [...surface.querySelectorAll<HTMLElement>(FOCUSABLE)])
    .filter(el => el.tabIndex >= 0 && isShown(el) && el.getAttribute('role') !== 'separator')
}

/** Where focus lands inside a pane that is not a chat: the terminal's input, the item the pane marks
 *  as current (the open page, the open chat), its first list row, then its first control. A text field
 *  only when the body has nothing else, or the next J would be typed into it. */
function landingTarget(region: HTMLElement): HTMLElement | null | undefined {
  if (surfacesOf(region).some(surface => queryVisible(TERMINAL_SLOT, surface))) {
    return document.querySelector<HTMLElement>(TERMINAL_INPUT)
  }

  const stops = stopsIn(region)
  // The body comes before the tab strip: the keys move between panes, not tabs.
  const inBody = stops.filter(el => el.closest('[data-zone-body],[data-pane-host]'))
  const controls = inBody.length ? inBody : stops

  return (
    stops.find(el => el.matches('[aria-current="page"]')) ??
    stops.find(el => el.matches('[data-slot="row-button"]')) ??
    controls.find(el => !takesText(el)) ??
    controls[0]
  )
}

/** The chat surface in a zone, when its editor can take focus. */
function chatSurfaceIn(region: HTMLElement): HTMLElement | undefined {
  // A page (Connections, Library) keeps the chat it covers mounted and inert in the same zone.
  const surface = surfacesOf(region)
    .flatMap(el => queryAllVisible<HTMLElement>('[data-composer-target]', el))
    .find(isShown)

  const editable =
    surface?.querySelector(`[data-slot="${RICH_INPUT_SLOT}"][contenteditable="true"]`) || $composerPopout.get().poppedOut

  return editable ? surface : undefined
}

/** What the user sees of a control: a radio or checkbox is often a hidden dot inside its tile. */
const visiblePart = (el: Element): Element => (isChoiceInput(el) && el.closest('label')) || el

const boxOf = (el: Element) => visiblePart(el).getBoundingClientRect()

function land(el: HTMLElement): void {
  // Always a keyboard move: show the ring even when the last thing used was the mouse.
  el.focus({ focusVisible: true, preventScroll: true })
  visiblePart(el).scrollIntoView?.({ block: 'nearest', inline: 'nearest' })
}

function focusRegion(region: HTMLElement): void {
  const active = document.activeElement
  const chat = chatSurfaceIn(region)

  // Focus retries a composer queued earlier would pull the keyboard back to it.
  if (active instanceof HTMLElement && active.dataset.slot === RICH_INPUT_SLOT) {
    yieldComposerFocus(active)
  }

  if (region.dataset.treeGroup) {
    noteActiveTreeGroup(region.dataset.treeGroup)
  }

  holdKeyboardPane(chat ? null : region)

  if (chat) {
    // Only the selected chat's composer accepts focus, so split chats have to change hands first.
    claimFloatingComposer(chat.dataset.composerSurfaceId ?? '')
    requestComposerFocus(chat.dataset.composerTarget)

    return
  }

  const target = landingTarget(region)

  if (!target) {
    // Nothing to operate (an empty zone, a read-only page): the pane itself takes focus, so the next
    // press still starts from here.
    region.tabIndex = -1
  }

  land(target ?? region)
}

/** Move focus to the pane on that side. Returns false when there is none; focus then stays where it is.
 *  An open menu, picker or dialog holds focus, so there the keys move inside it instead. */
export function focusNeighborPane(direction: PaneDirection): boolean {
  const layer = openLayer()

  if (layer) {
    return moveInLayer(layer, direction)
  }

  if ([...document.querySelectorAll(HOLDS_FOCUS)].some(isShown)) {
    return false
  }

  const regions = [...document.querySelectorAll<HTMLElement>(REGION)].filter(region => {
    const box = region.getBoundingClientRect()

    return box.width > 0 && box.height > 0 && isShown(region)
  })

  const from = currentRegion(regions)

  if (!from) {
    return false
  }

  const others = regions.filter(region => region !== from)

  const index = neighborIndex(
    from.getBoundingClientRect(),
    others.map(region => region.getBoundingClientRect()),
    direction
  )

  if (index < 0) {
    return false
  }

  focusRegion(others[index])

  return true
}

/** Widgets with their own arrow keys: a menu, the file tree, a list of options, a slider. */
const OWNS_ARROWS =
  '[role="tree"],[role="listbox"],[role="grid"],[role="menu"],[role="radiogroup"],[role="slider"],[role="spinbutton"]'

const takesText = (el: Element) => isEditableTarget(el) && !isChoiceInput(el)

/** Native radios sit in a `radiogroup` too, but there these keys only move: Space picks. */
function ownsArrows(el: Element): boolean {
  const owner = el.closest(OWNS_ARROWS)

  return Boolean(owner && !(isChoiceInput(el) && owner.getAttribute('role') === 'radiogroup'))
}

const LAYER = '[role="menu"],[role="listbox"],[role="dialog"],[role="alertdialog"]'

const ARROW = { down: 'ArrowDown', left: 'ArrowLeft', right: 'ArrowRight', up: 'ArrowUp' } as const

const forwarded = new WeakSet<Event>()

/** Whether this keydown is an arrow pressed for the user by {@link pressArrow}. It belongs to the widget:
 *  the dispatcher resolves no shortcut for it, or a pane key rebound to that arrow would answer itself. */
export const isForwardedArrow = (event: Event): boolean => forwarded.has(event)

/** Press an arrow in a widget that moves by arrows itself. Returns whether it answered: some radio groups
 *  and sliders carry the role without the keys. */
function pressArrow(el: Element, direction: PaneDirection): boolean {
  const key = ARROW[direction]
  const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, code: key, key })
  const before = document.activeElement

  forwarded.add(event)

  return !el.dispatchEvent(event) || document.activeElement !== before
}

/** The open menu, picker or dialog the keyboard is in. One fading out has let go of it. */
export function openLayer(): HTMLElement | null {
  const layer = document.activeElement?.closest<HTMLElement>(LAYER)

  return layer?.closest('[data-state="open"]') ? layer : null
}

/** Whether two boxes sit side by side: the middle of each is level with the other. Mutual, so a tall
 *  scroller is not on the line of everything in it. */
function level(one: DOMRect, two: DOMRect): boolean {
  const middle = (box: DOMRect) => box.top + box.height / 2
  const spans = (box: DOMRect, y: number) => box.height > 0 && y > box.top && y < box.bottom

  return spans(one, middle(two)) && spans(two, middle(one))
}

const onSameLine = (a: Element, b: Element) => level(boxOf(a), boxOf(b))

/** The whole item a list row is part of: as far out as its containers are no taller than its line. */
function itemOf(row: HTMLElement): Element {
  const box = boxOf(row)
  let item: Element = row

  while (item.parentElement && level(box, boxOf(item.parentElement))) {
    item = item.parentElement
  }

  return item
}

/** What up/down step between: everything but the buttons a list row carries beside it (its ⋮), which
 *  left/right reach. */
function linesOf(stops: readonly HTMLElement[]): HTMLElement[] {
  const rows = stops
    .filter(el => el.matches('[data-slot="row-button"]'))
    .map(row => ({ box: boxOf(row), item: itemOf(row) }))

  return stops.filter(el => {
    // Rows can share a line too (Show more, Show less): none of them is another's button.
    if (el.matches('[data-slot="row-button"]')) {
      return true
    }

    const box = boxOf(el)

    return !rows.some(({ box: rowBox, item }) => item.contains(el) && level(rowBox, box))
  })
}

/** The items after (or before) `active`, nearest first. */
function itemsBeyond(items: readonly HTMLElement[], active: Element, step: -1 | 1): HTMLElement[] {
  const wanted = step > 0 ? Node.DOCUMENT_POSITION_FOLLOWING : Node.DOCUMENT_POSITION_PRECEDING
  const beyond = items.filter(el => active.compareDocumentPosition(el) & wanted)

  return step > 0 ? beyond : beyond.reverse()
}

/** The leading items on the line of `anchor`. Only a run: another column may be level with it too. */
function lineRun(items: readonly HTMLElement[], anchor: Element): HTMLElement[] {
  const end = items.findIndex(el => !onSameLine(anchor, el))

  return items.slice(0, end < 0 ? items.length : end)
}

/** Move to the next line of items, onto the one nearest the focused one's own left edge. At either end
 *  focus stays put. */
function stepLine(items: readonly HTMLElement[], step: -1 | 1): void {
  const active = document.activeElement!
  const beyond = itemsBeyond(items, active, step)

  const rest = beyond
    .slice(lineRun(beyond, active).length)
    .filter(el => !(active.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_CONTAINS))

  if (!rest.length) {
    return
  }

  const left = boxOf(active).left
  const away = (el: Element) => Math.abs(boxOf(el).left - left)

  land([rest[0], ...lineRun(rest.slice(1), rest[0])].reduce((best, el) => (away(el) < away(best) ? el : best)))
}

/** Move to the item beside the focused one on its line. By position, not document order, so left is left
 *  in a right-to-left language too. Returns false when there is none. */
function stepAlongLine(items: readonly HTMLElement[], direction: 'left' | 'right'): boolean {
  const active = document.activeElement!
  const middle = (el: Element) => boxOf(el).left + boxOf(el).width / 2
  const sign = direction === 'right' ? 1 : -1
  const distance = (el: Element) => (middle(el) - middle(active)) * sign

  const beside = ([-1, 1] as const)
    .flatMap(step => lineRun(itemsBeyond(items, active, step), active))
    .filter(el => distance(el) > 0)
    .sort((a, b) => distance(a) - distance(b))

  // The other options of a radio group first: a strip's scroll button floats over its tiles.
  const next = beside.find(el => isChoiceInput(active) && isChoiceInput(el) && el.name === active.name) ?? beside[0]

  if (next) {
    land(next)
  }

  return Boolean(next)
}

const isVertical = (direction: PaneDirection): direction is 'down' | 'up' => direction === 'up' || direction === 'down'

function moveInLayer(layer: HTMLElement, direction: PaneDirection): boolean {
  const active = document.activeElement!
  const editing = takesText(active)

  // A picker's search field moves its list with the arrows while the caret stays in the field.
  const drivesList = editing && layer.querySelector('[role="listbox"],[role="option"],[role^="menuitem"]')

  // A submenu can be a panel of plain controls (the color swatches): nothing in it answers the arrows.
  const panel = layer.matches('[role="menu"]') && !editing && !layer.querySelector('[role^="menuitem"]')
  const items = [...layer.querySelectorAll<HTMLElement>(FOCUSABLE)].filter(el => el.tabIndex >= 0 && isShown(el))

  const owned = ownsArrows(active) && !panel

  if (owned && pressArrow(active, direction)) {
    return true
  }

  if (drivesList && isVertical(direction)) {
    pressArrow(active, direction)
  } else if (isVertical(direction)) {
    stepLine(items, direction === 'down' ? 1 : -1)
  } else if (!editing && !stepAlongLine(items, direction) && !owned) {
    // Nothing on that side: left still leaves a submenu.
    pressArrow(active, direction)
  }

  return true
}

/** Move within the open layer, else within the pane holding the keyboard: up/down between lines of
 *  items, left/right along one. Returns false when neither has the keyboard (the key then means what it
 *  always did). */
export function movePaneItem(direction: PaneDirection): boolean {
  const layer = openLayer()

  if (layer) {
    // Opened any other way, a menu keeps its letters: they jump to the item that starts with them.
    return movingByKeyboard() && moveInLayer(layer, direction)
  }

  const pane = keyboardPane()
  const active = document.activeElement

  if (!pane || active?.getAttribute('role') === 'separator') {
    return false
  }

  if (!active || active === document.body || active === pane) {
    land(landingTarget(pane) ?? pane)

    return true
  }

  // Not into a text field: j would type there and the arrows would move its caret. Tab reaches those.
  const stops = stopsIn(pane).filter(el => !takesText(el))

  const owned = ownsArrows(active)

  if (owned && pressArrow(active, direction)) {
    return true
  }

  if (isVertical(direction)) {
    stepLine(linesOf(stops), direction === 'down' ? 1 : -1)
  } else if (owned) {
    // A tree folds on left/right without marking the key as used.
    if (!active.closest('[role="tree"]')) {
      stepAlongLine(stops, direction)
    }
  } else if (active.closest('[role="tablist"]') || !stepAlongLine(stops, direction)) {
    // Tabs, and a row that folds, have a left and right of their own.
    pressArrow(active, direction)
  }

  return true
}

/** Open the focused item's menu, the one its ⋮ button and a right-click open. Only in a pane holding the
 *  keyboard; false elsewhere. */
export function openItemMenu(): boolean {
  const active = document.activeElement

  if (!keyboardPane() || !active || active === document.body || openLayer()) {
    return false
  }

  const box = active.getBoundingClientRect()
  // The file tree focuses a wrapper around the row its menu belongs to.
  const row = active.querySelector(':scope > [data-slot="tree-row"]') ?? active

  row.dispatchEvent(
    new MouseEvent('contextmenu', {
      bubbles: true,
      button: 2,
      cancelable: true,
      clientX: box.left + Math.min(24, box.width / 2),
      clientY: box.bottom
    })
  )

  return true
}
