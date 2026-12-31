import { flushSync } from 'react-dom'

import { $activeTreeGroup, $hoveredTreeGroup, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { isEditableTarget, OVERLAY_SURFACE } from '@/lib/keybinds/combo'
import { isTouchInteraction } from '@/lib/touch-interaction'
import { $composerPopout } from '@/store/composer-popout'
import { $frontedChat, type OpenWatch, watchOpen } from '@/store/fronted-chat'

import { $floatingComposerOwner, type FloatingComposerOwner } from './floating-state'
import {
  type ComposerTarget,
  EDIT_COMPOSER_ROOT,
  focusComposerInput,
  markActiveComposer,
  yieldComposerFocus
} from './focus'
import { placeCaretEnd, rememberedCarets } from './rich-editor'

const surfaces = new Map<string, Omit<FloatingComposerOwner, 'id'>>()
const captureOwners = new Set<string>()
let pointer: { x: number; y: number } | null = null
let pointerDownTarget: Element | null = null
let keyboardNavigation = false
let floatingLayerFocused = false
let reconcileQueued = false
/** A chat the user opened whose composer is not on screen yet, until their next move. */
let awaited: { target: ComposerTarget; watch: OpenWatch } | null = null
// Guard against layout-shift ping-pong: if a hover focus switch causes a side panel to shift a
// split divider back under a near-stationary pointer, ignore immediate bounce-back pointermoves
// until the user either clicks or moves deliberately (>= 24px) into the other pane.
const HOVER_BOUNCE_WINDOW_MS = 350
const HOVER_BOUNCE_DISTANCE_PX = 24
// `fromRect` is where the pane the pointer LEFT sat when the switch happened. A pointermove that
// reports it again from OUTSIDE that rect was never over it: the pane GREW into the space the
// pointer is in (a split divider shifting), so it must never bounce back — not after deliberate
// travel, not after 350ms. Captured before `flushSync` commits: once the layout reacts, the old
// rect is gone.
let lastHoverSwitch: {
  at: number
  from: string
  fromRect: DOMRect | null
  to: string
  x: number
  y: number
} | null = null
/** The inline message edit lives in the transcript, outside every composer
 * host, and takes focus programmatically when a bubble is clicked. That focus
 * is the user's choice, not a delayed callback to redirect: stealing it hands
 * the caret back to the pane composer, and the edit's blur guard then cancels
 * the edit ~80ms after it opened (#112935). */
const inInlineEdit = (el: Element | null) => Boolean(el?.closest(EDIT_COMPOSER_ROOT))

/** The native overflow menu (⋮ → Download, Playback speed) of an inline
 * <audio controls>/<video controls> lives in the element's user-agent shadow
 * root, so its focus is retargeted to the AUDIO/VIDEO host. Redirecting that
 * focus to the pane composer — on focusin or on the next pointermove — made
 * Chromium close the menu the instant it opened (#135225). */
const inNativeMediaControls = (el: Element | null) => Boolean(el?.closest('audio[controls], video[controls]'))

/** A caret the user placed in a live text-entry surface outside every composer
 * — the clarify answer box, the transcript find bar, a dialog field — is their
 * own focus, exactly like the inline edit: moving the pointer must not hand the
 * caret back to the pane composer, and a refused redirect must leave that
 * element's focusin visible to React. Composer editors are excluded, so
 * hover-switching between panes keeps behaving as before (#114245). */
const keepsOwnFocus = (el: Element | null) =>
  inNativeMediaControls(el) ||
  inInlineEdit(el) ||
  (isEditableTarget(el) && !el?.closest('[data-slot="composer-rich-input"]'))

/** Focus inside an open floating layer — a popover, menu, listbox or dialog
 * portaled over the transcript — is the user's own as well. Radix moves focus
 * into such a layer when it opens and dismisses it the moment focus leaves, so
 * pulling the caret back to the pane composer on the very next pointermove
 * closed the message reaction picker before the pointer could reach it. */
const inFloatingLayer = (el: Element | null) => Boolean(el?.closest(OVERLAY_SURFACE))

function rememberCaret(editor: EventTarget | null) {
  const selection = window.getSelection()

  if (editor instanceof HTMLElement && editor.dataset.slot === 'composer-rich-input' && selection?.rangeCount) {
    const range = selection.getRangeAt(0)

    if (editor.contains(range.commonAncestorContainer)) {
      rememberedCarets.set(editor, range.cloneRange())
    }
  }
}

const trackBlur = (event: FocusEvent) => rememberCaret(event.target)

const releasePointer = () => {
  pointerDownTarget = null
}

/** A non-collapsed selection anchored outside the composer editor is the user
 * selecting transcript text: focusing the composer must not clear it. */
function selectionOutsideComposer(): boolean {
  const selection = window.getSelection()

  if (!selection || selection.rangeCount === 0) {
    return false
  }

  if (selection.rangeCount === 1 && selection.getRangeAt(0).collapsed) {
    return false
  }

  if (selection.isCollapsed) {
    return false
  }

  const { anchorNode } = selection
  const anchorEl = anchorNode instanceof Element ? anchorNode : (anchorNode?.parentElement ?? null)

  return !anchorEl?.closest('[data-slot="composer-rich-input"]')
}

/** Every focus-follow branch (pointermove and focusin) funnels here, so the
 * selection and floating-layer guards live at this chokepoint rather than at
 * one call site. */
function focusSelectedComposer() {
  const owner = $floatingComposerOwner.get()

  if (!owner || isTouchInteraction() || selectionOutsideComposer() || inFloatingLayer(document.activeElement)) {
    return
  }

  const host = [...document.querySelectorAll<HTMLElement>('[data-composer-owner]')].find(
    el => el.dataset.composerOwner === owner.id
  )

  const editor = host?.querySelector<HTMLElement>('[data-slot="composer-rich-input"]')

  if (editor && document.activeElement !== editor) {
    focusComposerInput(editor)
    const caret = rememberedCarets.get(editor)
    const selection = window.getSelection()

    if (caret && editor.contains(caret.startContainer) && editor.contains(caret.endContainer) && selection) {
      selection.removeAllRanges()
      selection.addRange(caret)
    } else {
      placeCaretEnd(editor)
    }
  }
}

function selectSurface(id: string) {
  const captureOwner = [...captureOwners].find(owner => surfaces.has(owner))
  const surface = surfaces.get(id)

  if (!surface || ($composerPopout.get().poppedOut && captureOwner && captureOwner !== id)) {
    return
  }

  if ($floatingComposerOwner.get()?.id !== id) {
    rememberCaret(document.activeElement)
    $floatingComposerOwner.set({ id, ...surface })
  }

  markActiveComposer(surface.target)
}

function surfaceAt(target: Element): string | undefined {
  const host = target.closest<HTMLElement>('[data-composer-owner]')

  if (host) {
    return host.hasAttribute('data-floating-composer-target') ? undefined : host.dataset.composerOwner
  }

  const id = target.closest<HTMLElement>('[data-chat-surface]')?.dataset.composerSurfaceId

  if (id && surfaces.has(id)) {
    return id
  }

  const groupId = target.closest<HTMLElement>('[data-tree-group]')?.dataset.treeGroup

  return [...surfaces].find(([, surface]) => surface.groupId === groupId)?.[0]
}

/** The rect of the zone holding `id`'s surface, or null when it has none laid
 *  out (jsdom, a detached or not-yet-rendered pane): zero-size rects carry no
 *  position, so the geometry guard must stay out of their way. */
function surfaceGroupRect(id: string): DOMRect | null {
  const groupId = surfaces.get(id)?.groupId

  if (!groupId) {
    return null
  }

  const group = [...document.querySelectorAll<HTMLElement>('[data-tree-group]')].find(
    element => element.dataset.treeGroup === groupId
  )
  const rect = group?.getBoundingClientRect()

  return rect && rect.width > 0 && rect.height > 0 ? rect : null
}

const clearHoverBounce = () => {
  lastHoverSwitch = null
}

function isLayoutShiftHoverBounce(targetId: string, prevId: string | undefined, event: PointerEvent): boolean {
  if (!lastHoverSwitch) {
    return false
  }

  if (prevId !== lastHoverSwitch.to) {
    lastHoverSwitch = null

    return false
  }

  if (targetId !== lastHoverSwitch.from) {
    return false
  }

  const { fromRect } = lastHoverSwitch
  const x = event.clientX
  const y = event.clientY
  // The zone the pointer LEFT reports itself under the pointer again from
  // OUTSIDE the box it occupied: it grew over the pointer, the pointer never
  // moved into it. That is the split animation, not a choice — staying there
  // must not bounce the focus back however far or long the pointer travels.
  if (fromRect && (x < fromRect.left || x > fromRect.right || y < fromRect.top || y > fromRect.bottom)) {
    return true
  }

  // Back inside the box the pointer actually left: a tremor right after the
  // switch is the layout shift, deliberate travel or a later move is the user.
  const elapsed = Date.now() - lastHoverSwitch.at
  const moved = Math.hypot(x - lastHoverSwitch.x, y - lastHoverSwitch.y)

  if (elapsed < HOVER_BOUNCE_WINDOW_MS && moved < HOVER_BOUNCE_DISTANCE_PX) {
    return true
  }

  lastHoverSwitch = null

  return false
}

function commitPointerSurface(id: string, event: PointerEvent): boolean {
  const prevId = $floatingComposerOwner.get()?.id

  if (prevId === id) {
    // The pointer settled inside the surface it switched to. Keep the guard
    // armed for its whole window: a layout shift can re-target a move 1–2
    // events after the switch, and clearing it here would let that bounce.
    if (event.type === 'pointermove' && lastHoverSwitch && Date.now() - lastHoverSwitch.at >= HOVER_BOUNCE_WINDOW_MS) {
      lastHoverSwitch = null
    }

    return true
  }

  if (event.type === 'pointermove' && isLayoutShiftHoverBounce(id, prevId, event)) {
    return false
  }

  if (event.type === 'pointermove' && prevId) {
    lastHoverSwitch = {
      at: Date.now(),
      from: prevId,
      // Read BEFORE the switch rerenders the layout this rect describes.
      fromRect: surfaceGroupRect(prevId),
      to: id,
      x: event.clientX,
      y: event.clientY
    }
  }

  flushSync(() => selectSurface(id))

  return true
}

function trackPointer(event: PointerEvent) {
  const target = event.target instanceof Element ? event.target : null

  if (event.type === 'pointerdown') {
    pointerDownTarget = target
    keyboardNavigation = false
    lastHoverSwitch = null
  } else {
    if (pointer?.x === event.clientX && pointer.y === event.clientY) {
      return
    }

    pointer = { x: event.clientX, y: event.clientY }
    pointerDownTarget = null
    keyboardNavigation = false
  }

  if (!target || (event.type === 'pointermove' && event.buttons !== 0)) {
    return
  }

  const id = surfaceAt(target)

  if (!id) {
    // Pointing anywhere but a live sash (the status bar, header, sidebar,
    // preview rail) means the user left the surfaces the switch was between.
    // A sash can still shift the split under the pointer, so keep the guard.
    if (event.type === 'pointermove' && !target.closest('[data-sash-overlap]')) {
      lastHoverSwitch = null
    }

    return
  }

  if (!commitPointerSurface(id, event)) {
    return
  }

  const active = document.activeElement

  const alreadyTyping =
    active instanceof HTMLElement &&
    active.dataset.slot === 'composer-rich-input' &&
    active.closest<HTMLElement>('[data-composer-owner]')?.dataset.composerOwner === id

  if (event.type === 'pointermove' && !isTouchInteraction(event) && !alreadyTyping && !keepsOwnFocus(active)) {
    focusSelectedComposer()
  }
}
/** Keys the timeline rail moves its roving focus with (timeline-rail.tsx): focus they land on a tick is
 * the user's keyboard navigation, kept on the tick, never handed to the composer. */
const TIMELINE_NAVIGATION_KEYS = new Set(['ArrowUp', 'ArrowDown', 'Home', 'End'])

const isTimelineNavigation = (event: KeyboardEvent) =>
  TIMELINE_NAVIGATION_KEYS.has(event.key) &&
  event.target instanceof Element &&
  Boolean(event.target.closest('[data-timeline-index]'))

function trackKey(event: KeyboardEvent) {
  if (event.type === 'keydown') {
    lastHoverSwitch = null
  }

  if (isTimelineNavigation(event)) {
    // The rail may focus the destination tick after a re-render (virtualized rows), past the keyup.
    keyboardNavigation = true

    return
  }

  keyboardNavigation = event.type === 'keydown' && event.key === 'Tab' && !event.ctrlKey && !event.metaKey
}

function trackFocus(event: FocusEvent) {
  const target = event.target instanceof Element ? event.target : null

  if (!target) {
    return
  }

  // A closing portal can detach its focused node before restoring its opener,
  // leaving relatedTarget null. Keep the last focus origin across that teardown.
  const fromFloatingLayer =
    floatingLayerFocused || inFloatingLayer(event.relatedTarget instanceof Element ? event.relatedTarget : null)

  floatingLayerFocused = inFloatingLayer(target)

  const hostId = target.closest<HTMLElement>('[data-composer-owner]')?.dataset.composerOwner

  if (hostId === $floatingComposerOwner.get()?.id) {
    return
  }

  const id = hostId ?? surfaceAt(target)

  if (!id) {
    return
  }

  // Navigation selects the recipient without moving the caret. Tab headers
  // must update the owning split too, while retaining their roving focus.
  if (
    target.closest('[role="tab"]') ||
    isTouchInteraction() ||
    keyboardNavigation ||
    fromFloatingLayer ||
    keepsOwnFocus(target) ||
    // Only a keyboard answer to the approval before it focuses a card itself; one replaced under the
    // keyboard leaves it on the waiting stack.
    target.matches('[data-slot="tool-approval-card"], [data-stack-waiting]') ||
    (pointerDownTarget && target.contains(pointerDownTarget))
  ) {
    flushSync(() => selectSurface(id))
  } else {
    // A refused redirect leaves focus where it landed: that element's focusin
    // must still reach React and other root listeners.
    if (selectionOutsideComposer()) {
      return
    }

    event.stopImmediatePropagation()
    const owner = $floatingComposerOwner.get()

    if (owner) {
      noteActiveTreeGroup(owner.groupId)
    }

    focusSelectedComposer()
  }
}

function reconcile() {
  const owner = $floatingComposerOwner.get()
  const groupId = owner?.groupId ?? $hoveredTreeGroup.get() ?? $activeTreeGroup.get()
  const replacement = [...surfaces].find(([, surface]) => surface.groupId === groupId)?.[0]
  const next = replacement ?? (owner && surfaces.has(owner.id) ? owner.id : surfaces.keys().next().value)

  if (!next) {
    $floatingComposerOwner.set(null)
  } else {
    selectSurface(next)
  }
}

/** Registration can span an old tab's cleanup and its replacement's mount.
 * Reconcile after that commit, never temporarily select an unrelated split. */
export function registerFloatingComposer(id: string, surface: Omit<FloatingComposerOwner, 'id'>): () => void {
  surfaces.set(id, surface)

  if (surfaces.size === 1) {
    floatingLayerFocused = inFloatingLayer(document.activeElement)
    window.addEventListener('pointermove', trackPointer, true)
    window.addEventListener('pointerdown', trackPointer, true)
    window.addEventListener('focusin', trackFocus, true)
    window.addEventListener('focusout', trackBlur, true)
    window.addEventListener('pointerup', releasePointer, true)
    window.addEventListener('keydown', trackKey, true)
    window.addEventListener('keyup', trackKey, true)
    window.addEventListener('resize', clearHoverBounce)
    window.addEventListener('blur', clearHoverBounce)
    document.documentElement.addEventListener('pointerleave', clearHoverBounce)
  }

  if (!$floatingComposerOwner.get() || $floatingComposerOwner.get()?.groupId === surface.groupId) {
    selectSurface(id)
  }

  if (awaited?.target === surface.target) {
    const { movedOn } = awaited.watch
    awaited = null

    if (!movedOn) {
      handKeyboardTo(id)
    }
  }

  return () => {
    surfaces.delete(id)

    if (!reconcileQueued) {
      reconcileQueued = true
      queueMicrotask(() => {
        reconcileQueued = false
        flushSync(reconcile)
      })
    }

    if (surfaces.size === 0) {
      window.removeEventListener('pointermove', trackPointer, true)
      window.removeEventListener('pointerdown', trackPointer, true)
      window.removeEventListener('focusin', trackFocus, true)
      window.removeEventListener('focusout', trackBlur, true)
      window.removeEventListener('pointerup', releasePointer, true)
      window.removeEventListener('keydown', trackKey, true)
      window.removeEventListener('keyup', trackKey, true)
      window.removeEventListener('resize', clearHoverBounce)
      window.removeEventListener('blur', clearHoverBounce)
      document.documentElement.removeEventListener('pointerleave', clearHoverBounce)
      pointer = null
      pointerDownTarget = null
      keyboardNavigation = false
      floatingLayerFocused = false
      lastHoverSwitch = null
    }
  }
}

export function claimFloatingComposer(id: string) {
  selectSurface(id)
  const owner = $floatingComposerOwner.get()

  if (owner) {
    markActiveComposer(owner.target)
  }
}

function handKeyboardTo(id: string) {
  claimFloatingComposer(id)
  const active = document.activeElement

  // A running recording keeps its own chat; a tab reached with the keyboard keeps its roving focus; a
  // terminal or any other field that is not a chat keeps its caret.
  if ($floatingComposerOwner.get()?.id !== id || active?.closest('[role="tab"]') || keepsOwnFocus(active)) {
    return
  }

  // The chat the user left lets go first, also where no caret can land yet (touch, a page still
  // covering the chats). Letting go after would call off the retries that wait for the new one.
  const editor = active?.closest<HTMLElement>('[data-slot="composer-rich-input"]')

  if (editor && editor.closest<HTMLElement>('[data-composer-owner]')?.dataset.composerOwner !== id) {
    yieldComposerFocus(editor)
  }

  focusSelectedComposer()
}

/** The user brought an open chat to the front. Beside another split nothing mounts, so without this
 *  the pane lit up while what was typed next still went to the chat they had just left. */
$frontedChat.listen(chat => {
  const id = [...surfaces].find(([, surface]) => surface.target === chat?.target)?.[0]
  awaited = chat && !id ? { target: chat.target, watch: watchOpen() } : null

  if (id) {
    handKeyboardTo(id)
  }
})

/** Keep the microphone's stop controls and hotkey on its real owner. */
export function pinFloatingComposerCapture(id: string): () => void {
  captureOwners.add(id)
  claimFloatingComposer(id)

  return () => {
    captureOwners.delete(id)
  }
}
