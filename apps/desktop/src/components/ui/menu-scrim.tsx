import * as React from 'react'

import { cn } from '@/lib/utils'

/** True when an ancestor `DropdownMenu` or `ContextMenu` handles modal
 *  dismissal via `MenuBackdropScrim` instead of Radix's `modal={true}`
 *  (which mutates `document.body.style.pointerEvents` and sets
 *  `data-scroll-locked`, forcing full-document style recalcs on open/close). */
export const MenuModalContext = React.createContext(false)

/** Allows a descendant menu content node with an explicit non-body
 *  `portalContainer` (e.g. inside a dialog outside `DialogPortalContainerContext`)
 *  to request Radix's native modal lock from its owning root. */
export const MenuHostedContainerContext = React.createContext<((hosted: boolean) => void) | null>(null)

// Use a dedicated data-* attribute rather than a `class` on `body`: CSS rules
// like `[class~='not-prose'] *` put `class` in Blink's whole-subtree attribute
// invalidation set, so toggling even an unused class on `body` restyles every
// element in the document (~3,400 elements / 64ms vs ~44 elements / 2ms).
const DRAG_LOCK_ATTR = 'data-hermes-drag-lock'
const ARIA_HIDDEN_MARKER = 'data-hermes-aria-hidden'
const dragLockCounts = new WeakMap<Document, number>()
const ariaHiddenCounts = new WeakMap<Element, number>()
const ariaHiddenOriginals = new WeakMap<Element, string | null>()
const pendingAriaHiddenRestores = new WeakMap<Element, { observer: MutationObserver; original: string | null }>()
const activeScrimFocusStack: HTMLElement[] = []
let reclaimSuspendedUntilMicrotask = false
let isReclaimingFocus = false

export interface ScrimSession {
  isClosed: () => boolean
  markClosed: () => void
  markOpen: () => void
  register: (callbacks: { reacquire?: () => void; release: () => void }) => () => void
}

export const ScrimSessionContext = React.createContext<ScrimSession | null>(null)

function createScrimSession(): ScrimSession {
  let closed = false
  const listeners = new Set<{ reacquire?: () => void; release: () => void }>()

  return {
    isClosed: () => closed,
    markClosed: () => {
      if (closed) {
        return
      }

      closed = true
      suspendScrimFocusReclaim()

      for (const listener of listeners) {
        listener.release()
      }
    },
    markOpen: () => {
      if (!closed) {
        return
      }

      closed = false

      for (const listener of listeners) {
        listener.reacquire?.()
      }
    },
    register: callbacks => {
      listeners.add(callbacks)

      return () => {
        listeners.delete(callbacks)
      }
    }
  }
}

/** Coordinates synchronous teardown between a scrim-backed menu root/item
 *  (e.g. inside `onSelect` before Radix's `flushSync` commits a newly opened
 *  modal dialog or inline rename input) and its content hooks. */
export function useScrimSession(): ScrimSession {
  const [session] = React.useState(createScrimSession)

  return session
}

/** Wraps a menu item's `onSelect` handler so the owning scrim session releases
 *  `aria-hidden` and pauses focus reclaim *before* `onSelect` runs (and
 *  re-acquires if `event.defaultPrevented` keeps the menu open). */
export function wrapScrimMenuSelect<T extends { defaultPrevented: boolean }>(
  session: ScrimSession | null,
  onSelect: ((event: T) => void) | undefined
): ((event: T) => void) | undefined {
  if (!session) {
    return onSelect
  }

  return event => {
    session.markClosed()
    onSelect?.(event)

    if (event.defaultPrevented) {
      session.markOpen()
    }
  }
}

/** Briefly pauses `useReclaimScrimFocus` across the current synchronous turn
 *  (e.g. inside `onOpenChange(false)` before `releaseTypingFocus()` hands focus
 *  back to the opener) so closing an overlay does not yank focus back into the
 *  exiting surface before React commits `open={false}`. */
export function suspendScrimFocusReclaim(): void {
  if (reclaimSuspendedUntilMicrotask) {
    return
  }

  reclaimSuspendedUntilMicrotask = true
  queueMicrotask(() => {
    reclaimSuspendedUntilMicrotask = false
  })
}

const SKIP_ARIA_HIDDEN_TAGS = new Set(['LINK', 'SCRIPT', 'STYLE', 'TEMPLATE'])
const LIVE_REGION_SELECTOR = '[aria-live], [role="status"], [role="alert"]'

function isSiblingMenuOrGuard(element: Element): boolean {
  if (element.hasAttribute('data-radix-focus-guard')) {
    return true
  }

  return element.hasAttribute('data-radix-popper-content-wrapper') && Boolean(element.querySelector('[data-radix-menu-content]'))
}
const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
const ALLOWED_NESTED_LAYER_SELECTOR =
  '[data-radix-popper-content-wrapper], [data-radix-menu-content], [role="dialog"], [role="alertdialog"], [data-slot="dialog-content"], [data-slot="alert-dialog-content"], [data-slot="sheet-content"]'

/** True when a native Radix modal `Dialog` or `Sheet` currently holds `body`
 *  scroll-lock or `pointer-events: none`. Scrim-backed overlays opened above an
 *  active native modal stay `modal={true}` so their pointer events and wheel
 *  scrolling are not intercepted by the underlying modal's `RemoveScroll` lock. */
export function isModalLayerActive(): boolean {
  if (typeof document === 'undefined' || !document.body) {
    return false
  }

  return document.body.hasAttribute('data-scroll-locked') || document.body.style.pointerEvents === 'none'
}

/** Latches whether a scrim-backed overlay should use `modal={false}` +
 *  `MenuBackdropScrim` (vs Radix's native `modal={true}`) each time `open`
 *  transitions to `true`, so closing an underlying modal mid-flight does not
 *  flip `modal` underneath Radix. */
export function useScrimModalMode(modal: boolean, open: boolean | undefined, forceNative = false): boolean {
  const [latched, setLatched] = React.useState(() => modal && !forceNative && !isModalLayerActive())
  const [prevOpen, setPrevOpen] = React.useState(open)

  if (open !== prevOpen) {
    setPrevOpen(open)

    if (open) {
      setLatched(modal && !forceNative && !isModalLayerActive())
    }
  }

  if (!modal || forceNative) {
    return false
  }

  return open === undefined ? !isModalLayerActive() : latched
}

function acquireDragLock(doc: Document): () => void {
  const next = (dragLockCounts.get(doc) ?? 0) + 1
  dragLockCounts.set(doc, next)

  if (next === 1) {
    doc.body?.setAttribute(DRAG_LOCK_ATTR, '')
  }

  let released = false

  return () => {
    if (released) {
      return
    }

    released = true
    const current = (dragLockCounts.get(doc) ?? 1) - 1

    if (current <= 0) {
      dragLockCounts.delete(doc)
      doc.body?.removeAttribute(DRAG_LOCK_ATTR)
    } else {
      dragLockCounts.set(doc, current)
    }
  }
}

/** Keeps window-drag strips disabled (`data-hermes-drag-lock`) while a scrim-backed
 *  menu is mounted so outside clicks over titlebar/tab-bar drag regions still reach
 *  the scrim and dismiss the menu instead of dragging the OS window. */
export function useMenuDragLock(active: boolean) {
  React.useLayoutEffect(() => {
    if (!active || typeof document === 'undefined') {
      return undefined
    }

    return acquireDragLock(document)
  }, [active])
}

function collectKeepSets(body: HTMLElement, contentNode: HTMLElement) {
  const keep = new Set<Element>([contentNode])
  const ancestors = new Set<Element>()
  const markAncestors = (node: Element) => {
    let parent = node.parentElement

    while (parent && parent !== body) {
      ancestors.add(parent)
      keep.add(parent)
      parent = parent.parentElement
    }
  }

  markAncestors(contentNode)

  for (const live of body.querySelectorAll(LIVE_REGION_SELECTOR)) {
    keep.add(live)
    markAncestors(live)
  }

  return { ancestors, keep }
}

function restoreAriaHiddenValue(node: Element, original: string | null) {
  if (original === null) {
    node.removeAttribute('aria-hidden')
  } else {
    node.setAttribute('aria-hidden', original)
  }
}

function deferAriaHiddenRestoreUntilRadixReleases(node: Element, original: string | null) {
  const existing = pendingAriaHiddenRestores.get(node)

  if (existing) {
    existing.observer.disconnect()
  }

  if (typeof MutationObserver !== 'function') {
    restoreAriaHiddenValue(node, original)

    return
  }

  const observer = new MutationObserver(() => {
    if (node.hasAttribute('data-aria-hidden')) {
      return
    }

    observer.disconnect()
    pendingAriaHiddenRestores.delete(node)

    if ((ariaHiddenCounts.get(node) ?? 0) === 0) {
      restoreAriaHiddenValue(node, original)
    }
  })
  pendingAriaHiddenRestores.set(node, { observer, original })
  observer.observe(node, { attributeFilter: ['data-aria-hidden'], attributes: true })
}

function releaseHiddenNodes(nodes: Element[]) {
  for (const node of nodes) {
    const next = (ariaHiddenCounts.get(node) ?? 1) - 1

    if (next > 0) {
      ariaHiddenCounts.set(node, next)
      continue
    }

    ariaHiddenCounts.delete(node)
    const original = ariaHiddenOriginals.get(node) ?? null
    ariaHiddenOriginals.delete(node)
    node.removeAttribute(ARIA_HIDDEN_MARKER)

    if (!node.hasAttribute('data-aria-hidden')) {
      restoreAriaHiddenValue(node, original)
    } else {
      // Radix's `aria-hidden` package treats elements already carrying
      // `aria-hidden="true"` as uncontrolled and only strips `data-aria-hidden`
      // on dialog close. Wait until Radix drops `data-aria-hidden`, then restore.
      deferAriaHiddenRestoreUntilRadixReleases(node, original)
    }
  }
}

function hideSiblingsFromAssistiveTech(contentNode: HTMLElement): () => void {
  const body = contentNode.ownerDocument.body

  if (!body || !body.contains(contentNode)) {
    return () => undefined
  }

  const { ancestors, keep } = collectKeepSets(body, contentNode)
  const hidden: Element[] = []

  const walk = (parent: Element) => {
    for (const child of Array.from(parent.children)) {
      if (SKIP_ARIA_HIDDEN_TAGS.has(child.tagName) || isSiblingMenuOrGuard(child)) {
        continue
      }

      if (keep.has(child)) {
        if (ancestors.has(child)) {
          walk(child)
        }

        continue
      }

      const count = ariaHiddenCounts.get(child) ?? 0

      if (count === 0) {
        const pending = pendingAriaHiddenRestores.get(child)

        if (pending) {
          pending.observer.disconnect()
          pendingAriaHiddenRestores.delete(child)
          ariaHiddenOriginals.set(child, pending.original)
        } else {
          if (child.getAttribute('aria-hidden') === 'true') {
            continue
          }

          ariaHiddenOriginals.set(child, child.getAttribute('aria-hidden'))
        }

        child.setAttribute('aria-hidden', 'true')
        child.setAttribute(ARIA_HIDDEN_MARKER, 'true')
      }

      ariaHiddenCounts.set(child, count + 1)
      hidden.push(child)
    }
  }

  walk(body)

  let released = false

  return () => {
    if (!released) {
      released = true
      releaseHiddenNodes(hidden)
    }
  }
}

/** Hides background DOM siblings from screen readers via ref-counted
 *  `aria-hidden="true"` (preserving `[aria-live]`, `role="status"`, and
 *  `role="alert"` regions, matching Radix's `hideOthers`) without triggering
 *  Radix's `body.style.pointerEvents` or `data-scroll-locked` mutations. */
export function useHideSiblingsFromScreenReaders(active: boolean, contentNode: HTMLElement | null) {
  const session = React.useContext(ScrimSessionContext)

  React.useLayoutEffect(() => {
    if (!active || !contentNode) {
      return undefined
    }

    let release: (() => void) | null = null
    const acquire = () => {
      if (!release && contentNode.isConnected) {
        release = hideSiblingsFromAssistiveTech(contentNode)
      }
    }
    const drop = () => {
      if (release) {
        const fn = release
        release = null
        fn()
      }
    }

    if (session && contentNode.getAttribute('data-state') !== 'closed') {
      session.markOpen()
    }

    acquire()
    const unregister = session?.register({ reacquire: acquire, release: drop })

    return () => {
      unregister?.()
      drop()
    }
  }, [active, contentNode, session])
}

/** Actively reclaims focus when background code (e.g. a delayed composer focus
 *  retry) pulls focus outside the topmost open scrim-backed overlay, while
 *  respecting nested overlays and native modal dialogs. */
export function useReclaimScrimFocus(active: boolean, contentNode: HTMLElement | null) {
  const session = React.useContext(ScrimSessionContext)

  React.useLayoutEffect(() => {
    if (!active || !contentNode) {
      return undefined
    }

    if (session && contentNode.getAttribute('data-state') !== 'closed') {
      session.markOpen()
    }

    const doc = contentNode.ownerDocument
    activeScrimFocusStack.push(contentNode)
    let lastInside: HTMLElement | null =
      doc.activeElement instanceof HTMLElement && contentNode.contains(doc.activeElement)
        ? doc.activeElement
        : null

    const onFocusIn = (event: FocusEvent) => {
      const target = event.target

      if (
        isReclaimingFocus ||
        !(target instanceof HTMLElement) ||
        contentNode.getAttribute('data-state') === 'closed' ||
        session?.isClosed()
      ) {
        return
      }

      if (contentNode.contains(target)) {
        lastInside = target

        return
      }

      if (
        reclaimSuspendedUntilMicrotask ||
        activeScrimFocusStack[activeScrimFocusStack.length - 1] !== contentNode ||
        isModalLayerActive() ||
        target.closest(ALLOWED_NESTED_LAYER_SELECTOR)
      ) {
        return
      }

      const restoreTarget =
        lastInside && lastInside.isConnected && contentNode.contains(lastInside) ? lastInside : contentNode

      if (restoreTarget.isConnected) {
        isReclaimingFocus = true

        try {
          restoreTarget.focus({ preventScroll: true })
        } finally {
          isReclaimingFocus = false
        }
      }
    }

    doc.addEventListener('focusin', onFocusIn, true)

    return () => {
      doc.removeEventListener('focusin', onFocusIn, true)
      const index = activeScrimFocusStack.lastIndexOf(contentNode)

      if (index >= 0) {
        activeScrimFocusStack.splice(index, 1)
      }
    }
  }, [active, contentNode, session])
}

/** Cycles `Tab` / `Shift+Tab` inside a scrim-backed dialog container while
 *  allowing natural movement between interior focusable controls (e.g. buttons
 *  on CommandPalette subpages). */
export function cycleContainerTabFocus(event: React.KeyboardEvent<HTMLElement>) {
  if (event.defaultPrevented || event.key !== 'Tab') {
    return
  }

  const focusables = [...event.currentTarget.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)].filter(
    el => !el.closest('[hidden], [inert], [aria-hidden="true"]')
  )

  if (focusables.length === 0) {
    event.preventDefault()

    return
  }

  const first = focusables[0]!
  const last = focusables[focusables.length - 1]!
  const active = event.currentTarget.ownerDocument.activeElement

  if (event.shiftKey && (active === first || !event.currentTarget.contains(active))) {
    event.preventDefault()
    last.focus()
  } else if (!event.shiftKey && (active === last || !event.currentTarget.contains(active))) {
    event.preventDefault()
    first.focus()
  }
}

export function preventScrimOutsideFocus(event: Event) {
  event.preventDefault()
}

export function preventScrimSecondaryPointerOutside(event: {
  detail: { originalEvent: { button: number; ctrlKey: boolean } }
  preventDefault: () => void
}) {
  const { button, ctrlKey } = event.detail.originalEvent

  if (button === 2 || (button === 0 && ctrlKey)) {
    event.preventDefault()
  }
}

/** Shared Radix `DialogPrimitive.Content` guards when backed by `MenuBackdropScrim`. */
export const SCRIM_DIALOG_CONTENT_PROPS = {
  'aria-modal': 'true' as const,
  onFocusOutside: preventScrimOutsideFocus,
  onKeyDown: cycleContainerTabFocus,
  onPointerDownOutside: preventScrimSecondaryPointerOutside
}

/** Transparent full-viewport scrim placed directly behind a modal menu or
 *  dialog's content inside its portal. Catches outside pointerdown (letting
 *  Radix's `DismissableLayer` dismiss without firing clicks/hover underneath)
 *  and blocks wheel/touch scroll on background panes. Forwards `ref` and
 *  `data-state` so Radix `Presence` can run state-driven exit animations. */
export function MenuBackdropScrim({
  className,
  dataSlot = 'menu-backdrop-scrim',
  dataState,
  ref
}: {
  className?: string
  dataSlot?: string
  dataState?: 'closed' | 'open'
  ref?: React.Ref<HTMLDivElement>
} = {}) {
  const nodeRef = React.useRef<HTMLDivElement | null>(null)

  const attachRef = React.useCallback(
    (node: HTMLDivElement | null) => {
      nodeRef.current = node

      if (typeof ref === 'function') {
        ref(node)
      } else if (ref) {
        ;(ref as React.MutableRefObject<HTMLDivElement | null>).current = node
      }
    },
    [ref]
  )

  useMenuDragLock(true)

  React.useEffect(() => {
    const node = nodeRef.current

    if (!node) {
      return undefined
    }

    const blockScroll = (event: Event) => {
      event.preventDefault()
    }

    node.addEventListener('wheel', blockScroll, { passive: false })
    node.addEventListener('touchmove', blockScroll, { passive: false })

    return () => {
      node.removeEventListener('wheel', blockScroll)
      node.removeEventListener('touchmove', blockScroll)
    }
  }, [])

  return (
    <div
      aria-hidden="true"
      className={cn(
        'pointer-events-auto fixed inset-0 z-(--z-modal-popover) bg-transparent [-webkit-app-region:no-drag]',
        className
      )}
      data-slot={dataSlot}
      data-state={dataState}
      onContextMenu={event => event.preventDefault()}
      onPointerDown={event => event.preventDefault()}
      ref={attachRef}
    />
  )
}
