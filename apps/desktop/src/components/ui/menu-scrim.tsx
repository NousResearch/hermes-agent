import * as React from 'react'

import { cn } from '@/lib/utils'

/** True when an ancestor `DropdownMenu` or `ContextMenu` handles modal
 *  dismissal via `MenuBackdropScrim` instead of Radix's `modal={true}`
 *  (which mutates `document.body.style.pointerEvents`, sets `data-scroll-locked`,
 *  and toggles `aria-hidden` on `#root` — forcing full-document style recalcs
 *  on every open and close). */
export const MenuModalContext = React.createContext(false)

// Use a dedicated data-* attribute rather than a `class` on `body`: CSS rules
// like `[class~='not-prose'] *` put `class` in Blink's whole-subtree attribute
// invalidation set, so toggling even an unused class on `body` restyles every
// element in the document (~3,400 elements / 64ms vs ~44 elements / 2ms).
const DRAG_LOCK_ATTR = 'data-hermes-drag-lock'
const dragLockCounts = new WeakMap<Document, number>()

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

/** Transparent full-viewport scrim placed directly behind a modal menu's
 *  content inside its portal. Catches outside pointerdown (letting Radix's
 *  `DismissableLayer` dismiss without firing clicks/hover underneath) and blocks
 *  wheel/touch scroll on background panes, without mutating `body` or `#root`. */
export function MenuBackdropScrim({
  className,
  dataSlot = 'menu-backdrop-scrim'
}: { className?: string; dataSlot?: string } = {}) {
  const ref = React.useRef<HTMLDivElement>(null)

  useMenuDragLock(true)

  React.useEffect(() => {
    const node = ref.current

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
      onContextMenu={event => event.preventDefault()}
      onPointerDown={event => event.preventDefault()}
      ref={ref}
    />
  )
}
