import { createContext, type ReactNode, useCallback, useContext, useMemo, useState } from 'react'
import { createPortal } from 'react-dom'

import { usePortalShell } from '@/store/shell-variant'

/** The route frame's page-header actions slot (HADESK-627). The frame owns the H1 — Machines'
 *  "+ Add machine" sits opposite it — while the content that knows what to do lives in the page
 *  below. The frame renders the slot in the header and provides this context around both; a page
 *  mounts its own control with {@link SettingsPageHeaderActions}. */
/** Set on `.portal-page-header-actions` while its slot holds no control, so the box collapses. */
export const HEADER_ACTIONS_EMPTY_ATTR = 'data-actions-empty'

const HEADER_ACTIONS = '.portal-page-header-actions'

// `:empty` semantics: comments and processing instructions do not count as content.
const isContent = (node: Node) => node.nodeType === Node.ELEMENT_NODE || node.nodeType === Node.TEXT_NODE

/**
 * Mirror "the slot is `:empty`" onto the header actions box that holds it. Returns the cleanup.
 *
 * The box used to hide itself with `.portal-page-header-actions:has(> .contents:empty)`. Any
 * `:empty` inside `:has()` makes Blink re-check `:has()` subjects on child mutations anywhere in
 * the document, so every keystroke in the composer restyled thousands of elements and re-laid
 * out the window (about 90 ms per key on Linux), even on pages with no header. One childList
 * observer on the slot replaces the selector.
 */
export function bindHeaderActionsEmpty(slot: HTMLElement | null): () => void {
  const actions = slot?.parentElement

  if (!slot || !actions?.matches(HEADER_ACTIONS)) {
    return () => undefined
  }

  const sync = () => actions.toggleAttribute(HEADER_ACTIONS_EMPTY_ATTR, !Array.from(slot.childNodes).some(isContent))
  const observer = new MutationObserver(sync)

  sync()
  observer.observe(slot, { childList: true })

  return () => {
    observer.disconnect()
    actions.removeAttribute(HEADER_ACTIONS_EMPTY_ATTR)
  }
}

interface SettingsPageHeaderSlotContextValue {
  node: HTMLElement | null
  setNode: (node: HTMLElement | null) => void
}

const SettingsPageHeaderSlotContext = createContext<SettingsPageHeaderSlotContextValue>({
  node: null,
  setNode: () => undefined
})

export function SettingsPageHeaderActionsHost({ children }: { children: ReactNode }) {
  const [node, setNode] = useState<HTMLElement | null>(null)
  const value = useMemo(() => ({ node, setNode }), [node])

  return <SettingsPageHeaderSlotContext.Provider value={value}>{children}</SettingsPageHeaderSlotContext.Provider>
}

/** The header's empty box, rendered by the frame. `display: contents` keeps the header's own flex
 *  row untouched, so a portalled control lines up exactly as if the frame had drawn it. Classic's
 *  breadcrumb row never gains it. */
export function SettingsPageHeaderSlot() {
  const { setNode } = useContext(SettingsPageHeaderSlotContext)

  // React 19 callback ref: the returned cleanup runs on unmount instead of a call with null.
  const bindSlot = useCallback(
    (node: HTMLElement | null) => {
      setNode(node)
      const release = bindHeaderActionsEmpty(node)

      return () => {
        release()
        setNode(null)
      }
    },
    [setNode]
  )

  return usePortalShell() ? <span className="contents" ref={bindSlot} /> : null
}

/** A page's own header actions, mounted into the frame's header slot (nothing without the frame). */
export function SettingsPageHeaderActions({ children }: { children: ReactNode }) {
  const { node } = useContext(SettingsPageHeaderSlotContext)

  return node ? createPortal(children, node) : null
}
