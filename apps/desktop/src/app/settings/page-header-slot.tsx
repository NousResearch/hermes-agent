import { createContext, type ReactNode, useContext, useMemo, useState } from 'react'
import { createPortal } from 'react-dom'

import { usePortalShell } from '@/store/shell-variant'

/** The route frame's page-header actions slot (HADESK-627). The frame owns the H1 — Machines'
 *  "+ Add machine" sits opposite it — while the content that knows what to do lives in the page
 *  below. The frame renders the slot in the header and provides this context around both; a page
 *  mounts its own control with {@link SettingsPageHeaderActions}. */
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

  return usePortalShell() ? <span className="contents" ref={setNode} /> : null
}

/** A page's own header actions, mounted into the frame's header slot (nothing without the frame). */
export function SettingsPageHeaderActions({ children }: { children: ReactNode }) {
  const { node } = useContext(SettingsPageHeaderSlotContext)

  return node ? createPortal(children, node) : null
}
