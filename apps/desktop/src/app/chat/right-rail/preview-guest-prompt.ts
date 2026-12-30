import { type RefObject, useEffect, useRef, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'

import { guestId, type OffscreenGuest } from './preview-guest-offscreen'

interface GuestPromptEvent {
  request: null | { id: number }
  webContentsId: number
}

/** Both functions must be stable: they belong at module level. */
export interface GuestPromptBridge<E extends GuestPromptEvent> {
  /** The prompt cannot be shown: nobody is looking at this tab. */
  refuse: (webContentsId: number, id: number) => void
  subscribe: (callback: (event: E) => void) => (() => void) | undefined
}

/** What main last said about the page in `webviewRef`, and nothing about any other tab's. */
export function useGuestPrompt<E extends GuestPromptEvent>(
  webviewRef: RefObject<null | OffscreenGuest>,
  { refuse, subscribe }: GuestPromptBridge<E>,
  /** Every event of this page as it arrives: React may skip a state that the next one replaces. */
  onEvent?: (event: E) => void
) {
  const visible = usePaneVisible()
  const [event, setEvent] = useState<E | null>(null)
  const shownIdRef = useRef<number | undefined>(undefined)
  const onEventRef = useRef(onEvent)
  onEventRef.current = onEvent

  useEffect(
    () =>
      subscribe(next => {
        const own = guestId(webviewRef.current) === next.webContentsId
        const id = next.request?.id
        // One the user has seen stays for their return; an update of the page repeats it.
        const unseen = own && id !== undefined && !visible && id !== shownIdRef.current

        if (own) {
          shownIdRef.current = unseen ? undefined : id
          onEventRef.current?.(next)
        }

        setEvent(current =>
          own || current?.webContentsId === next.webContentsId ? (unseen ? { ...next, request: null } : next) : current
        )

        if (unseen) {
          refuse(next.webContentsId, id)
        }
      }),
    [refuse, subscribe, visible, webviewRef]
  )

  return [event, setEvent] as const
}
