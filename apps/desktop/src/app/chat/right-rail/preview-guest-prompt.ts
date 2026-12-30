import { type RefObject, useEffect, useState } from 'react'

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
  { refuse, subscribe }: GuestPromptBridge<E>
) {
  const visible = usePaneVisible()
  const [event, setEvent] = useState<E | null>(null)

  useEffect(
    () =>
      subscribe(next => {
        if (next.request && guestId(webviewRef.current) === next.webContentsId && !visible) {
          refuse(next.webContentsId, next.request.id)
        } else {
          setEvent(current =>
            guestId(webviewRef.current) === next.webContentsId || current?.webContentsId === next.webContentsId
              ? next
              : current
          )
        }
      }),
    [refuse, subscribe, visible, webviewRef]
  )

  return [event, setEvent] as const
}
