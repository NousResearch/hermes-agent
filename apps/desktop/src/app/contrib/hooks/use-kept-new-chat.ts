import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { browserDraftOwnerFromHash } from '@/lib/browser-session-url'
import { $activeConnectionId } from '@/store/connections'
import { keptNewChatOwner, launchKeepsNewChat, rememberNewChatShown } from '@/store/launch-restore'
import { $activeGatewayProfile, $newChatProfile, $newChatRoute, pinNewChatRoute } from '@/store/profile'
import { isMainWindow } from '@/store/windows'

import { appViewForPath, isOverlayView, NEW_CHAT_ROUTE } from '../../routes'
import { adoptRoutedNewChatOwner, isRoutedDraftOwnerActive } from '../../session/routed-draft-owner'

interface KeptNewChatParams {
  locationPathname: string
  profileReady: boolean
  userActed: boolean
}

/**
 * Remembers that the window shows a new chat, and which agent it is for, so a launch that opens on
 * its unsent message again (`launchKeepsNewChat`) sends it to that agent and not to the startup one.
 * The main window alone: a chat in a window of its own says nothing about the new chat left here.
 */
export function useKeptNewChat({ locationPathname, profileReady, userActed }: KeptNewChatParams): void {
  const [kept] = useState(() =>
    // A Webapp address already names its draft's agent.
    launchKeepsNewChat() && !browserDraftOwnerFromHash() ? keptNewChatOwner() : null
  )
  const adoptedRef = useRef(false)
  const route = useStore($newChatRoute)
  const profile = useStore($newChatProfile)
  const activeProfile = useStore($activeGatewayProfile)
  const activeConnection = useStore($activeConnectionId)

  // Pinned at once: a message sent before the gateway is up belongs to that agent too.
  useEffect(() => {
    if (kept) {
      pinNewChatRoute(kept)
    }
  }, [kept])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- a one-time lifecycle latch
  useEffect(() => {
    if (!kept || !profileReady || adoptedRef.current) {
      return
    }

    adoptedRef.current = true
    const pinned = $newChatRoute.get()

    // The user may have picked another agent, or opened a chat, while the gateway was coming up.
    if (
      locationPathname === NEW_CHAT_ROUTE &&
      pinned?.connectionId === kept.connectionId &&
      pinned.profile === kept.profile &&
      !isRoutedDraftOwnerActive(kept)
    ) {
      adoptRoutedNewChatOwner(kept)
    }
  }, [kept, locationPathname, profileReady])

  // Not gated on the gateway: a message typed while it is away is kept too. The `/` a launch starts
  // on says nothing until the user works in it.
  useEffect(() => {
    if (!isMainWindow()) {
      return
    }

    if (locationPathname === NEW_CHAT_ROUTE) {
      if (userActed) {
        rememberNewChatShown(true)
      }
    } else if (!isOverlayView(appViewForPath(locationPathname))) {
      rememberNewChatShown(false)
    }
  }, [activeConnection, activeProfile, locationPathname, profile, route, userActed])
}
