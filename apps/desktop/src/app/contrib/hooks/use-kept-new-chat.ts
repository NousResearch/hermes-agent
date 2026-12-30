import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { browserDraftOwnerFromHash } from '@/lib/browser-session-url'
import { $activeConnectionId, $connectionsRegistry } from '@/store/connections'
import { keptNewChatOwner, launchKeepsNewChat, rememberNewChatShown } from '@/store/left-on-new-chat'
import {
  $activeGatewayProfile,
  $newChatProfile,
  $newChatRoute,
  isLegacyNewChatProfile,
  pinLegacyNewChatProfile,
  pinNewChatRoute
} from '@/store/profile'
import { isMainWindow } from '@/store/windows'

import { appViewForPath, isOverlayView, NEW_CHAT_ROUTE } from '../../routes'
import { prepareNewSessionFor } from '../../session/new-session-route'
import { adoptRoutedNewChatOwner, isRoutedDraftOwnerActive } from '../../session/routed-draft-owner'
import { clearRemovedDraftBinding } from '../../settings/disconnect-connection'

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
  const registry = useStore($connectionsRegistry)

  // Pinned at once: a message sent before the gateway is up belongs to that agent too.
  useEffect(() => {
    if (kept?.connectionId) {
      pinNewChatRoute({ ...kept, connectionId: kept.connectionId })
    } else if (kept) {
      pinLegacyNewChatProfile(kept.profile)
    }
  }, [kept])

  // Its connection was removed since: the text stays, for the agent the window opens on.
  useEffect(() => {
    if (kept?.connectionId && registry && !registry.connections.some(({ id }) => id === kept.connectionId)) {
      clearRemovedDraftBinding(kept.connectionId)
    }
  }, [kept, registry])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- a one-time lifecycle latch
  useEffect(() => {
    if (!kept || !profileReady || adoptedRef.current) {
      return
    }

    adoptedRef.current = true
    const pinned = $newChatRoute.get()

    // The user may have picked another agent, or opened a chat, while the gateway was coming up.
    if (locationPathname !== NEW_CHAT_ROUTE) {
      return
    }

    if (!kept.connectionId) {
      if (isLegacyNewChatProfile(kept.profile)) {
        prepareNewSessionFor({ profile: kept.profile, route: null })
      }

      return
    }

    const owner = { ...kept, connectionId: kept.connectionId }

    if (
      pinned?.connectionId === owner.connectionId &&
      pinned.profile === owner.profile &&
      !isRoutedDraftOwnerActive(owner)
    ) {
      adoptRoutedNewChatOwner(owner)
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
