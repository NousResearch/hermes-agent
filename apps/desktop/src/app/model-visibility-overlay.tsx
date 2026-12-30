import { useStore } from '@nanostores/react'

import { ModelVisibilityDialog } from '@/components/model-visibility-dialog'
import type { HermesGateway } from '@/hermes'
import { modelSetupOwner } from '@/lib/model-options'
import { resolveModelPickerOwner } from '@/lib/model-picker-owner'
import { $modelVisibilityOpen, setModelVisibilityOpen } from '@/store/model-visibility'
import { startManualOnboarding } from '@/store/onboarding'
import { $gatewayState, $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { requestForSessionProfile } from '@/store/session-request-router'
import { $focusedRuntimeId, $sessionTiles } from '@/store/session-states'
import { isAuxiliaryWindow } from '@/store/windows'

import { useChatOwner } from './chat/use-chat-owner'
import type { ProviderSettingsOwner } from './settings/provider-settings-route'

/** A chat's route names its machine, so its requests must never go out on the window's own socket. */
const neverAmbient = () => Promise.reject(new Error('A routed request needs its own route'))

interface ModelVisibilityOverlayProps {
  gateway?: HermesGateway
  onOpenProviders: (owner: ProviderSettingsOwner) => void
  ownerConnectionId?: string
  profile: string
}

export function ModelVisibilityOverlay({
  gateway,
  onOpenProviders,
  ownerConnectionId,
  profile
}: ModelVisibilityOverlayProps) {
  const gatewayOpen = useStore($gatewayState) === 'open'
  const open = useStore($modelVisibilityOpen)

  // The list and "Add provider" both belong to the chat the user is in: one owner, whatever the window or the
  // Settings scope points at. A primary chat can belong to another agent than the window's.
  const focusedStoredSessionId = useStore($focusedStoredSessionId)
  const chat = useChatOwner(focusedStoredSessionId)

  const owner = resolveModelPickerOwner({
    ambientConnectionId: chat.connectionId ?? ownerConnectionId,
    ambientProfile: chat.profile ?? profile,
    focusedStoredSessionId,
    selectedStoredSessionId: useStore($selectedStoredSessionId),
    sessionTiles: useStore($sessionTiles)
  })

  const { connectionId, route } = owner
  const sessionId = useStore($focusedRuntimeId)

  const listRoute =
    route ?? (connectionId && connectionId !== ownerConnectionId ? { connectionId, profile: owner.profile } : undefined)

  if (!gatewayOpen) {
    return null
  }

  const openProviderSetup = () => {
    const target = modelSetupOwner(owner.connectionId, owner.profile, route?.profile)

    // Auxiliary windows mount no onboarding overlay; they open that agent's provider settings.
    if (isAuxiliaryWindow()) {
      onOpenProviders(target)

      return
    }

    startManualOnboarding(undefined, owner.connectionId === undefined ? target.profile : target)
  }

  return (
    <ModelVisibilityDialog
      gw={gateway}
      onOpenChange={setModelVisibilityOpen}
      onOpenProviders={openProviderSetup}
      open={open}
      ownerConnectionId={owner.connectionId}
      profile={owner.profile}
      // Asked on the chat's own machine: one with no runtime yet cannot get the window's list.
      request={
        listRoute && ((method, params) => requestForSessionProfile(listRoute, neverAmbient, method, params))
      }
      sessionId={sessionId}
    />
  )
}
