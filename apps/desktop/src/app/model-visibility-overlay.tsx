import { useStore } from '@nanostores/react'

import { ModelVisibilityDialog } from '@/components/model-visibility-dialog'
import type { HermesGateway } from '@/hermes'
import { modelSetupOwner } from '@/lib/model-options'
import { resolveModelPickerOwner } from '@/lib/model-picker-owner'
import { $modelVisibilityOpen, setModelVisibilityOpen } from '@/store/model-visibility'
import { startManualOnboarding } from '@/store/onboarding'
import { $activeSessionId, $gatewayState, $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionTiles } from '@/store/session-states'
import { isAuxiliaryWindow } from '@/store/windows'

import type { ProviderSettingsOwner } from './settings/provider-settings-route'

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
  const activeSessionId = useStore($activeSessionId)
  const gatewayOpen = useStore($gatewayState) === 'open'
  const open = useStore($modelVisibilityOpen)

  if (!gatewayOpen) {
    return null
  }

  // "Add provider" must configure the gateway and profile of the chat the user
  // is in, not whatever the Settings scope currently points at.
  const openProviderSetup = () => {
    const owner = resolveModelPickerOwner({
      ambientConnectionId: ownerConnectionId,
      ambientProfile: profile,
      focusedStoredSessionId: $focusedStoredSessionId.get(),
      selectedStoredSessionId: $selectedStoredSessionId.get(),
      sessionTiles: $sessionTiles.get()
    })

    const target = modelSetupOwner(owner.connectionId, owner.profile, owner.route?.profile)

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
      ownerConnectionId={ownerConnectionId}
      profile={profile}
      sessionId={activeSessionId}
    />
  )
}
