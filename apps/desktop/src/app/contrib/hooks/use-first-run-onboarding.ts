import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { firstRunIntro } from '@/components/onboarding/first-run/kickoff'
import type { HermesConnection } from '@/global'
import { hasBrowserHostBootstrap, isBrowserHostedDesktop } from '@/lib/platform'
import { activeGatewayRoute, dialedGatewayModeFor, isActivePrimary, useGatewayActivationEpoch } from '@/store/gateway'
import { $primaryGatewayRoute, type PrimaryGatewayRoute } from '@/store/gateway-primary-route'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { markOnboardingDecided } from '@/store/onboarding-presence'
import {
  $onboardingChatOpener,
  decideOnboarding,
  type OnboardingRequest,
  type OnboardingResume
} from '@/store/onboarding-run'
import { $connection } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { isSessionOwnerRoute } from '@/store/session-request-router'
import { isMainWindow } from '@/store/windows'

import { sessionRpcOwner } from '../session-rpc-dispatcher'

function modeForConnection(
  connectionId: null | string,
  profile: string,
  connection: Pick<HermesConnection, 'connectionId' | 'mode'> | null,
  primaryRoute: PrimaryGatewayRoute
): 'local' | 'remote' | null {
  const dialed = dialedGatewayModeFor(connectionId, profile)

  if (dialed) {
    return dialed
  }

  if (connectionId && primaryRoute.connectionId === connectionId && primaryRoute.mode) {
    return primaryRoute.mode
  }

  if (connection?.mode && (!connectionId || !connection.connectionId || connection.connectionId === connectionId)) {
    return connection.mode
  }

  return null
}

function resolveOnboardingTargetMode(
  connection: Pick<HermesConnection, 'connectionId' | 'mode'> | null,
  primaryRoute: PrimaryGatewayRoute,
  focusedStoredSessionId: null | string,
  _activationEpoch: number
): 'local' | 'remote' | null {
  const owner = sessionRpcOwner(focusedStoredSessionId)

  if (isSessionOwnerRoute(owner)) {
    const ownerMode = owner.mode ?? modeForConnection(owner.connectionId, owner.profile, connection, primaryRoute)

    if (ownerMode) {
      return ownerMode
    }
  } else if (typeof owner === 'string' && owner.trim()) {
    const profileMode = modeForConnection(null, owner, connection, primaryRoute)

    if (profileMode) {
      return profileMode
    }
  }

  if (isActivePrimary()) {
    // Primary route survives selectionRevision races where publish(conn) was skipped.
    return primaryRoute.mode ?? connection?.mode ?? null
  }

  const activeRoute = activeGatewayRoute()

  return modeForConnection(activeRoute.connectionId, activeRoute.profile, connection, primaryRoute)
}

export function useFirstRunOnboarding(request: OnboardingRequest, open: OnboardingResume, gatewayOpen: boolean): void {
  const connection = useStore($connection)
  const primaryRoute = useStore($primaryGatewayRoute)
  const focusedStoredSessionId = useStore($focusedStoredSessionId)
  const gatewaySwitching = useStore($gatewaySwitching)
  const activationEpoch = useGatewayActivationEpoch()
  const skipByHost = !isMainWindow() || hasBrowserHostBootstrap() || isBrowserHostedDesktop()

  const targetMode =
    skipByHost || gatewaySwitching
      ? null
      : resolveOnboardingTargetMode(connection, primaryRoute, focusedStoredSessionId, activationEpoch)

  useEffect(() => {
    if (skipByHost) {
      markOnboardingDecided()

      return
    }

    if (gatewaySwitching) {
      return
    }

    if (targetMode === 'remote') {
      markOnboardingDecided()
    } else if (targetMode === 'local' && gatewayOpen) {
      void decideOnboarding(request, open, { intro: firstRunIntro() })
    }
  }, [gatewayOpen, gatewaySwitching, open, request, skipByHost, targetMode])

  useEffect(() => {
    if (!isMainWindow()) {
      return
    }

    $onboardingChatOpener.set(open)

    return () => $onboardingChatOpener.set(null)
  }, [open])
}
