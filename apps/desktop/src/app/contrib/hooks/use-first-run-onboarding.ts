import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { cloudPrimaryRow } from '@/app/gateway/hooks/cloud-primary'
import { leaveIntro } from '@/components/onboarding/first-run/intro'
import { firstRunIntro } from '@/components/onboarding/first-run/kickoff'
import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import { hasBrowserHostBootstrap, isBrowserHostedDesktop } from '@/lib/platform'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { activeGatewayRoute, isActivePrimary, useGatewayActivationEpoch } from '@/store/gateway'
import { dialedGatewayModeFor } from '@/store/gateway-dialed-mode'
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
import { isSessionOwnerRoute, type SessionOwnerRoute } from '@/store/session-request-router'
import { ownerConnectionMode } from '@/store/session-states'
import { decideOnboarding as decideSetupGuide } from '@/store/setup-guide'
import { $setupGuideOnboarding } from '@/store/shell-policy'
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

// onboarding.state goes to this owner (the session RPC dispatcher), so the primary's mode never stands in
// for it. The owner's dialed socket outranks its route mode and the registry's connection kind: a per-profile
// remote override on the local entry dials a remote backend, while Bot Mode stamps the route's mode from the
// connection alone. Until the window's gateway opens, the registry or a socket may still name an unknown
// owner; once it is open, an owner still unknown skips the check. Waiting longer would hold the boot overlay
// with no Continue (only decideOnboarding arms it), for good if the registry read never lands.
function ownerRouteMode(
  owner: SessionOwnerRoute,
  connection: Pick<HermesConnection, 'connectionId' | 'mode'> | null,
  primaryRoute: PrimaryGatewayRoute,
  gatewayOpen: boolean
): 'local' | 'remote' | null {
  const mode =
    dialedGatewayModeFor(owner.connectionId, owner.profile) ??
    ownerConnectionMode(owner) ??
    modeForConnection(owner.connectionId, owner.profile, connection, primaryRoute)

  return mode ?? (gatewayOpen ? 'remote' : null)
}

function resolveOnboardingTargetMode(
  connection: Pick<HermesConnection, 'connectionId' | 'mode'> | null,
  primaryRoute: PrimaryGatewayRoute,
  focusedStoredSessionId: null | string,
  gatewayOpen: boolean,
  _registry: DesktopConnectionsRegistry | null,
  _activationEpoch: number
): 'local' | 'remote' | null {
  const owner = sessionRpcOwner(focusedStoredSessionId)

  if (isSessionOwnerRoute(owner)) {
    return ownerRouteMode(owner, connection, primaryRoute, gatewayOpen)
  }

  if (typeof owner === 'string' && owner.trim()) {
    const profileMode = modeForConnection(null, owner, connection, primaryRoute)

    if (profileMode) {
      return profileMode
    }
  }

  if (isActivePrimary()) {
    // Primary route survives selectionRevision races where publish(conn) was skipped. A Cloud machine
    // primary is remote before its first dial answers: the app start never waits on that dial (asleep
    // or cold-starting) to learn there is no first-run check to hold the shell for.
    return primaryRoute.mode ?? connection?.mode ?? (cloudPrimaryRow() ? 'remote' : null)
  }

  const activeRoute = activeGatewayRoute()

  return modeForConnection(activeRoute.connectionId, activeRoute.profile, connection, primaryRoute)
}

export function useFirstRunOnboarding(request: OnboardingRequest, open: OnboardingResume, gatewayOpen: boolean): void {
  const connection = useStore($connection)
  const primaryRoute = useStore($primaryGatewayRoute)
  const focusedStoredSessionId = useStore($focusedStoredSessionId)
  const gatewaySwitching = useStore($gatewaySwitching)
  // Re-resolves when the registry lands, so an owner it names stops waiting.
  const registry = useStore($connectionsRegistry)
  const activationEpoch = useGatewayActivationEpoch()
  const setupGuide = useStore($setupGuideOnboarding)
  const lastMode = useRef<boolean | null>(null)
  const skipByHost = !isMainWindow() || hasBrowserHostBootstrap() || isBrowserHostedDesktop()

  const targetMode =
    skipByHost || gatewaySwitching
      ? null
      : resolveOnboardingTargetMode(
          connection,
          primaryRoute,
          focusedStoredSessionId,
          gatewayOpen,
          registry,
          activationEpoch
        )

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- previous processed mode detects transitions; never read as current state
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
      const switched = lastMode.current !== null && lastMode.current !== setupGuide
      lastMode.current = setupGuide

      if (setupGuide) {
        leaveIntro()
        void decideSetupGuide(request, switched)
      } else {
        void decideOnboarding(request, open, { intro: firstRunIntro(), freshLaunch: !switched }, switched)
      }
    }
  }, [gatewayOpen, gatewaySwitching, open, request, setupGuide, skipByHost, targetMode])

  useEffect(() => {
    if (!isMainWindow()) {
      return
    }

    $onboardingChatOpener.set(open)

    return () => $onboardingChatOpener.set(null)
  }, [open])
}
