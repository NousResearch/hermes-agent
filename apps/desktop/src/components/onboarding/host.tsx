import { useStore } from '@nanostores/react'
import { lazy, Suspense, useEffect, useMemo, useRef } from 'react'

import { $gateway, activeGatewayConnectionId } from '@/store/gateway'
import { $setupReadyTick } from '@/store/live-sync'
import {
  $desktopOnboarding,
  clearPendingProviderOAuth,
  type OnboardingContext,
  peekPendingProviderOAuth,
  refreshOnboarding,
  startProviderOAuth
} from '@/store/onboarding'
import { $setupGuidePhase } from '@/store/onboarding-phase'
import { $onboardingSurfaces, onboardingSurfaceActive } from '@/store/onboarding-presence'
import { captureOnboardingScope, requestOnboardingGateway } from '@/store/onboarding-scope'
import { $guideRecovery } from '@/store/setup-guide'
import { $setupGuideOnboarding } from '@/store/shell-policy'

const LazyDesktopOnboardingOverlay = lazy(() =>
  import('./index').then(mod => ({ default: mod.DesktopOnboardingOverlay }))
)

export interface DesktopOnboardingHostProps {
  enabled: boolean
  onCompleted?: () => void
  profile: string
  requestGateway: OnboardingContext['requestGateway']
}

/**
 * Lightweight cold-boot host for `DesktopOnboardingOverlay`.
 *
 * Keeps the readiness check and background `setup.ready` / pending-OAuth
 * listeners mounted from Frame 1, while deferring the ~76 KB onboarding wizard
 * UI (providers, setup guide, forms) until onboarding actually opens.
 */
export function DesktopOnboardingHost({
  enabled,
  onCompleted,
  profile,
  requestGateway
}: DesktopOnboardingHostProps) {
  const onboarding = useStore($desktopOnboarding)
  useStore($onboardingSurfaces)
  const guidePhase = useStore($setupGuidePhase)
  const guideRecovery = useStore($guideRecovery)
  const setupGuide = useStore($setupGuideOnboarding)
  const onCompletedRef = useRef(onCompleted)
  onCompletedRef.current = onCompleted
  useStore($gateway)
  const connectionId = activeGatewayConnectionId()

  const scope = useMemo(
    () => onboarding.targetScope ?? captureOnboardingScope({ connectionId, profile }),
    [onboarding.targetScope, profile, connectionId]
  )

  const ctx = useMemo<OnboardingContext>(
    () => ({
      scope,
      profile: scope.profile ?? undefined,
      requestGateway:
        scope.connectionId || (scope.profile && onboarding.targetScope)
          ? (method, params) => requestOnboardingGateway(scope, method, params)
          : requestGateway,
      onCompleted: () => onCompletedRef.current?.()
    }),
    [onboarding.targetScope, scope, requestGateway]
  )

  useEffect(() => {
    if (enabled || onboarding.requested) {
      void refreshOnboarding(ctx)
    }
  }, [ctx, enabled, onboarding.requested])

  useEffect(
    () =>
      $setupReadyTick.listen(() => {
        const untouched = () => {
          const current = $desktopOnboarding.get()

          return (
            !current.manual &&
            current.configured !== true &&
            current.flow.status === 'idle' &&
            current.mode === 'oauth' &&
            !current.localEndpoint
          )
        }

        if (untouched()) {
          void refreshOnboarding(ctx, untouched)
        }
      }),
    [ctx]
  )

  useEffect(() => {
    if (!onboarding.manual || onboarding.providers === null || onboarding.flow.status !== 'idle') {
      return
    }

    const pendingId = peekPendingProviderOAuth()

    if (!pendingId) {
      return
    }

    const provider = onboarding.providers.find(p => p.id === pendingId)

    if (provider) {
      clearPendingProviderOAuth()
      void startProviderOAuth(provider, ctx)
    } else if (onboarding.providers.length > 0) {
      clearPendingProviderOAuth()
    }
  }, [ctx, onboarding.flow.status, onboarding.manual, onboarding.providers])

  const showSetupGuide = setupGuide && !onboarding.manual && (guidePhase === 'shown' || guideRecovery)

  if (!showSetupGuide) {
    if (!onboarding.manual && onboardingSurfaceActive()) {
      return null
    }

    if (onboarding.configured === true && !onboarding.manual && !onboarding.freeTierReady) {
      return null
    }

    if (onboarding.firstRunSkipped && !onboarding.requested && !onboarding.manual && !onboarding.freeTierReady) {
      return null
    }

    if (onboarding.configured === null && !onboarding.manual && !onboarding.freeTierReady) {
      return null
    }
  }

  return (
    <Suspense fallback={null}>
      <LazyDesktopOnboardingOverlay
        enabled={enabled}
        onCompleted={onCompleted}
        profile={profile}
        requestGateway={requestGateway}
      />
    </Suspense>
  )
}
