import { type ComponentProps, lazy, Suspense } from 'react'

import { FreeTierSignInDialog } from '@/components/free-tier/sign-in-dialog'
import { DesktopOnboardingHost, type DesktopOnboardingHostProps } from '@/components/onboarding/host'
import { OnboardingEnd } from '@/components/onboarding/onboarding-end'
import { SharedMetricsConsentDialog } from '@/components/shared-metrics/consent-dialog'
import { isAuxiliaryWindow } from '@/store/windows'

const LazyDesktopInstallOverlay = lazy(() =>
  import('@/components/desktop-install-overlay').then(m => ({ default: m.DesktopInstallOverlay }))
)

type MainWindowOverlaysProps = Pick<
  DesktopOnboardingHostProps,
  'enabled' | 'profile' | 'requestGateway' | 'onCompleted'
> &
  Pick<ComponentProps<typeof FreeTierSignInDialog>, 'onSelectModel'>

/** App-level prompts stay available even when the user hides all shell chrome. */
export function MainWindowOverlays({
  enabled,
  profile,
  requestGateway,
  onSelectModel,
  onCompleted
}: MainWindowOverlaysProps) {
  if (isAuxiliaryWindow()) {
    return null
  }

  const hasDesktopBootstrap =
    typeof window !== 'undefined' && typeof window.hermesDesktop?.getBootstrapState === 'function'

  return (
    <>
      {hasDesktopBootstrap && (
        <Suspense fallback={null}>
          <LazyDesktopInstallOverlay />
        </Suspense>
      )}
      <DesktopOnboardingHost
        enabled={enabled}
        onCompleted={onCompleted}
        profile={profile}
        requestGateway={requestGateway}
      />
      <OnboardingEnd />
      <SharedMetricsConsentDialog enabled={enabled} profile={profile} />
      <FreeTierSignInDialog onSelectModel={onSelectModel} />
    </>
  )
}
