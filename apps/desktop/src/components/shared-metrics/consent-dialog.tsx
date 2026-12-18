import { useStore } from '@nanostores/react'
import { lazy, Suspense, useEffect, useId, useMemo, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  preventCloseButtonAutoFocus
} from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { ChevronDown } from '@/lib/icons'
import { $tourActive } from '@/lib/tour/tour-active'
import { cn } from '@/lib/utils'
import { requestGatewayForAgent } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import { $desktopOnboarding } from '@/store/onboarding'
import { $onboardingSurfaceClear } from '@/store/onboarding-presence'
import { normalizeProfileKey } from '@/store/profile'
import {
  $sharedMetricsConsent,
  $sharedMetricsDetailsOpen,
  answerSharedMetricsOffer,
  closeSharedMetricsDetails,
  readSharedMetricsConsent,
  SHARED_METRICS_DOCS_URL,
  type SharedMetricsChoice,
  sharedMetricsOfferPending,
  sharedMetricsProfileRequester
} from '@/store/shared-metrics'
import { usePortalShell } from '@/store/shell-variant'

interface SharedMetricsConsentDialogProps {
  /** The focused gateway is open. */
  enabled: boolean
  /** Re-ask per profile: each profile keeps its own opt-ins and install ID. */
  profile: string
}

const LazyUsageStatsDialog = lazy(() =>
  import('@/app/discovery/usage-stats-dialog').then(mod => ({ default: mod.UsageStatsDialog }))
)
const LazyDocsLink = lazy(() => import('@/components/onboarding/flow').then(mod => ({ default: mod.DocsLink })))

const CHOICE_ORDER: readonly SharedMetricsChoice[] = ['share', 'off']

/**
 * Owner of the one-time shared-metrics question, the Desktop twin of `hermes
 * setup`'s Shared Metrics section. It reads the focused profile's answer once
 * first-run onboarding is out of the way; an unanswered profile gets an OFFER in
 * the composer status stack (`SharedMetricsConsentStrip`), never a modal — a
 * healthy install opens straight to chat. An answer given in the CLI (or here,
 * or in Settings) is the same config keys, so nobody is asked twice. This host
 * also paints the "What is collected" details the strip opens on request:
 * two equal choices, neither preselected or focused, and closing it decides
 * nothing (the strip stays until answered).
 */
export function SharedMetricsConsentDialog({ enabled, profile: fallbackProfile }: SharedMetricsConsentDialogProps) {
  const scope = useStore($apiRequestScope)
  const profile = normalizeProfileKey(scope.profile ?? fallbackProfile)

  return <SharedMetricsConsentDialogForOwner connectionId={scope.connectionId} enabled={enabled} key={JSON.stringify([scope.connectionId, profile])} profile={profile} />
}

interface SharedMetricsConsentDialogOwnerProps extends SharedMetricsConsentDialogProps {
  connectionId: string | null
}

function SharedMetricsConsentDialogForOwner({ connectionId, enabled, profile }: SharedMetricsConsentDialogOwnerProps) {
  const { t } = useI18n()
  const copy = t.sharedMetrics
  const onboarding = useStore($desktopOnboarding)
  const surfaceClear = useStore($onboardingSurfaceClear)
  const tourActive = useStore($tourActive)
  const detailsId = useId()
  const consent = useStore($sharedMetricsConsent)
  const detailsOpen = useStore($sharedMetricsDetailsOpen)
  const [expanded, setExpanded] = useState(true)
  const [saving, setSaving] = useState(false)
  const portal = usePortalShell()

  const scopedRequest = useMemo(
    () => sharedMetricsProfileRequester(
      <T,>(method: string, params: Record<string, unknown> = {}) =>
        requestGatewayForAgent<T>(connectionId, profile, method, params),
      profile
    ),
    [connectionId, profile]
  )

  // Never over the provider picker, the free-tier welcome, onboarding or a tour on screen:
  // the question belongs to the moment after setup.
  const onboardingSettled =
    (onboarding.configured === true || onboarding.firstRunSkipped) &&
    !onboarding.manual &&
    !onboarding.freeTierReady &&
    surfaceClear &&
    !tourActive

  const ready = enabled && onboardingSettled

  useEffect(() => {
    $sharedMetricsConsent.set(null)

    if (!ready) {
      return
    }

    let cancelled = false

    void readSharedMetricsConsent(scopedRequest).then(next => {
      if (!cancelled) {
        $sharedMetricsConsent.set(next)
      }
    })

    return () => void (cancelled = true)
  }, [ready, profile, scopedRequest])

  if (!ready || !detailsOpen || !sharedMetricsOfferPending(consent)) {
    return null
  }

  const choose = async (choice: SharedMetricsChoice) => {
    if (saving) {
      return
    }

    setSaving(true)

    try {
      await answerSharedMetricsOffer(scopedRequest, choice, `${connectionId ?? ''}|${profile}`)
    } catch (err) {
      notifyError(err, copy.saveFailed)
    } finally {
      setSaving(false)
    }
  }

  // The redesign asks in the chat sidebar and explains in its own short dialog; the rules above hold.
  if (portal) {
    const reask = consent?.reask === true

    return (
      <Suspense fallback={null}>
        <LazyUsageStatsDialog choose={choose} onClose={closeSharedMetricsDetails} reask={reask} saving={saving} />
      </Suspense>
    )
  }

  return (
    <Dialog onOpenChange={open => $sharedMetricsDetailsOpen.set(open)} open>
      <DialogContent className="max-w-md" onOpenAutoFocus={preventCloseButtonAutoFocus}>
        <DialogHeader>
          <DialogTitle>{copy.dialogTitle}</DialogTitle>
          <DialogDescription>{copy.consentBody}</DialogDescription>
        </DialogHeader>

        <div className="grid gap-2">
          <button
            aria-controls={detailsId}
            aria-expanded={expanded}
            className="flex w-fit items-center gap-1 text-sm font-medium text-(--ui-text-secondary) hover:text-(--ui-text-primary)"
            onClick={() => setExpanded(value => !value)}
            type="button"
          >
            <ChevronDown className={cn('size-3.5 transition-transform', expanded ? 'rotate-0' : '-rotate-90')} />
            {copy.whatIsCollected}
          </button>
          {expanded ? (
            <div
              className="rounded-lg bg-(--ui-bg-tertiary)/40 px-3 py-2.5 text-[0.8125rem] leading-5 text-(--ui-text-secondary)"
              id={detailsId}
            >
              <ul className="list-disc space-y-0.5 pl-5">
                <li>{copy.collectedActivity}</li>
                <li>{copy.collectedModels}</li>
                <li>{copy.collectedNames}</li>
                <li>{copy.collectedUsage}</li>
                <li>{copy.collectedMilestones}</li>
                <li>{copy.collectedReliability}</li>
                <li>{copy.collectedMachine}</li>
              </ul>
            </div>
          ) : null}
        </div>

        <div className="grid gap-2 text-[0.8125rem] leading-5 text-(--ui-text-secondary)">
          <p>{copy.sending}</p>
          <div>
            <Suspense fallback={null}>
              <LazyDocsLink href={SHARED_METRICS_DOCS_URL}>{copy.readDocs}</LazyDocsLink>
            </Suspense>
          </div>
        </div>

        <div className="grid gap-2">
          {CHOICE_ORDER.map(choice => (
            <Button disabled={saving} key={choice} onClick={() => void choose(choice)} type="button" variant="outline">
              {copy[choice]}
            </Button>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  )
}
