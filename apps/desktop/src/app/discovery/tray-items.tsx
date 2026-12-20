import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { type ComponentType, createContext, use, useEffect } from 'react'
import { useNavigate } from 'react-router'

import { FreeTierNoticePill } from '@/components/free-tier/notice-pill'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { X } from '@/lib/icons'
import { $backendUpdateWait } from '@/store/backend-update-wait'
import { $checkInReopenable, reopenCheckIn } from '@/store/check-in'
import { $cronJobs } from '@/store/cron'
import { $firstTimeSplashReopenable, reopenFirstTimeSplash } from '@/store/first-time-splash'
import { $freeTierRoute } from '@/store/free-tier'
import { $trayFreeTierNotice, dismissFreeTierNotice, sanitizePortalNoticeUrl } from '@/store/free-tier-notices'
import { openFreeTierSignIn } from '@/store/free-tier-sign-in'
import {
  $mobileAppPlan,
  $mobileAppPlanEpoch,
  $mobileAppRoute,
  checkMobileAppPaidPlan,
  cloudMoveApplies,
  HERMES_MOBILE_URL,
  mobileAppPaidHere
} from '@/store/mobile-app-notice'
import { $newVersionReady } from '@/store/new-version'
import { createNotificationTray, type TrayItemSource, type TrayItemState } from '@/store/notification-tray'
import { $renameSplashReopenable, reopenRenameSplash } from '@/store/rename-splash'
import { $connection, $gatewayState } from '@/store/session'
import { $updateSignal } from '@/store/update-signal'
import { $backendUpdateApply, $updateOverlayOpen, openUpdateOverlayFor, startActiveUpdate } from '@/store/updates'
import { $usageStatsOfferPlace, clearUsageStatsOffer, openUsageStatsDetails } from '@/store/usage-stats-offer'
import { $signUpRequired, startSignUp } from '@/store/visitor-access'

import { openMachinesSettings } from '../redesign/portal-update-row'
import { CRON_ROUTE, NEW_CHAT_ROUTE } from '../routes'
import { latestRoutineResult, routineTitle } from '../routines/routine-model'
import { useAgentLabel } from '../routines/routine-parts'
import { formatMoment } from '../routines/routine-schedule'
import { refOf, selectRoutine } from '../routines/routines-store'
import { TRANSFER_SETTINGS_HREF } from '../settings/backup-palette'
import { useBillingApi } from '../settings/billing/api'

import { useDiscoveryCopy } from './discovery-copy'
import { useFirstTimeCopy } from './first-time-copy'
import { useUsageStatsCopy } from './usage-stats-copy'

export interface TrayCardProps {
  /** Closes the tray: call it before an action that takes the person somewhere else. */
  close: () => void
  /** Closes the tray and gives focus back to the bell: for an item that removes itself. */
  dismiss: () => void
  /** The item had news the person had not seen when the tray opened. */
  unseen: boolean
}

/** One entry of the notifications tray. Add an item by appending a definition to {@link TRAY_ITEMS};
 *  the tray, its bell and what counts as seen need no change. */
export interface TrayItemDefinition extends TrayItemSource {
  Card: ComponentType<TrayCardProps>
}

/** Takes the row's own item out of the tray (the tray provides it per row): every row can be
 *  dismissed without each item wiring it. */
export const TrayItemClearContext = createContext<(() => void) | null>(null)

interface TrayCardViewProps {
  /** The row's glyph: a codicon name. */
  glyph: string
  title: string
  description?: string
  action: { label: string; run: () => void }
  /** A second way on, listed under the first in the same row language. */
  secondaryAction?: { label: string; run: () => void }
  /** What the row's × does and says, for an item that has its own way out (it answers a question,
   *  say). Every other row's × clears it from the tray until it has news again. */
  clear?: { label: string; run: () => void }
  unseen: boolean
}

/** The tray's one row shape (Figma E6 18677:29931): a glyph, the title and its line, the action at
 *  the end with its chevron, in the welcome card's row language. Items compose it so every entry
 *  reads alike; an item that needs a different shape renders its own. */
export function TrayCard({
  action,
  clear: ownClear,
  description,
  glyph,
  secondaryAction,
  title,
  unseen
}: TrayCardViewProps) {
  const copy = useDiscoveryCopy()
  const clearFromTray = use(TrayItemClearContext)
  const clear = ownClear ?? (clearFromTray && { label: copy.tray.dismiss, run: clearFromTray })

  const actionButton = ({ label, run }: { label: string; run: () => void }) => (
    <Button
      className="discovery-check-in-action discovery-tray-card-action"
      key={label}
      onClick={run}
      size="inline"
      variant="text"
    >
      {label}
      <Codicon aria-hidden className="discovery-check-in-chevron" name="chevron-right" />
    </Button>
  )

  return (
    <article className="discovery-tray-card" data-slot="tray-card" data-unseen={unseen || undefined}>
      <Codicon aria-hidden className="discovery-welcome-glyph" name={glyph} />
      <div className="discovery-welcome-place-text">
        <h3 className="discovery-welcome-place-name discovery-tray-card-title">
          {title}
          {unseen && <Badge variant="default">{copy.tray.newBadge}</Badge>}
        </h3>
        {description && <p className="discovery-welcome-place-line">{description}</p>}
      </div>
      {secondaryAction ? (
        <div className="discovery-tray-card-actions">
          {actionButton(action)}
          {actionButton(secondaryAction)}
        </div>
      ) : (
        actionButton(action)
      )}
      {clear && (
        <Tip label={clear.label}>
          <Button
            aria-label={clear.label}
            className="discovery-tray-card-clear"
            onClick={clear.run}
            size="icon-xs"
            variant="ghost"
          >
            <X />
          </Button>
        </Tip>
      )}
    </article>
  )
}

/** The waiting update (store/update-signal.ts), while nothing is installing it: the rail's update row
 *  carries the install itself. */
const $pendingUpdate = computed($updateSignal, signal =>
  signal && signal.phase !== 'installing' ? { news: signal.news, target: signal.target } : null
)

function AppUpdateCard({ close, unseen }: TrayCardProps) {
  const copy = useDiscoveryCopy().updateItem

  return (
    <TrayCard
      action={{
        label: copy.action,
        run: () => {
          close()
          const target = $pendingUpdate.get()?.target

          // An update waiting on another saved machine is that machine's own Update, on Settings ▸ Machines.
          if (target === 'machines') {
            openMachinesSettings()
          } else {
            startActiveUpdate(target)
          }
        }
      }}
      description={copy.description}
      glyph="zap"
      title={copy.title}
      unseen={unseen}
    />
  )
}

const $backendUpdateWaitItem = computed(
  [$backendUpdateApply, $backendUpdateWait, $updateOverlayOpen],
  (apply, wait, overlayOpen) => {
    if (!apply.applying || !wait.waitingForIdle || overlayOpen) {
      return null
    }

    return { news: `waiting:${wait.activeWork.length}` }
  }
)

function BackendUpdateWaitCard({ close, unseen }: TrayCardProps) {
  const { t } = useI18n()
  const wait = useStore($backendUpdateWait)
  const count = wait.activeWork.length

  return (
    <TrayCard
      action={{
        label: t.updates.wait.pillHint(count),
        run: () => {
          close()
          openUpdateOverlayFor('backend')
        }
      }}
      description={t.updates.wait.pillTooltip(Math.max(1, count))}
      glyph="clock"
      title={t.updates.wait.waitingTitle}
      unseen={unseen}
    />
  )
}

function NewVersionCard({ unseen }: TrayCardProps) {
  const copy = useDiscoveryCopy().newVersion

  return (
    <TrayCard
      action={{ label: copy.refresh, run: () => window.location.reload() }}
      description={copy.description}
      glyph="zap"
      title={copy.title}
      unseen={unseen}
    />
  )
}

function RenameSplashCard({ close, unseen }: TrayCardProps) {
  const copy = useDiscoveryCopy().renameItem
  const navigate = useNavigate()

  return (
    <TrayCard
      action={{
        label: copy.action,
        run: () => {
          close()
          reopenRenameSplash()
          navigate(NEW_CHAT_ROUTE)
        }
      }}
      description={copy.description}
      glyph="robot"
      title={copy.title}
      unseen={unseen}
    />
  )
}

/** Sign up (Onboarding 18695:19432), for as long as it is required: news until the tray has been opened.
 *  A sign up that came back without signing the visitor in has its own screen (sign-in-recovery.tsx). */
const $signUpItem = computed($signUpRequired, required => (required ? { news: 'v1' } : null))

function SignUpCard({ close, unseen }: TrayCardProps) {
  const copy = useFirstTimeCopy()

  return (
    <TrayCard
      action={{
        label: copy.tray.signUp.action,
        run: () => {
          close()
          startSignUp('tray')
        }
      }}
      description={copy.tray.signUp.description}
      glyph="account"
      title={copy.tray.signUp.title}
      unseen={unseen}
    />
  )
}

function FirstTimeSplashCard({ close, unseen }: TrayCardProps) {
  const copy = useFirstTimeCopy().tray.meet
  const navigate = useNavigate()

  return (
    <TrayCard
      action={{
        label: copy.action,
        run: () => {
          close()
          reopenFirstTimeSplash()
          navigate(NEW_CHAT_ROUTE)
        }
      }}
      description={copy.description}
      glyph="sparkle"
      title={copy.title}
      unseen={unseen}
    />
  )
}

/** The check-in Dismiss put away (store/check-in.ts): Open brings it back on a new chat. */
function CheckInCard({ close, unseen }: TrayCardProps) {
  const copy = useFirstTimeCopy().tray.checkIn
  const navigate = useNavigate()

  return (
    <TrayCard
      action={{
        label: copy.action,
        run: () => {
          close()
          reopenCheckIn()
          navigate(NEW_CHAT_ROUTE)
        }
      }}
      description={copy.description}
      glyph="comment"
      title={copy.title}
      unseen={unseen}
    />
  )
}

/** The usage-stats question the sidebar card put away (store/usage-stats-offer.ts): listed until it
 *  is answered or cleared, news once. Review opens the short dialog, which can answer it. */
const $usageStatsItem = computed($usageStatsOfferPlace, place => (place === 'tray' ? { news: 'v1' } : null))

function UsageStatsCard({ close, dismiss, unseen }: TrayCardProps) {
  const copy = useUsageStatsCopy().tray

  return (
    <TrayCard
      action={{
        label: copy.action,
        run: () => {
          close()
          openUsageStatsDetails()
        }
      }}
      clear={{
        label: copy.clear,
        run: () => {
          dismiss()
          clearUsageStatsOffer()
        }
      }}
      description={copy.description}
      glyph="graph"
      title={copy.title}
      unseen={unseen}
    />
  )
}

/** An optional free-tier notice the backend attached to its status read (Figma 666:1406 §4.1,
 *  4.2d, 4.4): the tray's own row shape — a glyph, the notice's title and line, an optional tone
 *  pill and the solid "Upgrade plan" action (755:1789, 755:1899, 755:1810). The row is news while
 *  the notice is active; its × records the notice as dismissed everywhere. */
const $freeTierNoticeItem = computed($trayFreeTierNotice, notice => (notice ? { news: notice.id } : null))

function FreePlanNoticeCard({ close, dismiss, unseen }: TrayCardProps) {
  const notice = useStore($trayFreeTierNotice)
  const copy = useDiscoveryCopy()
  const { t } = useI18n()

  if (!notice) {
    return null
  }

  const tone = notice.tone ?? 'neutral'
  const ctaUrl = sanitizePortalNoticeUrl(notice.ctaUrl)

  return (
    <article
      className="discovery-tray-notice"
      data-slot="tray-notice"
      data-tone={tone}
      data-unseen={unseen || undefined}
    >
      <Codicon aria-hidden className="discovery-tray-notice-glyph" name="info" />
      <div className="discovery-tray-notice-text">
        {notice.badge && <FreeTierNoticePill tone={tone}>{notice.badge}</FreeTierNoticePill>}
        <h3 className="discovery-tray-notice-title">
          {notice.title}
          {unseen && <Badge variant="default">{copy.tray.newBadge}</Badge>}
        </h3>
        {notice.body && <p className="discovery-tray-notice-line">{notice.body}</p>}
        <button
          className="discovery-tray-notice-action"
          onClick={() => {
            close()

            if (ctaUrl) {
              openExternalLink(ctaUrl)

              return
            }

            openFreeTierSignIn()
          }}
          type="button"
        >
          {notice.ctaLabel ?? t.common.continue}
        </button>
      </div>
      {notice.dismissible !== false && (
        <Tip label={copy.tray.dismiss}>
          <Button
            aria-label={copy.tray.dismiss}
            className="discovery-tray-notice-clear"
            onClick={() => {
              dismissFreeTierNotice(notice)
              dismiss()
            }}
            size="icon-xs"
            variant="ghost"
          >
            <X />
          </Button>
        </Tip>
      )}
    </article>
  )
}

/** The newest routine run with a result to show (routine-model.ts): silent ticks never reach it. */
const $routineResult = computed($cronJobs, jobs => latestRoutineResult(jobs))

const $routineResultItem = computed($routineResult, result => (result ? { news: result.revision } : null))

/** A routine finished with a result: Open puts the person on that routine's page, where its run
 *  history holds the full output. Dismissing hides this run; the next one is news again. */
function RoutineResultCard({ close, unseen }: TrayCardProps) {
  const result = useStore($routineResult)
  const copy = useDiscoveryCopy().routineResult
  const agentLabel = useAgentLabel()
  const { locale } = useI18n()
  const navigate = useNavigate()

  if (!result) {
    return null
  }

  const { job } = result
  const agent = agentLabel(job.profile ?? '')
  const when = job.last_run_at ? formatMoment(job.last_run_at, locale) : ''

  return (
    <TrayCard
      action={{
        label: copy.action,
        run: () => {
          close()
          selectRoutine(refOf(job))
          navigate(CRON_ROUTE)
        }
      }}
      description={when ? copy.description(agent, when) : agent}
      glyph="clock"
      title={routineTitle(job)}
      unseen={unseen}
    />
  )
}

/** Hermes Mobile is out (store/mobile-app-notice.ts): news once for every install that reaches this
 *  version, listed while a backend whose agents the phone could reach is connected. Its × clears it
 *  for good: the token never changes, and the tray keeps it while the item is away. */
const $mobileAppItem = computed($gatewayState, (state): null | TrayItemState =>
  state === 'open' ? { news: 'v1' } : null
)

/** The mobile app's download page, and for a person on a paid Nous Portal plan a way to move their
 *  agents to Hermes Cloud, where they stay on for the app. The plan is read while the row shows,
 *  again for each route or account the window moves to. */
function MobileAppCard({ close, unseen }: TrayCardProps) {
  const copy = useDiscoveryCopy().mobileApp
  const api = useBillingApi()
  const navigate = useNavigate()
  const plan = useStore($mobileAppPlan)
  const epoch = useStore($mobileAppPlanEpoch)
  const connection = useStore($connection)
  const freeTierRoute = useStore($freeTierRoute)
  const route = useStore($mobileAppRoute)
  // A boolean, not the descriptor: window state (fullscreen, maximize) rides on it too.
  const cloudApplies = cloudMoveApplies(connection)
  const offerCloud = mobileAppPaidHere(plan, route, connection)

  useEffect(() => {
    void checkMobileAppPaidPlan({ fetchSubscriptionState: api.fetchSubscriptionState })
  }, [api, cloudApplies, epoch, freeTierRoute, route])

  return (
    <TrayCard
      action={{
        label: copy.action,
        run: () => {
          close()
          openExternalLink(HERMES_MOBILE_URL)
        }
      }}
      description={offerCloud ? copy.cloudDescription : copy.description}
      glyph="device-mobile"
      secondaryAction={
        offerCloud
          ? {
              label: copy.cloudAction,
              run: () => {
                close()
                void navigate(TRANSFER_SETTINGS_HREF)
              }
            }
          : undefined
      }
      title={copy.title}
      unseen={unseen}
    />
  )
}

/** The tray's items, in the order they list. */
export const TRAY_ITEMS: readonly TrayItemDefinition[] = [
  { id: 'sign-up', $state: $signUpItem, Card: SignUpCard },
  { id: 'routine-result', $state: $routineResultItem, Card: RoutineResultCard },
  { id: 'app-update', $state: $pendingUpdate, Card: AppUpdateCard },
  { id: 'backend-update-wait', $state: $backendUpdateWaitItem, Card: BackendUpdateWaitCard },
  { id: 'usage-stats', $state: $usageStatsItem, Card: UsageStatsCard },
  { id: 'free-tier-notice', $state: $freeTierNoticeItem, Card: FreePlanNoticeCard },
  {
    id: 'new-version',
    $state: computed($newVersionReady, ready => (ready ? { news: 'ready' } : null)),
    Card: NewVersionCard
  },
  // Once seen, the splash's entry is news once more: the splash says it can be found here.
  {
    id: 'rename-splash',
    $state: computed($renameSplashReopenable, reopenable => (reopenable ? { news: 'v1' } : null)),
    Card: RenameSplashCard
  },
  // The same for the first-time splash, which says it can be found here too.
  {
    id: 'first-time-splash',
    $state: computed($firstTimeSplashReopenable, reopenable => (reopenable ? { news: 'v1' } : null)),
    Card: FirstTimeSplashCard
  },
  // The check-in Dismiss put away, until it is answered.
  {
    id: 'check-in',
    $state: computed($checkInReopenable, reopenable => (reopenable ? { news: 'v1' } : null)),
    Card: CheckInCard
  },
  { id: 'mobile-app', $state: $mobileAppItem, Card: MobileAppCard, keepWhileAbsent: true }
]

export const notificationTray = createNotificationTray(TRAY_ITEMS)
