import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { type ComponentType, createContext, use, useEffect, useId } from 'react'
import { useNavigate } from 'react-router'

import { FreeTierNoticePill } from '@/components/free-tier/notice-pill'
import { Button } from '@/components/ui/button'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { HOVERABLE_TIP_DELAY_MS, Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { X } from '@/lib/icons'
import { relativeTime } from '@/lib/time'
import { $backendUpdateWait } from '@/store/backend-update-wait'
import { $checkInReopenable, reopenCheckIn } from '@/store/check-in'
import { $cronJobs } from '@/store/cron'
import {
  dismissEditorialNotice,
  type EditorialNotice,
  editorialNoticeGlyph,
  markEditorialNoticeSeen,
  sanitizeEditorialNoticeUrl
} from '@/store/editorial-notices'
import { $firstTimeSplashReopenable, reopenFirstTimeSplash } from '@/store/first-time-splash'
import { $freeTierRoute } from '@/store/free-tier'
import {
  $trayFreeTierNotice,
  dismissFreeTierNotice,
  type FreeTierNoticeTone,
  sanitizePortalNoticeUrl
} from '@/store/free-tier-notices'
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
import { $activePluginReviews, pluginReviewOwnerKey } from '@/store/plugin-update-reviews'
import { $renameSplashReopenable, reopenRenameSplash } from '@/store/rename-splash'
import { $connection, $gatewayState } from '@/store/session'
import { $portalShell } from '@/store/shell-variant'
import { $updateSignal } from '@/store/update-signal'
import { $backendUpdateApply, $updateOverlayOpen, openUpdateOverlayFor, startActiveUpdate } from '@/store/updates'
import { $usageStatsOfferPlace, clearUsageStatsOffer, openUsageStatsDetails } from '@/store/usage-stats-offer'
import { $signUpRequired, startSignUp } from '@/store/visitor-access'

import { agentPluginUpdatesHref } from '../agent-settings/agent-page-route'
import { machinesLabel, openMachinesSettings } from '../redesign/portal-update-row'
import { CRON_ROUTE, NEW_CHAT_ROUTE } from '../routes'
import { latestRoutineResult, routineTitle } from '../routines/routine-model'
import { useAgentLabel } from '../routines/routine-parts'
import { refOf, selectRoutine } from '../routines/routines-store'
import { TRANSFER_SETTINGS_HREF } from '../settings/backup-palette'
import { useBillingApi } from '../settings/billing/api'
import { useMachineVersionCopy } from '../settings/machine-version-copy'

import { useDiscoveryCopy } from './discovery-copy'
import { useFirstTimeCopy } from './first-time-copy'
import { MOBILE_APP_DOWNLOAD_URL, type TrayCardQr, TrayQrAttachment } from './tray-qr'
import { useUsageStatsCopy } from './usage-stats-copy'

export interface TrayCardProps {
  /** Closes the tray: call it before an action that takes the person somewhere else. */
  close: () => void
  /** Closes the tray and gives focus back to the bell: for an item that removes itself. */
  dismiss: () => void
  /** The item had news the person had not seen when the tray opened. */
  unseen: boolean
}

export type TraySection = 'app-updates' | 'from-hermes'

/** One entry of the notifications tray. Add an item by appending a definition to {@link TRAY_ITEMS};
 *  the tray, its bell and what counts as seen need no change. */
export interface TrayItemDefinition extends TrayItemSource {
  Card: ComponentType<TrayCardProps>
  /** Which heading the tray files the row under. */
  section: TraySection
}

/** Takes the row's own item out of the tray (the tray provides it per row): every row can be
 *  dismissed without each item wiring it. */
export const TrayItemClearContext = createContext<(() => void) | null>(null)

/** Marks the row's current announcement read (the tray provides it per row). */
export const TrayItemReadContext = createContext<(() => void) | null>(null)

/** The one tooltip open in the tray at a time. The tray owns it so Escape closes a tip (the
 *  header's × or any card's ×) before it closes the tray. A card rendered outside the tray keeps
 *  its tip uncontrolled. */
export interface TrayTipState {
  openId: null | string
  setOpenId: (id: null | string) => void
}

export const TrayTipContext = createContext<TrayTipState | null>(null)

export type TrayCtaEmphasis = 'primary' | 'secondary' | 'tertiary'

/** One row's data, in the shape both native items and CMS notices share. */
export interface TrayCardData {
  category: string
  headline: string
  summary?: string
  /** An external publication or author credit, kept apart from the sent date. */
  sourceLabel?: string
  publishedAt?: string
  badge?: { label: string; tone: FreeTierNoticeTone }
  /** Optional scannable QR code attached to the card (reusable across native and editorial cards). */
  qr?: TrayCardQr
  cta?: { label: string; run: () => void; emphasis?: TrayCtaEmphasis; external?: boolean }
  /** Optional second action beside the primary CTA (e.g. Hermes Cloud transfer on mobile promo). */
  secondaryCta?: { label: string; run: () => void; emphasis?: TrayCtaEmphasis; external?: boolean }
  /** An item with its own way out (it answers a question, say) overrides the tray's clear. */
  dismiss?: { label: string; run: () => void }
  dismissible?: boolean
  /** Live account conditions keep their recovery action loud after the card is read. */
  strongWhenRead?: boolean
}

/** The card's own × when the item brings one, else the tray's clear (unless it is a live condition). */
function resolveDismiss(
  data: TrayCardData,
  clearItem: null | (() => void),
  label: string
): TrayCardData['dismiss'] {
  if (data.dismiss) {
    return data.dismiss
  }

  return data.dismissible === false || !clearItem ? undefined : { label, run: clearItem }
}

/** Unread keeps the action's own emphasis; a read card demotes it. A live account condition stays
 *  loud even after it is read, because reading is not resolution. */
function ctaEmphasis(data: TrayCardData, unseen: boolean): TrayCtaEmphasis {
  return unseen || data.strongWhenRead ? (data.cta?.emphasis ?? 'primary') : 'tertiary'
}

function TrayCardHeading({
  badge,
  headline,
  unseen
}: {
  badge: TrayCardData['badge']
  headline: string
  unseen: boolean
}) {
  const copy = useDiscoveryCopy()

  return (
    <div className="discovery-tray-card-head">
      <h3 className="discovery-tray-card-title">
        {headline}
        {unseen && <span className="sr-only">{copy.tray.unread}</span>}
      </h3>
      {badge && <FreeTierNoticePill tone={badge.tone ?? 'neutral'}>{badge.label}</FreeTierNoticePill>}
    </div>
  )
}

function TrayCardLines({ sourceLabel, summary }: { sourceLabel?: string; summary?: string }) {
  if (!summary && !sourceLabel) {
    return null
  }

  return (
    <>
      {summary && <p className="discovery-tray-card-summary">{summary}</p>}
      {sourceLabel && <p className="discovery-tray-card-source">{sourceLabel}</p>}
    </>
  )
}

function TrayCardFoot({
  cta,
  emphasis,
  onRun,
  onSecondaryRun,
  publishedAt,
  secondaryCta,
  secondaryEmphasis,
  sent
}: {
  cta?: TrayCardData['cta']
  emphasis: TrayCtaEmphasis
  onRun: () => void
  onSecondaryRun?: () => void
  publishedAt?: string
  secondaryCta?: TrayCardData['secondaryCta']
  secondaryEmphasis?: TrayCtaEmphasis
  sent: string
}) {
  if (!cta && !secondaryCta && !sent) {
    return null
  }

  return (
    <div className="discovery-tray-card-foot">
      {cta && <TrayCta cta={cta} emphasis={emphasis} onRun={onRun} />}
      {secondaryCta && onSecondaryRun && (
        <TrayCta cta={secondaryCta} emphasis={secondaryEmphasis ?? 'secondary'} onRun={onSecondaryRun} />
      )}
      {sent && (
        <time className="discovery-tray-card-when" dateTime={publishedAt}>
          {sent}
        </time>
      )}
    </div>
  )
}

/** The tray's one card (HADESK-1076): a 32px pixel tile, the title and its lines, then the action
 *  at the bottom-left and the relative sent date at the bottom-right. Native notices and editorial
 *  notices compose it so every entry reads alike. */
export function TrayCard({ data, onRead, unseen }: { data: TrayCardData; onRead?: () => void; unseen: boolean }) {
  const copy = useDiscoveryCopy()
  const clearItem = use(TrayItemClearContext)
  const readFromContext = use(TrayItemReadContext)
  const read = onRead ?? readFromContext
  const tip = use(TrayTipContext)
  const tipId = useId()
  const { locale } = useI18n()
  const dismiss = resolveDismiss(data, clearItem, copy.tray.dismissNotification)
  const publishedMs = data.publishedAt ? new Date(data.publishedAt).valueOf() : Number.NaN
  // A timestamp the card's own copy carries may not parse (a hand-authored delivery): show no
  // date rather than let `Intl.RelativeTimeFormat` throw on the NaN.
  const sent = Number.isFinite(publishedMs) ? relativeTime(publishedMs, Date.now(), locale) : ''

  return (
    <article
      className="discovery-tray-card"
      data-category={data.category}
      data-slot="tray-card"
      data-tone={data.badge?.tone}
      data-unread={unseen || undefined}
    >
      <span aria-hidden className="discovery-tray-card-tile" data-slot="tray-card-tile">
        <PixelIcon name={editorialNoticeGlyph(data.category)} />
      </span>
      <div className="discovery-tray-card-content">
        <TrayCardHeading badge={data.badge} headline={data.headline} unseen={unseen} />
        <TrayCardLines sourceLabel={data.sourceLabel} summary={data.summary} />
        {data.qr && <TrayQrAttachment qr={data.qr} />}
        <TrayCardFoot
          cta={data.cta}
          emphasis={ctaEmphasis(data, unseen)}
          onRun={() => {
            read?.()
            data.cta?.run()
          }}
          onSecondaryRun={
            data.secondaryCta
              ? () => {
                  read?.()
                  data.secondaryCta?.run()
                }
              : undefined
          }
          publishedAt={data.publishedAt}
          secondaryCta={data.secondaryCta}
          secondaryEmphasis={unseen || data.strongWhenRead ? (data.secondaryCta?.emphasis ?? 'secondary') : 'tertiary'}
          sent={sent}
        />
      </div>
      {dismiss && (
        <Tip
          delayDuration={HOVERABLE_TIP_DELAY_MS}
          label={dismiss.label}
          onOpenChange={tip ? next => tip.setOpenId(next ? tipId : null) : undefined}
          open={tip ? tip.openId === tipId : undefined}
        >
          <Button
            aria-label={copy.tray.dismissNamed(data.headline)}
            className="discovery-tray-card-clear"
            onClick={dismiss.run}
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

function TrayCta({ cta, emphasis, onRun }: { cta: NonNullable<TrayCardData['cta']>; emphasis: TrayCtaEmphasis; onRun: () => void }) {
  const copy = useDiscoveryCopy()
  const label = (
    <>
      {cta.label}
      {cta.external && (
        <>
          <PixelIcon className="discovery-tray-card-cta-external" name="external-link" />
          <span className="sr-only">{` (${copy.tray.opensInNewTab})`}</span>
        </>
      )}
    </>
  )

  if (emphasis === 'tertiary') {
    return (
      <button className="discovery-tray-card-cta" data-emphasis="tertiary" onClick={onRun} type="button">
        {label}
      </button>
    )
  }

  return (
    <Button
      className="discovery-tray-card-cta"
      data-emphasis={emphasis}
      onClick={onRun}
      size="sm"
      variant={emphasis === 'secondary' ? 'secondary' : 'default'}
    >
      {label}
    </Button>
  )
}

/** The waiting update (store/update-signal.ts), while nothing is installing it: the rail's update row
 *  carries the install itself. */
const $pendingUpdate = computed($updateSignal, signal => (signal && signal.phase !== 'installing' ? signal : null))

function AppUpdateCard({ close, unseen }: TrayCardProps) {
  const copy = useDiscoveryCopy().updateItem
  const { t } = useI18n()
  const machineCopy = useMachineVersionCopy()
  const update = useStore($pendingUpdate)
  const machines = update?.target === 'machines' ? update.machines : null

  return (
    <TrayCard
      data={{
        category: 'update',
        cta: {
          label: machines ? t.profiles.connectGateway : copy.action,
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
        },
        headline: machines ? machineCopy.machineUpdates : copy.title,
        summary: machines ? machinesLabel(machines, machineCopy) : copy.description
      }}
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
      data={{
        category: 'update',
        cta: {
          label: t.updates.wait.pillHint(count),
          run: () => {
            close()
            openUpdateOverlayFor('backend')
          }
        },
        headline: t.updates.wait.waitingTitle,
        summary: t.updates.wait.pillTooltip(Math.max(1, count))
      }}
      unseen={unseen}
    />
  )
}

/** Plugin updates of the active agent that wait for a person. News per plugin and target, so the bell's dot
 *  returns for a new one; it stays listed, without a ×, until each is resolved. */
const $pluginReviewsItem = computed($activePluginReviews, active =>
  active ? { news: JSON.stringify([pluginReviewOwnerKey(active.owner), ...active.announced]) } : null
)

function PluginReviewsCard({ close, unseen }: TrayCardProps) {
  const active = useStore($activePluginReviews)
  const agentLabel = useAgentLabel()
  const navigate = useNavigate()
  const { t } = useI18n()

  if (!active) {
    return null
  }

  const { owner, reviews } = active
  const names = reviews.map(review => review.name).join(', ')

  return (
    <TrayCard
      data={{
        category: 'update',
        cta: {
          label: t.skills.plugins.reviewUpdates,
          run: () => {
            close()
            void navigate(agentPluginUpdatesHref(owner, $portalShell.get()))
          }
        },
        dismissible: false,
        headline: t.skills.plugins.reviewTitle(reviews.length),
        strongWhenRead: true,
        summary: [names, agentLabel(owner.profile)].filter(Boolean).join(' · ')
      }}
      unseen={unseen}
    />
  )
}

function NewVersionCard({ unseen }: TrayCardProps) {
  const copy = useDiscoveryCopy().newVersion

  return (
    <TrayCard
      data={{
        category: 'update',
        cta: { label: copy.refresh, run: () => window.location.reload() },
        headline: copy.title,
        summary: copy.description
      }}
      unseen={unseen}
    />
  )
}

function RenameSplashCard({ close, unseen }: TrayCardProps) {
  const copy = useDiscoveryCopy().renameItem
  const navigate = useNavigate()

  return (
    <TrayCard
      data={{
        category: 'intro',
        cta: {
          label: copy.action,
          run: () => {
            close()
            reopenRenameSplash()
            void navigate(NEW_CHAT_ROUTE)
          }
        },
        headline: copy.title,
        summary: copy.description
      }}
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
      data={{
        category: 'intro',
        cta: {
          label: copy.tray.signUp.action,
          run: () => {
            close()
            startSignUp('tray')
          }
        },
        headline: copy.tray.signUp.title,
        summary: copy.tray.signUp.description
      }}
      unseen={unseen}
    />
  )
}

function FirstTimeSplashCard({ close, unseen }: TrayCardProps) {
  const copy = useFirstTimeCopy().tray.meet
  const navigate = useNavigate()

  return (
    <TrayCard
      data={{
        category: 'intro',
        cta: {
          label: copy.action,
          run: () => {
            close()
            reopenFirstTimeSplash()
            void navigate(NEW_CHAT_ROUTE)
          }
        },
        headline: copy.title,
        summary: copy.description
      }}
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
      data={{
        category: 'feedback',
        cta: {
          label: copy.action,
          run: () => {
            close()
            reopenCheckIn()
            void navigate(NEW_CHAT_ROUTE)
          }
        },
        headline: copy.title,
        summary: copy.description
      }}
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
      data={{
        category: 'feedback',
        cta: {
          label: copy.action,
          run: () => {
            close()
            openUsageStatsDetails()
          }
        },
        dismiss: {
          label: copy.clear,
          run: () => {
            dismiss()
            clearUsageStatsOffer()
          }
        },
        headline: copy.title,
        summary: copy.description
      }}
      unseen={unseen}
    />
  )
}

/** An optional free-tier notice the backend attached to its status read (Figma 666:1406 §4.1,
 *  4.2d, 4.4): a Cloud Agent card whose recovery action stays loud for as long as the condition is
 *  live. The row is news while the notice is active; its × records the notice as dismissed
 *  everywhere, and a `dismissible: false` notice has no × at all (HADESK-1076, #167739). */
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
  const pinned = notice.dismissible === false

  return (
    <TrayCard
      data={{
        badge: notice.badge ? { label: notice.badge, tone } : undefined,
        category: 'cloud',
        cta: {
          external: Boolean(ctaUrl),
          label: notice.ctaLabel ?? t.common.continue,
          run: () => {
            close()

            if (ctaUrl) {
              openExternalLink(ctaUrl)

              return
            }

            openFreeTierSignIn()
          }
        },
        dismiss: pinned
          ? undefined
          : {
              label: copy.tray.dismissNotification,
              run: () => {
                dismissFreeTierNotice(notice)
                dismiss()
              }
            },
        dismissible: !pinned,
        headline: notice.title,
        strongWhenRead: pinned,
        summary: notice.body
      }}
      unseen={unseen}
    />
  )
}

/** The newest routine run with a result to show (routine-model.ts): silent ticks never reach it. */
const $routineResult = computed($cronJobs, jobs => latestRoutineResult(jobs))

const $routineResultItem = computed($routineResult, result => (result ? { news: result.revision } : null))

/** A routine finished with a result: Open puts the person on that routine's page, where its run
 *  history holds the full output. Dismissing hides this run; the next one is news again. */
function RoutineResultCard({ close, unseen }: TrayCardProps) {
  const result = useStore($routineResult)
  const agentLabel = useAgentLabel()
  const copy = useDiscoveryCopy().routineResult
  const navigate = useNavigate()

  if (!result) {
    return null
  }

  const { job } = result
  const agent = agentLabel(job.profile ?? '')

  return (
    <TrayCard
      data={{
        category: 'code',
        cta: {
          label: copy.action,
          run: () => {
            close()
            selectRoutine(refOf(job))
            void navigate(CRON_ROUTE)
          }
        },
        headline: routineTitle(job),
        publishedAt: job.last_run_at ?? undefined,
        summary: agent || undefined
      }}
      unseen={unseen}
    />
  )
}

/** A CMS-authored editorial card, rendered through the same card as the app's own notices. */
export function EditorialTrayCard({
  notice,
  onDismiss,
  unseen
}: {
  notice: EditorialNotice
  onDismiss?: () => void
  unseen: boolean
}) {
  const copy = useDiscoveryCopy()
  const navigate = useNavigate()
  const cta = notice.cta
  const external = cta?.external === true
  const destination = external ? sanitizeEditorialNoticeUrl(cta?.destination) : cta?.destination

  return (
    <TrayCard
      data={{
        category: notice.category,
        cta:
          cta && destination
            ? {
                emphasis: cta.emphasis,
                external,
                label: cta.label,
                run: () => {
                  if (external) {
                    openExternalLink(destination)
                  } else {
                    void navigate(destination)
                  }
                }
              }
            : undefined,
        dismiss:
          notice.dismissible === false
            ? undefined
            : {
                label: copy.tray.dismissNotification,
                run: () => {
                  dismissEditorialNotice(notice.id)
                  onDismiss?.()
                }
              },
        headline: notice.headline,
        publishedAt: notice.publishedAt,
        sourceLabel: notice.sourceLabel,
        summary: notice.summary
      }}
      onRead={() => markEditorialNoticeSeen(notice.id)}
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
 *  again for each route or account the window moves to. The card brings news rather than demanding
 *  anything, so its action is the quiet one: the loud primary is for the update that needs doing. */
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
      data={{
        category: 'mobile',
        cta: {
          emphasis: 'secondary',
          external: true,
          label: copy.action,
          run: () => {
            close()
            openExternalLink(HERMES_MOBILE_URL)
          }
        },
        headline: copy.title,
        qr: {
          label: copy.qrLabel,
          url: MOBILE_APP_DOWNLOAD_URL
        },
        secondaryCta: offerCloud
          ? {
              emphasis: 'secondary',
              label: copy.cloudAction,
              run: () => {
                close()
                void navigate(TRANSFER_SETTINGS_HREF)
              }
            }
          : undefined,
        summary: offerCloud ? copy.cloudDescription : copy.description
      }}
      unseen={unseen}
    />
  )
}

/** The tray's items, in the order they list. */
export const TRAY_ITEMS: readonly TrayItemDefinition[] = [
  { Card: SignUpCard, $state: $signUpItem, id: 'sign-up', section: 'from-hermes' },
  { Card: RoutineResultCard, $state: $routineResultItem, id: 'routine-result', section: 'from-hermes' },
  { Card: AppUpdateCard, $state: $pendingUpdate, id: 'app-update', section: 'app-updates' },
  { Card: BackendUpdateWaitCard, $state: $backendUpdateWaitItem, id: 'backend-update-wait', section: 'app-updates' },
  {
    Card: PluginReviewsCard,
    $state: $pluginReviewsItem,
    id: 'plugin-update-reviews',
    keepWhileAbsent: true,
    section: 'app-updates'
  },
  { Card: UsageStatsCard, $state: $usageStatsItem, id: 'usage-stats', section: 'from-hermes' },
  { Card: FreePlanNoticeCard, $state: $freeTierNoticeItem, id: 'free-tier-notice', section: 'from-hermes' },
  {
    Card: NewVersionCard,
    $state: computed($newVersionReady, ready => (ready ? { news: 'ready' } : null)),
    id: 'new-version',
    section: 'app-updates'
  },
  // Once seen, the splash's entry is news once more: the splash says it can be found here.
  {
    Card: RenameSplashCard,
    $state: computed($renameSplashReopenable, reopenable => (reopenable ? { news: 'v1' } : null)),
    id: 'rename-splash',
    section: 'from-hermes'
  },
  // The same for the first-time splash, which says it can be found here too.
  {
    Card: FirstTimeSplashCard,
    $state: computed($firstTimeSplashReopenable, reopenable => (reopenable ? { news: 'v1' } : null)),
    id: 'first-time-splash',
    section: 'from-hermes'
  },
  // The check-in Dismiss put away, until it is answered.
  {
    Card: CheckInCard,
    $state: computed($checkInReopenable, reopenable => (reopenable ? { news: 'v1' } : null)),
    id: 'check-in',
    section: 'from-hermes'
  },
  { Card: MobileAppCard, $state: $mobileAppItem, id: 'mobile-app', keepWhileAbsent: true, section: 'from-hermes' }
]

export const notificationTray = createNotificationTray(TRAY_ITEMS)
