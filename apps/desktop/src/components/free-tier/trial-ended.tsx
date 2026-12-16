import './trial-ended.css'

import { useStore } from '@nanostores/react'
import { type ReactNode, Suspense, useEffect } from 'react'

import { FreeTierNoticePill } from '@/components/free-tier/notice-pill'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import {
  $limitCardFreeTierNotice,
  dismissFreeTierNotice,
  evaluateFreeTierNoticeExperiments,
  type FreeTierNotice,
  limitCardNoticeForOwner,
  pendingLimitCardExperimentForOwner,
  sanitizePortalNoticeUrl
} from '@/store/free-tier-notices'
import { openFreeTierSignIn } from '@/store/free-tier-sign-in'

/** The notice's own action: a Portal destination opens there; anything else falls back to the
 *  surface's own meaning (the free-tier sign-in, or putting the notice away). */
function noticeAction(notice: FreeTierNotice, raw: string | undefined, fallback: () => void) {
  const url = sanitizePortalNoticeUrl(raw)

  if (url) {
    openExternalLink(url)

    return
  }

  fallback()
}

/**
 * The trial-ended notice as Figma 666:1406 draws it: in the composer's own place, never the
 * transcript. An empty chat gets the centered hard-stop card (4.2, 666:1625); a chat with history
 * gets the single-row read-only bar where a composer would be (4.2b 753:1621, 4.2c 754:1524), so
 * the existing conversation stays visible and unobstructed. Absent a `limit_card` notice this
 * renders nothing at all: the ordinary composer and the free-limit surfaces are untouched.
 */
export function FreeTierTrialEndedSurface({
  empty,
  notice: resolvedNotice
}: {
  empty: boolean
  /** The notice already resolved for this chat's owner. Omitted → the shared placement selector. */
  notice?: FreeTierNotice | null
}) {
  const placementNotice = useStore($limitCardFreeTierNotice)
  const notice = resolvedNotice === undefined ? placementNotice : resolvedNotice
  const { t } = useI18n()

  if (!notice) {
    return null
  }

  const tone = notice.tone ?? 'danger'
  const primary = notice.ctaLabel ?? t.freePlanLimit.viewPlans
  const secondary = notice.secondaryCtaLabel ?? null
  const openPrimary = () => noticeAction(notice, notice.ctaUrl, openFreeTierSignIn)
  const openSecondary = () =>
    noticeAction(notice, notice.secondaryCtaUrl, () => {
      if (notice.dismissible !== false) {
        dismissFreeTierNotice(notice)
      }
    })

  if (empty) {
    return (
      <section
        className="free-tier-trial"
        data-free-tier-notice=""
        data-slot="free-tier-trial-card"
        data-tone={tone}
      >
        <FreeTierNoticePill tone={tone}>{notice.badge ?? notice.title}</FreeTierNoticePill>
        <h2 className="free-tier-trial-title">{notice.title}</h2>
        {notice.body && <p className="free-tier-trial-body">{notice.body}</p>}
        <div className="free-tier-trial-actions">
          <button className="free-tier-notice-primary" onClick={openPrimary} type="button">
            {primary}
          </button>
          {secondary && (
            <button className="free-tier-notice-secondary" onClick={openSecondary} type="button">
              {secondary}
            </button>
          )}
        </div>
      </section>
    )
  }

  const line = notice.compactBody ?? notice.body

  return (
    <div className="free-tier-paused" data-free-tier-notice="" data-slot="free-tier-paused-bar" data-tone={tone}>
      <div className="free-tier-paused-status">
        <Codicon aria-hidden className="free-tier-paused-glyph" name="info" />
        <span className="free-tier-paused-text">
          <span className="free-tier-paused-title">{notice.compactTitle ?? notice.title}</span>
          {line && <span className="free-tier-paused-body">{line}</span>}
        </span>
      </div>
      <div className="free-tier-paused-actions">
        {secondary && (
          <button className="free-tier-notice-secondary" onClick={openSecondary} type="button">
            {secondary}
          </button>
        )}
        <button className="free-tier-notice-primary" onClick={openPrimary} type="button">
          {primary}
        </button>
      </div>
    </div>
  )
}

interface ComposerSlotProps {
  /** Keep the composer (and its Stop / Escape controls) mounted while an active turn is still streaming. */
  busy?: boolean
  children: ReactNode
  /** Whether the chat has nothing in it yet: the card's place rather than the bar's. */
  empty: boolean
  /** The composer's own pending skeleton, kept for the dormant path. */
  fallback: ReactNode
  /** The connection this chat runs on; a notice read from another gateway never replaces this composer. */
  ownerConnectionId?: string | null
}

/**
 * The composer's slot is the chat pane's own child (never inside the floating dock's portal), so
 * the trial-ended surface always draws inside `[data-chat-surface]`: the centered hard-stop card on
 * an empty chat, the read-only bar where the composer would be on an existing one (Figma 666:1406).
 * The notice is resolved for THIS chat's owner — a paused Cloud trial leaves a local chat's composer
 * alone. Absent a matching notice the composer mounts inside this slot's own suspense boundary
 * exactly as it did before.
 */
export function ComposerSlot({ busy = false, children, empty, fallback, ownerConnectionId }: ComposerSlotProps) {
  const notice = useStore(limitCardNoticeForOwner(ownerConnectionId))
  const pendingExperiment = useStore(pendingLimitCardExperimentForOwner(ownerConnectionId))

  useEffect(() => {
    if (pendingExperiment) {
      void evaluateFreeTierNoticeExperiments('limit_card', ownerConnectionId)
    }
  }, [ownerConnectionId, pendingExperiment])

  return notice && !busy ? (
    <FreeTierTrialEndedSurface empty={empty} notice={notice} />
  ) : (
    <Suspense fallback={fallback}>{children}</Suspense>
  )
}
