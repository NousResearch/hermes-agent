import './trial-ended.css'

import { useStore } from '@nanostores/react'
import { type ReactNode, Suspense } from 'react'

import { FreeTierNoticePill } from '@/components/free-tier/notice-pill'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import {
  $limitCardFreeTierNotice,
  dismissFreeTierNotice,
  type FreeTierNotice,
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
export function FreeTierTrialEndedSurface({ empty }: { empty: boolean }) {
  const notice = useStore($limitCardFreeTierNotice)
  const { t } = useI18n()

  if (!notice) {
    return null
  }

  const tone = notice.tone ?? 'danger'
  const primary = notice.ctaLabel ?? t.freePlanLimit.viewPlans
  const secondary = notice.secondaryCtaLabel ?? null
  const openPrimary = () => noticeAction(notice, notice.ctaUrl, openFreeTierSignIn)
  const openSecondary = () => noticeAction(notice, notice.secondaryCtaUrl, () => dismissFreeTierNotice(notice.id))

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
  children: ReactNode
  /** Whether the chat has nothing in it yet: the card's place rather than the bar's. */
  empty: boolean
  /** The composer's own pending skeleton, kept for the dormant path. */
  fallback: ReactNode
}

/**
 * The composer's place in a chat pane: while a trial-ended notice is active the composer gives way
 * to {@link FreeTierTrialEndedSurface} — the centered hard-stop card on an empty chat, the
 * read-only bar over an existing one, never a card inside the transcript (Figma 666:1406). Absent
 * a notice the composer mounts inside this slot's own suspense boundary exactly as it did before,
 * and only this slot re-renders when a notice comes or goes.
 */
export function ComposerSlot({ children, empty, fallback }: ComposerSlotProps) {
  const notice = useStore($limitCardFreeTierNotice)

  return notice ? (
    <FreeTierTrialEndedSurface empty={empty} />
  ) : (
    <Suspense fallback={fallback}>{children}</Suspense>
  )
}
