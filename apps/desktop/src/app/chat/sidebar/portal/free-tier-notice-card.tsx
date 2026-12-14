import './free-tier-notice-card.css'

import { useStore } from '@nanostores/react'

import { useDiscoveryCopy } from '@/app/discovery/discovery-copy'
import { FreeTierNoticePill } from '@/components/free-tier/notice-pill'
import { Button } from '@/components/ui/button'
import { openExternalLink } from '@/lib/external-link'
import { X } from '@/lib/icons'
import { $sidebarFreeTierNotice, dismissFreeTierNotice, sanitizePortalNoticeUrl } from '@/store/free-tier-notices'
import { openFreeTierSignIn } from '@/store/free-tier-sign-in'
import { $usageStatsOfferPlace } from '@/store/usage-stats-offer'
import { $signUpRequired } from '@/store/visitor-access'

/**
 * A free-tier notice at the foot of the chat sidebar, on the usage-stats card's slot: the trial's
 * neutral (3.2), warning (4.1) and ended (4.2) footers of Figma 660:4963. It appears only while
 * nothing else owns that slot: sign up wins over it, and so does the usage-stats question while it
 * asks there. Absent a notice this renders nothing at all, so the foot is unchanged for every
 * existing user.
 *
 * The badge is the card's one title when it says the same thing as `title`, which is how Figma draws
 * all three states (their titles are the pill's words); a notice whose badge and title differ gets
 * the title as a heading above the body so no copy is lost, and never twice.
 */
export function FreeTierNoticeCard() {
  const notice = useStore($sidebarFreeTierNotice)
  const signUpRequired = useStore($signUpRequired)
  const usageStatsPlace = useStore($usageStatsOfferPlace)
  const copy = useDiscoveryCopy()

  if (!notice || signUpRequired || usageStatsPlace === 'card') {
    return null
  }

  const tone = notice.tone ?? 'neutral'
  const badge = notice.badge ?? notice.title
  const heading = notice.badge && notice.badge !== notice.title ? notice.title : null
  const ctaUrl = sanitizePortalNoticeUrl(notice.ctaUrl)
  const open = () => {
    if (ctaUrl) {
      openExternalLink(ctaUrl)

      return
    }

    openFreeTierSignIn()
  }

  return (
    <section className="portal-notice-card" data-slot="free-tier-notice-offer" data-tone={tone}>
      <div className="portal-notice-card-head">
        <FreeTierNoticePill tone={tone}>{badge}</FreeTierNoticePill>
        <div className="portal-notice-card-meta">
          {notice.statusLabel && <span className="portal-notice-card-status">{notice.statusLabel}</span>}
          {notice.dismissible !== false && (
            <Button
              aria-label={copy.tray.dismiss}
              className="portal-notice-card-close"
              onClick={() => dismissFreeTierNotice(notice.id)}
              size="icon-xs"
              variant="ghost"
            >
              <X />
            </Button>
          )}
        </div>
      </div>
      {heading && <h2 className="portal-notice-card-title">{heading}</h2>}
      {notice.body && <p className="portal-notice-card-body">{notice.body}</p>}
      {notice.ctaLabel && (
        <button className="portal-notice-card-cta" onClick={open} type="button">
          {notice.ctaLabel}
        </button>
      )}
    </section>
  )
}
