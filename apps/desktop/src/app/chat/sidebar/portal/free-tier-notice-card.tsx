import './usage-stats-card.css'

import { useStore } from '@nanostores/react'

import { useDiscoveryCopy } from '@/app/discovery/discovery-copy'
import { Button } from '@/components/ui/button'
import { openExternalLink } from '@/lib/external-link'
import { X } from '@/lib/icons'
import { $sidebarFreeTierNotice, dismissFreeTierNotice, sanitizePortalNoticeUrl } from '@/store/free-tier-notices'
import { openFreeTierSignIn } from '@/store/free-tier-sign-in'
import { $usageStatsOfferPlace } from '@/store/usage-stats-offer'
import { $signUpRequired } from '@/store/visitor-access'

/**
 * A free-tier notice at the foot of the chat sidebar, on the usage-stats card's
 * slot. It appears only while nothing else owns that slot: sign up wins over it,
 * and so does the usage-stats question while it asks there. Absent a notice this
 * renders nothing at all, so the foot is unchanged for every existing user.
 */
export function FreeTierNoticeCard() {
  const notice = useStore($sidebarFreeTierNotice)
  const signUpRequired = useStore($signUpRequired)
  const usageStatsPlace = useStore($usageStatsOfferPlace)
  const copy = useDiscoveryCopy()

  if (!notice || signUpRequired || usageStatsPlace === 'card') {
    return null
  }

  const ctaUrl = sanitizePortalNoticeUrl(notice.ctaUrl)
  const open = () => {
    if (ctaUrl) {
      openExternalLink(ctaUrl)

      return
    }

    openFreeTierSignIn()
  }

  return (
    <section className="portal-usage-offer" data-slot="free-tier-notice-offer">
      <h2 className="portal-usage-offer-title">{notice.title}</h2>
      {notice.body && <p className="portal-usage-offer-body">{notice.body}</p>}
      {notice.ctaLabel && (
        <div className="portal-usage-offer-actions">
          <button className="portal-usage-offer-action" data-tone="primary" onClick={open} type="button">
            {notice.ctaLabel}
          </button>
        </div>
      )}
      {notice.dismissible !== false && (
        <Button
          aria-label={copy.tray.dismiss}
          className="portal-usage-offer-close"
          onClick={() => dismissFreeTierNotice(notice.id)}
          size="icon-xs"
          variant="ghost"
        >
          <X />
        </Button>
      )}
    </section>
  )
}
