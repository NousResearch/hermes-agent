import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { openExternalLink } from '@/lib/external-link'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $cloudWebAppUrl, $webAppNudgeDismissed, dismissWebAppNudge } from '@/store/web-app-nudge'

import { useFirstTimeCopy } from './first-time-copy'

/**
 * "Hermes works in your browser too" (Figma W1 3213:10743), under the Welcome screen's way on: a
 * cloud machine connected in Desktop already serves the web app, so this opens it in the person's
 * own browser. Not shown inside that web app itself, without a connected cloud machine, or once
 * dismissed on this device.
 */
export function WebAppNudge() {
  const copy = useFirstTimeCopy().splash.webApp
  const url = useStore($cloudWebAppUrl)
  const dismissed = useStore($webAppNudgeDismissed)

  if (!url || dismissed || isBrowserHostedDesktop()) {
    return null
  }

  return (
    <aside aria-label={copy.title} className="discovery-welcome-card discovery-web-app" data-slot="web-app-nudge">
      <div className="discovery-web-app-lead">
        <Codicon aria-hidden className="discovery-web-app-glyph" name="globe" />
        <div className="discovery-web-app-text">
          <p className="discovery-web-app-title">{copy.title}</p>
          <p className="discovery-web-app-body">{copy.body}</p>
        </div>
      </div>
      <Button className="discovery-web-app-open" onClick={() => openExternalLink(url)} variant="secondary">
        {copy.open}
      </Button>
      <button aria-label={copy.dismiss} className="discovery-web-app-dismiss" onClick={dismissWebAppNudge} type="button">
        <Codicon aria-hidden name="close" />
      </button>
    </aside>
  )
}
