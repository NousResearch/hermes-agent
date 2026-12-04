import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { $freeTierSignInOpen } from '@/store/free-tier'
import { openFreeTierSignIn } from '@/store/free-tier-sign-in'
import { $globalNavCollapsed } from '@/store/global-nav'

import { $widthClass } from './breakpoints'

/** The redesign has no statusbar, so its rail carries the free tier's standing Sign in (the
 *  statusbar chip's job) in every interface mode. Same state, same one sign-in dialog. It sits in
 *  the rail's foot as a standard nav row, aligned with Notifications and Settings. */
export function PortalFreeTierSignIn() {
  const { t } = useI18n()
  const open = useStore($freeTierSignInOpen)
  const storedCollapsed = useStore($globalNavCollapsed)
  const compact = useStore($widthClass) === 'compact'
  const collapsed = storedCollapsed || compact

  if (!open) {
    return null
  }

  const trigger = collapsed ? (
    <Button
      aria-label={t.freeTier.signIn}
      className="portal-chrome-button"
      data-slot="global-nav-sign-in"
      onClick={() => openFreeTierSignIn()}
      size="icon"
      type="button"
      variant="ghost"
    >
      <Codicon name="account" />
    </Button>
  ) : (
    <button
      aria-label={t.freeTier.signIn}
      className="portal-nav-row"
      data-slot="global-nav-sign-in"
      onClick={() => openFreeTierSignIn()}
      type="button"
    >
      <span aria-hidden className="portal-nav-row-icon">
        <Codicon name="account" />
      </span>
      <span className="portal-nav-row-label">{t.freeTier.signIn}</span>
    </button>
  )

  return collapsed ? (
    <Tip label={t.freeTier.signIn} placement="left-rail">
      {trigger}
    </Tip>
  ) : (
    trigger
  )
}
