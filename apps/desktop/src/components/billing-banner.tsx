import { useStore } from '@nanostores/react'
import { useEffect, useMemo } from 'react'

import { StatusRow } from '@/components/chat/status-row'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { billingCtaLabel, clearBillingBlock, runBillingRecovery, sessionBillingBlock } from '@/store/billing-block'
import { checkBillingRecovery } from '@/store/billing-recovery'
import { recordFriction } from '@/store/desktop-metrics'

const RECOVERY_POLL_MS = 60_000

/** While a Nous wall is on screen, notice a top-up: when the user comes back to Hermes, and once a minute. */
function useBillingRecovery(sessionId: null | string, isNous: boolean): void {
  useEffect(() => {
    if (!sessionId || !isNous) {
      return
    }

    const check = () => {
      if (document.visibilityState === 'visible') {
        void checkBillingRecovery(sessionId)
      }
    }

    check()
    window.addEventListener('focus', check)
    const id = window.setInterval(check, RECOVERY_POLL_MS)

    return () => {
      window.removeEventListener('focus', check)
      window.clearInterval(id)
    }
  }, [isNous, sessionId])
}

function firstLine(text: string): string {
  return (text || '').split('\n')[0]?.trim() ?? ''
}

/**
 * Persistent, in-stack billing wall for THIS session. Rendered as a shared
 * {@link StatusRow} — same chrome as its status-stack siblings, so it reads as
 * one piece with the composer card (no bordered alert-in-a-card). It never
 * disables the composer — slash commands (`/billing topup`, `/model`, `/login`) stay
 * usable — it only offers recovery: Nous opens Settings → Billing in-app, other
 * providers deep-link out. The failed turn's card also names the wall (it can't
 * know whether this banner is on screen: a collapsed drawer, a popped-out
 * composer); a wall in a background chat also raises a sticky toast.
 */
export function BillingBanner({ sessionId }: { sessionId: null | string }) {
  const active = useStore(useMemo(() => sessionBillingBlock(sessionId), [sessionId]))
  const { t } = useI18n()
  useBillingRecovery(sessionId, Boolean(active?.block.is_nous))

  if (!active || !sessionId) {
    return null
  }

  const { block } = active
  const copy = t.billingBlock
  const title = block.is_nous ? copy.titleNous : copy.titleProvider(block.provider_label)
  const message = firstLine(block.message) || copy.fallbackMessage

  return (
    <StatusRow
      leading={<Codicon aria-hidden className="text-destructive/85" name="credit-card" size="0.8rem" />}
      trailing={
        <>
          <Button
            className="text-foreground/90 hover:text-foreground"
            onClick={() => runBillingRecovery(block)}
            size="micro"
            type="button"
            variant="text"
          >
            {billingCtaLabel(block, copy)}
          </Button>
          <Button
            aria-label={copy.dismiss}
            className="size-4 rounded-md text-muted-foreground/60 hover:text-foreground/90"
            onClick={() => {
              recordFriction('notice_dismissed', 'billing_banner')
              clearBillingBlock(sessionId)
            }}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Codicon name="close" size="0.75rem" />
          </Button>
        </>
      }
      trailingVisible
    >
      <span className="min-w-0 truncate text-[0.73rem] leading-4 text-foreground/92">
        <span className="font-medium">{title}</span>
        {message && <span className="text-muted-foreground/80"> · {message}</span>}
      </span>
    </StatusRow>
  )
}
