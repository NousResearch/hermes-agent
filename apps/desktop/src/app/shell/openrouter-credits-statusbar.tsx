import type { SessionAccountUsage } from '@hermes/shared'
import { useEffect, useMemo, useRef, useState } from 'react'

import type { StatusbarItem } from '@/app/shell/statusbar-controls'
import { useI18n } from '@/i18n'
import { CreditCard } from '@/lib/icons'

const REFRESH_MS = 5 * 60 * 1000

interface OpenRouterCreditsOptions {
  enabled: boolean
  ownerKey: string
  requestGateway: <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>
  routeAuthorized: boolean
  routeProfile: string
  routeRevision: number | undefined
  sessionId: null | string
  turnActive: boolean
}

export function useOpenRouterCreditsStatusbarItem({
  enabled,
  ownerKey,
  requestGateway,
  routeAuthorized,
  routeProfile,
  routeRevision,
  sessionId,
  turnActive
}: OpenRouterCreditsOptions): StatusbarItem {
  const copy = useI18n().t.shell.statusbar
  const generationRef = useRef<{
    enabled: boolean
    key: symbol
    ownerKey: string
    requestGateway: OpenRouterCreditsOptions['requestGateway']
    routeAuthorized: boolean
    routeProfile: string
    routeRevision: number | undefined
    sessionId: null | string
  } | null>(null)
  let generation = generationRef.current
  if (
    !generation ||
    generation.enabled !== enabled ||
    generation.ownerKey !== ownerKey ||
    generation.requestGateway !== requestGateway ||
    generation.routeAuthorized !== routeAuthorized ||
    generation.routeProfile !== routeProfile ||
    generation.routeRevision !== routeRevision ||
    generation.sessionId !== sessionId
  ) {
    generation = {
      enabled,
      key: Symbol('openrouter-credits-route'),
      ownerKey,
      requestGateway,
      routeAuthorized,
      routeProfile,
      routeRevision,
      sessionId
    }
    generationRef.current = generation
  }
  const readingKey = generation.key
  const [reading, setReading] = useState<{ key: symbol; usage: SessionAccountUsage } | null>(null)

  useEffect(() => {
    setReading(current => (current?.key === readingKey ? current : null))
    if (!enabled || !routeAuthorized || !routeProfile || !ownerKey || !sessionId || turnActive) {
      return
    }

    let cancelled = false
    let inFlight = false
    const load = async () => {
      if (inFlight) {
        return
      }
      inFlight = true
      try {
        const usage = await requestGateway<SessionAccountUsage>('session.account_usage', {
          session_id: sessionId,
          profile: routeProfile
        })
        if (!cancelled) {
          setReading({ key: readingKey, usage })
        }
      } catch {
        if (!cancelled) {
          setReading(null)
        }
      } finally {
        inFlight = false
      }
    }

    void load()
    const timer = window.setInterval(() => void load(), REFRESH_MS)

    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [enabled, ownerKey, readingKey, requestGateway, routeAuthorized, routeProfile, routeRevision, sessionId, turnActive])

  const usage = reading?.key === readingKey ? reading.usage : null
  const balance = usage?.provider === 'openrouter' ? usage.credit_balance_usd : null
  const visible = enabled && typeof balance === 'number' && Number.isFinite(balance) && balance >= 0

  return useMemo<StatusbarItem>(
    () => ({
      hidden: !visible,
      href: 'https://openrouter.ai/settings/credits',
      icon: <CreditCard className="size-3" />,
      id: 'openrouter-credits',
      label: visible ? `OpenRouter · $${balance.toFixed(2)}` : undefined,
      title: copy.openRouterCreditsTitle,
      toggleLabel: visible ? copy.toggleOpenRouterCredits : undefined,
      variant: 'link'
    }),
    [balance, copy, visible]
  )
}
