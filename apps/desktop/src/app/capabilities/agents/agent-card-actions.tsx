import { useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { errorPageText } from '@/lib/error-page-text'
import { AlertTriangle, Check, Info, MessageSquareText, Plus } from '@/lib/icons'

import { useMarketCopy } from './market-copy'
import type { useMarketAgents } from './use-market-agents'

interface AgentCardActionsProps {
  title: string
  copies: readonly string[]
  /** The catalog removed every copy's agent: its sheet says why, and Market offers no chat. */
  removed: boolean
  /** Listed in a format this app cannot read: its sheet says so. */
  newerFormat?: boolean
  market: Pick<ReturnType<typeof useMarketAgents>, 'chat' | 'loading' | 'error'>
  onOpen: () => void
}

export function AgentCardActions({ title, copies, removed, newerFormat, market, onOpen }: AgentCardActionsProps) {
  const { t } = useI18n()
  const copy = useMarketCopy()
  const [opening, setOpening] = useState(false)
  const [error, setError] = useState<string>()
  const direct = copies.length === 1 && !removed
  const details = removed || (Boolean(newerFormat) && !copies.length)
  const label = details ? t.notifications.details : direct ? copy.chat : copies.length ? t.common.choose : copy.add
  const Icon = details ? Info : copies.length ? MessageSquareText : Plus

  async function startChat() {
    setOpening(true)
    setError(undefined)
    try {
      await market.chat(copies[0])
    } catch (reason) {
      setError(errorPageText(reason) || copy.fail)
    } finally {
      setOpening(false)
    }
  }

  return (
    <span className="inline-flex max-w-full flex-wrap items-center justify-end gap-1.5">
      {removed ? (
        <Badge size="xs" variant="destructive">
          <AlertTriangle aria-hidden />
          {copy.recalledBadge}
        </Badge>
      ) : (
        copies.length > 0 && (
          <Badge size="xs" variant="success">
            <Check aria-hidden />
            {t.catalog.added}
          </Badge>
        )
      )}
      <Button
        aria-haspopup={direct ? undefined : 'dialog'}
        aria-label={`${label}: ${title}`}
        className="relative z-10 max-w-full whitespace-normal disabled:pointer-events-auto"
        disabled={direct && (market.loading || Boolean(market.error))}
        loading={opening}
        onClick={direct ? startChat : onOpen}
        size="xs"
        variant="outline"
      >
        <Icon aria-hidden />
        {label}
      </Button>
      {direct && (
        <span className="sr-only" role="status">
          {opening && `${t.common.connecting}: ${title}`}
        </span>
      )}
      {error && (
        // Zero width with a full minimum: its own line, never a wider slot.
        <span className="w-0 min-w-full text-end text-xs text-destructive wrap-anywhere" role="alert">
          {error}
        </span>
      )}
    </span>
  )
}
