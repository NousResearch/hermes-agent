import type { WatchData } from '@hermes/shared'

import { WORK_STATUS_SUCCESS_CLASS } from '@/components/chat/scaffold-row'
import { Badge } from '@/components/ui/badge'
import { Codicon } from '@/components/ui/codicon'
import { ConnectorLogo } from '@/components/ui/connector-logo'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { connectorSubject } from '@/lib/connector-tools'
import { cn } from '@/lib/utils'
import type { ChatCard } from '@/store/cards'

import { CardActions } from './card-actions'
import { CardShell } from './card-shell'

interface WatchProps {
  card: ChatCard
  data: WatchData
}

const CHIP = 'flex min-w-0 gap-1.5 rounded-xs bg-(--ui-bg-quaternary) px-2 py-1 text-xs text-(--ui-text-primary)'

function Bolt() {
  return <Codicon aria-hidden className="mt-0.5 shrink-0 text-(--portal-text-brand)" name="zap" size={11} />
}

export function WatchBody({ card, data }: WatchProps) {
  const { t } = useI18n()

  return (
    <CardShell aside={<Badge variant="muted">{data.account}</Badge>} card={card} connector={data.connector}>
      {/* Never cut short: the person agrees to all of it. */}
      <p className={cn(CHIP, 'items-start justify-self-start')}>
        <Bolt />
        <span className="min-w-0 break-words">{data.what}</span>
      </p>
      {data.elsewhere ? (
        <p className="text-xs text-(--ui-text-tertiary)">{t.connectors.watchCard.alreadyOn(data.elsewhere.agent)}</p>
      ) : null}
      <CardActions card={card} />
    </CardShell>
  )
}

/** One line after the answer. It records the moment, so it stays true when the watch ends later. */
export function WatchReceipt({ card, data }: WatchProps) {
  const { t } = useI18n()
  const copy = t.connectors.watchCard
  const started = card.state === 'done'
  const ending = started ? copy.started : card.state === 'declined' ? t.connectors.skip : card.outcome && copy.failed

  if (!ending) {
    return null
  }

  return (
    <div
      className="my-1 flex max-w-lg min-w-0 items-center gap-2 text-xs text-(--ui-text-secondary)"
      data-card-outcome={card.state}
    >
      <span aria-hidden className="flex shrink-0">
        <ConnectorLogo className="size-4 rounded-sm text-[0.5rem]" connector={connectorSubject(data.connector)} />
      </span>
      <Tip label={data.what}>
        <span className={cn(CHIP, 'items-start')}>
          <Bolt />
          <span className="truncate">{data.what}</span>
        </span>
      </Tip>
      <span className="shrink-0">
        {data.app} · {data.account}
      </span>
      <span className="ms-auto flex shrink-0 items-center gap-1 font-medium">
        {started ? <Codicon aria-hidden className={WORK_STATUS_SUCCESS_CLASS} name="check" size={12} /> : null}
        {ending}
      </span>
    </div>
  )
}
