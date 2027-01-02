import { memo } from 'react'

import { Badge } from '@/components/ui/badge'
import { RowButton } from '@/components/ui/row-button'
import { useI18n } from '@/i18n'
import { middleClickHandlers } from '@/lib/middle-click'
import { cn } from '@/lib/utils'
import type { InboxRow } from '@/store/inbox'

import { type OpenSessionIntent, openSessionIntentFromModifiers } from '../open-session'

import { InboxRowActions } from './inbox-row-menu'

export interface InboxRowCardProps {
  item: InboxRow
  /** The agent that ran the routine; absent when only one could have. */
  agentLabel?: string
  /** How long ago it arrived, in words. The words, not the clock: most rows sit out a minute tick. */
  age: string
  onArchive: (item: InboxRow) => Promise<void>
  onOpen: (item: InboxRow, intent: OpenSessionIntent) => void
  /** Folded under its routine's card: show only what differs from it. */
  compact?: boolean
}

/** One result in the Inbox list. */
export const InboxRowCard = memo(function InboxRowCard({
  age,
  agentLabel,
  compact,
  item,
  onArchive,
  onOpen
}: InboxRowCardProps) {
  const { t } = useI18n()
  const copy = t.inbox

  const preview = (
    <span className="line-clamp-2 min-w-0 text-xs leading-relaxed text-(--ui-text-tertiary)">
      {item.preview || copy.noPreview}
    </span>
  )

  return (
    <InboxRowActions item={item} onArchive={onArchive} onOpen={onOpen}>
      <RowButton
        className={cn(
          'flex w-full items-start gap-2.5 rounded-(--portal-radius-settings-card,var(--radius-xl)) bg-(--ui-bg-card) px-4 text-left group-hover/row:bg-[image:linear-gradient(var(--portal-surface-row-hover,var(--chrome-action-hover)),var(--portal-surface-row-hover,var(--chrome-action-hover)))] focus-visible:bg-[image:linear-gradient(var(--portal-surface-row-hover,var(--chrome-action-hover)),var(--portal-surface-row-hover,var(--chrome-action-hover)))] focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring/40',
          // `relative` holds the screen-reader text inside the scroller.
          compact ? 'relative py-2' : 'py-3'
        )}
        onClick={event => onOpen(item, openSessionIntentFromModifiers(event))}
        {...middleClickHandlers(() => onOpen(item, 'tab'))}
      >
        <span
          aria-label={item.unread ? copy.unread : undefined}
          className={cn('mt-1.5 size-1.5 shrink-0 rounded-full', item.unread ? 'bg-(--ui-success)' : 'bg-transparent')}
          role={item.unread ? 'status' : undefined}
        />
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className={cn('flex min-w-0 gap-2', compact ? 'items-baseline' : 'items-center')}>
            {compact ? (
              <>
                <span className="sr-only">{item.job_name}, </span>
                {preview}
              </>
            ) : (
              <>
                <span
                  className={cn(
                    'min-w-0 truncate text-[0.8125rem]',
                    item.unread ? 'font-semibold text-foreground' : 'font-medium text-(--ui-text-secondary)'
                  )}
                >
                  {item.job_name}
                </span>
                {agentLabel && (
                  <span className="max-w-1/3 truncate text-xs text-(--ui-text-tertiary)">{agentLabel}</span>
                )}
              </>
            )}
            {item.running && (
              <Badge size="xs" variant="warn">
                {copy.running}
              </Badge>
            )}
            {item.failed && (
              <Badge size="xs" variant="destructive">
                {t.common.failed}
              </Badge>
            )}
            <span className="inbox-row-time ml-auto shrink-0 text-[0.6875rem] text-(--ui-text-tertiary) tabular-nums">
              {age}
            </span>
          </span>
          {!compact && preview}
        </span>
      </RowButton>
    </InboxRowActions>
  )
})
