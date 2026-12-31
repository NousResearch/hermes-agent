import { Badge } from '@/components/ui/badge'
import { RowButton } from '@/components/ui/row-button'
import { useI18n } from '@/i18n'
import { relativeTime } from '@/lib/time'
import { cn } from '@/lib/utils'
import type { InboxRow } from '@/store/inbox'

interface InboxRowCardProps {
  item: InboxRow
  /** The agent that ran the routine. */
  agentLabel: string
  /** The page's minute clock (ms), so every row's age moves together. */
  now: number
  onOpen: (item: InboxRow) => void
}

/** One result in the Inbox list. */
export function InboxRowCard({ agentLabel, item, now, onOpen }: InboxRowCardProps) {
  const { locale, t } = useI18n()
  const copy = t.inbox

  return (
    <RowButton
      className="flex w-full items-start gap-2.5 rounded-(--portal-radius-settings-card,var(--radius-xl)) bg-(--ui-bg-card) px-4 py-3 text-left hover:bg-[image:linear-gradient(var(--portal-surface-row-hover,var(--chrome-action-hover)),var(--portal-surface-row-hover,var(--chrome-action-hover)))] focus-visible:bg-[image:linear-gradient(var(--portal-surface-row-hover,var(--chrome-action-hover)),var(--portal-surface-row-hover,var(--chrome-action-hover)))] focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring/40"
      onClick={() => onOpen(item)}
    >
      <span
        aria-label={item.unread ? copy.unread : undefined}
        className={cn('mt-1.5 size-1.5 shrink-0 rounded-full', item.unread ? 'bg-(--ui-success)' : 'bg-transparent')}
        role={item.unread ? 'status' : undefined}
      />
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="flex min-w-0 items-center gap-2">
          <span
            className={cn(
              'min-w-0 truncate text-[0.8125rem]',
              item.unread ? 'font-semibold text-foreground' : 'font-medium text-(--ui-text-secondary)'
            )}
          >
            {item.job_name}
          </span>
          <span className="max-w-1/3 truncate text-xs text-(--ui-text-tertiary)">{agentLabel}</span>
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
          <span className="ml-auto shrink-0 text-[0.6875rem] text-(--ui-text-tertiary) tabular-nums">
            {relativeTime(item.delivered_at * 1000, now, locale)}
          </span>
        </span>
        <span className="line-clamp-2 text-xs leading-relaxed text-(--ui-text-tertiary)">
          {item.preview || copy.noPreview}
        </span>
      </span>
    </RowButton>
  )
}
