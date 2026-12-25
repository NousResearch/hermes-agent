import type { AwarenessAccount, AwarenessStatusResult } from '@hermes/shared'

import { Switch } from '@/components/ui/switch'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { formatClock, formatDayTime } from '@/lib/time'
import { cn } from '@/lib/utils'

import { useAccountWatch, useWatchStatus } from '../data/watch'
import type { AccountRow } from '../types'

import { type ConnectionsCopy, useConnectionsCopy } from './connections-copy'

const META = 'text-[length:var(--portal-type-meta-size)]'

function checkedAt(iso: string, locale: string): string {
  const date = new Date(iso)

  return date.toDateString() === new Date().toDateString() ? formatClock(date, locale) : formatDayTime(date, locale)
}

/** What a watched account is doing: paused, the check's own error, or when it was last read. */
function watchedState(row: AwarenessAccount, copy: ConnectionsCopy['watch'], locale: string): string {
  if (row.paused) {
    return copy.paused
  }

  return row.error || (row.last_ok_at ? copy.lastChecked(checkedAt(row.last_ok_at, locale)) : copy.firstCheck)
}

interface WatchRowProps {
  account: AccountRow
  disabled: boolean
  name: string
  profile: ProfileScope
}

function WatchRow({ account, disabled, name, profile, status }: WatchRowProps & { status: AwarenessStatusResult }) {
  const copy = useConnectionsCopy().watch
  const { locale } = useI18n()
  const { note, on, pending, setOn, watched } = useAccountWatch(profile, account, status, copy)
  const failing = on && watched !== undefined && !watched.paused && Boolean(watched.error)

  const description = status.watch_refusal
    ? copy.onlyDefaultAgent
    : on
      ? watched
        ? watchedState(watched, copy, locale)
        : copy.firstCheck
      : copy.description

  return (
    <div className="flex items-center gap-3 pb-2" data-slot="account-watch">
      <div className="min-w-0 flex-1">
        <p className="text-[length:var(--portal-type-ui-size)] text-(--portal-text-secondary)">{copy.title}</p>
        <p className={cn(META, failing ? 'text-(--portal-text-danger)' : 'text-(--portal-text-tertiary)')}>
          {description}
        </p>
        {note ? (
          <p
            className={cn(
              META,
              'mt-1',
              note.kind === 'error' ? 'text-(--portal-text-danger)' : 'text-(--portal-text-secondary)'
            )}
            role={note.kind === 'error' ? 'alert' : 'status'}
          >
            {note.text}
          </p>
        ) : null}
      </div>
      <Switch
        // One app can list several accounts, so the name says which one this is.
        aria-label={`${copy.title}: ${name}`}
        checked={on}
        disabled={disabled || pending || Boolean(status.watch_refusal)}
        onCheckedChange={next => void setOn(next)}
      />
    </div>
  )
}

/** The switch that has Hermes check one connected account. Absent for an app it cannot watch, a sign-in that
 *  is not finished, and a backend that does not know the feature. */
export function AccountWatchRow(props: WatchRowProps) {
  const { account, profile } = props
  const status = useWatchStatus(profile)

  if (!status?.watchable_apps.includes(account.connector) || account.status === 'pending') {
    return null
  }

  return <WatchRow {...props} status={status} />
}

/** One line on top of the page while at least one account is watched. */
export function WatchStatusLine({ profile }: { profile: ProfileScope }) {
  const copy = useConnectionsCopy().watch
  const { locale } = useI18n()
  const status = useWatchStatus(profile)

  if (!status || status.accounts.length === 0) {
    return null
  }

  const summaryAt = status.next_digest_at ? formatClock(new Date(status.next_digest_at), locale) : ''

  const parts = [
    copy.watching(status.accounts.length),
    copy.alertsToday(status.alerts_today),
    summaryAt ? copy.waiting(status.waiting_for_digest, summaryAt) : ''
  ]

  return (
    <p className="conn-section-note" data-slot="watch-status">
      {parts.filter(Boolean).join(copy.joiner)}
    </p>
  )
}
