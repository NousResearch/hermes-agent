import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { WATCHING_ACCOUNTS_DOCS_URL } from '@/lib/docs'
import { relativeTime } from '@/lib/time'
import { cn } from '@/lib/utils'

import {
  $awareness,
  awarenessFor,
  refreshAwareness,
  setWatching,
  watchedEntry,
  watchOnSpelling,
  type WatchTarget
} from '../data/awareness'
import { accountName } from '../data/join'
import { localServerName } from '../derive'
import type { AccountRow, ConnectorCardModel } from '../types'

/**
 * What the app's page can offer to watch: each connected hosted account of an app Hermes has a
 * watcher for, or the profile's own MCP server (`mcp:<server>`, which the CLI watches too). A
 * plugin's server is not in `mcp_servers`, so it has no switch.
 */
export function watchTargets(
  card: ConnectorCardModel,
  accounts: readonly AccountRow[],
  watchableApps: readonly string[]
): WatchTarget[] {
  if (card.ways.hosted?.connected === true) {
    if (!watchableApps.includes(card.slug)) {
      return []
    }

    return accounts
      .filter(account => !account.disabled)
      .map(account => ({
        alias: account.alias ?? null,
        app: card.slug,
        connectionId: account.connection_id,
        kind: 'hosted',
        name: accountName(account)
      }))
  }

  if (card.ways.local !== null && card.plugin === undefined) {
    return [{ kind: 'mcp', name: card.name, server: localServerName(card) }]
  }

  return []
}

export interface WatchCardProps {
  accounts: readonly AccountRow[]
  card: ConnectorCardModel
  profile: ProfileScope
}

/** "Let Hermes watch this": one switch per account, off until the user turns it on. */
export function WatchCard({ accounts, card, profile }: WatchCardProps) {
  const { t } = useI18n()
  const copy = t.awareness.watch
  const state = awarenessFor(useStore($awareness), profile)
  const [notice, setNotice] = useState<{ kind: 'error' | 'info'; text: string } | null>(null)

  useEffect(() => {
    void refreshAwareness(profile)
  }, [profile])

  const targets = watchTargets(card, accounts, state.status?.watchable_apps ?? [])

  if (state.status === null || targets.length === 0) {
    return null
  }

  const toggle = async (target: WatchTarget, on: boolean) => {
    setNotice(null)
    const entry = watchedEntry(state.status, target)
    const outcome = await setWatching(profile, on || !entry ? watchOnSpelling(target) : entry.key, on)

    if (!outcome.ok) {
      setNotice({ kind: 'error', text: `${copy.failed}: ${outcome.message}` })

      return
    }

    setNotice({
      kind: 'info',
      text: outcome.warning ?? (on ? copy.turnedOn(target.name) : copy.turnedOff(target.name))
    })
  }

  return (
    <section className="conn-card conn-card-watch grid gap-2" data-slot="awareness-watch">
      <div>
        <h3 className="conn-sheet-section-title text-[length:var(--portal-type-section-size)] font-medium text-(--portal-text-primary)">
          {copy.title}
        </h3>
        <p className="mt-1 text-[length:var(--portal-type-ui-size)] text-(--portal-text-tertiary)">{copy.body}</p>
        <Button
          className="mt-1 h-auto px-0"
          onClick={() => void window.hermesDesktop?.openExternal?.(WATCHING_ACCOUNTS_DOCS_URL)}
          size="inline"
          variant="textStrong"
        >
          {copy.learnMore}
        </Button>
      </div>
      <ul className="grid">
        {targets.map(target => (
          <WatchRow
            entry={watchedEntry(state.status, target)}
            key={watchOnSpelling(target)}
            onChange={on => void toggle(target, on)}
            pending={state.pending.some(
              item => item === watchOnSpelling(target) || item === watchedEntry(state.status, target)?.key
            )}
            target={target}
          />
        ))}
      </ul>
      {notice ? (
        <p
          className={cn(
            'text-[length:var(--portal-type-meta-size)]',
            notice.kind === 'error' ? 'text-(--portal-text-danger)' : 'text-(--portal-text-secondary)'
          )}
          role={notice.kind === 'error' ? 'alert' : 'status'}
        >
          {notice.text}
        </p>
      ) : null}
    </section>
  )
}

interface WatchRowProps {
  entry: ReturnType<typeof watchedEntry>
  onChange: (on: boolean) => void
  pending: boolean
  target: WatchTarget
}

function WatchRow({ entry, onChange, pending, target }: WatchRowProps) {
  const { locale, t } = useI18n()
  const copy = t.awareness.watch
  const label = copy.switchLabel(target.name)

  const meta = entry
    ? entry.paused
      ? copy.paused
      : entry.last_check_at
        ? copy.lastChecked(relativeTime(Date.parse(entry.last_check_at), Date.now(), locale))
        : copy.notCheckedYet
    : null

  return (
    <li
      className="flex items-center gap-3 border-t border-(--portal-stroke-divider) py-2 first:border-t-0"
      data-watch-target={watchOnSpelling(target)}
    >
      <div className="min-w-0 flex-1">
        <p className="truncate text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)">
          {target.name}
        </p>
        {meta ? (
          <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">{meta}</p>
        ) : null}
        {entry?.broken ? (
          <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-badge-warn-ink)" role="alert">
            {copy.broken(entry.broken)}
          </p>
        ) : null}
      </div>
      <Switch aria-label={label} checked={entry !== undefined} disabled={pending} onCheckedChange={onChange} />
    </li>
  )
}
