import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { WATCHING_ACCOUNTS_DOCS_URL } from '@/lib/docs'
import { relativeTime } from '@/lib/time'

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

import { BrokenWatchNotice } from './broken-watch-notice'

/** Whether Awareness watches this app's installed local MCP server (false when none is installed). */
export function useWatchingLocalServer(card: ConnectorCardModel, profile: ProfileScope, installed: boolean): boolean {
  const status = awarenessFor(useStore($awareness), profile).status
  const server: WatchTarget = { kind: 'mcp', name: card.name, server: localServerName(card) }

  return installed && watchedEntry(status, server) !== undefined
}

/**
 * What the app's page can offer to watch: each connected hosted account of an app Hermes has a
 * watcher for, or a local MCP server (`mcp:<server>`, which the CLI watches too), the user's own
 * or one a plugin brings: the backend's server inventory merges both, and watches, reads and
 * trust-gates them alike.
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

  if (card.ways.local !== null) {
    return [{ kind: 'mcp', name: card.name, server: localServerName(card) }]
  }

  return []
}

export interface WatchCardProps {
  accounts: readonly AccountRow[]
  /** The app page offers Reconnect for this local server (its header menu's own action). */
  canReconnect: boolean
  card: ConnectorCardModel
  onReconnect: () => void
  profile: ProfileScope
}

/** "Let Hermes watch this": one switch per account, off until the user turns it on. */
export function WatchCard({ accounts, canReconnect, card, onReconnect, profile }: WatchCardProps) {
  const { t } = useI18n()
  const copy = t.awareness.watch
  const state = awarenessFor(useStore($awareness), profile)
  const [notice, setNotice] = useState<null | string>(null)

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

    // The row's own status line already says Watching / Off; only a refusal or a caveat adds words.
    setNotice(outcome.ok ? outcome.warning : `${copy.failed}: ${outcome.message}`)
  }

  const reconnect = card.ways.hosted?.connected === true || canReconnect ? onReconnect : undefined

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
            onReconnect={reconnect}
            pending={state.pending.some(
              item => item === watchOnSpelling(target) || item === watchedEntry(state.status, target)?.key
            )}
            target={target}
          />
        ))}
      </ul>
      {notice ? (
        <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-danger)" role="alert">
          {notice}
        </p>
      ) : null}
    </section>
  )
}

interface WatchRowProps {
  entry: ReturnType<typeof watchedEntry>
  onChange: (on: boolean) => void
  onReconnect?: () => void
  pending: boolean
  target: WatchTarget
}

type WatchEntry = NonNullable<ReturnType<typeof watchedEntry>>
type WatchCopy = ReturnType<typeof useI18n>['t']['awareness']['watch']

/**
 * The one status line under a switch: "Off", or "Watching · <last check>". "Last checked" is a
 * check that worked; when the latest one failed the line says so (and when it last worked).
 */
export function watchStatusLine(entry: undefined | WatchEntry, copy: WatchCopy, locale: string): string {
  if (!entry) {
    return copy.statusOff
  }

  if (entry.paused) {
    return copy.statusWatching(copy.paused)
  }

  const ago = (stamp: string) => relativeTime(Date.parse(stamp), Date.now(), locale)

  if (!entry.last_check_at) {
    return copy.statusWatching(copy.notCheckedYet)
  }

  if (entry.last_status !== 'error') {
    return copy.statusWatching(copy.lastChecked(ago(entry.last_check_at)))
  }

  const failed = copy.couldntCheck(ago(entry.last_check_at))

  return copy.statusWatching(entry.last_ok_at ? `${failed} · ${copy.lastWorked(ago(entry.last_ok_at))}` : failed)
}

function WatchRow({ entry, onChange, onReconnect, pending, target }: WatchRowProps) {
  const { locale, t } = useI18n()
  const copy = t.awareness.watch
  const label = copy.switchLabel(target.name)

  return (
    <li
      className="flex items-center gap-3 border-t border-(--portal-stroke-divider) py-2 first:border-t-0"
      data-watch-target={watchOnSpelling(target)}
    >
      <div className="min-w-0 flex-1">
        <p className="truncate text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)">
          {target.name}
        </p>
        <p
          className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)"
          data-slot="awareness-watch-status"
        >
          {watchStatusLine(entry, copy, locale)}
        </p>
        {entry?.broken ? (
          <BrokenWatchNotice detail={entry.broken} name={target.name} onReconnect={onReconnect} />
        ) : null}
      </div>
      <Switch aria-label={label} checked={entry !== undefined} disabled={pending} onCheckedChange={onChange} />
    </li>
  )
}
