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
  awarenessKey,
  type AwarenessState,
  refreshAwareness,
  setWatching,
  staleAgainst,
  useAwarenessOwner,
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
  const status = awarenessFor(useStore($awareness), useAwarenessOwner(profile)).status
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

    const live = accounts.filter(account => !account.disabled)

    return live.map(account => ({
      alias: account.alias ?? null,
      app: card.slug,
      connectionId: account.connection_id,
      kind: 'hosted',
      name: accountName(account),
      only: live.length === 1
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
  // The machine and profile this card shows, followed as the window moves to another machine.
  const owner = useAwarenessOwner(profile)
  const ownerKey = awarenessKey(owner)
  const state = awarenessFor(useStore($awareness), owner)
  // Each machine and profile keeps its own notice: a write's result is shown only under the owner it
  // reports on, and a late answer from one never replaces or clears another's.
  const [notices, setNotices] = useState<Readonly<Record<string, null | string>>>({})
  const notice = notices[ownerKey] ?? null
  const noteFor = (key: string, text: null | string) => setNotices(all => ({ ...all, [key]: text }))

  useEffect(() => {
    void refreshAwareness(owner)
  }, [owner])

  const targets = watchTargets(card, accounts, state.status?.watchable_apps ?? [])
  const hosted = card.ways.hosted
    ? { accounts, connected: card.ways.hosted.connected, retiredAccounts: card.ways.hosted.retiredAccounts }
    : null

  // A watched sign-in of this app that the reconnect replaced: it is not shown as watching anything.
  const stale = (state.status?.accounts ?? []).filter(entry => entry.app === card.slug && staleAgainst(entry, hosted))
  // A stored grant of this app that names no single account here (a bare legacy "gmail" when there
  // are several): never bound to one silently, only offered to stop, exactly as stored.
  const unmatched = (state.status?.accounts ?? []).filter(
    entry =>
      entry.app === card.slug &&
      !stale.includes(entry) &&
      !targets.some(target => watchedEntry(state.status, target)?.key === entry.key)
  )

  if (state.status === null || (targets.length === 0 && stale.length === 0 && unmatched.length === 0)) {
    return null
  }

  // A profile that cannot watch (only main Hermes does) offers no switch to turn on, only its reason;
  // a watch that is on still shows, so it can be turned off, and every stop button stays.
  const refusal = state.status.watch_refusal || ''
  const shown = refusal ? targets.filter(target => watchedEntry(state.status, target) !== undefined) : targets

  const toggle = async (target: WatchTarget, on: boolean) => {
    const key = ownerKey

    noteFor(key, null)
    const entry = watchedEntry(state.status, target)

    // Off stops exactly the stored grant this row shows: by label, a bare legacy "gmail" would go with
    // "gmail@conn_1" (both labelled "gmail"), withdrawing a consent the user never saw here.
    const outcome =
      on || !entry
        ? await setWatching(owner, watchOnSpelling(target), on)
        : await setWatching(owner, entry.key, false, { exact: true })

    // The row's own status line already says Watching / Off; only a refusal or a caveat adds words.
    noteFor(key, outcome.ok ? outcome.warning : `${copy.failed}: ${outcome.message}`)
  }

  const stopOld = async (grant: string) => {
    const key = ownerKey

    noteFor(key, null)
    const outcome = await setWatching(owner, grant, false, { exact: true })

    noteFor(key, outcome.ok ? outcome.warning : `${copy.failed}: ${outcome.message}`)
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
      {stale.map(entry => (
        <div
          className="grid gap-1 rounded-md border border-(--portal-stroke-divider) p-2"
          data-slot="awareness-stale-sign-in"
          key={entry.key}
          role="status"
        >
          <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-secondary)">
            {copy.staleSignIn(card.name)}
          </p>
          <Button
            className="h-auto justify-self-start px-0"
            disabled={state.pending.includes(entry.key)}
            onClick={() => void stopOld(entry.key)}
            size="inline"
            variant="textStrong"
          >
            {copy.stopOld}
          </Button>
        </div>
      ))}
      {unmatched.map(entry => (
        <div
          className="grid gap-1 rounded-md border border-(--portal-stroke-divider) p-2"
          data-awareness-grant={entry.key}
          data-slot="awareness-unmatched-grant"
          key={entry.key}
          role="status"
        >
          <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-secondary)">
            {copy.unmatchedGrant(card.name, entry.label)}
          </p>
          <Button
            className="h-auto justify-self-start px-0"
            disabled={state.pending.includes(entry.key)}
            onClick={() => void stopOld(entry.key)}
            size="inline"
            variant="textStrong"
          >
            {copy.stopThisWatch}
          </Button>
        </div>
      ))}
      {refusal ? (
        <p
          className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)"
          data-slot="awareness-watch-refused"
        >
          {refusal}
        </p>
      ) : null}
      <ul className="grid">
        {shown.map(target => (
          <WatchRow
            appName={card.name}
            entry={watchedEntry(state.status, target)}
            key={watchOnSpelling(target)}
            onChange={on => void toggle(target, on)}
            onReconnect={reconnect}
            pending={state.pending.some(
              item => item === watchOnSpelling(target) || item === watchedEntry(state.status, target)?.key
            )}
            stopping={stoppingOf(state, target)}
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
  /** The app's name as the page shows it ("Gmail"). */
  appName: string
  entry: ReturnType<typeof watchedEntry>
  onChange: (on: boolean) => void
  onReconnect?: () => void
  pending: boolean
  /** A stopped watch the Portal has not finished removing. */
  stopping?: StopState
  target: WatchTarget
}

/** unconfirmed: the Portal has not confirmed the unwatch (the backend keeps asking; status lists it).
 *  vendor_cleanup: the Portal ended the watch and said the app's own cleanup is still running. */
export type StopState = 'unconfirmed' | 'vendor_cleanup'

/** The stop state the backend reported for this target: the status list, else this window's own stop. */
export function stoppingOf(state: AwarenessState, target: WatchTarget): StopState | undefined {
  if (target.kind !== 'hosted') {
    return undefined
  }

  if (state.status?.stopping?.some(row => row.connection_id === target.connectionId)) {
    return 'unconfirmed'
  }

  return state.stops[watchOnSpelling(target)] === 'cleanup_pending' ? 'vendor_cleanup' : undefined
}

/** What is still true after a stop the Portal has not finished; never reads as watching or as cleaned up. */
export function stoppingLine(stopping: StopState, copy: WatchCopy, appName: string): string {
  return stopping === 'vendor_cleanup' ? copy.stoppingVendorCleanup(appName) : copy.stoppingUnconfirmed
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

  if (entry.inactive) {
    return copy.statusWatching(copy.inactive)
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

/**
 * How the account reaches Hermes, from what is known: the watcher's real interval, and a pushed
 * update only once one was received here (a push registration alone says nothing). Empty when off.
 */
export function watchReachLine(entry: undefined | WatchEntry, copy: WatchCopy, locale: string): string {
  if (!entry || entry.paused || entry.inactive) {
    return ''
  }

  const parts =
    entry.coverage === 'checkin'
      ? [copy.checkedFewTimesADay]
      : entry.check_every_minutes
        ? [copy.checkedEvery(entry.check_every_minutes)]
        : []

  // Push is named only once a change really arrived by push; a registration alone says nothing.
  if (entry.push === 'delivering' && entry.last_received_via === 'push' && entry.last_received) {
    parts.push(copy.pushArrived(relativeTime(Date.parse(entry.last_received), Date.now(), locale)))
  }

  return parts.join(' · ')
}

/** An unnamed account among several: the backend refuses to watch it until it has a name. */
export const needsName = (target: WatchTarget): boolean => target.kind === 'hosted' && !target.only && !target.alias

function WatchRow({ appName, entry, onChange, onReconnect, pending, stopping, target }: WatchRowProps) {
  const { locale, t } = useI18n()
  const copy = t.awareness.watch
  const label = copy.switchLabel(target.name)
  // Turning on needs a name first; a watch already on can always be turned off.
  const blocked = !entry && needsName(target)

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
        {watchReachLine(entry, copy, locale) ? (
          <p
            className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)"
            data-slot="awareness-watch-reach"
          >
            {watchReachLine(entry, copy, locale)}
          </p>
        ) : null}
        {blocked ? (
          <p
            className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)"
            data-slot="awareness-watch-name-first"
          >
            {copy.nameFirst(appName)}
          </p>
        ) : null}
        {stopping && !entry ? (
          <p
            className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)"
            data-slot="awareness-watch-stopping"
          >
            {stoppingLine(stopping, copy, appName)}
          </p>
        ) : null}
        {entry?.broken ? (
          <BrokenWatchNotice detail={entry.broken} name={target.name} onReconnect={onReconnect} />
        ) : null}
      </div>
      <Switch
        aria-label={label}
        checked={entry !== undefined}
        disabled={pending || blocked}
        onCheckedChange={onChange}
      />
    </li>
  )
}
