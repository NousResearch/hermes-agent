import type { AwarenessAccountStatus } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { WATCHING_ACCOUNTS_DOCS_URL } from '@/lib/docs'
import { formatDayTime } from '@/lib/time'

import { PageCard, PageSection } from '../../../redesign/page-section'
import {
  $awareness,
  awarenessFor,
  formatClock,
  formatCostToday,
  isStaleSignIn,
  personReason,
  pollAwareness,
  refreshAwareness,
  useAwarenessOwner,
  watchedDisplayName
} from '../data/awareness'
import type { ConnectorCardModel } from '../types'

import { BrokenWatchNotice } from './broken-watch-notice'
import { stoppingLine, watchReachLine, watchStatusLine } from './watch-card'

export interface AwarenessPanelProps {
  /** The page's app cards, to name each watched account the way the page does. */
  cards: readonly ConnectorCardModel[]
  profile: ProfileScope
}

const GROUP_TITLE = 'text-[length:var(--portal-type-meta-size)] font-medium text-(--portal-text-secondary)'
const META = 'text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)'

/**
 * The Connections page's Awareness panel: "Today" (what watching did, from the same code as
 * `hermes awareness status`, and each watched account's last check) and when Hermes steps in. All of
 * it is read-only: quiet hours and the digest time are learned, the daily cap is fixed. Re-read every
 * 30 s while the panel is on screen (a background tick changes them).
 */
export function AwarenessPanel({ cards, profile }: AwarenessPanelProps) {
  const { locale, t } = useI18n()
  const copy = t.awareness.panel
  // Followed as the window moves to another machine: that machine's numbers, read at once.
  const owner = useAwarenessOwner(profile)
  const state = awarenessFor(useStore($awareness), owner)

  useEffect(() => {
    void refreshAwareness(owner)

    return pollAwareness(owner)
  }, [owner])

  const status = state.status

  if (status === null) {
    return state.error ? (
      <PageSection className="conn-section" data-slot="awareness-panel" title={copy.title}>
        <PageCard>
          <div className="flex items-center gap-3 p-4 text-[length:var(--portal-type-ui-size)]" role="alert">
            <span className="flex-1 text-(--portal-text-secondary)">{copy.loadFailed}</span>
            <Button onClick={() => void refreshAwareness(owner)} size="xs" variant="outline">
              {copy.retry}
            </Button>
          </div>
        </PageCard>
      </PageSection>
    ) : null
  }

  const stats: readonly [string, string, string?][] = [
    [copy.itemsSorted, String(status.triaged_today)],
    [
      copy.costToday,
      formatCostToday(status.cost_today_usd, copy.costUnderCent),
      // Named only from a real verdict today: never a reserved or failed call, nor the configured model.
      status.sorted_by_model && (status.triaged_by_model_today ?? 0) > 0
        ? copy.sortedBy(status.sorted_by_model)
        : undefined
    ],
    [copy.savedForDigest, copy.items(status.in_digest)]
  ]

  const quietSource = copy.quietSource[status.quiet_source as keyof typeof copy.quietSource] ?? copy.quietSource.default

  const quietWindow = copy.quietWindow(
    formatClock(status.quiet_start, locale),
    formatClock(status.quiet_end, locale),
    quietSource
  )

  const digestSource =
    copy.digestSource[status.digest_source as keyof typeof copy.digestSource] ?? copy.digestSource.default

  const people = status.people ?? []

  return (
    <PageSection
      className="conn-section"
      data-slot="awareness-panel"
      description={copy.subtitle}
      meta={status.in_quiet_hours ? <Badge variant="muted">{copy.quietNow}</Badge> : undefined}
      title={copy.title}
    >
      <PageCard>
        <div className="grid gap-4 p-4">
          {status.accounts.length === 0 ? (
            <p
              className="text-[length:var(--portal-type-ui-size)] text-(--portal-text-secondary)"
              data-slot="awareness-empty"
            >
              {copy.empty}{' '}
              <Button
                className="h-auto px-0"
                onClick={() => void window.hermesDesktop?.openExternal?.(WATCHING_ACCOUNTS_DOCS_URL)}
                size="inline"
                variant="textStrong"
              >
                {t.awareness.watch.learnMore}
              </Button>
            </p>
          ) : null}

          <section aria-label={copy.today} className="grid gap-3" data-slot="awareness-today">
            <h3 className={GROUP_TITLE}>{copy.today}</h3>
            {/* The daily cap is a budget guard, not a number to track: named only once it held something back. */}
            <p
              className="text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)"
              data-slot="awareness-stepped-in"
            >
              {copy.steppedIn(status.wakes_today)}
            </p>
            {status.held_by_cap_today > 0 ? (
              <p className={META} data-slot="awareness-daily-limit">
                {copy.dailyLimitReached(status.held_by_cap_today)}
              </p>
            ) : null}
            <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3" data-slot="awareness-stats">
              {stats.map(([label, value, hint]) => (
                <div className="grid gap-0.5" key={label}>
                  <dt className={META}>{label}</dt>
                  <dd className="text-[length:var(--portal-type-section-size)] font-medium text-(--portal-text-primary)">
                    {value}
                  </dd>
                  {hint ? <dd className={META}>{hint}</dd> : null}
                </div>
              ))}
            </dl>

            {status.accounts.length > 0 ? (
              <div className="grid gap-1" data-slot="awareness-accounts">
                <h4 className={META}>{copy.accounts}</h4>
                <ul className="grid">
                  {status.accounts.map(account => (
                    <WatchedAccountRow
                      account={account}
                      key={account.key}
                      name={watchedDisplayName(account, cards)}
                      stale={isStaleSignIn(account, cards)}
                    />
                  ))}
                </ul>
              </div>
            ) : null}

            {(status.stopping ?? [])
              // A connection watched again is watching, never also "stopped".
              .filter(row => !status.accounts.some(account => account.connection_id === row.connection_id))
              .map(row => {
                const app = appOfConnection(cards, row.connection_id) ?? ''

                return (
                  <p className={META} data-slot="awareness-stopping" key={row.connection_id}>
                    {app ? `${app}: ` : ''}
                    {stoppingLine('unconfirmed', t.awareness.watch, app)}
                  </p>
                )
              })}

            <div className="grid gap-1" data-slot="awareness-people">
              <h4 className={META}>{copy.importantPeople}</h4>
              {people.length === 0 ? (
                <p className={META}>{copy.importantPeopleEmpty}</p>
              ) : (
                <ul className="grid">
                  {people.map(person => (
                    <li
                      className="flex flex-wrap items-baseline gap-x-3 border-t border-(--portal-stroke-divider) py-2 first:border-t-0"
                      key={person.name}
                    >
                      <span className="text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)">
                        {person.name}
                      </span>
                      <span className={META}>{personReason(person, copy)}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section>

          <section
            aria-label={copy.settings}
            className="grid gap-3 border-t border-(--portal-stroke-divider) pt-4"
            data-slot="awareness-settings"
          >
            <h3 className={GROUP_TITLE}>{copy.settings}</h3>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="col-span-2 grid gap-1" data-slot="awareness-quiet-hours">
                <span className={META}>{copy.quietHours}</span>
                <span className="text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)">
                  {quietWindow}
                </span>
                <span className={META}>{copy.quietHint}</span>
              </div>
              <div className="grid gap-1" data-slot="awareness-digest-at">
                <span className={META}>{copy.digestAt}</span>
                <span className="text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)">
                  {copy.digestWindow(formatClock(status.digest_at, locale), digestSource)}
                </span>
                {status.next_digest_at ? (
                  <span className={META}>
                    {copy.nextDigest(formatDayTime(new Date(status.next_digest_at), locale))}
                  </span>
                ) : null}
              </div>
            </div>
          </section>
        </div>
      </PageCard>
    </PageSection>
  )
}

/** The app whose hosted accounts list this connection (a stopped watch names only its connection). */
function appOfConnection(cards: readonly ConnectorCardModel[], connectionId: string): string | undefined {
  return cards.find(card => card.ways.hosted?.accounts.some(account => account.connection_id === connectionId))?.name
}

interface WatchedAccountRowProps {
  account: AwarenessAccountStatus
  name: string
  /** The sign-in is no longer connected: never shown as watching. */
  stale: boolean
}

/**
 * Triage's own reason for the newest change, when it is worth reading: one that needed the user or
 * went to the digest. An ignored change, or one with no recorded reason, says nothing.
 */
export function lastReasonLine(
  account: AwarenessAccountStatus,
  copy: { lastForDigest: (reason: string) => string; lastNeededYou: (reason: string) => string }
): string {
  const reason = account.last_reason?.trim()

  if (!reason) {
    return ''
  }

  if (account.last_verdict === 'needs_now') {
    return copy.lastNeededYou(reason)
  }

  return account.last_verdict === 'digest' ? copy.lastForDigest(reason) : ''
}

function WatchedAccountRow({ account, name, stale }: WatchedAccountRowProps) {
  const { locale, t } = useI18n()
  const reach = stale ? '' : watchReachLine(account, t.awareness.watch, locale)
  const reason = lastReasonLine(account, t.awareness.watch)

  return (
    <li
      className="flex flex-wrap items-baseline gap-x-3 border-t border-(--portal-stroke-divider) py-2 first:border-t-0"
      data-awareness-account={account.key}
    >
      <span className="min-w-0 flex-1 truncate text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)">
        {name}
      </span>
      <span className={META} data-slot="awareness-account-status">
        {stale ? t.awareness.watch.noLongerConnected : watchStatusLine(account, t.awareness.watch, locale)}
      </span>
      {reach ? (
        <span className={`w-full ${META}`} data-slot="awareness-account-reach">
          {reach}
        </span>
      ) : null}
      {reason && !stale ? (
        <span className={`w-full ${META}`} data-slot="awareness-account-reason">
          {reason}
        </span>
      ) : null}
      {account.broken && !stale ? (
        <div className="w-full">
          <BrokenWatchNotice detail={account.broken} name={name} />
        </div>
      ) : null}
    </li>
  )
}
