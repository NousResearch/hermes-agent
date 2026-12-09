import type { AwarenessAccountStatus } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type FormEvent, useEffect, useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { WATCHING_ACCOUNTS_DOCS_URL } from '@/lib/docs'
import { formatDayTime } from '@/lib/time'

import { PageCard, PageSection } from '../../../redesign/page-section'
import {
  $awareness,
  awarenessFor,
  type AwarenessSettingKey,
  formatClock,
  formatCostToday,
  personReason,
  pollAwareness,
  refreshAwareness,
  saveAwarenessSetting,
  watchedDisplayName
} from '../data/awareness'
import type { ConnectorCardModel } from '../types'

import { BrokenWatchNotice } from './broken-watch-notice'
import { watchStatusLine } from './watch-card'

export interface AwarenessPanelProps {
  /** The page's app cards, to name each watched account the way the page does. */
  cards: readonly ConnectorCardModel[]
  profile: ProfileScope
}

const GROUP_TITLE = 'text-[length:var(--portal-type-meta-size)] font-medium text-(--portal-text-secondary)'
const META = 'text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)'

/**
 * The Connections page's Awareness panel: "Today" (what watching did, from the same code as
 * `hermes awareness status`, and each watched account's last check) and "Settings" (the bounds,
 * saved through `config.set`). Every number is re-read from the backend after a save, and every 30 s
 * while the panel is on screen (a background tick changes them).
 */
export function AwarenessPanel({ cards, profile }: AwarenessPanelProps) {
  const { locale, t } = useI18n()
  const copy = t.awareness.panel
  const state = awarenessFor(useStore($awareness), profile)

  useEffect(() => {
    void refreshAwareness(profile)

    return pollAwareness(profile)
  }, [profile])

  const status = state.status

  if (status === null) {
    return state.error ? (
      <PageSection className="conn-section" data-slot="awareness-panel" title={copy.title}>
        <PageCard>
          <div className="flex items-center gap-3 p-4 text-[length:var(--portal-type-ui-size)]" role="alert">
            <span className="flex-1 text-(--portal-text-secondary)">{copy.loadFailed}</span>
            <Button onClick={() => void refreshAwareness(profile)} size="xs" variant="outline">
              {copy.retry}
            </Button>
          </div>
        </PageCard>
      </PageSection>
    ) : null
  }

  const stats: readonly [string, string, string?][] = [
    [copy.steppedIn, copy.steppedInValue(status.wakes_today, status.max_wakes_per_day)],
    [copy.itemsSorted, String(status.triaged_today)],
    [
      copy.costToday,
      formatCostToday(status.cost_today_usd, copy.costUnderCent),
      status.triage_model ? copy.sortedBy(status.triage_model) : undefined
    ],
    [copy.savedForDigest, copy.items(status.in_digest)]
  ]

  const quietSource = copy.quietSource[status.quiet_source as keyof typeof copy.quietSource] ?? copy.quietSource.default

  const quietWindow = copy.quietWindow(
    formatClock(status.quiet_start, locale),
    formatClock(status.quiet_end, locale),
    quietSource
  )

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
            <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4" data-slot="awareness-stats">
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
                    <WatchedAccountRow account={account} key={account.key} name={watchedDisplayName(account, cards)} />
                  ))}
                </ul>
              </div>
            ) : null}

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
              <SettingField
                caption={copy.dailyCap}
                hint={copy.dailyCapHint}
                label={copy.dailyCap}
                profile={profile}
                setting="awareness.max_wakes_per_day"
                type="number"
                value={String(status.max_wakes_per_day)}
              />
              <SettingField
                caption={copy.digestAt}
                hint={
                  status.next_digest_at
                    ? copy.nextDigest(formatDayTime(new Date(status.next_digest_at), locale))
                    : undefined
                }
                label={copy.digestAt}
                profile={profile}
                setting="awareness.digest_at"
                type="time"
                value={status.digest_at}
              />
            </div>
          </section>
        </div>
      </PageCard>
    </PageSection>
  )
}

interface WatchedAccountRowProps {
  account: AwarenessAccountStatus
  name: string
}

function WatchedAccountRow({ account, name }: WatchedAccountRowProps) {
  const { locale, t } = useI18n()

  return (
    <li
      className="flex flex-wrap items-baseline gap-x-3 border-t border-(--portal-stroke-divider) py-2 first:border-t-0"
      data-awareness-account={account.key}
    >
      <span className="min-w-0 flex-1 truncate text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)">
        {name}
      </span>
      <span className={META}>{watchStatusLine(account, t.awareness.watch, locale)}</span>
      {account.broken ? (
        <div className="w-full">
          <BrokenWatchNotice detail={account.broken} name={name} />
        </div>
      ) : null}
    </li>
  )
}

interface SettingFieldProps {
  /** The visible caption above the field. */
  caption?: string
  hint?: string
  label: string
  profile: ProfileScope
  setting: AwarenessSettingKey
  type: 'number' | 'time'
  value: string
}

function SettingField({ caption, hint, label, profile, setting, type, value }: SettingFieldProps) {
  const { t } = useI18n()
  const copy = t.awareness.panel
  const [draft, setDraft] = useState(value)
  const [message, setMessage] = useState<{ error: boolean; text: string } | null>(null)

  useEffect(() => setDraft(value), [value])

  const save = async (event?: FormEvent) => {
    event?.preventDefault()

    if (draft.trim() === value) {
      return
    }

    const outcome = await saveAwarenessSetting(profile, setting, draft.trim())

    setMessage(
      outcome.ok ? { error: false, text: copy.saved } : { error: true, text: `${copy.saveFailed}: ${outcome.message}` }
    )
  }

  return (
    <form className="grid gap-1" data-awareness-setting={setting} onSubmit={event => void save(event)}>
      {caption ? (
        <span className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">{caption}</span>
      ) : null}
      <Input
        aria-label={label}
        className="h-8 text-xs"
        max={type === 'number' ? 1000 : undefined}
        min={type === 'number' ? 0 : undefined}
        onBlur={() => void save()}
        onChange={event => {
          setDraft(event.currentTarget.value)
          setMessage(null)
        }}
        type={type}
        value={draft}
      />
      {message ? (
        <span
          className={
            message.error
              ? 'text-[length:var(--portal-type-meta-size)] text-(--portal-text-danger)'
              : 'text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)'
          }
          role={message.error ? 'alert' : 'status'}
        >
          {message.text}
        </span>
      ) : hint ? (
        <span className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">{hint}</span>
      ) : null}
    </form>
  )
}
