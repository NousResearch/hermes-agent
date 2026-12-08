import { useStore } from '@nanostores/react'
import { type FormEvent, useEffect, useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { WATCHING_ACCOUNTS_DOCS_URL } from '@/lib/docs'
import { formatDayTime, relativeTime } from '@/lib/time'

import { PageCard, PageSection } from '../../../redesign/page-section'
import {
  $awareness,
  awarenessFor,
  type AwarenessSettingKey,
  refreshAwareness,
  saveAwarenessSetting
} from '../data/awareness'

const USD = new Intl.NumberFormat(undefined, { currency: 'USD', maximumFractionDigits: 4, style: 'currency' })

export interface AwarenessPanelProps {
  profile: ProfileScope
}

/**
 * The Connections page's Awareness panel: what watching did (the numbers `hermes awareness status`
 * prints), the settings that bound it, and each watched account's last check. Settings save through
 * `config.set`; every number is re-read from the backend after a save.
 */
export function AwarenessPanel({ profile }: AwarenessPanelProps) {
  const { locale, t } = useI18n()
  const copy = t.awareness.panel
  const state = awarenessFor(useStore($awareness), profile)

  useEffect(() => {
    void refreshAwareness(profile)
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

  const stats: readonly [string, string][] = [
    [copy.wakes, copy.wakesValue(status.wakes_today, status.max_wakes_per_day)],
    [copy.triage, String(status.triage_calls)],
    [copy.cost, USD.format(status.total_cost_usd)],
    [copy.waiting, String(status.in_digest)]
  ]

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

          <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4" data-slot="awareness-stats">
            {stats.map(([label, value]) => (
              <div className="grid gap-0.5" key={label}>
                <dt className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">{label}</dt>
                <dd className="text-[length:var(--portal-type-section-size)] font-medium text-(--portal-text-primary)">
                  {value}
                </dd>
              </div>
            ))}
          </dl>

          <div className="grid gap-3 sm:grid-cols-3" data-slot="awareness-settings">
            <fieldset className="grid gap-1">
              <legend className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">
                {copy.quietHours}
              </legend>
              <div className="flex items-center gap-2">
                <SettingField
                  label={copy.quietFrom}
                  profile={profile}
                  setting="awareness.quiet_hours.start"
                  type="time"
                  value={status.quiet_start}
                />
                <SettingField
                  label={copy.quietTo}
                  profile={profile}
                  setting="awareness.quiet_hours.end"
                  type="time"
                  value={status.quiet_end}
                />
              </div>
            </fieldset>
            <SettingField
              caption={copy.dailyCap}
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

          {status.accounts.length > 0 ? (
            <div className="grid gap-1" data-slot="awareness-accounts">
              <h3 className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">
                {copy.accounts}
              </h3>
              <ul className="grid">
                {status.accounts.map(account => (
                  <li
                    className="flex flex-wrap items-baseline gap-x-3 border-t border-(--portal-stroke-divider) py-2 first:border-t-0"
                    data-awareness-account={account.key}
                    key={account.key}
                  >
                    <span className="min-w-0 flex-1 truncate text-[length:var(--portal-type-body-size)] text-(--portal-text-primary)">
                      {account.label}
                    </span>
                    <span className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">
                      {account.paused
                        ? t.awareness.watch.paused
                        : account.last_check_at
                          ? t.awareness.watch.lastChecked(
                              relativeTime(Date.parse(account.last_check_at), Date.now(), locale)
                            )
                          : t.awareness.watch.notCheckedYet}
                    </span>
                    {account.broken ? (
                      <p
                        className="w-full text-[length:var(--portal-type-meta-size)] text-(--portal-badge-warn-ink)"
                        data-slot="awareness-broken"
                        role="alert"
                      >
                        {t.awareness.watch.broken(account.broken)}
                      </p>
                    ) : null}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>
      </PageCard>
    </PageSection>
  )
}

interface SettingFieldProps {
  /** A visible caption above the field; quiet hours' pair shares its fieldset legend instead. */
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
