import type { CatalogRoutineChange, CatalogUpdateChoices } from '@/api/profiles'
import { Checkbox } from '@/components/ui/checkbox'
import type { CronJob } from '@/hermes'

import { useDeliveryLabel } from '../../routines/routine-detail'

import { useAppPackCopy } from './app-pack-copy'
import { useMarketCopy } from './market-copy'
import { scheduleLabel, useScheduleWords } from './schedule-label'

interface ChoiceProps {
  choices: CatalogUpdateChoices
  disabled: boolean
  onChange: (choices: CatalogUpdateChoices) => void
}

/** What a running or new routine says now and will say, with the choice to leave a running one on. */
export function RoutineChanges({
  routines,
  choices,
  disabled,
  onChange
}: ChoiceProps & { routines: readonly CatalogRoutineChange[] }) {
  const c = useAppPackCopy()
  const market = useMarketCopy()
  const words = useScheduleWords()
  const deliveryLabel = useDeliveryLabel()
  const fields = { prompt: market.instructions, schedule: c.schedule, delivery: c.delivery, skills: c.skills }
  const { keepRunning } = choices

  function show(field: keyof typeof fields, value: string) {
    if (field === 'delivery') {
      return deliveryLabel({ deliver: value } as CronJob)
    }
    // The exact expression stays visible: a friendly label can hide a detail.
    return field === 'schedule' && value.split(/\s+/).length === 5 ? `${scheduleLabel(value, words)} · ${value}` : value
  }

  return routines.map(row => {
    const kept = keepRunning.includes(row.id)
    return (
      <section className="app-pack-row" key={row.id}>
        <strong>
          {c.routine} · <bdi>{row.name}</bdi>
        </strong>
        {(Object.keys(fields) as (keyof typeof fields)[]).map(
          field =>
            row.after[field] !== undefined && (
              <dl className="app-pack-compare" key={field}>
                {row.before[field] && (
                  <>
                    <dt>
                      {fields[field]} · {c.now}
                    </dt>
                    <dd dir="auto">{show(field, row.before[field])}</dd>
                  </>
                )}
                <dt>
                  {fields[field]} · {c.afterUpdate}
                </dt>
                <dd dir="auto">{show(field, row.after[field] || '—')}</dd>
              </dl>
            )
        )}
        {row.files.length > 0 && (
          <dl className="app-pack-compare">
            <dt>{c.usedFiles}</dt>
            {row.files.map(path => (
              <dd dir="ltr" key={path}>
                {path}
              </dd>
            ))}
          </dl>
        )}
        {row.active && <p>{row.pauses && !kept ? c.pauses : c.staysOn}</p>}
        {row.can_keep && (
          <label className="app-pack-actions">
            <Checkbox
              checked={kept}
              disabled={disabled}
              onCheckedChange={value =>
                onChange({
                  ...choices,
                  keepRunning: value === true ? [...keepRunning, row.id] : keepRunning.filter(id => id !== row.id)
                })
              }
            />
            {c.keepRunning}
          </label>
        )}
      </section>
    )
  })
}

/** An update from another repository is a new author until the user says otherwise. */
export function SourceChange({
  change,
  choices,
  disabled,
  onChange
}: ChoiceProps & { change: { old: string; new: string } }) {
  const c = useAppPackCopy()
  return (
    <div className="app-pack-row" role="group">
      <p role="alert">{c.newSource(change.old, change.new)}</p>
      <label className="app-pack-actions">
        <Checkbox
          checked={choices.acceptSource}
          disabled={disabled}
          onCheckedChange={value => onChange({ ...choices, acceptSource: value === true })}
        />
        {c.acceptSource}
      </label>
    </div>
  )
}
