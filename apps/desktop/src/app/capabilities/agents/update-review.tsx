import { Fragment, type ReactNode, useEffect, useRef, useState } from 'react'

import type { CatalogRoutineChange, CatalogUpdateChoices } from '@/api/profiles'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { useI18n } from '@/i18n'
import type { CronJob } from '@/types/cron'

import { useDeliveryLabel } from '../../routines/routine-detail'
import { useRoutinesCopy } from '../../routines/routines-copy'
import { catalogLabel } from '../catalog/catalog-data'

import { Footer } from './agent-footer'
import type { AppPackUpdate, useAppPack } from './app-pack'
import { useAppPackCopy } from './app-pack-copy'
import { useMarketCopy } from './market-copy'
import { scheduleLabel, useScheduleWords } from './schedule-label'

const ROUTINE = /^routine:([^:]+)(?::(name|delivery|prompt|schedule|add-paused))?$/
/** How the gateway names a newly required key among the changes. */
const REQUIRED_KEY = /^required key: (.+)$/

/** One change: what it is about, and what it says. */
function Change({ title, children }: { title: ReactNode; children: ReactNode }) {
  return (
    <section>
      <h4>{title}</h4>
      {children}
    </section>
  )
}

function useItemLabel(names?: ReadonlyMap<string, string>) {
  const c = useAppPackCopy()
  const market = useMarketCopy()
  const routines = useRoutinesCopy()
  const { t } = useI18n()
  const files = new Map([
    ['distribution.yaml', c.agentInfo],
    ['config.yaml', t.settings.pluginPages.agentSettings],
    ['SOUL.md', market.instructions]
  ])
  const fields = new Map([
    ['name', routines.name],
    ['delivery', c.delivery],
    ['prompt', market.instructions],
    ['schedule', c.schedule],
    ['add-paused', market.paused]
  ])
  return (path: string) => {
    const routine = ROUTINE.exec(path)
    if (routine) {
      const name = names?.get(routine[1]) || catalogLabel(routine[1])
      return <bdi>{[c.routine, name, fields.get(routine[2])].filter(Boolean).join(' · ')}</bdi>
    }
    const label = files.get(path)
    return (
      <>
        {label && `${label} · `}
        <bdi>{path}</bdi>
      </>
    )
  }
}

interface ChoiceProps {
  choices: CatalogUpdateChoices
  disabled: boolean
  onChange: (choices: CatalogUpdateChoices) => void
}

/** What a running or new routine says now and will say, with the choice to leave a running one on. */
function RoutineChange({ routine, choices, disabled, onChange }: ChoiceProps & { routine: CatalogRoutineChange }) {
  const c = useAppPackCopy()
  const market = useMarketCopy()
  const words = useScheduleWords()
  const deliveryLabel = useDeliveryLabel()
  const { id, name, before, after, files, active, pauses, can_keep: canKeep } = routine
  const { keepRunning } = choices
  const kept = keepRunning.includes(id)
  const fields = { schedule: c.schedule, delivery: c.delivery, skills: c.skills, prompt: market.instructions }

  function show(field: keyof typeof fields, value: string) {
    if (field === 'delivery') {
      return deliveryLabel({ deliver: value } as CronJob)
    }
    if (field !== 'schedule' || value.split(/\s+/).length !== 5) {
      return value
    }
    const label = scheduleLabel(value, words)
    return label === words.copy.schedule.custom ? value : label
  }

  return (
    <>
      {(Object.keys(fields) as (keyof typeof fields)[]).map(field => {
        const next = after[field]
        const old = before[field]
        if (next === undefined) {
          return null
        }
        const text = <bdi>{next ? show(field, next) : '—'}</bdi>
        return (
          <Change
            key={field}
            title={
              <>
                <bdi>{name}</bdi> · {fields[field]}
              </>
            }
          >
            {field === 'prompt' ? (
              <dl className="market-compare">
                {old && (
                  <>
                    <dt>{c.now}</dt>
                    <dd dir="auto">{old}</dd>
                  </>
                )}
                <dt>{c.afterUpdate}</dt>
                <dd dir="auto">{next || '—'}</dd>
              </dl>
            ) : (
              <p>
                {old && (
                  <>
                    <bdi>{show(field, old)}</bdi> <span className="market-arrow">→</span>{' '}
                  </>
                )}
                {text}
              </p>
            )}
          </Change>
        )
      })}
      {(files.length > 0 || active || canKeep) && (
        <Change title={<bdi>{name}</bdi>}>
          {active && <p>{pauses && !kept ? c.pauses : c.staysOn}</p>}
          {canKeep && (
            <label className="market-choice">
              <Checkbox
                checked={kept}
                disabled={disabled}
                onCheckedChange={value =>
                  onChange({
                    ...choices,
                    keepRunning: value === true ? [...keepRunning, id] : keepRunning.filter(other => other !== id)
                  })
                }
              />
              {c.keepRunning}
            </label>
          )}
          {files.length > 0 && (
            <>
              <p>{c.usedFiles}</p>
              <ul>
                {files.map(path => (
                  <li key={path}>
                    <bdi>{path}</bdi>
                  </li>
                ))}
              </ul>
            </>
          )}
        </Change>
      )}
    </>
  )
}

interface UpdateBodyProps extends ChoiceProps {
  update: AppPackUpdate
  canApply: boolean
  /** Titles of what the release requires that the copy does not have yet. */
  requires: readonly string[]
}

function UpdateBody({ update, canApply, requires, choices, disabled, onChange }: UpdateBodyProps) {
  const c = useAppPackCopy()
  const market = useMarketCopy()
  const label = useItemLabel(update.routineNames)
  const { sourceChange, conflicts, routines = [] } = update
  const described = (id: string) => routines.find(row => row.id === id)
  const keys = update.requiredEnv ?? update.changes.flatMap(path => REQUIRED_KEY.exec(path)?.[1] ?? [])
  const files = update.changes.filter(path => !ROUTINE.test(path) && !REQUIRED_KEY.test(path))
  const lists = {
    // The entries above already show these.
    changes: update.changes.filter(path => {
      const [, id, field] = ROUTINE.exec(path) ?? []
      return id && described(id)?.after[field as 'prompt'] === undefined
    }),
    activeRoutines: update.activeRoutines?.filter(id => !described(id)).map(id => `routine:${id}`),
    conflicts,
    preserved: update.preserved.filter(path => !conflicts.includes(path)),
    retired: update.retired,
    removedDependencies: update.removedDependencies
  }
  return (
    <div className="market-card market-changes">
      {!canApply && !conflicts.length && (
        <section role="alert">
          <h4>{c.blocked}</h4>
          {requires.length > 0 && <p>{market.requiredUpdate}</p>}
        </section>
      )}
      {sourceChange && (
        <section>
          <p role="alert">{c.newSource(sourceChange.old, sourceChange.new)}</p>
          <label className="market-choice">
            <Checkbox
              checked={choices.acceptSource}
              disabled={disabled}
              onCheckedChange={value => onChange({ ...choices, acceptSource: value === true })}
            />
            {c.acceptSource}
          </label>
        </section>
      )}
      {routines.map(routine => (
        <RoutineChange choices={choices} disabled={disabled} key={routine.id} onChange={onChange} routine={routine} />
      ))}
      {(keys.length > 0 || requires.length > 0) && (
        <Change title={c.newRequirement}>
          <ul>
            {keys.map(name => (
              <li key={name}>
                <code dir="ltr">{name}</code>
              </li>
            ))}
            {requires.map(title => (
              <li key={title}>{title}</li>
            ))}
          </ul>
        </Change>
      )}
      {(Object.keys(lists) as (keyof typeof lists)[]).map(kind => (
        <Fragment key={kind}>
          {Boolean(lists[kind]?.length) && (
            <Change title={kind === 'conflicts' && canApply ? c.retainedConflicts : c[kind]}>
              <ul>
                {lists[kind]?.map(path => (
                  <li key={path}>{label(path)}</li>
                ))}
              </ul>
            </Change>
          )}
        </Fragment>
      ))}
      {files.length > 0 && (
        <Change title={c.changedFiles(files.length)}>
          <ul>
            {files.map(path => (
              <li key={path}>{label(path)}</li>
            ))}
          </ul>
        </Change>
      )}
    </div>
  )
}

const NOTHING: CatalogUpdateChoices = { keepRunning: [], acceptSource: false }

/** The update review: the button that opens it, and the view that takes the sheet's place while it is open. */
export function useUpdateReview(
  { update: offer, failure }: ReturnType<typeof useAppPack>,
  requires: readonly string[],
  setup: ReactNode
) {
  const c = useAppPackCopy()
  const { t } = useI18n()
  const heading = useRef<HTMLHeadingElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)
  // Nothing is kept running or accepted until the user says so, for this one release.
  const [review, setReview] = useState<{ id: string; choices: CatalogUpdateChoices }>()
  const update = offer?.update
  const open = Boolean(update && review?.id === update.reviewId)
  useEffect(() => {
    if (open) {
      heading.current?.focus()
    }
  }, [open])
  if (!offer || !update) {
    return undefined
  }

  const { apply, disabled } = offer
  const choices = open ? review!.choices : NOTHING
  const canApply =
    update.canApply && Boolean(update.reviewId) && update.conflicts.every(path => update.preserved.includes(path))
  const { from, to, reviewId } = update
  function close() {
    setReview(undefined)
    requestAnimationFrame(() => trigger.current?.focus())
  }

  return {
    open,
    trigger: (
      <div className="market-card market-update">
        <strong>{c.versions(from, to)}</strong>
        <Button
          disabled={disabled}
          onClick={() => setReview({ id: reviewId, choices: NOTHING })}
          ref={trigger}
          variant="secondary"
        >
          {c.reviewUpdate}
        </Button>
      </div>
    ),
    body: (
      <>
        <section className="market-text">
          <h3 className="outline-none" ref={heading} tabIndex={-1}>
            {c.reviewUpdate}
          </h3>
          <p className="market-versions">{c.versions(from, to)}</p>
          <UpdateBody
            canApply={canApply}
            choices={choices}
            disabled={disabled}
            onChange={next => setReview({ id: reviewId, choices: next })}
            requires={requires}
            update={update}
          />
        </section>
        {setup}
      </>
    ),
    footer: (
      <Footer
        notes={
          failure && (
            <p className="market-problem" role="alert">
              {failure}
            </p>
          )
        }
      >
        <Button onClick={close} variant="secondary">
          {t.updates.notNow}
        </Button>
        {canApply && (
          <Button
            disabled={disabled || Boolean(update.sourceChange && !choices.acceptSource)}
            loading={disabled}
            onClick={() => apply(choices)}
          >
            {update.conflicts.length ? c.keepAndApply : c.apply}
          </Button>
        )}
      </Footer>
    )
  }
}
