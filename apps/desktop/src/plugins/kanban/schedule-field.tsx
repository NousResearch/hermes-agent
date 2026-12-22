/**
 * Wake-time control for the Scheduled column.
 *
 * `scheduled` is a locked lane — a park only makes sense with a deadline, so a
 * drag can't carry one. This is the board's half of `hermes kanban schedule
 * --until`: it shows a parked card's wake time and lets the user set, move or
 * clear it, and PATCHes `status: 'scheduled'` with an ISO `scheduled_until`
 * (the plugin API hands it to `schedule_task(until=…)`, the same parser the CLI
 * uses). "Wake now" unblocks through the ordinary `ready` transition.
 */

import { Button, Codicon, Input, Tip } from '@hermes/plugin-sdk'
import { useState } from 'react'

import { ago, type KanbanText, useKanban } from './ui'

/** Columns the backend's `schedule_task` accepts a park from. `running` is
 *  left out on purpose (parking a live worker is an operator action, not a
 *  drawer button) and `triage`/`review`/`done`/`archived` are not parkable. */
export const SCHEDULABLE_STATUSES = ['todo', 'ready', 'blocked'] as const

const pad = (n: number) => String(n).padStart(2, '0')

/** `datetime-local` speaks local wall time as `YYYY-MM-DDTHH:mm`. */
function localInputValue(date: Date): string {
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`
}

/** Default the form to the next full hour, so an untouched submit is valid. */
function defaultWakeInput(): string {
  const next = new Date(Date.now() + 60 * 60 * 1000)
  next.setMinutes(0, 0, 0)

  return localInputValue(next)
}

/** What the control can act on: a parked card, or one the backend will park. */
export function canSchedule(status: string): boolean {
  return status === 'scheduled' || (SCHEDULABLE_STATUSES as readonly string[]).includes(status)
}

/** Human text for a wake deadline: relative ("in 8 hr") — the board's own unit. */
export function wakeLabel(scheduledUntil: null | number | undefined, k: KanbanText): null | string {
  const when = ago(scheduledUntil)

  return when ? k.wakesIn(when) : null
}

export function ScheduleField({
  onSchedule,
  onWake,
  pending,
  scheduledUntil,
  status
}: {
  /** `untilISO` is a UTC ISO 8601 stamp derived from the local picker value. */
  onSchedule: (untilISO: string, reason: string) => void
  onWake: () => void
  pending?: boolean
  scheduledUntil?: null | number
  status: string
}) {
  const k = useKanban()
  const [open, setOpen] = useState(false)
  const [value, setValue] = useState(defaultWakeInput)
  const [reason, setReason] = useState('')
  const [error, setError] = useState<null | string>(null)

  if (!canSchedule(status)) {
    return null
  }

  const parked = status === 'scheduled'
  const deadline = wakeLabel(scheduledUntil, k)

  const openForm = () => {
    setValue(scheduledUntil ? localInputValue(new Date(scheduledUntil * 1000)) : defaultWakeInput())
    setReason('')
    setError(null)
    setOpen(true)
  }

  const submit = () => {
    const picked = new Date(value)

    // An empty or garbled picker value parses to NaN; a past time would wake on
    // the very next tick, which reads as "it ran immediately" — refuse both here
    // rather than round-tripping to a 400 or a surprise run.
    if (!value || Number.isNaN(picked.getTime()) || picked.getTime() <= Date.now()) {
      setError(k.scheduleInvalid)

      return
    }

    onSchedule(picked.toISOString(), reason.trim())
    setOpen(false)
  }

  return (
    <div className="flex flex-col gap-1">
      {parked &&
        (deadline ? (
          <Tip label={k.wakesInTip}>
            <span className="cursor-help">{deadline}</span>
          </Tip>
        ) : (
          <span className="text-(--ui-text-quaternary)">{k.noWakeTime}</span>
        ))}
      {!open && (
        <div className="flex flex-wrap items-center gap-1">
          <Button disabled={pending} onClick={openForm} size="xs" variant="ghost">
            <Codicon name="watch" size="0.75rem" />
            {parked ? k.rescheduleAction : k.scheduleAction}
          </Button>
          {parked && (
            <Button disabled={pending} onClick={onWake} size="xs" variant="ghost">
              <Codicon name="debug-continue" size="0.75rem" />
              {k.wakeNow}
            </Button>
          )}
        </div>
      )}
      {open && (
        <div className="flex flex-col gap-1.5">
          <Input
            aria-label={k.wakeTime}
            min={localInputValue(new Date())}
            onChange={event => {
              setValue(event.target.value)
              setError(null)
            }}
            step={60}
            type="datetime-local"
            value={value}
          />
          <Input
            aria-label={k.scheduleReason}
            onChange={event => setReason(event.target.value)}
            placeholder={k.scheduleReasonPlaceholder}
            value={reason}
          />
          {error && <span className="text-[0.6875rem] text-destructive">{error}</span>}
          <div className="flex items-center gap-1">
            <Button disabled={pending} onClick={submit} size="xs" variant="secondary">
              {k.scheduleSubmit}
            </Button>
            <Button onClick={() => setOpen(false)} size="xs" variant="ghost">
              {k.cancel}
            </Button>
          </div>
          <span className="text-[0.625rem] leading-snug text-(--ui-text-quaternary)">{k.scheduleHint}</span>
        </div>
      )}
    </div>
  )
}
