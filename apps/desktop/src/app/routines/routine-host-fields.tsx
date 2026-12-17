import { Button } from '@/components/ui/button'
import { Field, FieldHint } from '@/components/ui/field'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'

import { MODEL_DEFAULT, type RoutineDraft } from './routine-draft'
import type { HostCheck, RunOnChoice } from './routine-host'
import { deliveryTargets } from './routine-model'
import { useRoutinesCopy } from './routines-copy'

// Radix selects reject '': the sheet's own machine rides this value.
const HERE = '__here__'

interface RunOnFieldProps {
  choices: readonly RunOnChoice[]
  value: null | string
  onChange: (choice: RunOnChoice) => void
  /** A routine that runs a script stored on its machine: it can only run there. */
  pinnedByScript: boolean
  /** Editing: picking another machine makes a paused copy there (the note under the field says so). */
  copying: boolean
  /** A paused attempt is in flight: its retry stays bound to the machine it started on. */
  locked?: boolean
}

/** Run on: the sheet's own machine, or another one the app is signed in to. Shown only when there is
 *  such another machine. */
export function RunOnField({ choices, copying, locked = false, onChange, pinnedByScript, value }: RunOnFieldProps) {
  const copy = useRoutinesCopy()
  const own = choices[0]

  if (choices.length < 2 || !own) {
    return null
  }

  if (pinnedByScript) {
    return (
      <Field label={copy.runOn}>
        <FieldHint>{copy.scriptStaysHere(own.label)}</FieldHint>
      </Field>
    )
  }

  const chosen = choices.find(choice => choice.connectionId === value) ?? own

  return (
    <Field htmlFor="routine-run-on" label={copy.runOn}>
      <Select
        disabled={locked}
        onValueChange={next => {
          const choice = choices.find(row => (row.connectionId ?? HERE) === next)

          if (choice) {
            onChange(choice)
          }
        }}
        value={value ?? HERE}
      >
        <SelectTrigger id="routine-run-on">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {choices.map(choice => (
            <SelectItem key={choice.connectionId ?? HERE} value={choice.connectionId ?? HERE}>
              {choice.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {copying && value !== null && <FieldHint>{copy.copyNote(chosen.label)}</FieldHint>}
    </Field>
  )
}

interface HostNoticeProps {
  check: HostCheck
  draft: RoutineDraft
  /** The chosen machine's name. */
  host: string
  /** The sheet's own machine's name: what only it has. */
  here: string
  set: (patch: Partial<RoutineDraft>) => void
  onDropLocalOnly: () => void
}

/** What the chosen machine lacks, each with the one change that corrects it. Save stays blocked while
 *  any is listed (routine-host.ts::hostBlocksSave). */
export function HostNotice({ check, draft, here, host, onDropLocalOnly, set }: HostNoticeProps) {
  const { t } = useI18n()
  const copy = useRoutinesCopy()

  if (check.state === 'here') {
    return null
  }

  if (check.state === 'checking') {
    return (
      <p aria-live="polite" className="routines-field-note">
        {copy.hostChecking(host)}
      </p>
    )
  }

  if (check.state === 'failed') {
    return (
      <div className="routines-host-gaps" role="alert">
        <FieldHint error>{copy.hostCheckFailed(host)}</FieldHint>
        <Button onClick={check.retry} size="inline" type="button" variant="textStrong">
          {copy.actions.retry}
        </Button>
      </div>
    )
  }

  const { channels, localOnly, model, skills } = check.gaps

  const gaps: { key: string; text: string; fix: string; apply: () => void }[] = [
    ...(model ? [{ apply: () => set({ model: MODEL_DEFAULT }), fix: copy.useDefaultModel, key: 'model', text: copy.hostLacksModel(model, host) }] : []),
    ...(skills.length
      ? [
          {
            apply: () => set({ skills: draft.skills.filter(skill => !skills.includes(skill)) }),
            fix: copy.runWithoutSkills,
            key: 'skills',
            text: copy.hostLacksSkills(skills.join(', '), host)
          }
        ]
      : []),
    ...(channels.length
      ? [
          {
            apply: () =>
              set({ deliver: deliveryTargets(draft.deliver).filter(id => !channels.includes(id)).join(',') || 'local' }),
            fix: copy.stopSending,
            key: 'channels',
            text: copy.hostLacksChannels(channels.map(id => t.cron.deliveryLabels[id] ?? id).join(', '), host)
          }
        ]
      : []),
    ...(localOnly ? [{ apply: onDropLocalOnly, fix: copy.copyWithout, key: 'local', text: copy.hostLocalOnly(here) }] : [])
  ]

  if (!gaps.length) {
    return null
  }

  return (
    <ul className="routines-host-gaps" role="alert">
      {gaps.map(gap => (
        <li key={gap.key}>
          <FieldHint error>{gap.text}</FieldHint>
          <Button onClick={gap.apply} size="inline" type="button" variant="textStrong">
            {gap.fix}
          </Button>
        </li>
      ))}
    </ul>
  )
}
