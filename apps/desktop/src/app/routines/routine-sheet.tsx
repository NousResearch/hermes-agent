import { randomUuid } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useMemo, useRef, useState } from 'react'

import { ambientOwnerConnectionId } from '@/api/client'
import { Button } from '@/components/ui/button'
import { Field, FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
  useSheetExitPayload
} from '@/components/ui/sheet'
import { Textarea } from '@/components/ui/textarea'
import {
  type AutomationBlueprint,
  createCronJob,
  createPausedCronJob,
  type CronJob,
  deleteCronJob,
  getAutomationBlueprints,
  getPausedCronTarget,
  type PausedCronTarget,
  pinCronOwner,
  updateCronJob
} from '@/hermes'
import { useI18n } from '@/i18n'
import { firstRunText, nextFirstRun } from '@/lib/routine-first-run'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { agentBackendProfile } from '@/store/fleet-roster'
import { captureIaRecorder } from '@/store/ia-metrics'
import { $interfaceMode } from '@/store/interface-mode'
import { notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $profileRemoteOverrides } from '@/store/profile-remote-override'

import { jobIsScriptOnly } from '../cron/cron-job-model'

import {
  blankDraft,
  createPayload,
  type DraftError,
  draftFromJob,
  draftFromTemplate,
  type RoutineDraft,
  updatePayload,
  validateDraft,
  zoneNotKept
} from './routine-draft'
import { DeliveryField, ScheduleField } from './routine-fields'
import { routineTitle } from './routine-model'
import {
  AdvancedFields,
  AgentField,
  type StartFrom,
  StartFromField,
  TimezoneField,
  useAgentZone,
  useHasAgentChoice
} from './routine-sheet-fields'
import { ROUTINE_FORM_ID, RoutineSheetFooter } from './routine-sheet-footer'
import type { RoutineSource } from './routine-source'
import { RoutineTemplates } from './routine-templates'
import { useRoutinesCopy } from './routines-copy'
import {
  $routineSheet,
  closeRoutineSheet,
  refOf,
  sameRoutine,
  selectRoutine,
  type RoutineSheet as SheetState
} from './routines-store'

/** Where each draft error sends focus: the field that has to change. */
const ERROR_FIELD: Record<DraftError, string> = { prompt: 'routine-instruction', schedule: 'routine-frequency' }

function focusInvalidField(invalid: DraftError) {
  const field = document.getElementById(ERROR_FIELD[invalid])
  const control = field?.matches('input, textarea')
    ? field
    : field?.querySelector<HTMLElement>('button, input, textarea')
  control?.focus()
}

/** A profile alias can be repointed without changing the selected machine's ID. */
function pausedTarget(source: RoutineSource, profile: string) {
  const connectionId = source.connectionId ?? ambientOwnerConnectionId() ?? null
  const backend = agentBackendProfile({ connectionId, profile }) ?? profile
  const connection = $connectionsRegistry.get()?.connections.find(row => row.id === connectionId)
  const override = source.connectionId ? null : $profileRemoteOverrides.get()[profile]?.url
  const key = JSON.stringify([
    connectionId,
    connection?.url,
    connection?.host,
    connection?.port,
    connection?.user,
    override,
    profile,
    backend
  ])

  return key
}

interface PausedAttempt {
  id: string
  target: string
  resolved?: PausedCronTarget
}

/** Bind before the first POST, not after its (possibly lost) response. Repeat the read on every retry. */
async function resolvePausedAttempt(attempt: PausedAttempt, source: RoutineSource, profile: string, changed: string) {
  if (attempt.target !== pausedTarget(source, profile)) {
    throw new Error(changed)
  }

  const current = await getPausedCronTarget(attempt.id, source.createScope(profile))
  const previous = attempt.resolved

  if (!current?.install_id || !current.profile || attempt.target !== pausedTarget(source, profile)) {
    throw new Error(changed)
  }

  if (previous && (current.install_id !== previous.install_id || current.profile !== previous.profile)) {
    throw new Error(changed)
  }

  return current
}

function confirmedPaused(saved: CronJob, profile: string): boolean {
  return (
    Boolean(saved?.id) &&
    saved.profile === profile.trim().toLowerCase() &&
    saved.state === 'paused' &&
    saved.enabled === false &&
    saved.next_run_at === null
  )
}

interface RoutineSheetProps {
  source: RoutineSource
  /** Delete was confirmed in the edit sheet's footer: the page holds it, with Undo. */
  onDelete: (job: CronJob) => void
}

interface ActiveRoutineSheet {
  job: CronJob | null
  key: string
  sheet: SheetState
}

/** The one place a routine is created or changed (rev 1394:21355): a sheet from the stage's end, full
 *  width on compact. Esc, the scrim, × and Cancel close it; focus returns to what opened it. */
export function RoutineSheet({ onDelete, source }: RoutineSheetProps) {
  const sheet = useStore($routineSheet)
  const editing = sheet.mode === 'edit' ? (source.jobs.find(job => sameRoutine(job, sheet.ref)) ?? null) : null
  // An edit whose routine left the list (deleted elsewhere) has nothing to show.
  const open = sheet.mode === 'create' || editing !== null
  // Opened by a store write, not a Radix trigger: remember what had focus so closing returns there.
  const opener = useRef<HTMLElement | null>(null)
  // A second opening for the same agent is still a new draft, even during the previous exit animation.
  const liveKey = useMemo(() => (sheet.mode === 'closed' ? null : randomUuid()), [sheet])
  const { payload: active, release } = useSheetExitPayload<ActiveRoutineSheet>(
    open && liveKey ? { job: editing, key: liveKey, sheet } : null
  )

  return (
    <Sheet onOpenChange={next => !next && closeRoutineSheet()} open={open}>
      <SheetContent
        className="routines-sheet"
        // The page's control language (buttons, fields, selects) applies inside the sheet too.
        data-page-surface=""
        onCloseAutoFocus={event => {
          if (opener.current?.isConnected) {
            event.preventDefault()
            opener.current.focus({ preventScroll: true })
          }

          opener.current = null
        }}
        onExitComplete={release}
        onOpenAutoFocus={() => {
          opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
        }}
        side="right"
      >
        {active && (
          <RoutineSheetBody
            job={active.job}
            key={active.key}
            onDelete={onDelete}
            sheet={active.sheet}
            source={source}
          />
        )}
      </SheetContent>
    </Sheet>
  )
}

interface BodyProps {
  sheet: SheetState
  job: CronJob | null
  source: RoutineSource
  onDelete: (job: CronJob) => void
}

function initialDraft(sheet: SheetState, job: CronJob | null, fallbackProfile: string): RoutineDraft {
  if (job) {
    return draftFromJob(job)
  }

  return blankDraft((sheet.mode === 'create' && sheet.profile) || fallbackProfile || 'default')
}

/** The ready-made catalog for the agent a new routine is for, read once Template is chosen. */
function useTemplates(source: RoutineSource, profile: string, wanted: boolean) {
  return useQuery({
    enabled: wanted && Boolean(profile),
    queryFn: async () => (await getAutomationBlueprints(profile, source.connectionId)).blueprints,
    queryKey: ['cron-blueprints', source.connectionId ?? '', profile]
  })
}

function firstRoutineRecorder(job: CronJob | null, source: RoutineSource) {
  const firstRoutine = !job && !source.loading && !source.error && source.jobs.length === 0

  return firstRoutine ? captureIaRecorder('click') : null
}

function RoutineSheetBody({ job, onDelete, sheet, source }: BodyProps) {
  const { locale, t } = useI18n()
  const copy = useRoutinesCopy()
  const activeProfile = useStore($activeGatewayProfile)
  const developer = useStore($interfaceMode) === 'advanced'
  const agentChoice = useHasAgentChoice()
  const [draft, setDraft] = useState(() => initialDraft(sheet, job, activeProfile))
  const [start, setStart] = useState<null | StartFrom>(null)
  const [template, setTemplate] = useState<AutomationBlueprint | null>(null)
  const [error, setError] = useState<DraftError | null>(null)
  const [saving, setSaving] = useState(false)
  // A retry belongs to this draft on this machine, even if its text changes after a lost response.
  const [staged, setStaged] = useState<null | PausedAttempt>(null)
  const [confirmingDelete, setConfirmingDelete] = useState(false)
  const templates = useTemplates(source, draft.profile, !job && start === 'template')
  const set = (patch: Partial<RoutineDraft>) => setDraft(current => ({ ...current, ...patch }))
  const choosing = !job && start === 'template' && !template
  const showFields = Boolean(job) || start === 'blank' || Boolean(template)
  // An inherited zone runs on the agent's computer's clock, not this device's: previews read it there.
  const agentZone = useAgentZone(source, draft.profile, job)
  const clockZone = draft.timezone || agentZone

  const pickStart = (next: StartFrom) => {
    setStart(next)
    setTemplate(null)

    if (next === 'blank') {
      set({ skills: [] })
    }
  }

  const pickTemplate = (picked: AutomationBlueprint) => {
    setTemplate(picked)
    setDraft(current => draftFromTemplate(picked, current))
  }

  // The sheet can be replaced without a page or profile switch. Its exit animation keeps this body alive.
  const ownsSheet = () => $routineSheet.get() === sheet

  async function save(attempt: null | PausedAttempt) {
    return source.mutate(async isCurrent => {
      // A backend that drops a picked zone (it predates per-routine zones) would run the schedule on
      // its own clock instead: the save fails, and a routine it just created is removed.
      if (job) {
        const asked = updatePayload(draft, job)
        const updated = await updateCronJob(job.id, asked, source.scopeFor(job))

        if (asked.timezone && zoneNotKept(asked.timezone, updated)) {
          throw new Error(copy.timezoneUnsupported)
        }

        return updated
      }

      const scope = source.createScope(draft.profile)
      // Fixed when the create is sent (no await precedes either dispatch below): removing a routine
      // the save could not keep must reach the machine it was made on, not the one the window
      // switched to meanwhile.
      let owner = pinCronOwner(scope)
      const body = createPayload(draft)

      if (!attempt) {
        const created = await createCronJob(body, scope)

        if (zoneNotKept(draft.timezone, created)) {
          await deleteCronJob(created.id, owner())

          throw new Error(copy.timezoneUnsupported)
        }

        return created
      }

      const resolved = await resolvePausedAttempt(attempt, source, draft.profile, copy.pausedTargetChanged)

      if (!isCurrent()) {
        return null
      }

      setStaged({ ...attempt, resolved })
      owner = pinCronOwner(scope)
      const saved = await createPausedCronJob(attempt.id, body, scope, resolved)

      if (!confirmedPaused(saved, resolved.profile)) {
        throw new Error(copy.pauseUnconfirmed)
      }

      if (zoneNotKept(draft.timezone, saved)) {
        await deleteCronJob(saved.id, owner())

        throw new Error(copy.timezoneUnsupported)
      }

      return saved
    }, ownsSheet)
  }

  /** Validate and save; `paused` (Save paused) creates the routine paused in the same request. */
  async function persist(paused: boolean) {
    if (saving || !ownsSheet()) {
      return
    }

    const attempt = staged ?? (paused ? { id: randomUuid(), target: pausedTarget(source, draft.profile) } : null)
    setStaged(attempt)
    const invalid = validateDraft(draft, job ?? undefined)
    setError(invalid)

    if (invalid) {
      focusInvalidField(invalid)

      return
    }

    setSaving(true)
    // Saved where the list had none: the first routine (`sticking`), counted under the consent and
    // profile the save started with.
    const recordFirstRoutine = firstRoutineRecorder(job, source)

    try {
      const saved = await save(attempt)

      if (saved && ownsSheet()) {
        recordFirstRoutine?.('ia.sticking.first_routine')

        // A new routine's toast says when it first runs (rev 1406:24302); a paused one, that it waits.
        const first = job || paused ? null : nextFirstRun(draft.pick, Date.now(), clockZone)
        const when = paused ? copy.savedPaused : first ? copy.firstRun(firstRunText(first, locale, Date.now())) : ''

        notify({
          kind: 'success',
          message: [routineTitle(saved), when].filter(Boolean).join(' · '),
          title: job ? t.cron.updated : t.cron.created
        })
        closeRoutineSheet()
        selectRoutine(refOf(saved))
      }
    } catch (err) {
      if (ownsSheet()) {
        notifyError(err, attempt ? copy.pauseUnconfirmed : t.cron.failedSave)
      }
    } finally {
      if (ownsSheet()) {
        setSaving(false)
      }
    }
  }

  return (
    <>
      <div className="routines-sheet-scroll" data-sheet-scroll="">
        <SheetHeader className="routines-sheet-header">
          <SheetTitle>{job ? copy.editTitle(routineTitle(job)) : copy.createTitle}</SheetTitle>
          <SheetDescription className="sr-only">{job ? routineTitle(job) : copy.emptyDescription}</SheetDescription>
        </SheetHeader>
        <form
          className="routines-form"
          id={ROUTINE_FORM_ID}
          noValidate
          onSubmit={event => {
            event.preventDefault()
            void persist(staged !== null)
          }}
        >
          {agentChoice && (
            <AgentField
              locked={Boolean(job || staged)}
              onChange={profile => set({ profile })}
              profile={draft.profile}
            />
          )}
          {!job && <StartFromField onChange={pickStart} value={start} />}
          {choosing && (
            <RoutineTemplates
              failed={templates.isError}
              loading={templates.isPending}
              onPick={pickTemplate}
              onRetry={() => void templates.refetch()}
              templates={templates.data ?? []}
            />
          )}
          {template && (
            <p className="routines-field-note">
              {copy.fromTemplate(template.title)}{' '}
              <Button onClick={() => setTemplate(null)} size="inline" type="button" variant="textStrong">
                {copy.actions.change}
              </Button>
            </p>
          )}
          {showFields && (
            <RoutineFields
              agentZone={agentZone}
              developer={developer}
              draft={draft}
              error={error}
              job={job}
              set={patch => {
                set(patch)
                setError(null)
              }}
              source={source}
            />
          )}
        </form>
      </div>
      <RoutineSheetFooter
        clockZone={clockZone}
        confirmingDelete={confirmingDelete}
        draft={draft}
        job={job}
        onConfirmDelete={setConfirmingDelete}
        onDelete={() => {
          if (job) {
            closeRoutineSheet()
            onDelete(job)
          }
        }}
        onSavePaused={() => void persist(true)}
        pausedOnly={staged !== null}
        ready={showFields}
        saving={saving}
        source={source}
      />
    </>
  )
}

interface FieldsProps {
  /** The agent's own zone, from its gateway ('' unknown). */
  agentZone: string
  draft: RoutineDraft
  set: (patch: Partial<RoutineDraft>) => void
  error: DraftError | null
  job: CronJob | null
  source: RoutineSource
  developer: boolean
}

/** Name, instruction, frequency, where results go, and Advanced. */
function RoutineFields({ agentZone, developer, draft, error, job, set, source }: FieldsProps) {
  const copy = useRoutinesCopy()
  const scriptOnly = job ? jobIsScriptOnly(job) : false

  return (
    <>
      <Field htmlFor="routine-name" label={copy.name} optional optionalLabel={copy.optional}>
        <Input
          id="routine-name"
          onChange={event => set({ name: event.target.value })}
          placeholder={copy.namePlaceholder}
          value={draft.name}
        />
      </Field>
      {scriptOnly && !draft.prompt ? (
        <Field label={copy.instruction}>
          <FieldHint>{copy.scriptRoutine}</FieldHint>
        </Field>
      ) : (
        <Field htmlFor="routine-instruction" label={copy.instruction}>
          <Textarea
            aria-describedby={error === 'prompt' ? 'routine-instruction-error' : undefined}
            aria-invalid={error === 'prompt' || undefined}
            className="routines-instruction-input"
            id="routine-instruction"
            onChange={event => set({ prompt: event.target.value })}
            placeholder={copy.instructionPlaceholder}
            value={draft.prompt}
          />
          {error === 'prompt' && (
            <span id="routine-instruction-error">
              <FieldHint error>{copy.instructionRequired}</FieldHint>
            </span>
          )}
        </Field>
      )}
      <ScheduleField invalid={error === 'schedule'} onChange={pick => set({ pick })} pick={draft.pick} />
      <TimezoneField agentZone={agentZone} draft={draft} onChange={timezone => set({ timezone })} />
      <DeliveryField
        onChange={deliver => set({ deliver })}
        profile={draft.profile}
        source={source}
        value={draft.deliver}
      />
      <AdvancedFields
        draft={draft}
        routineId={developer && job ? job.id : undefined}
        scriptOnly={scriptOnly}
        set={set}
      />
    </>
  )
}
