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
  getAutomationBlueprints,
  getPausedCronTarget,
  type PausedCronTarget,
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
  copyPayload,
  createPayload,
  type DraftError,
  draftFromJob,
  draftFromTemplate,
  type RoutineDraft,
  updatePayload,
  validateDraft
} from './routine-draft'
import { DeliveryField, ScheduleField } from './routine-fields'
import {
  agentOnHost,
  hostBlocksSave,
  localOnlyOf,
  type RunOnChoice,
  useHostCheck,
  useRunOnChoices
} from './routine-host'
import { HostNotice, RunOnField } from './routine-host-fields'
import { routineTitle } from './routine-model'
import { AdvancedFields, AgentField, type StartFrom, StartFromField, useHasAgentChoice } from './routine-sheet-fields'
import { ROUTINE_FORM_ID, RoutineSheetFooter } from './routine-sheet-footer'
import type { RoutineSource } from './routine-source'
import { RoutineTemplates } from './routine-templates'
import { useRoutinesCopy } from './routines-copy'
import { $routineSheet, closeRoutineSheet, refOf, sameRoutine, selectRoutine, type RoutineSheet as SheetState } from './routines-store'

/** Where each draft error sends focus: the field that has to change. */
const ERROR_FIELD: Record<DraftError, string> = { prompt: 'routine-instruction', schedule: 'routine-frequency' }

function focusInvalidField(invalid: DraftError) {
  const field = document.getElementById(ERROR_FIELD[invalid])
  const control = field?.matches('input, textarea') ? field : field?.querySelector<HTMLElement>('button, input, textarea')
  control?.focus()
}

/** A profile alias can be repointed without changing the selected machine's ID. `chosen` is the Run on
 *  machine (null: the one the page shows); a per-profile remote override applies only to the latter. */
function pausedTarget(source: RoutineSource, profile: string, chosen: null | string) {
  const connectionId = chosen ?? source.connectionId ?? ambientOwnerConnectionId() ?? null
  const backend = agentBackendProfile({ connectionId, profile }) ?? profile
  const connection = $connectionsRegistry.get()?.connections.find(row => row.id === connectionId)
  const override = chosen || source.connectionId ? null : $profileRemoteOverrides.get()[profile]?.url
  const key = JSON.stringify([
    connectionId, connection?.url, connection?.host, connection?.port, connection?.user, override, profile, backend
  ])

  return key
}

interface PausedAttempt {
  id: string
  target: string
  resolved?: PausedCronTarget
}

/** Bind before the first POST, not after its (possibly lost) response. Repeat the read on every retry. */
async function resolvePausedAttempt(attempt: PausedAttempt, source: RoutineSource, draft: RoutineDraft, changed: string) {
  const { connectionId, profile } = draft

  if (attempt.target !== pausedTarget(source, profile, connectionId)) {
    throw new Error(changed)
  }

  const current = await getPausedCronTarget(attempt.id, source.createScope(profile, connectionId))
  const previous = attempt.resolved

  if (!current?.install_id || !current.profile || attempt.target !== pausedTarget(source, profile, connectionId)) {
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
  // Run on (routine-host.ts): another machine creates the routine there, or copies this one there.
  const hostChoices = useRunOnChoices(t.settings.gateway.webappHostTitle)
  const [homeProfile] = useState(draft.profile)
  const [localOnly, setLocalOnly] = useState(() => localOnlyOf(job))
  const hostCheck = useHostCheck(draft, localOnly)
  const host = hostChoices.find(choice => choice.connectionId === draft.connectionId) ?? hostChoices[0]
  const copying = Boolean(job) && draft.connectionId !== null

  const pickHost = (choice: RunOnChoice) =>
    set({
      connectionId: choice.connectionId,
      profile: choice.connectionId === null ? homeProfile : agentOnHost(draft.profile, choice.profiles)
    })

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
      // Editing never moves a routine: another machine gets a separate paused copy (persist forces the attempt).
      if (job && !copying) {
        return updateCronJob(job.id, updatePayload(draft, job), source.scopeFor(job))
      }

      const scope = source.createScope(draft.profile, draft.connectionId)
      const body = job ? copyPayload(draft, job) : createPayload(draft)

      if (!attempt) {
        return createCronJob(body, scope)
      }

      const resolved = await resolvePausedAttempt(attempt, source, draft, copy.pausedTargetChanged)

      if (!isCurrent()) {
        return null
      }

      setStaged({ ...attempt, resolved })
      const saved = await createPausedCronJob(attempt.id, body, scope, resolved)

      if (!confirmedPaused(saved, resolved.profile)) {
        throw new Error(copy.pauseUnconfirmed)
      }

      return saved
    }, ownsSheet)
  }

  /** Validate and save; `paused` (Save paused) creates the routine paused in the same request. A copy
   *  to another machine is always a paused attempt with the same draft-id idempotency and target fence. */
  async function persist(requested: boolean) {
    // Enter in a field submits too: the chosen machine's gaps block it like the buttons.
    if (saving || !ownsSheet() || hostBlocksSave(hostCheck)) {
      return
    }

    const paused = requested || copying
    const attempt = staged ?? (paused ? { id: randomUuid(), target: pausedTarget(source, draft.profile, draft.connectionId) } : null)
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
        const elsewhere = draft.connectionId !== null
        const hostLabel = host?.label ?? ''

        if (!elsewhere) {
          recordFirstRoutine?.('ia.sticking.first_routine')
        }

        // A new routine's toast says when it first runs (rev 1406:24302); a paused one, that it waits;
        // and where, when not here.
        const first = job || paused ? null : nextFirstRun(draft.pick, Date.now())
        const when = paused && !copying ? copy.savedPaused : first ? copy.firstRun(firstRunText(first, locale, Date.now())) : ''
        const where = elsewhere && !job ? copy.createdOn(hostLabel) : ''

        notify({
          kind: 'success',
          message: [routineTitle(saved), when, where].filter(Boolean).join(' · '),
          title: copying ? copy.copiedPaused(hostLabel) : job ? t.cron.updated : t.cron.created
        })
        closeRoutineSheet()

        // A routine made on another machine is listed there, not on this page.
        if (!elsewhere) {
          selectRoutine(refOf(saved))
        }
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
          <RunOnField
            choices={hostChoices}
            copying={Boolean(job)}
            locked={staged !== null}
            onChange={pickHost}
            pinnedByScript={Boolean(job?.script)}
            value={draft.connectionId}
          />
          {(draft.connectionId === null ? agentChoice : (host?.profiles.length ?? 0) > 1) && (
            <AgentField
              locked={Boolean(staged) || (Boolean(job) && !copying)}
              names={draft.connectionId === null ? undefined : host?.profiles}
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
            <HostNotice
              check={hostCheck}
              draft={draft}
              here={hostChoices[0]?.label ?? ''}
              host={host?.label ?? ''}
              onDropLocalOnly={() => setLocalOnly({ chained: [], workdir: null })}
              set={set}
            />
          )}
          {showFields && (
            <RoutineFields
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
        blocked={hostBlocksSave(hostCheck)}
        confirmingDelete={confirmingDelete}
        copying={copying}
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
  draft: RoutineDraft
  set: (patch: Partial<RoutineDraft>) => void
  error: DraftError | null
  job: CronJob | null
  source: RoutineSource
  developer: boolean
}

/** Name, instruction, frequency, where results go, and Advanced. */
function RoutineFields({ developer, draft, error, job, set, source }: FieldsProps) {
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
      <DeliveryField
        connectionId={draft.connectionId}
        onChange={deliver => set({ deliver })}
        profile={draft.profile}
        source={source}
        value={draft.deliver}
      />
      <AdvancedFields draft={draft} routineId={developer && job ? job.id : undefined} scriptOnly={scriptOnly} set={set} />
    </>
  )
}
