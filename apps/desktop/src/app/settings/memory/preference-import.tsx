import { useStore } from '@nanostores/react'
import { useEffect, useId, useRef, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { CopyButton } from '@/components/ui/copy-button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Field, FieldHint } from '@/components/ui/field'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Textarea } from '@/components/ui/textarea'
import { applyPreferenceImport, type PreferenceImportTarget, previewPreferenceImport } from '@/hermes'
import { useI18n } from '@/i18n'
import type { PreferenceImportTranslations } from '@/i18n/types_preference_import'
import { $memoryStatusRevision } from '@/store/memory-status'
import { $profiles } from '@/store/profile'
import { $settingsScopeProfile } from '@/store/settings-scope'
import type {
  PreferenceImportApplyResponse,
  PreferenceImportCandidate,
  PreferenceImportPreviewResponse,
  PreferenceImportResolution
} from '@/types/hermes'

import { ListRow } from '../primitives'
import { settingsScopeLabel, settingsScopeProfile, useSettingsRequestScope } from '../profile-scope'

/** Per line: a checkbox for new/action lines and for a line another pasted line contradicts,
 *  keep/replace/both for a conflict with a saved fact. Duplicates and refused lines have no choice. */
export type PreferenceChoice = 'both' | 'keep' | 'off' | 'on' | 'replace'

/** A conflict with another line of the same paste, not with anything saved: the server keeps at most
 *  one value per subject, so these are picked one-or-none, never "keep saved" or "keep both". */
const inPaste = (candidate: PreferenceImportCandidate) =>
  candidate.kind === 'conflict' && candidate.reason === 'in_paste'

export function defaultChoice(candidate: PreferenceImportCandidate): PreferenceChoice {
  if (candidate.kind === 'conflict' && !inPaste(candidate)) {
    return 'keep'
  }

  return candidate.selected ? 'on' : 'off'
}

const PICKED: Partial<Record<PreferenceChoice, PreferenceImportResolution>> = {
  both: 'add',
  on: 'add',
  replace: 'replace'
}

/** The facts the user picked, in paste order. Duplicates and refused lines never leave the client
 *  (the server re-checks every pick anyway). */
export function importPicks(
  candidates: readonly PreferenceImportCandidate[],
  choices: readonly PreferenceChoice[]
): { text: string; resolution: PreferenceImportResolution }[] {
  return candidates.flatMap((candidate, index) => {
    const resolution = PICKED[choices[index] ?? defaultChoice(candidate)]
    const pickable = candidate.kind !== 'duplicate' && candidate.kind !== 'refused'

    return pickable && resolution ? [{ resolution, text: candidate.text }] : []
  })
}

const KIND_VARIANT: Record<PreferenceImportCandidate['kind'], 'default' | 'destructive' | 'muted' | 'warn'> = {
  action: 'warn',
  conflict: 'warn',
  duplicate: 'muted',
  new: 'default',
  refused: 'destructive'
}

/** Settings › Memory & Context › Persistent memory: the entry point. */
export function PreferenceImportRow({ profile }: { profile?: string }) {
  const { t } = useI18n()
  const p = t.settings.preferenceImport
  const [open, setOpen] = useState(false)

  return (
    <>
      <ListRow
        action={
          <Button data-slot="preference-import-open" onClick={() => setOpen(true)} size="xs" variant="outline">
            {p.open}
          </Button>
        }
        description={p.rowDesc}
        title={p.rowTitle}
      />
      {open ? <PreferenceImportDialog onClose={() => setOpen(false)} profile={profile} /> : null}
    </>
  )
}

/** A pick step belongs to the preview (and the agent) it was read for, never to the dialog's current
 *  target: a save always goes where its preview came from, with that preview's token. */
type Step =
  | { kind: 'done'; agent: string; result: PreferenceImportApplyResponse }
  | { kind: 'paste' }
  | {
      kind: 'pick'
      agent: string
      choices: PreferenceChoice[]
      preview: PreferenceImportPreviewResponse
      target: PreferenceImportTarget
      /** The paste exactly as previewed: the save echoes it with the preview's token. */
      text: string
    }

export interface ImportError {
  status: number
  /** The route's stable refusal id (`preview_stale`, `conflicting_picks`, …), or ''. */
  code: string
  message: string
}

/** A REST helper's error as the import reads it: the HTTP status (`statusCode`, or the bridge's
 *  `"409: {json}"` prefix) and FastAPI's `detail`, a string or `{ code, message }`. */
export function importError(err: unknown): ImportError {
  const text = err instanceof Error ? err.message : String(err)
  const raw = text.replace(/^Error invoking remote method 'hermes:api': Error: /, '')
  const prefix = /^(\d{3}):\s*/.exec(raw)
  const statusCode = (err as { statusCode?: unknown } | null)?.statusCode
  const status = typeof statusCode === 'number' ? statusCode : prefix ? Number(prefix[1]) : Number.NaN
  const body = prefix ? raw.slice(prefix[0].length) : raw

  try {
    const detail = (JSON.parse(body) as { detail?: unknown }).detail

    if (typeof detail === 'string') {
      return { code: '', message: detail, status }
    }

    if (detail && typeof detail === 'object') {
      const { code, message } = detail as { code?: unknown; message?: unknown }

      return {
        code: typeof code === 'string' ? code : '',
        message: typeof message === 'string' ? message : body,
        status
      }
    }
  } catch {
    // Not JSON: the text itself.
  }

  return { code: '', message: body, status }
}

/** A backend that predates the import: the route is missing (FastAPI's bare 404 / a 405). An unknown
 *  profile is also a 404, but names the profile, so it is shown as is. */
function unsupportedBackend({ message, status }: ImportError): boolean {
  return status === 405 || (status === 404 && message === 'Not Found')
}

function PreferenceImportDialog({ onClose, profile: requested }: { onClose: () => void; profile?: string }) {
  const { t } = useI18n()
  const p = t.settings.preferenceImport
  const scope = useSettingsRequestScope(requested)
  const pinned = settingsScopeProfile(scope)
  const scopeProfile = useStore($settingsScopeProfile)
  const profiles = useStore($profiles)
  const ambientMachine = useStore($apiRequestScope).connectionId
  // An embedded agent page pins its owner (machine and profile); Settings starts on the page's scope
  // and lets the user pick the profile on the window's machine.
  const fixed = typeof scope === 'object' && scope !== null
  // An owner without a connection id is on the window's active machine.
  const machine = (fixed && scope.connectionId) || ambientMachine
  const [target, setTarget] = useState(() => pinned || scopeProfile || 'default')
  const [text, setText] = useState('')
  const [step, setStep] = useState<Step>({ kind: 'paste' })
  const [busy, setBusy] = useState<'' | 'preview' | 'save'>('')
  const [error, setError] = useState('')
  // Every request takes a ticket; only the latest one may touch the dialog. A machine or owner
  // switch, or closing the dialog, retires the ticket in flight.
  const ticket = useRef(0)
  const inFlight = useRef<'' | 'preview' | 'save'>('')
  const owner = `${machine ?? ''}::${fixed ? pinned : ''}`
  const [seenOwner, setSeenOwner] = useState(owner)
  const info = profiles.find(row => row.name === target)
  const agent = info ? settingsScopeLabel(info) : target

  /** Retires the request in flight: its answer, when it lands, no longer touches the dialog. */
  const retire = () => {
    ticket.current += 1
    inFlight.current = ''
  }

  useEffect(() => retire, [])

  // The machine (or the embedded page's agent) changed under the dialog: a preview read from the old
  // one must not be saved here. A save already sent finishes and reports where it went.
  useEffect(() => {
    // A failed save leaves the old picks on screen. Recheck ownership when it settles
    // before allowing a retry, while still reporting a successful save to its original agent.
    if (owner === seenOwner || busy === 'save') {
      return
    }

    setSeenOwner(owner)

    if (fixed && pinned) {
      setTarget(pinned)
    }

    // A stale save can already have returned to paste. Warn before sending retained text elsewhere.
    if (inFlight.current === 'preview' || step.kind === 'pick' || (step.kind === 'paste' && text.trim())) {
      retire()
      setBusy('')
      setStep({ kind: 'paste' })
      setError(p.machineChanged)
    }
  }, [busy, fixed, owner, p.machineChanged, pinned, seenOwner, step.kind, text])

  const runPreview = async () => {
    if (inFlight.current) {
      return
    }

    const mine = ++ticket.current
    const requestTarget: PreferenceImportTarget = { connectionId: machine, profile: target }
    const requestText = text
    inFlight.current = 'preview'
    setBusy('preview')
    setError('')

    try {
      const preview = await previewPreferenceImport(requestTarget, requestText)

      if (mine !== ticket.current) {
        return
      }

      if (typeof preview.preview_token !== 'string' || !preview.preview_token) {
        setError(p.unsupported)

        return
      }

      setStep({
        agent,
        choices: preview.candidates.map(defaultChoice),
        kind: 'pick',
        preview,
        target: requestTarget,
        text: requestText
      })
    } catch (err) {
      if (mine !== ticket.current) {
        return
      }

      const failure = importError(err)
      setError(
        unsupportedBackend(failure)
          ? p.unsupported
          : failure.message
            ? `${p.previewFailed} ${failure.message}`
            : p.previewFailed
      )
    } finally {
      if (mine === ticket.current) {
        inFlight.current = ''
        setBusy('')
      }
    }
  }

  const runApply = async (pick: Extract<Step, { kind: 'pick' }>) => {
    if (inFlight.current) {
      return
    }

    const mine = ++ticket.current
    inFlight.current = 'save'
    setBusy('save')
    setError('')

    try {
      const result = await applyPreferenceImport(
        pick.target,
        { previewToken: pick.preview.preview_token, text: pick.text },
        importPicks(pick.preview.candidates, pick.choices)
      )

      if (!result.ok) {
        if (mine === ticket.current) {
          setError(result.error || p.failedTitle)
        }
        return
      }

      // The write happened whatever the dialog shows now; memory views re-read either way.
      $memoryStatusRevision.set($memoryStatusRevision.get() + 1)

      if (mine === ticket.current) {
        setStep({ agent: pick.agent, kind: 'done', result })
      }
    } catch (err) {
      if (mine !== ticket.current) {
        return
      }

      const failure = importError(err)

      if (failure.status === 409 && failure.code !== 'conflicting_picks') {
        // The memory changed since this preview, or its token was already used: it can't be saved.
        setStep({ kind: 'paste' })
        setError(p.stalePreview)
      } else if (failure.code === 'conflicting_picks') {
        setError(p.conflictingPicks)
      } else {
        setError(unsupportedBackend(failure) ? p.unsupported : failure.message)
      }
    } finally {
      if (mine === ticket.current) {
        inFlight.current = ''
        setBusy('')
      }
    }
  }

  return (
    <Dialog onOpenChange={open => !open && onClose()} open>
      <DialogContent className="max-w-2xl" data-slot="preference-import-dialog">
        <DialogHeader>
          <DialogTitle>{step.kind === 'pick' ? p.previewTitle(step.agent) : p.title}</DialogTitle>
          {step.kind === 'paste' ? <DialogDescription>{p.description}</DialogDescription> : null}
        </DialogHeader>

        {step.kind === 'paste' ? (
          <div className="grid gap-4">
            <Field htmlFor="preference-import-prompt" label={p.promptLabel}>
              <div className="grid gap-2">
                <Textarea
                  className="min-h-24 resize-none text-xs"
                  id="preference-import-prompt"
                  readOnly
                  value={p.exportPrompt}
                />
                <CopyButton
                  buttonSize="xs"
                  buttonVariant="outline"
                  className="justify-self-start"
                  label={p.copyPrompt}
                  showLabel
                  text={p.exportPrompt}
                />
              </div>
            </Field>
            <Field htmlFor="preference-import-target" label={p.targetLabel}>
              <Select disabled={fixed || Boolean(busy)} onValueChange={setTarget} value={target}>
                <SelectTrigger
                  className="sm:max-w-72"
                  data-slot="preference-import-target"
                  id="preference-import-target"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(profiles.some(row => row.name === target) ? profiles : [...profiles, { name: target }]).map(row => (
                    <SelectItem key={row.name} value={row.name}>
                      {'path' in row ? settingsScopeLabel(row) : row.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <FieldHint>{p.targetHint}</FieldHint>
            </Field>
            <Field htmlFor="preference-import-paste" label={p.pasteLabel}>
              <Textarea
                className="min-h-36 resize-y"
                data-slot="preference-import-paste"
                id="preference-import-paste"
                onChange={event => setText(event.target.value)}
                placeholder={p.pastePlaceholder}
                readOnly={Boolean(busy)}
                value={text}
              />
              <FieldHint error={Boolean(error)}>{error || p.untrustedNote}</FieldHint>
            </Field>
            <DialogFooter>
              <Button onClick={onClose} type="button" variant="outline">
                {p.cancel}
              </Button>
              <Button
                data-slot="preference-import-preview"
                disabled={Boolean(busy) || !text.trim()}
                onClick={() => void runPreview()}
              >
                {busy ? p.previewing : p.preview}
              </Button>
            </DialogFooter>
          </div>
        ) : null}

        {step.kind === 'pick' ? (
          <PickStep
            busy={busy === 'save'}
            choices={step.choices}
            error={error}
            onBack={() => {
              setError('')
              setStep({ kind: 'paste' })
            }}
            onChange={choices => setStep({ ...step, choices })}
            onSave={() => void runApply(step)}
            p={p}
            preview={step.preview}
          />
        ) : null}

        {step.kind === 'done' ? <DoneStep agent={step.agent} onClose={onClose} p={p} result={step.result} /> : null}
      </DialogContent>
    </Dialog>
  )
}

interface PickStepProps {
  busy: boolean
  choices: PreferenceChoice[]
  error: string
  onBack: () => void
  onChange: (choices: PreferenceChoice[]) => void
  onSave: () => void
  p: PreferenceImportTranslations
  preview: PreferenceImportPreviewResponse
}

function PickStep({ busy, choices, error, onBack, onChange, onSave, p, preview }: PickStepProps) {
  const count = importPicks(preview.candidates, choices).length

  // Picking a line drops the picks of the lines the server put in its conflict group (one subject,
  // different values). A backend without groups leaves every pick alone; its save refuses a clash.
  const set = (index: number, choice: PreferenceChoice) => {
    const group = preview.candidates[index]?.group

    onChange(
      preview.candidates.map((candidate, i) => {
        const current = choices[i] ?? defaultChoice(candidate)

        if (i === index) {
          return choice
        }

        if (PICKED[choice] && group && candidate.group === group && PICKED[current]) {
          return inPaste(candidate) ? 'off' : 'keep'
        }

        return current
      })
    )
  }

  return (
    <div className="grid gap-3">
      {preview.candidates.length === 0 ? <p className="text-sm text-(--ui-text-secondary)">{p.nothingFound}</p> : null}
      {!preview.user_profile_enabled ? <p className="text-sm text-(--ui-text-warning)">{p.userProfileOff}</p> : null}
      <ul className="grid max-h-[50vh] gap-2 overflow-y-auto pr-1" data-slot="preference-import-candidates">
        {preview.candidates.map((candidate, index) => (
          <CandidateRow
            candidate={candidate}
            choice={choices[index] ?? defaultChoice(candidate)}
            key={`${index}:${candidate.text}`}
            onChoice={choice => set(index, choice)}
            p={p}
          />
        ))}
      </ul>
      <p className="text-xs text-(--ui-text-tertiary)">
        {p.usage(preview.usage.used, preview.usage.limit)} {p.untrustedNote}
      </p>
      {error ? <FieldHint error>{error}</FieldHint> : null}
      <DialogFooter>
        <Button data-slot="preference-import-back" disabled={busy} onClick={onBack} type="button" variant="outline">
          {p.back}
        </Button>
        <Button
          data-slot="preference-import-save"
          disabled={busy || count === 0 || !preview.user_profile_enabled}
          onClick={onSave}
        >
          {busy ? p.saving : p.save(count)}
        </Button>
      </DialogFooter>
    </div>
  )
}

function candidateLabel(candidate: PreferenceImportCandidate, p: PreferenceImportTranslations) {
  if (candidate.kind === 'duplicate') {
    if (candidate.reason === 'pending') {
      return p.kindPending
    }
    return candidate.existing ? p.kind.duplicate : p.kindRepeated
  }
  return inPaste(candidate) ? p.kindInPaste : p.kind[candidate.kind]
}

interface CandidateRowProps {
  candidate: PreferenceImportCandidate
  choice: PreferenceChoice
  onChoice: (choice: PreferenceChoice) => void
  p: PreferenceImportTranslations
}

function CandidateRow({ candidate, choice, onChoice, p }: CandidateRowProps) {
  const pasteConflict = inPaste(candidate)
  const pending = candidate.kind === 'duplicate' && candidate.reason === 'pending'
  const checkable = candidate.kind === 'new' || candidate.kind === 'action' || pasteConflict
  const id = useId()

  return (
    <li
      className="grid grid-cols-[auto_1fr] items-start gap-x-3 gap-y-1 rounded-md border border-(--ui-stroke-tertiary) px-3 py-2"
      data-kind={candidate.kind}
      data-slot="preference-import-candidate"
    >
      <Checkbox
        aria-labelledby={id}
        checked={checkable ? choice === 'on' : choice === 'replace' || choice === 'both'}
        className="mt-0.5"
        disabled={!checkable}
        onCheckedChange={value => onChoice(value === true ? 'on' : 'off')}
      />
      <div className="grid min-w-0 gap-1">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span className="min-w-0 break-words text-sm" id={id}>
            {candidate.text}
          </span>
          <Badge variant={KIND_VARIANT[candidate.kind]}>{candidateLabel(candidate, p)}</Badge>
        </div>
        {candidate.existing && candidate.kind !== 'new' ? (
          <span className="text-xs text-(--ui-text-tertiary)">
            {pasteConflict
              ? p.inPasteAs(candidate.existing)
              : pending
                ? p.pendingAs(candidate.existing)
                : p.savedAs(candidate.existing)}
          </span>
        ) : null}
        {pasteConflict ? <span className="text-xs text-(--ui-text-tertiary)">{p.inPasteHint}</span> : null}
        {candidate.kind === 'action' ? <span className="text-xs text-(--ui-text-tertiary)">{p.actionHint}</span> : null}
        {candidate.kind === 'refused' && (candidate.reason === 'too_long' || candidate.reason === 'unsafe') ? (
          <span className="text-xs text-(--ui-text-tertiary)">{p.refusedReason[candidate.reason]}</span>
        ) : null}
        {candidate.kind === 'conflict' && !pasteConflict ? (
          <SegmentedControl
            onChange={(id: PreferenceChoice) => onChoice(id)}
            options={[
              { id: 'keep', label: p.conflictKeep },
              { id: 'replace', label: p.conflictReplace },
              { id: 'both', label: p.conflictBoth }
            ]}
            sizing="content"
            value={choice}
          />
        ) : null}
      </div>
    </li>
  )
}

/** The lines a staged import is holding, exactly as the server reports them; none from an older
 *  backend that does not say, since the client can't know which picks its re-check dropped. */
export function stagedFacts(result: PreferenceImportApplyResponse): string[] {
  return Array.isArray(result.staged_facts) ? result.staged_facts.filter(fact => typeof fact === 'string') : []
}

function DoneStep({
  agent,
  onClose,
  p,
  result
}: {
  agent: string
  onClose: () => void
  p: PreferenceImportTranslations
  result: PreferenceImportApplyResponse
}) {
  return (
    <div className="grid gap-3" data-slot="preference-import-result" data-state={result.staged ? 'staged' : 'saved'}>
      <p className="text-sm font-medium">{result.staged ? p.stagedTitle : p.savedTitle}</p>
      {result.staged ? (
        <StagedDetail agent={agent} p={p} result={result} />
      ) : (
        <p className="text-sm text-(--ui-text-secondary)">
          {p.saved(result.added, result.replaced, agent)} {result.added + result.replaced > 0 ? p.newChatsNote : null}
        </p>
      )}
      {result.skipped.duplicate.length > 0 ? (
        <p className="text-xs text-(--ui-text-tertiary)">{p.skippedDuplicates(result.skipped.duplicate.length)}</p>
      ) : null}
      <DialogFooter>
        <Button onClick={onClose}>{p.close}</Button>
      </DialogFooter>
    </div>
  )
}

/** A staged import: what is waiting, its pending id, the exact approve command for this agent, and
 *  USER.md usage as it stands (the server's count; nothing is projected client-side). */
function StagedDetail({
  agent,
  p,
  result
}: {
  agent: string
  p: PreferenceImportTranslations
  result: PreferenceImportApplyResponse
}) {
  const facts = stagedFacts(result)
  const id = typeof result.pending_id === 'string' && result.pending_id ? result.pending_id : ''
  const command = id ? `/memory approve ${id}` : ''

  return (
    <>
      <p className="text-sm text-(--ui-text-secondary)">{p.staged(agent)}</p>
      {facts.length > 0 ? (
        <div className="grid gap-1">
          <p className="text-xs text-(--ui-text-tertiary)">{p.stagedFactsLabel}</p>
          <ul className="grid max-h-[30vh] gap-1 overflow-y-auto pr-1" data-slot="preference-import-staged-facts">
            {facts.map((fact, index) => (
              <li className="break-words rounded-md border border-(--ui-stroke-tertiary) px-3 py-1.5 text-sm" key={`${index}:${fact}`}>
                {fact}
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      {id ? (
        <div className="grid gap-1" data-slot="preference-import-approve">
          <p className="text-xs text-(--ui-text-tertiary)" data-slot="preference-import-pending-id">
            {p.pendingId(id)}
          </p>
          <p className="text-sm text-(--ui-text-secondary)">{p.approveIn(agent)}</p>
          <div className="flex min-w-0 items-center gap-2">
            <code className="min-w-0 break-all rounded-md bg-(--ui-bg-tertiary) px-2 py-1 font-mono text-xs">{command}</code>
            <CopyButton buttonSize="xs" buttonVariant="outline" label={p.copyCommand} showLabel text={command} />
          </div>
        </div>
      ) : (
        <p className="text-sm text-(--ui-text-secondary)">{p.approveFallback(agent)}</p>
      )}
      <p className="text-xs text-(--ui-text-tertiary)">
        {id ? `${p.pendingListHint} ` : null}
        {p.usageBeforeApproval(result.usage.used, result.usage.limit)}
      </p>
    </>
  )
}
