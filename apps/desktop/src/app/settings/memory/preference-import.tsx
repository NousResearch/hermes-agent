import { useStore } from '@nanostores/react'
import { useState } from 'react'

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
import { applyPreferenceImport, previewPreferenceImport } from '@/hermes'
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

/** Per line: a checkbox for new/action lines, keep/replace/both for a conflict. Duplicates and
 *  refused lines have no choice. */
export type PreferenceChoice = 'both' | 'keep' | 'off' | 'on' | 'replace'

export function defaultChoice(candidate: PreferenceImportCandidate): PreferenceChoice {
  if (candidate.kind === 'conflict') {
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

type Step =
  | { kind: 'done'; result: PreferenceImportApplyResponse }
  | { kind: 'paste' }
  | { kind: 'pick'; choices: PreferenceChoice[]; preview: PreferenceImportPreviewResponse }

function PreferenceImportDialog({ onClose, profile: requested }: { onClose: () => void; profile?: string }) {
  const { t } = useI18n()
  const p = t.settings.preferenceImport
  const scope = useSettingsRequestScope(requested)
  const pinned = settingsScopeProfile(scope)
  const scopeProfile = useStore($settingsScopeProfile)
  const profiles = useStore($profiles)
  // An embedded agent page pins its owner; Settings starts on the page's scope and lets the user pick.
  const fixed = typeof scope === 'object' && scope !== null
  const [target, setTarget] = useState(() => pinned || scopeProfile || 'default')
  const [text, setText] = useState('')
  const [step, setStep] = useState<Step>({ kind: 'paste' })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const info = profiles.find(row => row.name === target)
  const agent = info ? settingsScopeLabel(info) : target

  const runPreview = async () => {
    setBusy(true)
    setError('')

    try {
      const preview = await previewPreferenceImport(target, text)
      setStep({ choices: preview.candidates.map(defaultChoice), kind: 'pick', preview })
    } catch (err) {
      setError(err instanceof Error && err.message ? `${p.previewFailed} ${err.message}` : p.previewFailed)
    } finally {
      setBusy(false)
    }
  }

  const runApply = async (preview: PreferenceImportPreviewResponse, choices: PreferenceChoice[]) => {
    setBusy(true)
    setError('')

    try {
      const result = await applyPreferenceImport(target, importPicks(preview.candidates, choices))
      $memoryStatusRevision.set($memoryStatusRevision.get() + 1)
      setStep({ kind: 'done', result })
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog onOpenChange={open => !open && onClose()} open>
      <DialogContent className="max-w-2xl" data-slot="preference-import-dialog">
        <DialogHeader>
          <DialogTitle>{step.kind === 'pick' ? p.previewTitle(agent) : p.title}</DialogTitle>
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
              <Select disabled={fixed} onValueChange={setTarget} value={target}>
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
                disabled={busy || !text.trim()}
                onClick={() => void runPreview()}
              >
                {busy ? p.previewing : p.preview}
              </Button>
            </DialogFooter>
          </div>
        ) : null}

        {step.kind === 'pick' ? (
          <PickStep
            busy={busy}
            choices={step.choices}
            error={error}
            onBack={() => setStep({ kind: 'paste' })}
            onChange={choices => setStep({ ...step, choices })}
            onSave={() => void runApply(step.preview, step.choices)}
            p={p}
            preview={step.preview}
          />
        ) : null}

        {step.kind === 'done' ? <DoneStep agent={agent} onClose={onClose} p={p} result={step.result} /> : null}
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
  const set = (index: number, choice: PreferenceChoice) => onChange(choices.map((c, i) => (i === index ? choice : c)))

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
        <Button onClick={onBack} type="button" variant="outline">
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

interface CandidateRowProps {
  candidate: PreferenceImportCandidate
  choice: PreferenceChoice
  onChoice: (choice: PreferenceChoice) => void
  p: PreferenceImportTranslations
}

function CandidateRow({ candidate, choice, onChoice, p }: CandidateRowProps) {
  const checkable = candidate.kind === 'new' || candidate.kind === 'action'
  const id = `preference-import-${candidate.kind}-${encodeURIComponent(candidate.text).slice(0, 40)}`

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
          <Badge variant={KIND_VARIANT[candidate.kind]}>{p.kind[candidate.kind]}</Badge>
        </div>
        {candidate.existing && candidate.kind !== 'new' ? (
          <span className="text-xs text-(--ui-text-tertiary)">{p.savedAs(candidate.existing)}</span>
        ) : null}
        {candidate.kind === 'action' ? <span className="text-xs text-(--ui-text-tertiary)">{p.actionHint}</span> : null}
        {candidate.kind === 'refused' && candidate.reason ? (
          <span className="text-xs text-(--ui-text-tertiary)">{p.refusedReason[candidate.reason]}</span>
        ) : null}
        {candidate.kind === 'conflict' ? (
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
  const title = !result.ok ? p.failedTitle : result.staged ? p.stagedTitle : p.savedTitle

  return (
    <div
      className="grid gap-3"
      data-slot="preference-import-result"
      data-state={!result.ok ? 'failed' : result.staged ? 'staged' : 'saved'}
    >
      <p className="text-sm font-medium">{title}</p>
      {!result.ok ? <p className="text-sm text-(--ui-text-secondary)">{result.error}</p> : null}
      {result.ok && result.staged ? <p className="text-sm text-(--ui-text-secondary)">{p.staged(agent)}</p> : null}
      {result.ok && !result.staged ? (
        <p className="text-sm text-(--ui-text-secondary)">
          {p.saved(result.added, result.replaced, agent)} {result.added + result.replaced > 0 ? p.newChatsNote : null}
        </p>
      ) : null}
      {result.skipped.duplicate.length > 0 ? (
        <p className="text-xs text-(--ui-text-tertiary)">{p.skippedDuplicates(result.skipped.duplicate.length)}</p>
      ) : null}
      <DialogFooter>
        <Button onClick={onClose}>{p.close}</Button>
      </DialogFooter>
    </div>
  )
}
