import { useCallback, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Field, FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import type { ImageBriefCopy } from '@/i18n/types_image_brief'
import { cn } from '@/lib/utils'

import {
  draftPatch,
  EMPTY_DRAFT,
  imageBriefApi,
  type ImageBriefDraft,
  type ImageBriefScope,
  ImageBriefStaleError,
  type ImageBriefState,
  type ImageBriefTarget,
  ImageBriefUnreadableError,
  targetChanged
} from './image-brief'

const NONE = '__none__'

function useBriefEditor(open: boolean, scope: ImageBriefScope, c: ImageBriefCopy) {
  const [state, setState] = useState<ImageBriefState | null>(null)
  const [draft, setDraft] = useState<ImageBriefDraft>(EMPTY_DRAFT)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [stale, setStale] = useState(false)
  // The saved brief file is damaged: no state can load, only Clear (confirmed first) recovers.
  const [unreadable, setUnreadable] = useState(false)
  const [confirmingClear, setConfirmingClear] = useState(false)

  const adopt = useCallback((next: ImageBriefState) => {
    setState(next)
    setDraft(next.brief)
    setUnreadable(false)
  }, [])

  const run = useCallback(
    async (action: () => Promise<ImageBriefState>) => {
      setBusy(true)
      setError('')
      setStale(false)
      setConfirmingClear(false)

      try {
        adopt(await action())
      } catch (err) {
        if (err instanceof ImageBriefStaleError) {
          // Nothing was confirmed: show what changed and make the user look before confirming again.
          adopt(err.state)
          setStale(true)
        } else if (err instanceof ImageBriefUnreadableError) {
          setDraft(EMPTY_DRAFT)
          setState(null)
          setUnreadable(true)
        } else {
          setError(c.loadFailed)
        }
      } finally {
        setBusy(false)
      }
    },
    [adopt, c.loadFailed]
  )

  const { connectionId, profile } = scope

  useEffect(() => {
    if (open) {
      void run(() => imageBriefApi.get({ connectionId, profile }))
    }
  }, [connectionId, open, profile, run])

  return { busy, confirmingClear, draft, error, run, setConfirmingClear, setDraft, stale, state, unreadable }
}

/**
 * Editor for the draft-only image brief. Every action only reads or edits the
 * saved draft: nothing here sends a message or renders an image.
 */
export function ImageBriefDialog({ onOpenChange, open, scope }: ImageBriefDialogProps) {
  const { t } = useI18n()
  const c = t.composer.imageBrief
  const { busy, confirmingClear, draft, error, run, setConfirmingClear, setDraft, stale, state, unreadable } =
    useBriefEditor(open, scope, c)
  const fieldsDisabled = busy || !state
  const dirty = hasDraftChanges(state, draft)
  const set = (key: keyof ImageBriefDraft) => (value: string) => setDraft(d => ({ ...d, [key]: value }))

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent className="max-h-[85vh] max-w-lg overflow-y-auto" data-testid="image-brief-dialog">
        <DialogHeader>
          <DialogTitle>{c.title}</DialogTitle>
          <DialogDescription>{c.description}</DialogDescription>
        </DialogHeader>

        <div className="grid gap-4">
          <Field label={c.shapeLabel}>
            <SegmentedControl
              disabled={fieldsDisabled}
              onChange={set('shape')}
              options={[
                { id: '', label: c.shapeUnset },
                ...(state?.shapes ?? []).map(id => ({ id, label: shapeName(c, id) }))
              ]}
              sizing="content"
              value={draft.shape}
            />
          </Field>

          <p className="m-0 text-xs text-muted-foreground" data-testid="image-brief-draft-only">
            {c.draftOnly}
          </p>

          <Field htmlFor="image-brief-text" label={c.textLabel} optional optionalLabel={c.optional}>
            <Textarea
              disabled={fieldsDisabled}
              id="image-brief-text"
              onChange={e => set('preserve_text')(e.target.value)}
              placeholder={c.textPlaceholder}
              rows={2}
              value={draft.preserve_text}
            />
            <FieldHint>{c.textHint}</FieldHint>
          </Field>

          <Field htmlFor="image-brief-reference" label={c.referenceLabel} optional optionalLabel={c.optional}>
            <Input
              disabled={fieldsDisabled}
              id="image-brief-reference"
              onChange={e => set('reference')(e.target.value)}
              placeholder={c.referencePlaceholder}
              value={draft.reference}
            />
          </Field>

          <Field label={c.starterLabel} optional optionalLabel={c.optional}>
            <SegmentedControl
              className="flex flex-wrap"
              disabled={fieldsDisabled}
              onChange={id => set('starter')(id === NONE ? '' : id)}
              options={[
                { id: NONE, label: c.starterNone },
                ...(state?.starters ?? []).map(id => ({ id, label: starterName(c, id) }))
              ]}
              sizing="content"
              value={draft.starter || NONE}
            />
          </Field>

          <BriefFeedback c={c} error={error} stale={stale} state={state} unreadable={unreadable} />
        </div>

        {confirmingClear ? (
          <DialogFooter className="items-center gap-2 sm:justify-between" data-testid="image-brief-clear-confirm">
            <FieldHint>{unreadable ? c.clearUnreadableConfirm : c.clearConfirm}</FieldHint>
            <div className="flex items-center gap-2">
              <Button disabled={busy} onClick={() => setConfirmingClear(false)} type="button" variant="ghost">
                {t.common.cancel}
              </Button>
              <Button
                data-testid="image-brief-clear-yes"
                disabled={busy}
                onClick={() => void run(() => imageBriefApi.clear(scope))}
                type="button"
                variant="destructive"
              >
                {busy ? c.working : c.clear}
              </Button>
            </div>
          </DialogFooter>
        ) : (
          <DialogFooter className="items-center gap-2 sm:justify-between">
            <Button
              data-testid="image-brief-clear"
              disabled={busy || !(unreadable || state?.exists)}
              onClick={() => setConfirmingClear(true)}
              type="button"
              variant="ghost"
            >
              {c.clear}
            </Button>
            <div className="flex items-center gap-2">
              {dirty && state?.exists && state.confirmed && <FieldHint>{c.unsavedHint}</FieldHint>}
              <Button
                data-testid="image-brief-save"
                disabled={fieldsDisabled || !dirty}
                onClick={() => state && void run(() => imageBriefApi.save(scope, state.brief, draft))}
                type="button"
                variant="outline"
              >
                {busy ? c.working : c.save}
              </Button>
              <Button
                data-testid="image-brief-confirm"
                disabled={busy || dirty || !state?.exists || state.status === 'confirmed'}
                onClick={() => state && void run(() => imageBriefApi.confirm(scope, state))}
                type="button"
              >
                {state && targetChanged(state) ? c.confirmChanged : c.confirm}
              </Button>
            </div>
          </DialogFooter>
        )}
      </DialogContent>
    </Dialog>
  )
}

function BackendPanel({ copy: c, state }: { copy: ImageBriefCopy; state: ImageBriefState }) {
  const { backend, target } = state
  const shapes = Object.entries(backend.shapes)
    .map(([shape, size]) => `${shapeName(c, shape)} (${size || c.providerSize})`)
    .join(', ')

  const changed = targetChanged(state)

  return (
    <div
      className={cn(
        'grid gap-1 rounded-md border px-3 py-2 text-xs',
        changed ? 'border-(--ui-stroke-secondary)' : 'border-(--ui-stroke-tertiary)'
      )}
      data-testid="image-brief-backend"
    >
      <div className="text-[0.65rem] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)">
        {c.backendLabel}
      </div>
      <div className="font-medium text-foreground">
        {backend.provider ? c.backendValue(backend.provider, backend.model) : c.backendNone}
      </div>
      {shapes && <div className="text-muted-foreground">{c.backendShapes(shapes)}</div>}
      <div className="font-medium text-foreground" data-testid="image-brief-resolved">
        {resolvedLabel(c, state)}
      </div>
      {state.converted && state.intent && (
        <div className="text-foreground" data-testid="image-brief-converted">
          {c.converted(shapeName(c, state.intent), shapeName(c, target.shape), target.size || c.providerSize)}
        </div>
      )}
      {changed && state.confirmed && (
        <div className="text-warning" data-testid="image-brief-changed" role="alert">
          {c.changedTarget(describeTarget(c, state.confirmed), describeTarget(c, target))}
        </div>
      )}
      <div className="text-muted-foreground" data-testid="image-brief-status">
        {statusLabel(c, state)}
      </div>
    </div>
  )
}

/** The shape and size the next image renders at, named even when the brief sets no shape. */
function BriefFeedback({
  c,
  error,
  stale,
  state,
  unreadable
}: {
  c: ImageBriefCopy
  error: string
  stale: boolean
  state: ImageBriefState | null
  unreadable: boolean
}) {
  return (
    <>
      {stale && (
        <p
          className="m-0 rounded-md border border-(--ui-stroke-secondary) px-3 py-2 text-xs text-warning"
          data-testid="image-brief-stale"
          role="alert"
        >
          {c.staleWarning}
        </p>
      )}
      {state && <BackendPanel copy={c} state={state} />}
      {unreadable && (
        <div className="text-sm text-destructive" data-testid="image-brief-unreadable" role="alert">
          {c.unreadable}
        </div>
      )}
      {error && <FieldHint error>{error}</FieldHint>}
    </>
  )
}

function hasDraftChanges(state: ImageBriefState | null, draft: ImageBriefDraft) {
  return state !== null && Object.keys(draftPatch(state.brief, draft)).length > 0
}

function resolvedLabel(c: ImageBriefCopy, { intent, target }: ImageBriefState) {
  if (!target.shape) {
    return c.resolvedDefault
  }

  const label = intent ? c.resolved : c.resolvedUnset

  return label(shapeName(c, target.shape), target.size || c.providerSize)
}

function statusLabel(c: ImageBriefCopy, state: ImageBriefState) {
  if (state.status === 'confirmed') {
    return c.statusConfirmed
  }

  if (state.status === 'needs_reconfirm') {
    return targetChanged(state) ? c.statusNeedsReconfirm : c.statusEdited
  }

  return c.statusDraft
}

function describeTarget(c: ImageBriefCopy, target: ImageBriefTarget) {
  return `${c.backendValue(target.provider, target.model)}, ${shapeName(c, target.shape)} (${target.size || c.providerSize})`
}

function shapeName(c: ImageBriefCopy, shape: string) {
  return c.shapeNames[shape as keyof ImageBriefCopy['shapeNames']] ?? shape
}

function starterName(c: ImageBriefCopy, starter: string) {
  return c.starterNames[starter as keyof ImageBriefCopy['starterNames']] ?? starter
}

interface ImageBriefDialogProps {
  onOpenChange: (open: boolean) => void
  open: boolean
  scope: ImageBriefScope
}
