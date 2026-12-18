import { reviewReadCommand } from '@hermes/shared/review-read-command'
import { useStore } from '@nanostores/react'
import { type FormEvent, useState } from 'react'

import { requestComposerInsert } from '@/app/chat/composer/focus'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Tip } from '@/components/ui/tooltip'
import type { HermesReviewTargetMode } from '@/global'
import { useI18n } from '@/i18n'
import type { ReviewCompareCopy } from '@/i18n/types_review_compare'
import {
  $reviewRepoKey,
  $reviewScopeTarget,
  adoptMovedReviewTarget,
  clearReviewPin,
  pinnedReviewAccess,
  pinReviewRange,
  pinReviewTarget,
  reviewOwner,
  reviewRepoCwd
} from '@/store/review'
import {
  $reviewPin,
  $reviewPinDrift,
  $reviewPinUnavailable,
  $reviewTurnRecords,
  type ReviewPin,
  settledTurnsIn,
  turnPin
} from '@/store/review-range'

const short = (id: string) => id.slice(0, 7)

/** The scope row's compare menu: pin one past turn of this repository, or open the base picker. */
export function ReviewCompareMenu({ onChooseBase }: { onChooseBase: () => void }) {
  const { t } = useI18n()
  const c = t.statusStack.coding.compare
  const records = useStore($reviewTurnRecords)
  // Subscribed so the list follows the pane's repo (path AND machine); read through the resolvers.
  useStore($reviewRepoKey)
  // Every retained turn of this repository (the record list is already bounded); the menu
  // scrolls, so none is listed in the store yet unreachable here.
  const owner = reviewOwner()
  // No machine known for the pane's chat: no turn of any machine belongs to it.
  const turns = owner === undefined ? [] : settledTurnsIn(reviewRepoCwd(), owner, records)

  return (
    <DropdownMenu>
      <Tip label={c.menu}>
        <DropdownMenuTrigger asChild>
          <Button aria-label={c.menu} className="size-5 shrink-0" size="icon-xs" variant="ghost">
            <Codicon name="git-compare" size="0.8125rem" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent
        align="end"
        className="max-h-[min(24rem,var(--radix-dropdown-menu-content-available-height))] w-72"
        data-slot="review-compare-menu"
      >
        <DropdownMenuLabel>{c.pastTurns}</DropdownMenuLabel>
        {turns.length === 0 && <DropdownMenuItem disabled>{c.noTurns}</DropdownMenuItem>}
        {turns.map(record => {
          const pin = turnPin(record, records)
          const label = record.prompt || c.untitledTurn

          return (
            <DropdownMenuItem
              data-turn-id={record.id}
              disabled={!pin}
              key={record.id}
              onSelect={() => pin && pinReviewRange(pin)}
            >
              <span className="min-w-0 flex-1 truncate">{pin ? label : c.turnNotRecorded(label)}</span>
            </DropdownMenuItem>
          )
        })}
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={onChooseBase}>{c.chooseBase}</DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

const ERROR_COPY: Record<'invalid' | 'unknown' | 'unrelated', (c: ReviewCompareCopy, ref: string) => string> = {
  invalid: c => c.errorInvalid,
  unknown: (c, ref) => c.errorUnknown(ref),
  unrelated: (c, ref) => c.errorUnrelated(ref)
}

/** Name a branch, tag or commit and how to compare with it. A refusal stays in the form; the
 *  pane's current comparison is never replaced by a guess. */
export function ReviewBaseForm({ onDone }: { onDone: () => void }) {
  const { t } = useI18n()
  const c = t.statusStack.coding.compare
  const [ref, setRef] = useState('')
  const [mode, setMode] = useState<HermesReviewTargetMode>('mergeBase')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    setBusy(true)

    try {
      const refusal = await pinReviewTarget(ref, mode)

      if (refusal) {
        setError(ERROR_COPY[refusal](c, ref.trim()))
      } else {
        onDone()
      }
    } finally {
      setBusy(false)
    }
  }

  return (
    <form
      className="flex shrink-0 flex-col gap-1.5 px-2 pb-2"
      data-slot="review-base-form"
      data-suppress-pane-reveal-side=""
      onSubmit={event => void submit(event)}
    >
      <Input
        aria-invalid={Boolean(error)}
        aria-label={c.refLabel}
        autoFocus
        onChange={event => {
          setRef(event.target.value)
          setError('')
        }}
        placeholder={c.refPlaceholder}
        size="sm"
        value={ref}
      />
      <SegmentedControl<HermesReviewTargetMode>
        className="w-full [&>button]:px-2"
        onChange={setMode}
        options={[
          { id: 'mergeBase', label: c.modeMergeBase },
          { id: 'commit', label: c.modeCommit }
        ]}
        value={mode}
      />
      {error && (
        <p className="text-[0.66rem] text-(--ui-red)" role="alert">
          {error}
        </p>
      )}
      <div className="flex justify-end gap-1">
        <Button onClick={onDone} size="xs" type="button" variant="ghost">
          {c.cancel}
        </Button>
        <Button disabled={busy || !ref.trim()} size="xs" type="submit">
          {c.compare}
        </Button>
      </div>
    </form>
  )
}

function pinTitle(c: ReviewCompareCopy, pin: ReviewPin): string {
  return pin.kind === 'turn' ? c.pinnedTurn(pin.prompt || c.untitledTurn) : c.pinnedTarget(pin.ref, short(pin.base))
}

/** Every way the current resolution differs from the pin: the ref, its merge base (which moves
 *  when HEAD merges or rebases even though the ref stayed put), and the tip HEAD has reached. */
function driftNotes(c: ReviewCompareCopy, pin: ReviewPin, drift: ReturnType<typeof $reviewPinDrift.get>): string[] {
  if (pin.kind !== 'target' || !drift) {
    return []
  }

  if (drift.gone) {
    return [c.refGone(pin.ref)]
  }

  const targetMoved = drift.target !== pin.target
  const notes: string[] = []

  if (drift.sha !== pin.base) {
    notes.push(targetMoved ? c.movedNewBase(pin.ref, short(drift.sha)) : c.baseMoved(pin.ref, short(drift.sha)))
  } else if (targetMoved) {
    notes.push(c.movedSameBase(pin.ref, short(drift.target)))
  }

  if (drift.head !== pin.head) {
    notes.push(c.tipMoved(short(drift.head)))
  }

  return notes
}

/** What the pinned comparison is, its immutable ends, and what it does NOT include. */
export function ReviewPinBanner() {
  const { t } = useI18n()
  const c = t.statusStack.coding.compare
  const pin = useStore($reviewPin)
  const drift = useStore($reviewPinDrift)
  const unavailable = useStore($reviewPinUnavailable)
  const scopeTarget = useStore($reviewScopeTarget)

  if (!pin) {
    return null
  }

  const moved = driftNotes(c, pin, drift)
  const adopt = drift && !drift.gone && (drift.sha !== pin.base || drift.head !== pin.head) ? drift : null
  const committed = pin.kind === 'turn' && pin.startHead !== pin.endHead

  // Only this click asks the pin's machine how its agent reads the range; the request is inserted
  // into the composer for the user to finish and send, never sent on its own.
  const askReview = async () => {
    const access = await pinnedReviewAccess()

    if (access) {
      const repo = access.cwd.split(/[\\/]/).filter(Boolean).pop() || access.cwd
      const prompt = c.askReviewPrompt(repo, pinTitle(c, pin), reviewReadCommand(access), Boolean(access.objects))
      requestComposerInsert(prompt, { target: scopeTarget })
    }
  }

  return (
    <div
      className="mx-2 mb-1.5 flex shrink-0 flex-col gap-1 rounded-md border border-(--ui-stroke-secondary) px-2 py-1.5 text-[0.66rem]"
      data-pin-kind={pin.kind}
      data-slot="review-pin-banner"
      data-suppress-pane-reveal-side=""
    >
      <div className="flex items-center gap-1">
        <span className="min-w-0 flex-1 truncate text-(--ui-text-primary)">{pinTitle(c, pin)}</span>
        <Tip label={c.clear}>
          <Button aria-label={c.clear} className="size-4" onClick={clearReviewPin} size="icon-xs" variant="ghost">
            <Codicon name="close" size="0.75rem" />
          </Button>
        </Tip>
      </div>
      <div className="font-mono text-(--ui-text-tertiary)" data-slot="review-pin-range">
        {c.range(short(pin.base), short(pin.head))} · {c.readOnly}
      </div>
      {committed && <div className="text-(--ui-text-secondary)">{c.committedDuringTurn}</div>}
      {pin.kind === 'turn' && pin.changedBefore && (
        <div className="text-(--ui-text-secondary)">{c.changedBeforeTurn}</div>
      )}
      {moved.length > 0 && (
        <div className="flex items-center gap-1 text-(--ui-yellow)" data-slot="review-pin-drift" role="status">
          <span className="flex min-w-0 flex-1 flex-col">
            {moved.map(note => (
              <span key={note}>{note}</span>
            ))}
          </span>
          {adopt && (
            <Button onClick={adoptMovedReviewTarget} size="xs" variant="ghost">
              {adopt.sha !== pin.base ? c.useNewBase : c.useNewTip}
            </Button>
          )}
        </div>
      )}
      {unavailable && (
        <div className="text-(--ui-yellow)" data-slot="review-pin-unavailable" role="status">
          {c.unavailable}
        </div>
      )}
      {!unavailable && (
        <div className="flex justify-end">
          <Button onClick={() => void askReview()} size="xs" variant="ghost">
            {c.askReview}
          </Button>
        </div>
      )}
    </div>
  )
}
