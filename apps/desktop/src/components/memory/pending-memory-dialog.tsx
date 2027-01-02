import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  preventCloseButtonAutoFocus
} from '@/components/ui/dialog'
import { EmptyState } from '@/components/ui/empty-state'
import { Loader } from '@/components/ui/loader'
import { approvePendingMemoryWrite, discardPendingMemoryWrite, getPendingMemoryWrites } from '@/hermes'
import { useI18n } from '@/i18n'
import type { MemoryLayersTranslations } from '@/i18n/types_memory_layers'
import { Brain } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { refreshMemoryStatus } from '@/store/memory-status'
import { $pendingMemoryDialog, closePendingMemoryDialog } from '@/store/pending-memory'
import type { PendingMemoryItem, PendingMemoryOperation, PendingMemoryResponse } from '@/types/hermes'

type PendingMemoryCopy = MemoryLayersTranslations['pendingMemory']

type DiffTone = 'add' | 'remove'

const DIFF_TONE: Record<DiffTone, { block: string; label: string; mark: string }> = {
  add: {
    block: 'border-(--ui-diff-add-border) bg-(--ui-diff-add-background)',
    label: 'text-(--ui-diff-add-foreground)',
    mark: 'bg-[color-mix(in_srgb,var(--ui-diff-add-border)_24%,transparent)] text-(--ui-diff-add-foreground)'
  },
  remove: {
    block: 'border-(--ui-diff-remove-border) bg-(--ui-diff-remove-background)',
    label: 'text-(--ui-diff-remove-foreground)',
    mark: 'bg-[color-mix(in_srgb,var(--ui-diff-remove-border)_24%,transparent)] text-(--ui-diff-remove-foreground)'
  }
}

export interface HighlightedSpan {
  match: boolean
  text: string
}

/**
 * Split `text` around the first occurrence of `span` so a patch preview can
 * mark the exact changed words inside the whole entry. No occurrence (or no
 * span) leaves the text as one plain segment; text never gets dropped.
 */
export function splitHighlightedSpan(
  text: null | string | undefined,
  span: null | string | undefined
): HighlightedSpan[] {
  const source = text ?? ''
  const needle = span ?? ''

  if (!needle) {
    return [{ match: false, text: source }]
  }

  const index = source.indexOf(needle)

  return index < 0 ? [{ match: false, text: source }] : splitHighlightedRange(source, index, needle.length)
}

/**
 * Split `text` around `[start, start + length)`. A patch preview locates the
 * changed words by OFFSET in the Before entry and reuses that offset in After:
 * searching After for the new words' text alone marks the first repeated
 * occurrence ("whole milk" at Tea) instead of the edited one (at Coffee).
 * An out-of-bounds range leaves the text as one plain segment.
 */
export function splitHighlightedRange(
  text: null | string | undefined,
  start: number,
  length: number
): HighlightedSpan[] {
  const source = text ?? ''

  if (length <= 0 || start < 0 || start + length > source.length) {
    return [{ match: false, text: source }]
  }

  const segments: HighlightedSpan[] = []

  if (start > 0) {
    segments.push({ match: false, text: source.slice(0, start) })
  }

  segments.push({ match: true, text: source.slice(start, start + length) })

  if (start + length < source.length) {
    segments.push({ match: false, text: source.slice(start + length) })
  }

  return segments
}

function originLabel(m: PendingMemoryCopy, origin: string): string {
  if (origin === 'background_review') {
    return m.originBackground
  }

  if (origin === 'foreground') {
    return m.originForeground
  }

  return origin.trim() || m.originUnknown
}

function targetLabel(m: PendingMemoryCopy, target: string): string {
  if (target === 'memory') {
    return m.targetMemory
  }

  if (target === 'user') {
    return m.targetUser
  }

  return target
}

function actionLabel(m: PendingMemoryCopy, action: string): string {
  if (action === 'add') {
    return m.actionAdd
  }

  if (action === 'remove') {
    return m.actionRemove
  }

  return m.actionEdit
}

function actionTone(action: string): 'default' | 'destructive' | 'success' {
  if (action === 'add') {
    return 'success'
  }

  if (action === 'remove') {
    return 'destructive'
  }

  return 'default'
}

function errorMessage(error: unknown, fallback: string): string {
  const raw = error instanceof Error ? error.message : typeof error === 'string' ? error : ''

  return raw.trim() || fallback
}

const DiffBlock = ({
  highlight,
  label,
  strike,
  text,
  tone
}: {
  highlight?: { length: number; start: number }
  label: string
  strike?: boolean
  text: null | string
  tone: DiffTone
}) => {
  const style = DIFF_TONE[tone]
  const segments = highlight
    ? splitHighlightedRange(text, highlight.start, highlight.length)
    : [{ match: false, text: text ?? '' }]

  return (
    <div
      className={cn('rounded-r-[4px] border-l-2 py-1.5 pr-2.5 pl-2.5', style.block)}
      data-testid={`pending-memory-diff-${tone}`}
    >
      <div className={cn('mb-1 text-[0.65rem] font-semibold uppercase tracking-wide', style.label)}>{label}</div>
      <p className="whitespace-pre-wrap break-words text-[length:var(--conversation-text-font-size)] leading-relaxed text-(--ui-text-primary)">
        {segments.map((segment, index) =>
          segment.match ? (
            <mark
              className={cn('rounded-[2px] px-0.5', style.mark, strike && 'line-through')}
              data-highlight="true"
              key={index}
            >
              {segment.text}
            </mark>
          ) : (
            <span key={index}>{segment.text}</span>
          )
        )}
      </p>
    </div>
  )
}

const OperationPreview = ({ m, operation }: { m: PendingMemoryCopy; operation: PendingMemoryOperation }) => {
  const showBefore = operation.action !== 'add' && operation.before !== null
  const showAfter = operation.action !== 'remove' && operation.after !== null
  const isPatch = operation.action === 'patch'
  const before = operation.before ?? ''
  const after = operation.after ?? ''
  const oldText = operation.old_text ?? ''
  const newText = operation.new_text ?? ''
  // Locate the edited words ONCE, in Before, then reuse that offset in After.
  // Re-finding them in After by text alone marks a repeated word earlier in
  // the entry ("whole milk" at Tea) instead of the one the patch changed.
  const start = isPatch && oldText ? before.indexOf(oldText) : -1
  const beforeMatch = start >= 0 ? { length: oldText.length, start } : undefined
  const afterStart =
    start >= 0 && after.slice(start, start + newText.length) === newText ? start : after.indexOf(newText)
  const afterMatch = isPatch && newText && afterStart >= 0 ? { length: newText.length, start: afterStart } : undefined

  return (
    <div className="flex flex-col gap-2" data-testid="pending-memory-operation">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary)">
          {targetLabel(m, operation.target)}
        </span>
        <Badge variant={actionTone(operation.action)}>{actionLabel(m, operation.action)}</Badge>
      </div>
      {showBefore ? (
        <DiffBlock highlight={beforeMatch} label={m.before} strike={isPatch} text={operation.before} tone="remove" />
      ) : null}
      {showAfter ? <DiffBlock highlight={afterMatch} label={m.after} text={operation.after} tone="add" /> : null}
    </div>
  )
}

interface PendingItemProps {
  busy: null | string
  disabled: boolean
  item: PendingMemoryItem
  m: PendingMemoryCopy
  onApprove: () => void
  onDiscard: () => void
}

const PendingItem = ({ busy, disabled, item, m, onApprove, onDiscard }: PendingItemProps) => {
  const canApprove = !item.stale && !item.unpinned

  return (
    <article className="flex flex-col gap-3" data-testid={`pending-memory-item-${item.id}`}>
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[length:var(--conversation-text-font-size)] font-medium text-(--ui-text-primary)">
          {originLabel(m, item.origin)}
        </span>
        {item.stale ? <Badge variant="warn">{m.stale}</Badge> : null}
        {item.unpinned ? <Badge variant="warn">{m.unpinned}</Badge> : null}
      </div>
      {item.stale ? (
        <p className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">{m.staleWhy}</p>
      ) : null}
      {item.unpinned ? (
        <p className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">{m.unpinnedWhy}</p>
      ) : null}
      <div className="flex flex-col gap-3">
        {item.operations.map((operation, index) => (
          <OperationPreview key={`${item.id}-${index}`} m={m} operation={operation} />
        ))}
      </div>
      <div className="flex flex-wrap items-center justify-end gap-2">
        <Button
          disabled={disabled}
          loading={busy === `discard:${item.id}`}
          onClick={onDiscard}
          size="sm"
          type="button"
          variant={canApprove ? 'ghost' : 'secondary'}
        >
          {m.discard}
        </Button>
        <Button
          disabled={disabled || !canApprove}
          loading={busy === `approve:${item.id}`}
          onClick={onApprove}
          size="sm"
          type="button"
        >
          {m.approve}
        </Button>
      </div>
    </article>
  )
}

const PendingMemoryDialogBody = ({
  initialData,
  profile
}: {
  initialData?: PendingMemoryResponse
  profile?: Parameters<typeof getPendingMemoryWrites>[0]
}) => {
  const { t } = useI18n()
  const m = t.settings.memoryLayers.pendingMemory
  const [data, setData] = useState<PendingMemoryResponse | null>(initialData ?? null)
  const [loading, setLoading] = useState(!initialData)
  const [error, setError] = useState<null | string>(null)
  const [warnings, setWarnings] = useState<string[]>([])
  const [busy, setBusy] = useState<null | string>(null)
  const [attempt, setAttempt] = useState(0)
  const mounted = useRef(true)
  const resyncSeq = useRef(0)

  // A mount flag, not a mirror of a reactive value: an action's POST resolves
  // after the user may have closed the dialog, and its re-read must not
  // repaint an unmounted list.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref
  useEffect(() => {
    mounted.current = true

    return () => {
      mounted.current = false
    }
  }, [])

  useEffect(() => {
    if (initialData) {
      return
    }

    let cancelled = false

    setLoading(true)

    getPendingMemoryWrites(profile)
      .then(next => {
        if (!cancelled) {
          setData(next)
          setError(null)
          setLoading(false)
        }
      })
      .catch(err => {
        if (!cancelled) {
          setError(errorMessage(err, m.loadFailed))
          setLoading(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [attempt, initialData, m.loadFailed, profile])

  const items = data?.items ?? []
  const anyApprovable = items.some(item => !item.stale && !item.unpinned)
  const busyAnything = busy !== null

  /**
   * Read the queue again AFTER a write. The applied rows are dropped
   * optimistically for instant feedback, then the backend's answer refreshes
   * the survivors' stale/unpinned flags and surfaces writes staged meanwhile.
   * A failed re-read keeps the optimistic list (a stale heading is better than
   * a blank one) and never clobbers the action's own error/warnings.
   */
  const reload = () => {
    const attemptId = ++resyncSeq.current

    return getPendingMemoryWrites(profile)
      .then(next => {
        if (mounted.current && attemptId === resyncSeq.current) {
          setData(next)
        }
      })
      .catch(() => undefined)
  }

  const dropItems = (targetedIds: readonly string[], failed: { id: string; error: string }[] = []) => {
    setData(previous => {
      if (!previous) {
        return previous
      }

      const targeted = new Set(targetedIds)
      const failedIds = new Set(failed.map(row => row.id))

      return {
        ...previous,
        items: previous.items.filter(item => !targeted.has(item.id) || failedIds.has(item.id))
      }
    })
  }

  const approve = async (pendingId: string) => {
    if (busyAnything) {
      return
    }

    // "All" means exactly the rows this dialog showed as approvable, never
    // whatever the backend has staged by the time the POST lands.
    const ids =
      pendingId === 'all' ? items.filter(item => !item.stale && !item.unpinned).map(item => item.id) : undefined
    const targetedIds = ids ?? [pendingId]

    setBusy(`approve:${pendingId}`)
    setError(null)
    setWarnings([])

    try {
      const result = await approvePendingMemoryWrite(pendingId, profile, ids)
      refreshMemoryStatus()
      setWarnings(result.warnings)
      dropItems(targetedIds, result.failed)

      if (result.failed.length > 0) {
        setError(
          pendingId === 'all' ? m.partialFailure(result.failed.length) : result.failed[0].error || m.approveFailed
        )
      }

      await reload()
    } catch (err) {
      setError(errorMessage(err, m.approveFailed))
    } finally {
      setBusy(null)
    }
  }

  const discard = async (pendingId: string) => {
    if (busyAnything) {
      return
    }

    const ids = pendingId === 'all' ? items.map(item => item.id) : undefined
    const targetedIds = ids ?? [pendingId]

    setBusy(`discard:${pendingId}`)
    setError(null)
    setWarnings([])

    try {
      const result = await discardPendingMemoryWrite(pendingId, profile, ids)
      const failed = result.failed ?? []
      refreshMemoryStatus()
      dropItems(targetedIds, failed)

      if (failed.length > 0) {
        setError(pendingId === 'all' ? m.partialFailure(failed.length) : failed[0].error || m.discardFailed)
      } else if (result.ok === false) {
        setError(m.discardFailed)
      }

      await reload()
    } catch (err) {
      setError(errorMessage(err, m.discardFailed))
    } finally {
      setBusy(null)
    }
  }

  return (
    <DialogContent
      className="max-w-2xl"
      data-testid="pending-memory-dialog"
      onOpenAutoFocus={preventCloseButtonAutoFocus}
      {...(error ? { banner: error } : {})}
    >
      <DialogHeader>
        <DialogTitle icon={Brain}>{m.title}</DialogTitle>
        <DialogDescription>{m.description}</DialogDescription>
      </DialogHeader>

      {loading && !data ? (
        <div className="grid place-items-center gap-2 py-10 text-(--ui-text-tertiary)">
          <Loader className="size-6" type="rose-curve" />
          <span className="text-[length:var(--conversation-caption-font-size)]">{m.loading}</span>
        </div>
      ) : !data ? (
        <div className="grid place-items-center gap-3 py-10">
          <span className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
            {m.loadFailed}
          </span>
          <Button onClick={() => setAttempt(value => value + 1)} size="sm" type="button" variant="outline">
            {m.retry}
          </Button>
        </div>
      ) : items.length === 0 ? (
        <EmptyState description={m.emptyDescription} title={m.emptyTitle} />
      ) : (
        <div className="flex flex-col gap-4">
          {items.map((item, index) => (
            <div className={cn(index > 0 && 'border-t border-(--ui-stroke-tertiary) pt-4')} key={item.id}>
              <PendingItem
                busy={busy}
                disabled={busyAnything}
                item={item}
                m={m}
                onApprove={() => void approve(item.id)}
                onDiscard={() => void discard(item.id)}
              />
            </div>
          ))}
        </div>
      )}

      {warnings.length > 0 ? (
        <div className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
          {warnings.join('\n')}
        </div>
      ) : null}

      <DialogFooter className="items-center gap-2 sm:justify-between">
        <span className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
          {data ? (data.write_approval ? m.approvalGateOn : m.approvalGateOff) : null}
        </span>
        <div className="flex flex-col-reverse gap-2 sm:flex-row sm:items-center">
          {items.length > 1 ? (
            <Button
              disabled={busyAnything}
              loading={busy === 'discard:all'}
              onClick={() => void discard('all')}
              size="sm"
              type="button"
              variant="ghost"
            >
              {m.discardAll}
            </Button>
          ) : null}
          {items.length > 1 && anyApprovable ? (
            <Button
              disabled={busyAnything}
              loading={busy === 'approve:all'}
              onClick={() => void approve('all')}
              size="sm"
              type="button"
            >
              {m.approveAll}
            </Button>
          ) : null}
          <Button onClick={closePendingMemoryDialog} size="sm" type="button" variant="secondary">
            {m.done}
          </Button>
        </div>
      </DialogFooter>
    </DialogContent>
  )
}

/**
 * The write-approval review for `/memory pending`, the chat's review note, and
 * Settings › Memory & Context. One mount per window; every entry point opens
 * `$pendingMemoryDialog` with the profile whose queue it means.
 */
export function PendingMemoryDialog() {
  const state = useStore($pendingMemoryDialog)

  if (!state.open) {
    return null
  }

  return (
    <Dialog onOpenChange={open => !open && closePendingMemoryDialog()} open>
      <PendingMemoryDialogBody initialData={state.initialData} key={state.nonce} profile={state.profile} />
    </Dialog>
  )
}
