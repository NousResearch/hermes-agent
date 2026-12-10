import {
  type KeyboardEvent,
  type MouseEvent,
  type ReactNode,
  useEffect,
  useLayoutEffect,
  useRef,
  useState
} from 'react'

import { StatusSection } from '@/components/chat/status-section'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { type Translations, useI18n } from '@/i18n'
import { ArrowUp, CornerDownLeft, iconSize, Pencil, StopAndSend, X } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { isSteerableEntry, type QueuedPromptEntry } from '@/store/composer-queue'

import { yieldComposerFocus } from './focus'

interface QueuePanelProps {
  busy: boolean
  /** The run finished while the FIFO head is open for editing: the queue waits on that edit, and
   *  saving it sends it. */
  editReadyToSend?: boolean
  editingId: null | string
  entries: QueuedPromptEntry[]
  /** The inline editor's text when it mounts (the engine holds the live copy). */
  getEditText: () => string
  onDelete: (id: string) => void
  /** Acknowledge a turn the gateway lost across a restart (`unknown` row) so
   *  the queued turns behind it flow again. Absent on non-canonical hosts. */
  onDiscardLost?: (id: string) => void
  /** Open a row for inline editing. The section expands and the row becomes a textarea. */
  onEdit: (entry: QueuedPromptEntry) => void
  /** Leave the inline edit: save the text back to the row, or cancel and keep the original. */
  onEditExit: (action: 'cancel' | 'save') => unknown
  /** Every change of the inline editor's text. */
  onEditTextChange: (text: string) => void
  /** Lift a park (explicit Stop/Esc halt) and let the queue flow again. */
  onResume: () => void
  onSendNow: (id: string) => void
  /** Deliver an entry as a mid-turn redirect (no interrupt). Absent when the
   *  host has no steer path — the affordance hides rather than dead-clicks. */
  onSteerNow?: (id: string) => void
  /** True after an explicit halt: entries wait until resumed / sent / edited. */
  parked: boolean
}

const entryPreview = (entry: QueuedPromptEntry, c: Translations['composer']) =>
  entry.displayKind === 'hidden'
    ? c.hiddenQueued
    : (entry.displayText ?? entry.text).trim() || (entry.attachments.length > 0 ? c.attachmentOnly : c.emptyTurn)

/** A preview long enough (or multiline enough) that two lines may still hide
 *  part of it — the entry gets an in-place expand/collapse toggle (#45664). */
const shouldOfferExpandedPreview = (preview: string) => preview.length > 140 || preview.includes('\n')

/** The collapsed header's hint is one line: fold newlines and runs of whitespace. */
const singleLine = (text: string) => text.replace(/\s+/g, ' ').trim()

/** The inline editor grows with its text up to this height, then scrolls. */
const EDITOR_MAX_HEIGHT_PX = 180

// Frameless 24×24 ghost buttons with 13–14px glyphs, shared by the collapsed header and each row.
const ACTION_BUTTON =
  'queue-action-btn size-6 rounded-[6px] text-[var(--portal-text-secondary,var(--muted-foreground))] hover:text-foreground [&_svg]:size-3.5'

const NEUTRAL_HOVER = 'hover:bg-(--ui-row-hover-background)'

const SEND_HOVER =
  'hover:bg-[color-mix(in_srgb,var(--portal-surface-brand,var(--primary))_16%,transparent)] hover:text-[var(--portal-text-brand,var(--primary))]'

const REMOVE_HOVER =
  'hover:bg-[var(--portal-surface-danger-hover,color-mix(in_srgb,var(--destructive)_16%,transparent))] hover:text-[var(--portal-text-danger,var(--destructive))]'

// The FIFO position, in tabular figures on the first text line of its row.
const FIFO_INDEX =
  'queue-row-index w-3.5 shrink-0 select-none py-1 text-right text-[0.68rem] leading-4 tabular-nums text-muted-foreground/60'

/** Action clicks must never reach the section toggle (or a row activator) behind them. */
const stopClick = (event: MouseEvent) => event.stopPropagation()

const stopKey = (event: KeyboardEvent) => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.stopPropagation()
  }
}

export function QueuePanel({
  busy,
  editReadyToSend = false,
  editingId,
  entries,
  getEditText,
  onDelete,
  onDiscardLost,
  onEdit,
  onEditExit,
  onEditTextChange,
  onResume,
  onSendNow,
  onSteerNow,
  parked
}: QueuePanelProps) {
  const { t } = useI18n()
  const c = t.composer
  const [expandedIds, setExpandedIds] = useState<ReadonlySet<string>>(() => new Set())

  const toggleExpanded = (id: string) => {
    setExpandedIds(current => {
      const next = new Set(current)

      if (next.has(id)) {
        next.delete(id)
      } else {
        next.add(id)
      }

      return next
    })
  }

  // The edited row's owner may retire it while its save is unconfirmed: the editor stays on screen
  // (below any remaining rows) so the save can be retried.
  const detachedEdit = editingId !== null && !entries.some(entry => entry.id === editingId)

  if (entries.length === 0 && !detachedEdit) {
    return null
  }

  // Steer only surfaces where it can actually deliver: a live turn to
  // redirect and an entry the redirect can carry (text-only, no slash).
  // A server row can be steered only when its owner serves the verb for it.
  const canSteerEntry = (entry: QueuedPromptEntry) =>
    busy &&
    Boolean(onSteerNow) &&
    (entry.serverStatus ? Boolean(entry.serverControls?.includes('steer')) : isSteerableEntry(entry))

  const actionsFor = (entry: QueuedPromptEntry) =>
    renderEntryActions({
      busy,
      c,
      canSteer: canSteerEntry(entry),
      editingId,
      entry,
      // The owner died mid-turn and recovered this row as `unknown`: the
      // FIFO behind it is paused until someone acknowledges the loss.
      lost: entry.serverStatus === 'unknown',
      onDelete,
      onDiscardLost,
      onEdit,
      onSendNow,
      onSteerNow
    })

  const renderEditor = (key: string, position: null | number, entry?: QueuedPromptEntry) => (
    <QueueInlineEditor
      // An attachment-only row may be saved with no words; a server row is text-only.
      allowEmpty={Boolean(entry && !entry.serverStatus && entry.attachments.length > 0)}
      attachmentsNote={entry && entry.attachments.length > 0 ? c.attachments(entry.attachments.length) : undefined}
      initialText={getEditText()}
      key={key}
      onExit={onEditExit}
      onTextChange={onEditTextChange}
      position={position}
      ready={editReadyToSend && Boolean(entry) && !entry?.serverStatus}
    />
  )

  const renderRow = (entry: QueuedPromptEntry) => {
    // The FIFO position, also where a lost row is previewed on the collapsed header.
    const position = entries.indexOf(entry) + 1

    if (editingId === entry.id) {
      return renderEditor(entry.id, position, entry)
    }

    const attachmentsCount = entry.attachments.length
    const lost = entry.serverStatus === 'unknown'
    const preview = entryPreview(entry, c)
    const canExpand = shouldOfferExpandedPreview(preview)
    const isExpanded = expandedIds.has(entry.id)

    return (
      <div
        className="queue-row mx-1.5 flex items-start gap-2 rounded-[6px] py-0.5 pr-1 pl-2 hover:bg-(--ui-row-hover-background)"
        data-slot="queue-row"
        key={entry.id}
      >
        <span aria-hidden className={FIFO_INDEX} data-slot="queue-row-index">
          {position}
        </span>
        <div className="min-w-0 flex-1 py-1">
          <p
            className={cn(
              'text-[0.73rem] leading-4 text-foreground/92',
              isExpanded ? 'max-h-40 overflow-y-auto whitespace-pre-wrap pr-1' : 'line-clamp-2 break-words'
            )}
          >
            {preview}
          </p>
          {(attachmentsCount > 0 || lost) && (
            <div className="mt-0.5 flex items-center gap-1.5 text-[0.64rem] text-muted-foreground/75">
              {lost && <span data-slot="queue-lost-note">{c.queueLostNote}</span>}
              {attachmentsCount > 0 && <span>{c.attachments(attachmentsCount)}</span>}
            </div>
          )}
        </div>
        <div
          className="queue-row-actions flex h-6 shrink-0 items-center gap-0.5"
          data-slot="queue-row-actions"
          data-visible={lost ? '' : undefined}
        >
          {canExpand && (
            <Tip label={isExpanded ? c.queueCollapse : c.queueExpand}>
              <Button
                aria-expanded={isExpanded}
                aria-label={isExpanded ? c.queueCollapse : c.queueExpand}
                className={cn(ACTION_BUTTON, NEUTRAL_HOVER)}
                onClick={() => toggleExpanded(entry.id)}
                size="icon-xs"
                type="button"
                variant="ghost"
              >
                <Codicon
                  className={cn('transition-transform', isExpanded && 'rotate-180')}
                  name="chevron-down"
                  size={iconSize.xs}
                />
              </Button>
            </Tip>
          )}
          {actionsFor(entry)}
        </div>
      </div>
    )
  }

  // A lost (`unknown`) turn pauses the FIFO until someone acknowledges it: its card and Discard
  // must be on screen without expanding the section, and the header names the pause (#134889 NF2).
  // A queue that only waits on the row being edited is not named paused: the editor says so itself.
  const lostEntries = entries.filter(entry => entry.serverStatus === 'unknown')
  const paused = parked || lostEntries.length > 0
  const first = entries[0]
  // Collapsed, one healthy entry: hint its text and offer its actions right on the header. With
  // several, hint only what runs next — per-item actions live on the expanded rows, unambiguous.
  const single = entries.length === 1 && !paused

  const collapsedHint =
    !first || lostEntries.length > 0 || (entries.length === 1 && parked)
      ? undefined
      : singleLine(entryPreview(first, c))

  // One keyed list: when the edited row is retired and its editor moves to the end, React moves
  // the same editor instead of mounting a new one (which would refocus it and reset its caret).
  const rows = entries.map(renderRow)

  if (detachedEdit && editingId !== null) {
    rows.push(renderEditor(editingId, null))
  }

  return (
    <StatusSection
      accessory={
        parked ? (
          <Tip label={c.queueResumeTip}>
            <Button
              className="text-muted-foreground/75 hover:text-foreground/90"
              onClick={onResume}
              size="micro"
              type="button"
              variant="text"
            >
              {c.queueResume}
            </Button>
          </Tip>
        ) : undefined
      }
      collapsedActions={single && first ? actionsFor(first) : undefined}
      collapsedHint={collapsedHint && (entries.length === 1 ? collapsedHint : c.queueNextPreview(collapsedHint))}
      // Editing happens in the row: opening an edit from the collapsed header (or with ArrowUp in
      // the composer) opens the section so the editor is on screen.
      forceOpen={editingId !== null}
      icon={<Codicon className="text-muted-foreground/70" name={paused ? 'debug-pause' : 'layers'} size="0.8rem" />}
      label={paused ? c.queuedPaused(entries.length) : c.queued(entries.length)}
      preview={lostEntries.length > 0 ? lostEntries.map(renderRow) : undefined}
    >
      {rows}
    </StatusSection>
  )
}

interface QueueInlineEditorProps {
  allowEmpty: boolean
  attachmentsNote?: string
  initialText: string
  onExit: (action: 'cancel' | 'save') => unknown
  onTextChange: (text: string) => void
  /** FIFO position, or null once the row has left the queue. */
  position: null | number
  /** The queue is waiting on this edit: saving sends it. */
  ready: boolean
}

/** A queued row being edited in place: its FIFO numeral, an auto-growing textarea and a footer
 *  with the key hint and Cancel / Save. The main composer is not involved. Rows are keyed by entry
 *  id, so the editor keeps its text, focus and caret when the row ahead of it is sent and it moves
 *  up the FIFO. */
function QueueInlineEditor({
  allowEmpty,
  attachmentsNote,
  initialText,
  onExit,
  onTextChange,
  position,
  ready
}: QueueInlineEditorProps) {
  const { t } = useI18n()
  const c = t.composer
  const [text, setText] = useState(initialText)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const canSave = allowEmpty || text.trim().length > 0

  // Open focused, caret at the end. Yield any queued main-composer focus retry first so a
  // mount/submit rAF from `focusComposerInput` cannot steal focus back off this textarea.
  useEffect(() => {
    const textarea = textareaRef.current

    if (textarea) {
      yieldComposerFocus(null)
      textarea.focus()
      textarea.setSelectionRange(textarea.value.length, textarea.value.length)
    }
  }, [])

  // Grow with the text up to the cap, then scroll inside.
  useLayoutEffect(() => {
    const textarea = textareaRef.current

    if (!textarea) {
      return
    }

    textarea.style.height = 'auto'
    textarea.style.height = `${Math.min(textarea.scrollHeight, EDITOR_MAX_HEIGHT_PX)}px`
    textarea.style.overflowY = textarea.scrollHeight > EDITOR_MAX_HEIGHT_PX ? 'auto' : 'hidden'
  }, [text])

  const exit = (action: 'cancel' | 'save') => {
    if (action === 'cancel' || canSave) {
      onExit(action)
    }
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    // Let an active IME composition consume both Escape (dismiss candidate list) and Enter
    // (commit preedit) without discarding or saving the row edit — and never let a composing
    // Escape bubble to a global handler that would halt the running turn.
    if (event.nativeEvent.isComposing || event.keyCode === 229) {
      if (event.key === 'Escape') {
        event.stopPropagation()
      }

      return
    }

    if (event.key === 'Escape') {
      // Cancels this edit only: the key never reaches a handler that would halt the running turn.
      event.preventDefault()
      event.stopPropagation()
      exit('cancel')

      return
    }

    // Enter saves; Shift+Enter is a newline.
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      event.stopPropagation()
      exit('save')
    }
  }

  const saveLabel = ready ? c.queueSaveAndSend : t.common.save

  return (
    <div
      className="queue-edit-card mx-1.5 my-0.5 flex items-start gap-2 rounded-[8px] border border-[color-mix(in_srgb,var(--portal-text-brand,var(--primary))_48%,transparent)] bg-[color-mix(in_srgb,var(--portal-surface-brand,var(--primary))_10%,transparent)] py-[3px] pr-2 pl-[7px]"
      data-ready={ready ? '' : undefined}
      data-slot="queue-edit"
    >
      <span aria-hidden className={FIFO_INDEX} data-slot="queue-row-index">
        {position}
      </span>
      <div className="min-w-0 flex-1">
        <textarea
          aria-label={c.queueEdit}
          className="block w-full resize-none border-0 bg-transparent py-1 text-[0.73rem] leading-4 text-foreground outline-none placeholder:text-muted-foreground/60"
          data-slot="queue-edit-input"
          onChange={event => {
            setText(event.target.value)
            onTextChange(event.target.value)
          }}
          onKeyDown={onKeyDown}
          ref={textareaRef}
          rows={1}
          style={{ maxHeight: EDITOR_MAX_HEIGHT_PX }}
          value={text}
        />
        {attachmentsNote && <div className="pb-1 text-[0.64rem] text-muted-foreground/75">{attachmentsNote}</div>}
        <div className="mt-1 border-t border-[color-mix(in_srgb,var(--portal-text-brand,var(--primary))_18%,transparent)]" />
        <div className="flex items-center justify-between gap-2 py-1">
          <span
            className={cn(
              'min-w-0 truncate text-[0.66rem] leading-4',
              ready ? 'text-[var(--portal-text-brand,var(--primary))]' : 'text-muted-foreground/80'
            )}
            data-slot="queue-edit-cue"
          >
            {ready ? c.queueEditPausedReady : c.queueEditHint}
          </span>
          {/* Plain buttons: the shared Button's shell-level variant styling would repaint the
              primary on hover, and these two carry their own fixed look in both shells. */}
          <div className="flex shrink-0 items-center gap-1">
            <button
              className="inline-flex h-6 items-center rounded-[6px] px-2 text-[0.68rem] text-foreground/80 transition-colors hover:bg-(--ui-row-hover-background) hover:text-foreground"
              onClick={() => exit('cancel')}
              type="button"
            >
              {t.common.cancel}
            </button>
            <button
              aria-label={saveLabel}
              className={cn(
                'inline-flex h-6 items-center gap-1 rounded-[6px] px-2 text-[0.68rem] font-medium transition-colors disabled:pointer-events-none disabled:opacity-40 [&_svg]:size-3',
                ready
                  ? 'bg-[var(--portal-surface-brand,var(--primary))] text-white hover:bg-[var(--portal-surface-brand-hover,var(--primary))]'
                  : 'bg-foreground text-background hover:bg-foreground/90'
              )}
              data-slot="queue-edit-save"
              disabled={!canSave}
              onClick={() => exit('save')}
              type="button"
            >
              {saveLabel}
              <CornerDownLeft aria-hidden />
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}

interface EntryActionsArgs {
  busy: boolean
  c: Translations['composer']
  canSteer: boolean
  editingId: null | string
  entry: QueuedPromptEntry
  lost: boolean
  onDelete: (id: string) => void
  onDiscardLost?: (id: string) => void
  onEdit: (entry: QueuedPromptEntry) => void
  onSendNow: (id: string) => void
  onSteerNow?: (id: string) => void
}

/** Per-row trailing actions: discard for a lost row, else Edit / Steer / Stop & send / Remove for a
 *  local one. A server row gets only the edit/steer its owner serves (plus Remove), never send-next:
 *  reordering it would break the owner's one FIFO. Every click stops at the button so the collapsed
 *  header never toggles underneath it. One row is edited at a time, so Edit is off elsewhere while
 *  an editor is open. */
function renderEntryActions({
  busy,
  c,
  canSteer,
  editingId,
  entry,
  lost,
  onDelete,
  onDiscardLost,
  onEdit,
  onSendNow,
  onSteerNow
}: EntryActionsArgs): ReactNode {
  const sendLabel = busy ? c.queueSendNext : c.queueSend

  const remove = (
    <Tip align="end" label={c.queueDelete}>
      <Button
        aria-label={c.queueDelete}
        className={cn(ACTION_BUTTON, REMOVE_HOVER)}
        data-slot="queue-remove"
        onClick={event => {
          stopClick(event)
          onDelete(entry.id)
        }}
        onKeyDown={stopKey}
        size="icon-xs"
        type="button"
        variant="ghost"
      >
        <X className="size-3.5" />
      </Button>
    </Tip>
  )

  if (lost && onDiscardLost) {
    return (
      <>
        <Tip label={c.queueLostDiscardTip}>
          <Button
            aria-label={c.queueLostDiscard}
            className="h-5 rounded-md px-1.5 text-[0.66rem]"
            data-slot="queue-lost-discard"
            onClick={event => {
              stopClick(event)
              onDiscardLost(entry.id)
            }}
            onKeyDown={stopKey}
            size="micro"
            type="button"
            variant="text"
          >
            {c.queueLostDiscard}
          </Button>
        </Tip>
        {remove}
      </>
    )
  }

  return (
    <>
      {(!entry.serverStatus || entry.serverControls?.includes('replace')) && (
        <Tip label={c.queueEdit}>
          <Button
            aria-label={c.queueEdit}
            className={cn(ACTION_BUTTON, NEUTRAL_HOVER)}
            disabled={editingId !== null}
            onClick={event => {
              stopClick(event)
              onEdit(entry)
            }}
            onKeyDown={stopKey}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Pencil className="size-3.5" />
          </Button>
        </Tip>
      )}
      {canSteer && (
        <Tip label={c.queueSteer}>
          <Button
            aria-label={c.queueSteer}
            className={cn(ACTION_BUTTON, NEUTRAL_HOVER)}
            onClick={event => {
              stopClick(event)
              onSteerNow?.(entry.id)
            }}
            onKeyDown={stopKey}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Codicon name="debug-step-over" size="0.875rem" />
          </Button>
        </Tip>
      )}
      {!entry.serverStatus && (
        <Tip label={sendLabel}>
          <Button
            aria-label={sendLabel}
            className={cn(ACTION_BUTTON, SEND_HOVER)}
            onClick={event => {
              stopClick(event)
              onSendNow(entry.id)
            }}
            onKeyDown={stopKey}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            {busy ? <StopAndSend className="size-3.5" /> : <ArrowUp className="size-3.5" />}
          </Button>
        </Tip>
      )}
      {remove}
    </>
  )
}
