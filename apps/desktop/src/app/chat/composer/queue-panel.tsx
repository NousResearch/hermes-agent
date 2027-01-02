import { useState } from 'react'

import { StatusRow } from '@/components/chat/status-row'
import { StatusSection } from '@/components/chat/status-section'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { type Translations, useI18n } from '@/i18n'
import { CornerDownLeft, iconSize, Pencil, SteeringWheel } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { isSteerableEntry, MAX_AUTO_DRAIN_ATTEMPTS, type QueuedPromptEntry } from '@/store/composer-queue'
import { sentCardAttachments } from '@/store/pending-submissions'

import { QueuedThumbs } from './queue-thumbs'

interface QueuePanelProps {
  busy: boolean
  editingId: null | string
  entries: QueuedPromptEntry[]
  onDelete: (id: string) => void
  /** Acknowledge a turn the gateway lost across a restart (`unknown` row) so
   *  the queued turns behind it flow again. Absent on non-canonical hosts. */
  onDiscardLost?: (id: string) => void
  onEdit: (entry: QueuedPromptEntry) => void
  /** The chat's machine has no connection: entries this app holds wait for it. */
  offline?: boolean
  /** Lift a park (explicit Stop/Esc halt) and let the queue flow again. */
  onResume: () => void
  onSendNow: (id: string) => void
  /** Deliver an entry as a mid-turn redirect (no interrupt). Absent when the
   *  host has no steer path — the affordance hides rather than dead-clicks. */
  onSteerNow?: (id: string) => void
  /** True after an explicit halt: entries wait until resumed / sent / edited. */
  parked: boolean
  /** The chat this queue belongs to: a sent picture is read from that chat's machine. */
  sessionKey?: string
}

const entryPreview = (entry: QueuedPromptEntry, attachmentsCount: number, c: Translations['composer']) =>
  entry.displayKind === 'hidden'
    ? c.hiddenQueued
    : (entry.displayText ?? entry.text).trim() || (attachmentsCount > 0 ? c.attachmentOnly : c.emptyTurn)

/** The files a card shows: its own, still on this computer, or the ones already sent to the chat's machine. */
const cardFiles = (entry: QueuedPromptEntry, sessionKey?: string) =>
  entry.attachments.length > 0
    ? { attachments: entry.attachments }
    : { attachments: sentCardAttachments(entry), sentTo: sessionKey }

/** A preview long enough (or multiline enough) that two lines may still hide
 *  part of it — the entry gets an in-place expand/collapse toggle (#45664). */
const shouldOfferExpandedPreview = (preview: string) => preview.length > 140 || preview.includes('\n')

/** Why a message this app holds will not go by itself. */
const heldReason = (entry: QueuedPromptEntry, offline: boolean, c: Translations['composer']): null | string => {
  if (entry.undelivered === 'not_sent') {
    return c.queueNotSentNote
  }

  if (entry.deliveryUnknown) {
    return c.queueUnconfirmedNote
  }

  return !offline && (entry.drainFailures ?? 0) >= MAX_AUTO_DRAIN_ATTEMPTS ? c.queueNotSentNote : null
}

interface RowNotesProps {
  entry: QueuedPromptEntry
  files: ReturnType<typeof cardFiles>
  isEditing: boolean
  note: null | string
}

function RowNotes({ entry, files, isEditing, note }: RowNotesProps) {
  const c = useI18n().t.composer
  const lost = entry.serverStatus === 'unknown'
  const count = files.attachments.length

  if (!(entry.automatic || count > 0 || isEditing || lost || note)) {
    return null
  }

  return (
    <div className="mt-0.5 flex items-center gap-1.5 text-[0.64rem] text-muted-foreground/75">
      {entry.automatic && <span>{c.queueAutomaticNote}</span>}
      {lost && <span data-slot="queue-lost-note">{c.queueLostNote}</span>}
      {note && <span data-slot="queue-held-note">{note}</span>}
      <QueuedThumbs {...files} />
      {count > 0 && <span>{c.attachments(count)}</span>}
      {isEditing && (
        <span className="text-[color-mix(in_srgb,var(--dt-composer-ring)_78%,var(--muted-foreground))]">
          {c.editingInComposer}
        </span>
      )}
    </div>
  )
}

export function QueuePanel({
  busy,
  editingId,
  entries,
  offline = false,
  onDelete,
  onDiscardLost,
  onEdit,
  onResume,
  onSendNow,
  onSteerNow,
  parked,
  sessionKey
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

  if (entries.length === 0) {
    return null
  }

  const renderRow = (entry: QueuedPromptEntry) => {
    const isEditing = editingId === entry.id
    const files = cardFiles(entry, sessionKey)
    const [icon, tone] = entry.automatic ? ['robot', 'text-muted-foreground/75'] : ['comment', 'text-foreground/92']

    // Steer only surfaces where it can actually deliver: a live turn to
    // redirect and an entry the redirect can carry (text-only, no slash).
    // A server row can be steered only when its owner serves the verb for it.
    const canSteer =
      busy &&
      Boolean(onSteerNow) &&
      (entry.serverStatus ? Boolean(entry.serverControls?.includes('steer')) : isSteerableEntry(entry))

    // The owner died mid-turn and recovered this row as `unknown`: the
    // FIFO behind it is paused until someone acknowledges the loss.
    const lost = entry.serverStatus === 'unknown'

    const heldNote = heldReason(entry, offline, c)
    const preview = entryPreview(entry, files.attachments.length, c)
    const canExpand = shouldOfferExpandedPreview(preview)
    const isExpanded = expandedIds.has(entry.id)

    return (
      <StatusRow
        className={cn(
          isEditing &&
            'ring-1 ring-inset ring-[color-mix(in_srgb,var(--dt-composer-ring)_40%,transparent)] bg-accent/25'
        )}
        dismiss={{ label: c.queueDelete, onDismiss: () => onDelete(entry.id) }}
        key={entry.id}
        leading={<Codicon className="text-muted-foreground/70" name={icon} size="0.8rem" />}
        trailing={
          <>
            {canExpand && (
              <Tip label={isExpanded ? c.queueCollapse : c.queueExpand}>
                <Button
                  aria-expanded={isExpanded}
                  aria-label={isExpanded ? c.queueCollapse : c.queueExpand}
                  className="size-5 rounded-md"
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
            {renderEntryActions({
              busy,
              c,
              editingId,
              entry,
              isEditing,
              lost,
              onDiscardLost,
              onEdit,
              onSendNow,
              onSteerNow,
              canSteer
            })}
          </>
        }
        trailingVisible={isEditing || lost || heldNote !== null}
      >
        <div className="min-w-0 flex-1">
          <p
            className={cn(
              'text-[0.73rem] leading-4',
              tone,
              isExpanded ? 'max-h-40 overflow-y-auto whitespace-pre-wrap pr-1' : 'line-clamp-2 break-words'
            )}
          >
            {preview}
          </p>
          <RowNotes entry={entry} files={files} isEditing={isEditing} note={heldNote} />
        </div>
      </StatusRow>
    )
  }

  // A lost (`unknown`) turn pauses the FIFO until someone acknowledges it: its card and Discard
  // must be on screen without expanding the section, and the header names the pause (#134889 NF2).
  const lostEntries = entries.filter(entry => entry.serverStatus === 'unknown')
  // So must a message that will not go by itself.
  const heldEntries = entries.filter(entry => entry.serverStatus === 'unknown' || entry.deliveryUnknown)
  const paused = parked || lostEntries.length > 0
  const automaticCount = entries.filter(entry => entry.automatic).length
  // Rows the gateway holds run there without this app; only the ones held here wait for the connection.
  const waiting = offline && entries.some(entry => !entry.serverStatus && !entry.deliveryUnknown)

  const label = paused
    ? c.queuedPaused(entries.length)
    : waiting
      ? c.queuedOffline(entries.length)
      : entries.every(entry => entry.undelivered === 'not_sent')
        ? c.queueNotDelivered
        : c.queued(entries.length)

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
      icon={<Codicon className="text-muted-foreground/70" name={paused ? 'debug-pause' : 'layers'} size="0.8rem" />}
      label={automaticCount > 0 ? `${label} · ${c.queuedAutomatic(automaticCount)}` : label}
      preview={heldEntries.length > 0 ? heldEntries.map(renderRow) : undefined}
    >
      {entries.map(renderRow)}
    </StatusSection>
  )
}

interface EntryActionsArgs {
  busy: boolean
  c: Translations['composer']
  canSteer: boolean
  editingId: null | string
  entry: QueuedPromptEntry
  isEditing: boolean
  lost: boolean
  onDiscardLost?: (id: string) => void
  onEdit: (entry: QueuedPromptEntry) => void
  onSendNow: (id: string) => void
  onSteerNow?: (id: string) => void
}

/** Per-row trailing actions: discard for a lost row, else edit/steer/send for a local one. A
 *  server row gets only the verbs its owner serves for it: the owner orders its own FIFO. */
function renderEntryActions({
  busy,
  c,
  canSteer,
  editingId,
  entry,
  isEditing,
  lost,
  onDiscardLost,
  onEdit,
  onSendNow,
  onSteerNow
}: EntryActionsArgs) {
  const sendLabel = busy && !entry.undelivered ? c.queueSendNext : c.queueSend

  return lost && onDiscardLost ? (
    <Tip label={c.queueLostDiscardTip}>
      <Button
        aria-label={c.queueLostDiscard}
        className="h-5 rounded-md px-1.5 text-[0.66rem]"
        data-slot="queue-lost-discard"
        onClick={() => onDiscardLost(entry.id)}
        size="micro"
        type="button"
        variant="text"
      >
        {c.queueLostDiscard}
      </Button>
    </Tip>
  ) : (
    <>
      {(!entry.serverStatus || entry.serverControls?.includes('replace')) && (
        <Tip label={c.queueEdit}>
          <Button
            aria-label={c.queueEdit}
            className="size-5 rounded-md"
            disabled={Boolean(editingId) && !isEditing}
            onClick={() => onEdit(entry)}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Pencil className={iconSize.xs} />
          </Button>
        </Tip>
      )}
      {canSteer && (
        <Tip label={c.queueSteer}>
          <Button
            aria-label={c.queueSteer}
            className="size-5 rounded-md"
            disabled={isEditing}
            onClick={() => onSteerNow?.(entry.id)}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <SteeringWheel className={iconSize.xs} />
          </Button>
        </Tip>
      )}
      {(!entry.serverStatus || entry.serverControls?.includes('send_next')) && (
        <Tip label={sendLabel}>
          <Button
            aria-label={sendLabel}
            className={entry.undelivered ? 'h-5 rounded-md px-1.5 text-[0.66rem]' : 'size-5 rounded-md'}
            disabled={isEditing}
            onClick={() => onSendNow(entry.id)}
            size={entry.undelivered ? 'micro' : 'icon-xs'}
            type="button"
            variant={entry.undelivered ? 'text' : 'ghost'}
          >
            {entry.undelivered ? c.queueSend : <CornerDownLeft className={iconSize.xs} />}
          </Button>
        </Tip>
      )}
    </>
  )
}
