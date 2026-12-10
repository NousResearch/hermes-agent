import { randomUuid } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useEffect, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { isSlashCommandText } from '@/lib/chat-runtime'
import { slashWithAttachmentsRefusal } from '@/lib/desktop-slash-commands'
import { triggerHaptic } from '@/lib/haptics'
import { useSessionSlice, useStoreSelector } from '@/lib/use-session-slice'
import { type ComposerAttachment, freezeComposerTransportPayload, isFreshDraftScope } from '@/store/composer'
import { resetBrowseState } from '@/store/composer-input-history'
import {
  $parkedQueueSessions,
  $queuedPromptEditHolds,
  $queuedPromptsBySession,
  acquireQueuedPromptEditHold,
  clearQueuedEntrySubmitting,
  clearQueuedPromptDrainFailures,
  drainableQueueHead,
  enqueueQueuedPrompt,
  getQueuedPrompts,
  isSteerableEntry,
  markQueuedEntrySubmitting,
  MAX_AUTO_DRAIN_ATTEMPTS,
  migrateQueuedPrompts,
  promoteQueuedPrompt,
  queuedPromptEditHeld,
  type QueuedPromptEntry,
  queuedSubmissionId,
  releaseQueuedPromptEditHold,
  removeQueuedPrompt,
  removeSentQueuedPrompt,
  resolveQueuedPromptTransport,
  serverOwnsComposerQueue,
  shouldAutoDrain,
  unparkQueuedPrompts,
  updateQueuedPrompt,
  withQueueDrainClaim
} from '@/store/composer-queue'
import { activeGateway } from '@/store/gateway'
import { notify } from '@/store/notifications'
import { isReplyPaused, useReplyPaused } from '@/store/paused-replies'
import { $sessionsLoading } from '@/store/session'

import { cloneAttachments, type QueueEditState } from '../composer-utils'
import { replaceQueuedPrompt } from '../discard-lost-prompt'
import { useComposerScope } from '../scope'
import type { ChatBarProps } from '../types'

/** Freeze terminal chips for queue persistence. Persists the chip/display
 *  form; fenced selection CONTENTS stay in the runtime map. Returns null when
 *  a chip has no selection payload (caller should abort without mutating the queue). */
export function freezeQueuedDraftText(
  text: string,
  copy: {
    terminalSelectionMissingTitle: string
    terminalSelectionMissingBody: string
  }
): null | { text: string; displayText?: string; frozenTransport?: string } {
  const trimmed = text.trim()

  if (!trimmed) {
    return { text }
  }

  const frozen = freezeComposerTransportPayload(trimmed)

  if (frozen.missingLabels.length > 0) {
    notify({
      kind: 'warning',
      title: copy.terminalSelectionMissingTitle,
      message: copy.terminalSelectionMissingBody
    })

    return null
  }

  const hasTerminalTransport = frozen.displayText !== frozen.transportText

  return {
    // Persist chips (or ordinary text). Never persist fenced selection contents.
    text: frozen.displayText,
    ...(hasTerminalTransport ? { displayText: frozen.displayText, frozenTransport: frozen.transportText } : {})
  }
}

// A new chat's queue (its fresh draft key: no session yet) drains as the chat's first message, which
// creates the session; a stored chat's queue drains into that chat.
const queueDrainTarget = (queueKey: string, runtimeSessionId: null | string) =>
  isFreshDraftScope(queueKey) ? {} : { sessionId: runtimeSessionId, storedSessionId: queueKey }

interface UseComposerQueueArgs {
  activeQueueSessionKey: string | null
  attachments: ComposerAttachment[]
  /** The profile's backend is starting, stopping or restarting (store/backend-transition.ts): the queue holds until it is done. */
  backendSwitching?: boolean
  busy: boolean
  clearDraft: () => void
  draftRef: RefObject<string>
  focusInput: () => void
  loadIntoComposer: (text: string, attachments: ComposerAttachment[]) => void
  onCancel: ChatBarProps['onCancel']
  onSteer: ChatBarProps['onSteer']
  onSubmit: ChatBarProps['onSubmit']
  queueEditRef: RefObject<QueueEditState | null>
  queueSessionKey: ChatBarProps['queueSessionKey']
  /** Ask the owner to replace a server-queued admission with edited text (default: through the
   *  active gateway, routed to the session's owner). */
  replaceServerQueued?: (admissionId: string, text: string, submissionId: string) => Promise<unknown>
  sessionId: string | null | undefined
}

/** A queued-row edit that could not be saved, followed by what the composer already holds (when it differs). */
const withPreEditDraft = (text: string, draft: string) => (draft.trim() && draft !== text ? `${text}\n\n${draft}` : text)

/** The owner answered with a named refusal: nothing was replaced. Anything else (a lost reply, a
 *  dropped connection) leaves the outcome unknown. */
const isOwnerRefusal = (error: unknown) => typeof (error as { data?: { reason?: unknown } } | null)?.data?.reason === 'string'

/**
 * The composer's queue engine — everything about queued turns: the per-session
 * queue store binding, inline queued-row editing (begin/exit), the shared drain
 * lock + send-then-remove sequence, manual send-now, and the edge-independent
 * auto-drain with bounded retries. A queued-row edit lives in the row's own
 * textarea: the composer draft is written only when a server row's edit can no
 * longer be saved, so the typed words are never dropped.
 */
export function useComposerQueue({
  activeQueueSessionKey,
  attachments,
  backendSwitching = false,
  busy,
  clearDraft,
  draftRef,
  focusInput,
  loadIntoComposer,
  onCancel,
  onSteer,
  onSubmit,
  queueEditRef,
  queueSessionKey,
  sessionId,
  replaceServerQueued = (admissionId, text, submissionId) => {
    const gateway = activeGateway()

    return gateway
      ? replaceQueuedPrompt(
          sessionId,
          activeQueueSessionKey ?? admissionId,
          admissionId,
          text,
          submissionId,
          gateway.request.bind(gateway)
        )
      : Promise.reject(new Error('Gateway unavailable'))
  }
}: UseComposerQueueArgs) {
  const { t } = useI18n()
  const scope = useComposerScope()

  // Per-session slice (edge): re-renders only when THIS session's queue changes,
  // not on cross-session queue churn (the plain atom's map ref changes on every
  // write; the keyed array does not).
  const queuedPrompts = useSessionSlice($queuedPromptsBySession, activeQueueSessionKey)

  // Parked = the user explicitly halted this session (Stop/Esc) while prompts
  // were queued. The map is tiny (only halted sessions) so a plain subscribe
  // is fine; the auto-drain effect below reads it as a gate.
  const parkedSessions = useStore($parkedQueueSessions)
  const queueParked = Boolean(activeQueueSessionKey && parkedSessions[activeQueueSessionKey])
  const sessionsLoading = useStore($sessionsLoading)
  const replyPaused = useReplyPaused(activeQueueSessionKey, sessionId)

  // Whether this queue's FIFO head is held for an edit, by any composer or window
  // (store/composer-queue-edit-holds.ts). One boolean about one row, so the auto-drain wakes when
  // that hold is released and is left alone by holds on other rows and other chats.
  const firstLocalEntryId = queuedPrompts.find(entry => !entry.serverStatus)?.id ?? null

  const headEditHeld = useStoreSelector(
    $queuedPromptEditHolds,
    holds => firstLocalEntryId !== null && holds[firstLocalEntryId] !== undefined
  )

  const [queueEdit, setQueueEdit] = useState<QueueEditState | null>(null)
  queueEditRef.current = queueEdit

  // This composer's identity as an editor, and the local row it holds for its open edit. The hold
  // is shared: the other composers on this chat, the background drain and other windows all honor
  // it, so none of them sends the row out from under the editor.
  const editOwnerIdRef = useRef('')
  editOwnerIdRef.current ||= randomUuid()
  // The entry id it holds. The hold follows the row, so a re-key of the queue does not disturb it.
  const editHoldRef = useRef<null | string>(null)

  const releaseEditHold = useCallback(() => {
    const held = editHoldRef.current

    if (held !== null) {
      editHoldRef.current = null
      releaseQueuedPromptEditHold(held, editOwnerIdRef.current)
    }
  }, [])

  // Another window took the same row in the same instant and its write landed last: the row is
  // its to edit, and this composer's editor closes (see the cleanup effect below).
  const editHoldLost = useStoreSelector($queuedPromptEditHolds, holds => {
    const held = editHoldRef.current

    return held !== null && holds[held] !== editOwnerIdRef.current
  })

  // Every way an edit ends (save, cancel, its row removed, the chat switched) goes through here,
  // so the hold is released exactly when the editor closes.
  const setQueueEditSnapshot = useCallback(
    (next: QueueEditState | null) => {
      const held = editHoldRef.current

      if (held !== null && held !== next?.entryId) {
        releaseEditHold()
      }

      queueEditRef.current = next
      setQueueEdit(next)
    },
    [queueEditRef, releaseEditHold]
  )

  // A composer that goes away takes its editor with it.
  useEffect(() => releaseEditHold, [releaseEditHold])

  const editingQueuedPrompt = queueEdit ? (queuedPrompts.find(entry => entry.id === queueEdit.entryId) ?? null) : null
  // What the inline editor holds right now. The row's textarea owns the text and reports every
  // change here, so typing never re-renders the composer.
  const queueEditTextRef = useRef('')

  const setQueuedEditText = useCallback((text: string) => {
    queueEditTextRef.current = text
  }, [])

  const getQueuedEditText = useCallback(() => queueEditTextRef.current, [])
  const attachmentsRef = useRef(attachments)
  attachmentsRef.current = attachments
  // A server row's edit: its id while editing, and while the owner answers its save. Presentation
  // only: the owner's FIFO keeps running (it may claim the row mid-edit), so the inline editor keeps
  // the edited text until the owner accepts the replacement.
  const serverEditRef = useRef<string | null>(null)
  // The one save the owner is answering: the exact edit it was made in, its own token and the
  // composer text at Save. Its answer settles only that save and never overwrites newer text.
  const serverSaveRef = useRef<{ edit: QueueEditState; text: string; token: symbol } | null>(null)
  // A save whose answer was lost: the owner may have committed it. Until a known outcome the edit
  // stays open and a Save of the same text retries under this identity (the owner replays it).
  const unconfirmedRef = useRef<{ admissionId: string; edited: string; submissionId: string } | null>(null)

  const closeQueueEdit = () => {
    serverEditRef.current = null
    unconfirmedRef.current = null
    setQueueEditSnapshot(null)
  }

  // Edited words that could not go back into the queue move to the composer draft, ahead of
  // whatever is already typed there (which is never overwritten).
  const keepEditedTextInComposer = (text: string) => {
    if (text.trim()) {
      loadIntoComposer(withPreEditDraft(text, draftRef.current), attachmentsRef.current)
    }
  }

  // The owner refused the replacement or started the row: nothing typed is lost. The edit closes
  // and its text becomes an unsent composer draft, with the reason.
  const keepServerEditAsDraft = (text: string) => {
    serverEditRef.current = null
    unconfirmedRef.current = null
    setQueueEditSnapshot(null)
    keepEditedTextInComposer(text)
    notify({
      kind: 'warning',
      title: t.promptNotices.sessionCommands.queueEditKeptTitle,
      message: t.promptNotices.sessionCommands.queueEditKept
    })
  }

  const currentQueueKeyRef = useRef(activeQueueSessionKey)
  currentQueueKeyRef.current = activeQueueSessionKey
  const prevQueueKeyRef = useRef(activeQueueSessionKey)
  const drainingQueueRef = useRef(false)
  const drainFailuresRef = useRef(new Map<string, number>())
  const [drainRetryTick, setDrainRetryTick] = useState(0)

  // Open a queued row for inline editing. One edit at a time; the main composer is not involved.
  const beginQueuedEdit = (entry: QueuedPromptEntry) => {
    // A server row is editable only when its owner serves `replace` for it.
    if (!activeQueueSessionKey || queueEdit || (entry.serverStatus && !entry.serverControls?.includes('replace'))) {
      return
    }

    // The row may have been sent (or removed) since the panel that offered it was drawn.
    if (!getQueuedPrompts(activeQueueSessionKey).some(queued => queued.id === entry.id)) {
      return
    }

    // A local row is held for this edit before the editor opens, so no drain can send it in
    // between. Another editor (a second composer, another window) already on the row keeps it,
    // and a row a drain is sending right now is not opened: its editor would close on acceptance.
    // A server row is not held here: its owner runs its own FIFO.
    if (!entry.serverStatus) {
      if (!acquireQueuedPromptEditHold(entry.id, editOwnerIdRef.current)) {
        return
      }

      editHoldRef.current = entry.id
    }

    serverEditRef.current = entry.serverStatus ? entry.id : null
    // Edit what the panel SHOWS. A queued `/skill` entry's text is the
    // expanded skill body — never put that in the editor.
    queueEditTextRef.current = entry.displayText ?? entry.text
    setQueueEditSnapshot({ entryId: entry.id, sessionKey: activeQueueSessionKey })
    triggerHaptic('selection')
  }

  const exitQueuedEdit = (action: 'cancel' | 'save'): boolean => {
    if (!queueEdit) {
      return false
    }

    if (action === 'save') {
      const text = queueEditTextRef.current
      // The inline editor changes the words only: the entry keeps its own attachments.
      const kept = editingQueuedPrompt?.attachments ?? []

      if (!text.trim() && kept.length === 0) {
        return false
      }

      // Editing a queued entry into a slash-command + attachment combo would
      // produce an undrainable entry (submitText rejects it on every attempt).
      // Refuse the save so the queue can never hold an entry that livelocks.
      if (isSlashCommandText(text) && kept.length) {
        notify({
          kind: 'warning',
          title: t.desktop.slashCommandIgnoredTitle,
          message: slashWithAttachmentsRefusal(text, t.desktop)
        })

        return false
      }

      const frozen = text.trim() ? freezeQueuedDraftText(text, t.composer) : { text }

      if (!frozen) {
        return false
      }

      // A server row's edit (its row may be gone while an unconfirmed save of it is retried).
      if (serverEditRef.current === queueEdit.entryId) {
        // The owner replaces the admission and its pending fanout repaints the card. Text only,
        // like the row it replaces: the owner serves `replace` only for text-only rows.
        if (!text.trim()) {
          return false
        }

        const edited = frozen.frozenTransport ?? frozen.text
        const entryId = queueEdit.entryId

        if (serverSaveRef.current?.edit === queueEdit) {
          return true // its save is already with the owner
        }

        if (edited !== editingQueuedPrompt?.text) {
          // The edit stays open until the owner answers: an accepted replacement closes it; a
          // refusal keeps the edited text as a composer draft; an unknown outcome keeps it open.
          const save = { edit: queueEdit, text, token: Symbol('queued-edit-save') }
          const retained = unconfirmedRef.current

          const submissionId =
            retained?.admissionId === entryId && retained.edited === edited ? retained.submissionId : randomUuid()

          serverSaveRef.current = save

          const settle = (outcome: 'accepted' | 'refused' | 'unconfirmed') => {
            if (serverSaveRef.current?.token !== save.token) {
              return
            }

            serverSaveRef.current = null
            // Cancelled, or cancelled and reopened: that later edit is not this save's to settle.
            const open = queueEditRef.current === save.edit
            // A known outcome spends the identity; an unknown one keeps it for the open edit's retry.
            unconfirmedRef.current = outcome === 'unconfirmed' && open ? { admissionId: entryId, edited, submissionId } : null

            if (!open) {
              return
            }

            if (outcome === 'unconfirmed') {
              notify({
                kind: 'warning',
                title: t.promptNotices.sessionCommands.queueEditUnconfirmedTitle,
                message: t.promptNotices.sessionCommands.queueEditUnconfirmed
              })

              return
            }

            // What the inline editor holds now, typed after Save included.
            const current = queueEditTextRef.current

            if (outcome === 'refused') {
              keepServerEditAsDraft(current)

              return
            }

            serverEditRef.current = null
            setQueueEditSnapshot(null)

            // Words typed after Save are not in the accepted replacement: keep them as a draft.
            if (current !== save.text) {
              keepEditedTextInComposer(current)
            }

            focusInput()
          }

          replaceServerQueued(entryId, edited, submissionId).then(
            () => settle('accepted'),
            error => settle(isOwnerRefusal(error) ? 'refused' : 'unconfirmed')
          )
          triggerHaptic('success')

          return true
        }

        triggerHaptic('success')
      } else {
        const saved = updateQueuedPrompt(queueEdit.sessionKey, queueEdit.entryId, {
          text: frozen.text,
          displayText: frozen.displayText ?? null,
          frozenTransport: frozen.frozenTransport ?? null
        })

        // A saved edit is fresh intent: a head held for this edit (or stuck on its retry budget)
        // gets a clean attempt from the auto-drain that closing the edit re-arms.
        drainFailuresRef.current.delete(queueEdit.entryId)
        clearQueuedPromptDrainFailures(queueEdit.sessionKey, queueEdit.entryId)
        triggerHaptic(saved ? 'success' : 'selection')
      }
    } else {
      triggerHaptic('cancel')
    }

    // Closing the edit releases the FIFO head it may have been holding: the auto-drain effect
    // keys on the edited id, so an idle queue sends the saved (or, on cancel, original) head now.
    serverEditRef.current = null
    unconfirmedRef.current = null
    setQueueEditSnapshot(null)
    focusInput()

    return true
  }

  // `submissionId` names the restored send this draft retries: the admission (or the local entry that
  // drains under its id) keeps it, so the owner never runs the interrupted original a second time.
  // `prompt` queues other words than the draft's with its attachments (a typed `/queue <prompt>`).
  const queueCurrentDraft = useCallback((submissionId?: string, prompt?: string) => {
    const draft = draftRef.current
    const text = prompt ?? draft

    if (!activeQueueSessionKey || (!text.trim() && attachments.length === 0)) {
      return false
    }

    // Slash commands cannot ride alongside attachments — the drain path would
    // reject the entry on every attempt (submitText warns + returns false) and
    // the queue would livelock. Refuse to enqueue it in the first place.
    if (isSlashCommandText(text) && attachments.length) {
      notify({
        kind: 'warning',
        title: t.desktop.slashCommandIgnoredTitle,
        message: slashWithAttachmentsRefusal(text, t.desktop)
      })

      return false
    }

    // Freeze `@terminal:` chips at enqueue. Persist the chip form; keep the
    // fenced selection in the runtime map so drain never re-resolves the live
    // label map and localStorage never stores terminal CONTENTS (#77078).
    const frozen = text.trim() ? freezeQueuedDraftText(text, t.composer) : { text }

    if (!frozen) {
      return false
    }

    // Canonical (gateway-owned) sessions admit busy input straight into the
    // durable gateway FIFO; the row comes back as a server-owned queue entry.
    // `fromQueue` submits skip the transport freeze, so send the frozen text.
    // Not while the reply is paused for its continuation (store/paused-replies.ts):
    // admitted now, the send would be drawn in the thread as the next turn's
    // prompt between the paused reply and its continuation, and would run ahead
    // of a continuation not yet admitted. The local queue holds it until the
    // continuation has completed.
    if (!replyPaused && serverOwnsComposerQueue(sessionId ?? activeQueueSessionKey)) {
      return Promise.resolve(
        onSubmit(frozen.frozenTransport ?? frozen.text, {
          attachments: cloneAttachments(attachments),
          ...(frozen.displayText ? { displayText: frozen.displayText } : {}),
          fromQueue: true,
          sessionId: sessionId ?? null,
          storedSessionId: activeQueueSessionKey,
          ...(submissionId ? { submission_id: submissionId } : {})
        })
      )
        .then(accepted => {
          if (accepted !== true) {
            return false
          }

          if (currentQueueKeyRef.current === activeQueueSessionKey && draftRef.current === draft) {
            clearDraft()
            scope.attachments.removeOccurrences(attachments)
          }

          return true
        })
        .catch(() => false)
    }

    if (
      !enqueueQueuedPrompt(activeQueueSessionKey, {
        ...(submissionId ? { id: submissionId } : {}),
        text: frozen.text,
        attachments,
        ...(frozen.displayText ? { displayText: frozen.displayText } : {}),
        ...(frozen.frozenTransport ? { frozenTransport: frozen.frozenTransport } : {})
      })
    ) {
      return false
    }

    clearDraft()
    // Queue entry retains blob: previews; revoke when the entry is discarded
    // or drained into a submit that takes ownership (see composer-queue).
    scope.attachments.clear({ retainPreviewUrls: true })
    triggerHaptic('selection')

    return true
  }, [activeQueueSessionKey, attachments, clearDraft, draftRef, scope.attachments, onSubmit, replyPaused, sessionId, t.composer, t.desktop])

  // All queue drain paths share one lock + send-then-remove sequence.
  // `pickEntry` lets each caller choose the head or an entry by id, from the
  // queue as it stands inside the cross-window claim. Resolves null when there
  // is nothing to send: another window already sent the picked entry.
  const runDrain = useCallback(
    async (pickEntry: (entries: QueuedPromptEntry[]) => QueuedPromptEntry | undefined): Promise<boolean | null> => {
      // Held while the profile's backend is away on purpose: sent now, it would land on a backend going away.
      if (backendSwitching || drainingQueueRef.current || !activeQueueSessionKey) {
        return false
      }

      const drainQueueSessionKey = activeQueueSessionKey
      const drainRuntimeSessionId = sessionId ?? null

      drainingQueueRef.current = true

      try {
        return await withQueueDrainClaim(drainQueueSessionKey, async queue => {
          // Server-owned rows already sit in the gateway FIFO; never re-send them.
          const entry = pickEntry(queue.filter(candidate => !candidate.serverStatus))

          if (!entry) {
            return null
          }

          const resolved = resolveQueuedPromptTransport(entry)

          if (!resolved.ok) {
            notify({
              kind: 'warning',
              title: t.composer.terminalSelectionMissingTitle,
              message: t.composer.queuedTerminalSelectionExpiredBody
            })
            drainFailuresRef.current.set(entry.id, MAX_AUTO_DRAIN_ATTEMPTS)

            return false
          }

          // From here until the send settles the row is being sent: no editor may open on it (it
          // would close, and lose its text, the moment the send is accepted). A row an editor took
          // first is not sent: that is nothing to send, not a failed send.
          if (!markQueuedEntrySubmitting(entry.id)) {
            return null
          }

          try {
            const accepted = await Promise.resolve(
              onSubmit(resolved.transportText, {
                attachments: entry.attachments,
                ...(resolved.displayText ? { displayText: resolved.displayText } : {}),
                ...(entry.displayKind ? { displayKind: entry.displayKind } : {}),
                fromQueue: true,
                submission_id: queuedSubmissionId(entry),
                ...queueDrainTarget(drainQueueSessionKey, drainRuntimeSessionId)
              })
            )

            if (accepted !== true) {
              return false
            }

            drainFailuresRef.current.delete(entry.id)
            // Submit now owns the blob: previews (optimistic bubble); do not revoke.
            removeSentQueuedPrompt(drainQueueSessionKey, entry.id, { retainPreviewUrls: true })
            resetBrowseState(drainRuntimeSessionId)
            // A successful drain means the queue is flowing again — lift any park
            // so the remaining entries follow. Manual drains (Enter on an empty
            // composer, the per-row send arrow) are exactly the resume gestures a
            // parked queue waits for; the auto path only reaches here unparked.
            unparkQueuedPrompts(drainQueueSessionKey)

            return true
          } finally {
            // After an accepted entry has left the queue, so there is no gap to open an editor in.
            clearQueuedEntrySubmitting(entry.id)
          }
        })
      } finally {
        drainingQueueRef.current = false
      }
    },
    [activeQueueSessionKey, backendSwitching, onSubmit, sessionId, t.composer]
  )

  const pickDrainHead = useCallback(
    (entries: QueuedPromptEntry[]) => {
      // FIFO order is the contract: a head open for inline editing holds the whole queue. It is
      // never sent half-typed, and nothing behind it is sent ahead of it. The editor may be this
      // composer's, a second composer's on the same chat, or another window's: the shared hold is
      // read fresh here, inside the drain claim.
      const head = drainableQueueHead(entries)

      return head && head.id !== queueEditRef.current?.entryId ? head : undefined
    },
    [queueEditRef] // reads the edit id off a ref so the lock-holder always sees the latest
  )

  // A row open in someone's editor (this composer's or any other) is not sent or steered by hand.
  const heldForEdit = useCallback(
    (id: string) => id === queueEditRef.current?.entryId || queuedPromptEditHeld(id),
    [queueEditRef]
  )

  // A message held for a paused reply's continuation goes once that has completed (the auto-drain below),
  // not on an empty Enter in between.
  const drainNextQueued = useCallback(
    async () => !replyPaused && (await runDrain(pickDrainHead)) === true,
    [pickDrainHead, replyPaused, runDrain]
  )

  const sendQueuedNow = useCallback(
    (id: string) => {
      // Held like the rest of the queue while the profile's backend is in a planned transition (runDrain).
      if (backendSwitching || !activeQueueSessionKey || heldForEdit(id)) {
        return false
      }

      if (busy) {
        // Promote to the head, then interrupt. The gateway always emits a
        // settle (message.complete + session.info running:false) when the
        // turn unwinds, and the busy→false auto-drain below sends this entry.
        // Unpark first: this interrupt exists to REACH the queue, so the
        // settle drain must flow — unlike a Stop/Esc halt, which parks.
        promoteQueuedPrompt(activeQueueSessionKey, id)
        unparkQueuedPrompts(activeQueueSessionKey)
        triggerHaptic('selection')
        void Promise.resolve(onCancel())

        return true
      }

      // A manual send clears the auto-drain backoff so a stuck entry the user
      // taps gets a fresh attempt (and re-enables auto-retry on success).
      drainFailuresRef.current.delete(id)
      // Same for the persisted budget the background drain keeps on the
      // entry (#98015) — a user gesture is fresh intent, not a replay.
      clearQueuedPromptDrainFailures(activeQueueSessionKey, id)

      return runDrain(entries => entries.find(e => e.id === id && !heldForEdit(e.id)))
    },
    [activeQueueSessionKey, backendSwitching, busy, heldForEdit, onCancel, runDrain]
  )

  // Deliver a queued entry as a mid-turn redirect — the queue-panel sibling of
  // the composer's steer-on-Enter. No interrupt, no drain lock: a redirect
  // rides the live turn (the gateway either restarts the active request with
  // its displayed context or waits for the current tool boundary), so the turn
  // keeps flowing and the remaining queue is untouched. Only meaningful while
  // busy — idle has no turn to redirect, and `sendQueuedNow` already covers it.
  const steerQueuedNow = useCallback(
    async (id: string): Promise<boolean> => {
      // Not into a reply on a backend in a planned transition: the entry waits in the queue (runDrain).
      if (backendSwitching || !onSteer || !busy || !activeQueueSessionKey || heldForEdit(id)) {
        return false
      }

      const entry = getQueuedPrompts(activeQueueSessionKey).find(e => e.id === id)

      if (!entry || !isSteerableEntry(entry)) {
        return false
      }

      const resolved = resolveQueuedPromptTransport(entry)

      if (!resolved.ok) {
        notify({
          kind: 'warning',
          title: t.composer.terminalSelectionMissingTitle,
          message: t.composer.queuedTerminalSelectionExpiredBody
        })

        return false
      }

      if (!markQueuedEntrySubmitting(entry.id)) {
        return false
      }

      try {
        triggerHaptic('submit')

        const accepted = await Promise.resolve(onSteer(resolved.transportText))

        // Rejected (turn already settling, gateway said no): leave the entry
        // queued exactly where it was — the settle drain picks it up, so the
        // words are never lost. Only a delivered redirect consumes the entry.
        if (!accepted) {
          return false
        }

        drainFailuresRef.current.delete(id)
        removeQueuedPrompt(activeQueueSessionKey, id)
        // A steer is the same "keep it moving" intent as a manual send — a park
        // from an earlier Stop must not hold back what's left of the queue.
        unparkQueuedPrompts(activeQueueSessionKey)

        return true
      } finally {
        clearQueuedEntrySubmitting(entry.id)
      }
    },
    [activeQueueSessionKey, backendSwitching, busy, heldForEdit, onSteer, t.composer]
  )

  // A message held for a paused reply's continuation (store/paused-replies.ts) stays queued until that has
  // completed. Whatever sends or steers one row gets these two: the queue panel's row buttons (the hook returns
  // them as sendQueuedNow / steerQueuedNow) and a second Enter. They ask the store as they run: a pause can
  // begin after the render that handed them out, or while a steer is still being answered.
  const sendQueuedUnlessPaused = useCallback(
    (id: string) => !isReplyPaused(activeQueueSessionKey, sessionId) && sendQueuedNow(id),
    [activeQueueSessionKey, sendQueuedNow, sessionId]
  )

  const steerQueuedUnlessPaused = useCallback(
    async (id: string) => !isReplyPaused(activeQueueSessionKey, sessionId) && steerQueuedNow(id),
    [activeQueueSessionKey, sessionId, steerQueuedNow]
  )

  // Double-Enter while busy. The entry usually sits in the queue because the
  // first Enter's steer didn't land, so retry that: the words join the live
  // turn as a bubble, with no interrupt and no settle wait. A payload a steer
  // can't carry (attachments, hidden notes, expanded skills) or a refused
  // steer falls back to send-now's interrupt.
  const busyRef = useRef(busy)
  busyRef.current = busy
  const steeringIdsRef = useRef(new Set<string>())

  const deliverQueuedNow = useCallback(
    async (id: string) => {
      const entry = activeQueueSessionKey ? getQueuedPrompts(activeQueueSessionKey).find(e => e.id === id) : undefined

      if (!busy || !entry || entry.displayKind || entry.displayText || !isSteerableEntry(entry)) {
        return sendQueuedUnlessPaused(id)
      }

      // A repeat Enter mid-steer must not interrupt the turn about to take it.
      if (steeringIdsRef.current.has(id)) {
        return true
      }

      steeringIdsRef.current.add(id)
      const steered = await steerQueuedUnlessPaused(id).finally(() => steeringIdsRef.current.delete(id))

      // Settled while we asked: the idle auto-drain already owns the entry.
      return (
        steered ||
        (busyRef.current &&
          getQueuedPrompts(activeQueueSessionKey!).some(e => e.id === id) &&
          sendQueuedUnlessPaused(id))
      )
    },
    [activeQueueSessionKey, busy, sendQueuedUnlessPaused, steerQueuedUnlessPaused]
  )

  // Edge-independent auto-drain: send the head whenever the session is idle and
  // the queue is non-empty, bounding retries so a thrown/rejected onSubmit (e.g.
  // a stale-session 404) can't strand the entry permanently nor spin-loop. The
  // drain lock serializes sends; a remount/reconnect resets the failure counts.
  const autoDrainNext = useCallback(() => {
    // A planned transition of the profile's backend holds the queue like a running turn; it drains once
    // the transition has completed.
    if (backendSwitching || busy || queueParked || drainingQueueRef.current || !activeQueueSessionKey) {
      return
    }

    const entry = pickDrainHead(queuedPrompts)

    if (!entry || (drainFailuresRef.current.get(entry.id) ?? 0) >= MAX_AUTO_DRAIN_ATTEMPTS) {
      return
    }

    let cancelled = false
    let retryTimer: ReturnType<typeof setTimeout> | undefined

    const onFail = () => {
      if (cancelled) {
        return
      }

      const fails = (drainFailuresRef.current.get(entry.id) ?? 0) + 1
      drainFailuresRef.current.set(entry.id, fails)

      if (fails >= MAX_AUTO_DRAIN_ATTEMPTS) {
        notify({
          id: 'composer-queue-stuck',
          kind: 'error',
          title: t.composer.queueStuckTitle,
          message: t.composer.queueStuckBody
        })
      } else {
        retryTimer = setTimeout(() => setDrainRetryTick(tick => tick + 1), 750 * fails)
      }
    }

    // Re-check `pickDrainHead` inside the claim: if the user opened this row for editing (or
    // another window already sent it) before the lock was acquired, hold the queue rather than
    // submitting the pre-edit text.
    void runDrain(entries => {
      const head = pickDrainHead(entries)

      return head?.id === entry.id ? head : undefined
    })
      .then(sent => {
        if (sent === false) {
          onFail()
        }
      })
      .catch(onFail)

    // A pending rejection must not schedule into a different session, a parked
    // queue, or an unmounted composer.
    return () => {
      cancelled = true
      clearTimeout(retryTimer)
    }
  }, [activeQueueSessionKey, backendSwitching, busy, pickDrainHead, queueParked, queuedPrompts, runDrain, t])

  // Re-key on a runtime session-id change. A stable stored id (queueSessionKey)
  // never churns, so a change there is a real session switch and must NOT
  // migrate; only the runtime-derived key (queueSessionKey falsy → key is
  // sessionId) churns on a backend bounce/resume of the same conversation.
  // Both sides must be runtime keys: leaving a stored chat for a fresh draft
  // is a switch too, and must not carry that chat's queue along (#139190).
  const runtimeKeyed = !queueSessionKey && activeQueueSessionKey === sessionId
  const prevRuntimeKeyedRef = useRef(runtimeKeyed)
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const prev = prevQueueKeyRef.current
    const prevRuntimeKeyed = prevRuntimeKeyedRef.current
    prevQueueKeyRef.current = activeQueueSessionKey
    prevRuntimeKeyedRef.current = runtimeKeyed

    if (!prevRuntimeKeyed || !runtimeKeyed || !prev || !activeQueueSessionKey || prev === activeQueueSessionKey) {
      return
    }

    // An editor open on a row of this queue moves with it. It is the same conversation under a new
    // runtime id, not a chat switch: the editor stays open (its hold is on the row, so it never
    // lapsed) and saves under the new key.
    const edit = queueEditRef.current

    if (edit?.sessionKey === prev) {
      const moved = { ...edit, sessionKey: activeQueueSessionKey }

      if (serverSaveRef.current?.edit === edit) {
        serverSaveRef.current.edit = moved
      }

      setQueueEditSnapshot(moved)
    }

    migrateQueuedPrompts(prev, activeQueueSessionKey)
  }, [activeQueueSessionKey, queueEditRef, runtimeKeyed, setQueueEditSnapshot])

  // Queued turns flow whenever the session is idle — on the busy→false settle
  // edge, on mount/reconnect, and after a re-key — so a swallowed edge can't
  // strand them. A park (explicit Stop/Esc) is the one gate: those entries wait
  // for the user. To cancel queued turns, the user deletes them from the panel.
  useEffect(() => {
    // Match the background drainer: preserve the retry budget while session
    // discovery runs at boot, on a gateway/profile switch, or over an empty list.
    if (sessionsLoading) {
      return
    }

    // A reply paused for an automatic continuation (store/paused-replies.ts) holds the queue like a running turn:
    // the queued send goes after the continuation, not into it.
    if (shouldAutoDrain({ isBusy: busy || replyPaused, parked: queueParked, queueLength: queuedPrompts.length })) {
      return autoDrainNext()
    }
    // `headEditHeld`: closing an edit that held this queue's head (here, in a sibling composer,
    // or in another window) resumes the FIFO at once. Only this queue's head: opening or closing
    // an edit on row #2 or another chat must not re-run this effect, whose cleanup cancels the
    // retry of a send still in flight.
  }, [autoDrainNext, busy, drainRetryTick, headEditHeld, queueParked, queuedPrompts.length, replyPaused, sessionsLoading])

  // Queue-edit cleanup: the edited row left the queue, or the chat changed. The composer draft is
  // left alone, except to receive a server row's edit that can no longer be saved.
  useEffect(() => {
    // Read live, not from this render: the re-key effect above may have just moved both the edit
    // and its row to the new key, and this render's values still describe the old one.
    const edit = queueEditRef.current

    if (!edit) {
      return
    }

    if (edit.sessionKey === activeQueueSessionKey && !editHoldLost) {
      const row = getQueuedPrompts(edit.sessionKey).find(entry => entry.id === edit.entryId)

      // A server row the owner started (or retired) is no longer editable.
      if (row && (!row.serverStatus || row.serverStatus === 'queued')) {
        return
      }

      // Our own replacement may have retired it: the owner's answer (or a retried save) settles it.
      if (serverSaveRef.current?.edit === edit || unconfirmedRef.current?.admissionId === edit.entryId) {
        return
      }

      if (serverEditRef.current === edit.entryId) {
        keepServerEditAsDraft(queueEditTextRef.current)

        return
      }
    }

    closeQueueEdit()
  }, [activeQueueSessionKey, editHoldLost, editingQueuedPrompt, queueEdit, setQueueEditSnapshot]) // eslint-disable-line react-hooks/exhaustive-deps

  // The run finished while the FIFO head is open for editing: the queue waits on that edit, and
  // saving it sends it. Not while something else already holds the queue (a park, a paused reply,
  // a backend transition), and never for a server row, whose owner runs its own FIFO.
  const queueEditHoldsHead =
    Boolean(queueEdit) &&
    !busy &&
    !backendSwitching &&
    !queueParked &&
    !replyPaused &&
    queuedPrompts.find(entry => !entry.serverStatus)?.id === queueEdit?.entryId

  return {
    beginQueuedEdit,
    deliverQueuedNow,
    drainNextQueued,
    editingQueuedPrompt,
    exitQueuedEdit,
    getQueuedEditText,
    queueCurrentDraft,
    queueEdit,
    queueEditHoldsHead,
    queueParked,
    queuedPrompts,
    sendQueuedNow: sendQueuedUnlessPaused,
    setQueuedEditText,
    steerQueuedNow: steerQueuedUnlessPaused
  }
}
