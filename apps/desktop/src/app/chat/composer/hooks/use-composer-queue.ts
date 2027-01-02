import { randomUuid } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useEffect, useRef, useState } from 'react'

import { type Translations, useI18n } from '@/i18n'
import { isSlashCommandText } from '@/lib/chat-runtime'
import { sanitizeComposerInput } from '@/lib/composer-input-sanitize'
import { rejectsSlashAttachments } from '@/lib/desktop-slash-commands'
import { triggerHaptic } from '@/lib/haptics'
import { useSessionSlice } from '@/lib/use-session-slice'
import type { BusyInputMode } from '@/store/busy-input-mode'
import { type ComposerAttachment, freezeComposerTransportPayload, isFreshDraftScope } from '@/store/composer'
import { resetBrowseState } from '@/store/composer-input-history'
import {
  $parkedQueueSessions,
  $queuedPromptsBySession,
  clearQueuedPromptDrainFailures,
  compileQueuedDrainBatch,
  enqueueQueuedPrompt,
  getQueuedPrompts,
  holdUnconfirmedQueuedPrompts,
  isSteerableEntry,
  MAX_AUTO_DRAIN_ATTEMPTS,
  migrateQueuedPrompts,
  noteUndeliveredUnconfirmed,
  pinQueuedDrainBatch,
  promoteQueuedPrompt,
  type QueuedPromptEntry,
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
import { notify, notifyError } from '@/store/notifications'
import { isReplyPaused, useReplyPaused } from '@/store/paused-replies'
import { queuedChatOffline, useQueuedChatOffline } from '@/store/queued-chat-route'
import { clearReplyTarget, type ReplyTarget, replyTargetFor } from '@/store/reply-target'
import { $sessionsLoading } from '@/store/session'

import { cloneAttachments, type QueueEditState } from '../composer-utils'
import { replaceQueuedPrompt, sendQueuedPromptNext } from '../discard-lost-prompt'
import { composerPlainText } from '../rich-editor'
import { useComposerScope } from '../scope'
import { steerServerQueued } from '../steer-server-queued'
import type { ChatBarProps } from '../types'

import { refuseLibraryChipsInQueue } from './library-chip-queue'
import { returnSlashFiles } from './return-slash-files'

// A control that cannot consume files would block the queue. Library revisions must be checked at
// send time, not when an editable queue row is saved.
function refuseQueueAttachments(text: string, chips: ComposerAttachment[], desktop: Translations['desktop']) {
  if (chips.length && rejectsSlashAttachments(text)) {
    notify({
      kind: 'warning',
      title: desktop.slashCommandIgnoredTitle,
      message: desktop.slashCommandIgnoredBody
    })

    return true
  }

  return refuseLibraryChipsInQueue(chips)
}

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
  /** The backend's `display.busy_input_mode`; null while unread. */
  busyInputMode?: BusyInputMode | null
  clearDraft: () => void
  composingRef?: RefObject<boolean>
  editorRevisionRef?: RefObject<number>
  draftRef: RefObject<string>
  editorRef?: RefObject<HTMLDivElement | null>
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
  /** The routed session is still loading: its runtime may still be the previous chat's, so the
   *  queue waits for the switch to settle before auto-draining (HADESK-620). */
  sessionLoading?: boolean
  sessionId: string | null | undefined
}

/** Text kept in the composer, followed by the draft a queued-row edit interrupted (when it differs). */
const withPreEditDraft = (text: string, draft: string) => (draft.trim() && draft !== text ? `${text}\n\n${draft}` : text)

/** The owner answered with a named refusal: nothing was replaced. Anything else (a lost reply, a
 *  dropped connection) leaves the outcome unknown. */
const isOwnerRefusal = (error: unknown) => typeof (error as { data?: { reason?: unknown } } | null)?.data?.reason === 'string'

/**
 * The composer's queue engine — everything about queued turns: the per-session
 * queue store binding, in-place queued-prompt editing (begin/step/exit), the
 * shared drain lock + send-then-remove sequence, manual send-now, and the
 * edge-independent auto-drain with bounded retries. It consumes the draft API
 * (draftRef/clearDraft/loadIntoComposer/focusInput) and writes the
 * coordinator-owned `queueEditRef` so the draft engine can read the edit state
 * without a back-reference. Behaviour-identical to the inline original.
 */
/** The value a queued send carries for its pending quote. */
function replyParamFor(scopeKey: null | string | undefined): { replyTo?: ReplyTarget } {
  const reply = replyTargetFor(scopeKey)

  return reply ? { replyTo: reply } : {}
}

/** Drop the quote this send consumed, never a newer one chosen while it flew. */
function clearCapturedReply(scopeKey: null | string | undefined, captured: { replyTo?: ReplyTarget }): void {
  if (captured.replyTo && replyTargetFor(scopeKey) === captured.replyTo) {
    clearReplyTarget(scopeKey)
  }
}

export function useComposerQueue({
  activeQueueSessionKey,
  attachments,
  backendSwitching = false,
  busy,
  busyInputMode = null,
  clearDraft,
  composingRef,
  editorRevisionRef,
  draftRef,
  editorRef,
  focusInput,
  loadIntoComposer,
  onCancel,
  onSteer,
  onSubmit,
  queueEditRef,
  queueSessionKey,
  sessionId,
  sessionLoading = false,
  replaceServerQueued = (admissionId, text, submissionId) => {
    if (sessionLoading) {
      return Promise.reject(new Error('Session loading'))
    }

    const gateway = activeGateway()

    return gateway
      ? replaceQueuedPrompt(
          sessionId,
          activeQueueSessionKey ?? admissionId,
          admissionId,
          text,
          submissionId,
          gateway.request.bind(gateway),
          getQueuedPrompts(activeQueueSessionKey).find(entry => entry.id === admissionId)?.replyTo
        )
      : Promise.reject(new Error('Gateway unavailable'))
  }
}: UseComposerQueueArgs) {
  const { t } = useI18n()
  const scope = useComposerScope()
  // The chat whose pending quote a queued send carries (the composer scope is authoritative).
  const replyScope = scope.sessionKey ?? activeQueueSessionKey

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
  const offline = useQueuedChatOffline(activeQueueSessionKey)

  const [queueEdit, setQueueEdit] = useState<QueueEditState | null>(null)
  queueEditRef.current = queueEdit

  const setQueueEditSnapshot = useCallback(
    (next: QueueEditState | null) => {
      queueEditRef.current = next
      setQueueEdit(next)
    },
    [queueEditRef]
  )

  const editingQueuedPrompt = queueEdit ? (queuedPrompts.find(entry => entry.id === queueEdit.entryId) ?? null) : null
  // A server row's edit: its id while editing, and while the owner answers its save. Presentation
  // only: the owner's FIFO keeps running (it may claim the row mid-edit), so the composer keeps
  // the edited text until the owner accepts the replacement.
  const serverEditRef = useRef<string | null>(null)
  // The one save the owner is answering: the exact edit it was made in, its own token and the
  // composer text at Save. Its answer settles only that save and never overwrites newer text.
  const serverSaveRef = useRef<{ edit: QueueEditState; text: string; token: symbol } | null>(null)
  // A save whose answer was lost: the owner may have committed it. Until a known outcome the edit
  // stays open and a Save of the same text retries under this identity (the owner replays it).
  const unconfirmedRef = useRef<{ admissionId: string; edited: string; submissionId: string } | null>(null)

  // The owner refused the replacement or started the row: nothing typed is lost. The edit stays
  // in the composer as an unsent draft (followed by the draft it interrupted), with the reason.
  const keepServerEditAsDraft = (edit: QueueEditState, text: string) => {
    serverEditRef.current = null
    unconfirmedRef.current = null
    setQueueEditSnapshot(null)
    loadIntoComposer(withPreEditDraft(text, edit.draft), edit.attachments)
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
  // The row a send-now promoted while busy: the settle drain sends it alone, as the per-row send it is.
  const sendNowIdRef = useRef<null | string>(null)
  // The same press until its one try starts: the user's own send, which may dial or wake the machine.
  const pressedSendRef = useRef<null | string>(null)
  const drainFailuresRef = useRef(new Map<string, number>())
  const [drainRetryTick, setDrainRetryTick] = useState(0)

  const beginQueuedEdit = (entry: QueuedPromptEntry) => {
    // A server row is editable only when its owner serves `replace` for it.
    if (!activeQueueSessionKey || queueEdit || (entry.serverStatus && !entry.serverControls?.includes('replace'))) {
      return
    }

    serverEditRef.current = entry.serverStatus ? entry.id : null
    setQueueEditSnapshot({
      attachments: cloneAttachments(attachments),
      draft: draftRef.current,
      entryId: entry.id,
      sessionKey: activeQueueSessionKey
    })
    // Edit what the panel SHOWS. A queued `/skill` entry's text is the
    // expanded skill body — never drop that into the composer.
    loadIntoComposer(entry.displayText ?? entry.text, entry.attachments)
    triggerHaptic('selection')
    focusInput()
  }

  // Walk queued entries while editing (ArrowUp = older, ArrowDown = newer),
  // saving the in-progress edit on each step. Stepping newer past the last
  // entry exits edit mode and restores the pre-edit draft.
  const stepQueuedEdit = (direction: -1 | 1) => {
    if (!queueEdit) {
      return false
    }

    // A server row's text lives in the owner's FIFO: only an explicit save replaces it.
    if (editingQueuedPrompt?.serverStatus) {
      return true
    }

    const index = queuedPrompts.findIndex(e => e.id === queueEdit.entryId)
    const target = index + direction

    if (index < 0 || target < 0) {
      return index >= 0 // at the oldest: swallow; missing entry: let it fall through
    }

    // A Library chip cannot be saved into a queued row: the edit stays open, chip and all.
    if (refuseLibraryChipsInQueue(attachments)) {
      return true
    }

    const frozen = draftRef.current.trim()
      ? freezeQueuedDraftText(draftRef.current, t.composer)
      : { text: draftRef.current }

    if (!frozen) {
      return true
    }

    const saved = updateQueuedPrompt(queueEdit.sessionKey, queueEdit.entryId, {
      attachments: cloneAttachments(attachments),
      text: frozen.text,
      displayText: frozen.displayText ?? null,
      frozenTransport: frozen.frozenTransport ?? null
    })

    const next = queuedPrompts[target]

    if (next) {
      setQueueEditSnapshot({ ...queueEdit, entryId: next.id })
      loadIntoComposer(next.displayText ?? next.text, next.attachments)
    } else {
      setQueueEditSnapshot(null)
      loadIntoComposer(queueEdit.draft, queueEdit.attachments)
    }

    triggerHaptic(saved ? 'success' : 'selection')
    focusInput()

    return true
  }

  const exitQueuedEdit = (action: 'cancel' | 'save'): boolean => {
    if (!queueEdit) {
      return false
    }

    if (action === 'save') {
      const text = draftRef.current
      const next = cloneAttachments(attachments)

      if (!text.trim() && next.length === 0) {
        return false
      }

      if (refuseQueueAttachments(text, next, t.desktop)) {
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
        if (next.length > 0 || !text.trim()) {
          return false
        }

        const edited = frozen.frozenTransport ?? frozen.text
        const entryId = queueEdit.entryId

        if (serverSaveRef.current?.edit === queueEdit) {
          return true // its save is already with the owner
        }

        if (edited !== editingQueuedPrompt?.text) {
          // The edit stays open until the owner answers: only an accepted replacement restores the
          // pre-edit draft; a refusal keeps the edited text; an unknown outcome keeps the edit open.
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
                durationMs: 0,
                title: t.promptNotices.sessionCommands.queueEditUnconfirmedTitle,
                message: t.promptNotices.sessionCommands.queueEditUnconfirmed
              })

              return
            }

            // What the composer holds now, typed after Save included.
            const current = draftRef.current

            if (outcome === 'refused') {
              keepServerEditAsDraft(save.edit, current)

              return
            }

            serverEditRef.current = null
            setQueueEditSnapshot(null)
            loadIntoComposer(
              current === save.text ? save.edit.draft : withPreEditDraft(current, save.edit.draft),
              save.edit.attachments
            )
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
          attachments: next,
          text: frozen.text,
          displayText: frozen.displayText ?? null,
          frozenTransport: frozen.frozenTransport ?? null
        })

        triggerHaptic(saved ? 'success' : 'selection')
      }
    } else {
      triggerHaptic('cancel')
    }

    serverEditRef.current = null
    unconfirmedRef.current = null
    setQueueEditSnapshot(null)
    loadIntoComposer(queueEdit.draft, queueEdit.attachments)
    focusInput()

    return true
  }

  const canInterrupt = !replyPaused && !backendSwitching && !sessionLoading

  // `submissionId` names the restored send this draft retries: the admission (or the local entry that
  // drains under its id) keeps it, so the owner never runs the interrupted original a second time.
  // `prompt` queues other words than the draft's with its attachments (a typed `/queue <prompt>`).
  const queueCurrentDraft = useCallback((submissionId?: string, prompt?: string, delivery?: 'interrupt') => {
    const draft = draftRef.current
    const text = prompt ?? draft
    const replyParam = replyParamFor(replyScope)

    if (!activeQueueSessionKey || (!text.trim() && attachments.length === 0)) {
      return false
    }

    if (refuseQueueAttachments(text, attachments, t.desktop)) {
      return false
    }

    // Freeze `@terminal:` chips at enqueue. Persist the chip form; keep the
    // fenced selection in the runtime map so drain never re-resolves the live
    // label map and localStorage never stores terminal CONTENTS (#77078).
    const frozen = freezeQueuedDraftText(text, t.composer)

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
    const interrupt = delivery === 'interrupt' && canInterrupt
    if (!replyPaused && serverOwnsComposerQueue(sessionId ?? activeQueueSessionKey)) {
      const submittedRevision = editorRevisionRef?.current
      const sentText = frozen.frozenTransport ?? frozen.text
      // A queued slash command can hand back files (and, for an unsent side send, its words) before
      // this admission resolves. Held until the draft is cleared below, so the clear cannot remove them.
      let unconsumed: [ComposerAttachment[], { prefill: boolean; text?: string }] | null = null
      const returnFiles = returnSlashFiles(
        scope.attachments,
        () => activeQueueSessionKey,
        () => currentQueueKeyRef.current,
        t.desktop,
        {
          get: () => (editorRef?.current ? composerPlainText(editorRef.current) : draftRef.current),
          set: next => loadIntoComposer(next, scope.attachments.$attachments.get())
        }
      )

      return Promise.resolve(
        onSubmit(sentText, {
          ...(isSlashCommandText(sentText)
            ? {
                onAttachmentsUnconsumed: (files: ComposerAttachment[], info: { prefill: boolean; text?: string }) =>
                  void (unconsumed = [files, info])
              }
            : {}),
          attachments: cloneAttachments(attachments),
          ...(frozen.displayText ? { displayText: frozen.displayText } : {}),
          ...replyParam,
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

          // Input is mirrored on the next frame. An ACK can arrive between the
          // edit and that flush, so only clear the draft that is still in the editor.
          if (
            currentQueueKeyRef.current === activeQueueSessionKey &&
            editorRevisionRef?.current === submittedRevision &&
            draftRef.current === draft &&
            !composingRef?.current &&
            (!editorRef?.current || sanitizeComposerInput(composerPlainText(editorRef.current)) === draft)
          ) {
            clearDraft()
          }

          // A newer edit protects the text, not files the gateway already took.
          // Occurrence identity preserves later additions, even of the same file.
          if (currentQueueKeyRef.current === activeQueueSessionKey) {
            scope.attachments.removeOccurrences(attachments)
          }

          clearCapturedReply(replyScope, replyParam)

          return true
        })
        .catch(() => false)
        .finally(() => {
          if (unconsumed) {
            returnFiles(...unconsumed)
          }
        })
    }

    const entry = enqueueQueuedPrompt(activeQueueSessionKey, {
      id: submissionId,
      interruptTurn: interrupt,
      ...frozen,
      ...replyParam,
      attachments
    })
    if (!entry) {
      return false
    }

    clearCapturedReply(replyScope, replyParam)

    clearDraft()
    // Queue entry retains blob: previews; revoke when the entry is discarded
    // or drained into a submit that takes ownership (see composer-queue).
    scope.attachments.clear({ retainPreviewUrls: true })
    triggerHaptic('selection')
    if (interrupt) {
      // Like Send now, not Stop: advance the queue without parking it.
      promoteQueuedPrompt(activeQueueSessionKey, entry.id)
      void Promise.resolve(onCancel('advance'))
    }

    return true
  }, [activeQueueSessionKey, attachments, canInterrupt, clearDraft, composingRef, draftRef, editorRef, editorRevisionRef, loadIntoComposer, scope.attachments, onCancel, onSubmit, replyPaused, replyScope, sessionId, t.composer, t.desktop])

  // All queue drain paths share one lock + send-then-remove sequence.
  // `pickEntry` lets each caller choose head, by-id, or skip-edited, from the
  // queue as it stands inside the cross-window claim. Resolves null when there
  // is nothing to send: another window already sent the picked entry. A pop
  // (`batch`) sends the picked entry with every local entry waiting behind it
  // as one message (compileQueuedDrainBatch); a per-row send sends that row.
  const runDrain = useCallback(
    async (
      pickEntry: (entries: QueuedPromptEntry[]) => QueuedPromptEntry | undefined,
      batch = false,
      automatic = false
    ): Promise<boolean | null> => {
      // Held while the profile's backend is away on purpose: sent now, it would land on a backend going away.
      if (sessionLoading || backendSwitching || drainingQueueRef.current || !activeQueueSessionKey) {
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

          // A per-row send is that row alone: its run ends before the next entry.
          const sent = compileQueuedDrainBatch(
            batch ? queue : [entry],
            entry.id,
            queueEditRef.current?.entryId
          )

          if (!sent) {
            notify({
              kind: 'warning',
              title: t.composer.terminalSelectionMissingTitle,
              durationMs: 0,
              message: t.composer.queuedTerminalSelectionExpiredBody
            })
            drainFailuresRef.current.set(entry.id, MAX_AUTO_DRAIN_ATTEMPTS)

            return false
          }

          pinQueuedDrainBatch(drainQueueSessionKey, sent)

          const accepted = await Promise.resolve(
            onSubmit(sent.transportText, {
              attachments: sent.attachments,
              ...(isSlashCommandText(sent.transportText)
                ? {
                    onAttachmentsUnconsumed: returnSlashFiles(
                      scope.attachments,
                      () => drainQueueSessionKey,
                      () => currentQueueKeyRef.current,
                      t.desktop,
                      {
                        get: () => draftRef.current,
                        set: next => loadIntoComposer(next, scope.attachments.$attachments.get())
                      }
                    )
                  }
                : {}),
              ...(sent.displayText ? { displayText: sent.displayText } : {}),
              ...(sent.displayKind ? { displayKind: sent.displayKind } : {}),
              ...(sent.goalResume ? { goalResume: sent.goalResume } : {}),
              ...(entry.replyTo ? { replyTo: entry.replyTo } : {}),
              ...(automatic && { automatic }),
              fromQueue: true,
              onResendUnsafe: () => holdUnconfirmedQueuedPrompts(drainQueueSessionKey, sent.entries),
              submission_id: sent.submissionId,
              ...(entry.undelivered && {
                keepsWords: true,
                onDeliveryUnknown: () => noteUndeliveredUnconfirmed(drainQueueSessionKey, entry.id)
              }),
              ...queueDrainTarget(drainQueueSessionKey, drainRuntimeSessionId)
            })
          )

          if (accepted !== true) {
            if (!getQueuedPrompts(drainQueueSessionKey).some(e => e.id === entry.id && e.deliveryUnknown)) {
              return false
            }

            // Held for the user; whatever is queued behind it still goes.
            setDrainRetryTick(tick => tick + 1)

            return null
          }

          drainFailuresRef.current.delete(entry.id)

          if (sendNowIdRef.current === entry.id) {
            sendNowIdRef.current = null
          }

          // Submit now owns the blob: previews (optimistic bubble); do not revoke.
          removeSentQueuedPrompt(drainQueueSessionKey, sent.entries)

          resetBrowseState(drainRuntimeSessionId)
          // A successful drain means the queue is flowing again — lift any park
          // so the remaining entries follow. Manual drains (Enter on an empty
          // composer, the per-row send arrow) are exactly the resume gestures a
          // parked queue waits for; the auto path only reaches here unparked.
          unparkQueuedPrompts(drainQueueSessionKey)

          return true
        })
      } finally {
        drainingQueueRef.current = false
      }
    },
    [activeQueueSessionKey, backendSwitching, draftRef, loadIntoComposer, onSubmit, queueEditRef, scope.attachments, sessionId, sessionLoading, t.composer, t.desktop]
  )

  const pickDrainHead = useCallback(
    (entries: QueuedPromptEntry[]) => {
      const skip = queueEditRef.current?.entryId

      return entries.find(e => !e.serverStatus && !e.deliveryUnknown && e.id !== skip)
    },
    [queueEditRef] // reads the edit id off a ref so the lock-holder always sees the latest
  )

  // A message held for a paused reply's continuation goes once that has completed (the auto-drain below),
  // not on an empty Enter in between.
  const drainNextQueued = useCallback(
    async () => !replyPaused && (await runDrain(pickDrainHead, true)) === true,
    [pickDrainHead, replyPaused, runDrain]
  )

  const sendQueuedNow = useCallback(
    (id: string) => {
      // Held like the rest of the queue while the profile's backend is in a planned transition (runDrain).
      if (sessionLoading || backendSwitching || !activeQueueSessionKey || id === queueEdit?.entryId) {
        return false
      }

      // A row the gateway holds: its owner reorders its own FIFO and stops the running turn.
      if (getQueuedPrompts(activeQueueSessionKey).find(e => e.id === id)?.serverControls?.includes('send_next')) {
        const gateway = activeGateway()

        if (!gateway) {
          return false
        }

        triggerHaptic('submit')

        return sendQueuedPromptNext(sessionId, activeQueueSessionKey, id, gateway.request.bind(gateway)).then(
          () => true,
          (error: unknown) => {
            notifyError(error, t.composer.queueStuckTitle)

            return false
          }
        )
      }

      // A spoken request that failed goes now or stays held: nothing sends it later by itself, and a running
      // turn (which may be this very request) is never stopped for it, the gateway queues it behind.
      if (getQueuedPrompts(activeQueueSessionKey).some(e => e.id === id && e.undelivered)) {
        return runDrain(entries => entries.find(e => e.id === id)).then(sent => {
          const held = getQueuedPrompts(activeQueueSessionKey).find(e => e.id === id)

          if (!sent && held) {
            notify({
              id: 'composer-queue-stuck',
              kind: 'warning',
              message: held.undelivered === 'unconfirmed' ? t.composer.queueUnconfirmedNote : t.composer.queueNotSentNote
            })
          }

          return sent
        })
      }

      // A manual send clears the auto-drain backoff so a stuck entry the user
      // taps gets a fresh attempt (and re-enables auto-retry on success).
      drainFailuresRef.current.delete(id)
      // Same for the persisted budget the background drain keeps on the
      // entry (#98015) — a user gesture is fresh intent, not a replay.
      clearQueuedPromptDrainFailures(activeQueueSessionKey, id)

      if (busy) {
        // Promote to the head, then interrupt. The gateway always emits a
        // settle (message.complete + session.info running:false) when the
        // turn unwinds, and the busy→false auto-drain below sends this entry.
        // Unpark first: this interrupt exists to REACH the queue, so the
        // settle drain must flow — unlike a Stop/Esc halt, which parks.
        promoteQueuedPrompt(activeQueueSessionKey, id)
        sendNowIdRef.current = id
        pressedSendRef.current = id
        unparkQueuedPrompts(activeQueueSessionKey)
        triggerHaptic('selection')
        void Promise.resolve(onCancel('advance'))

        return true
      }

      return runDrain(entries => entries.find(e => e.id === id))
    },
    [activeQueueSessionKey, backendSwitching, busy, onCancel, queueEdit, runDrain, sessionId, sessionLoading, t]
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
      if (
        sessionLoading ||
        backendSwitching ||
        !onSteer ||
        !busy ||
        !activeQueueSessionKey ||
        id === queueEditRef.current?.entryId
      ) {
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

      triggerHaptic('submit')

      // Only `interrupt` may cut the reply being written; under the other modes it joins the turn.
      const mode = busyInputMode === 'steer' || busyInputMode === 'queue' ? 'steer' : 'interrupt'
      const accepted = await Promise.resolve(onSteer(resolved.transportText, mode))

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
    },
    [activeQueueSessionKey, backendSwitching, busy, busyInputMode, onSteer, queueEditRef, sessionLoading, t.composer]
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
  // steer falls back to send-now's interrupt. A row the gateway holds goes through
  // the gateway's own steer, like its Steer button: refused, it stays queued.
  const busyRef = useRef(busy)
  busyRef.current = busy
  const steeringIdsRef = useRef(new Set<string>())

  const deliverQueuedNow = useCallback(
    async (id: string) => {
      if (sessionLoading) {
        return false
      }

      // A repeat Enter mid-steer must not interrupt the turn about to take it.
      if (steeringIdsRef.current.has(id)) {
        return true
      }

      const entry = activeQueueSessionKey ? getQueuedPrompts(activeQueueSessionKey).find(e => e.id === id) : undefined

      if (busy && activeQueueSessionKey && entry?.serverControls?.includes('steer')) {
        const gateway = activeGateway()

        if (!gateway || backendSwitching || id === queueEdit?.entryId || isReplyPaused(activeQueueSessionKey, sessionId)) {
          return false
        }

        triggerHaptic('submit')
        steeringIdsRef.current.add(id)

        return steerServerQueued(sessionId, activeQueueSessionKey, id, gateway.request.bind(gateway), t).finally(() =>
          steeringIdsRef.current.delete(id)
        )
      }

      if (!busy || !entry || entry.displayKind || entry.displayText || !isSteerableEntry(entry)) {
        return sendQueuedUnlessPaused(id)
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
    [activeQueueSessionKey, backendSwitching, busy, queueEdit, sendQueuedUnlessPaused, sessionId, sessionLoading, steerQueuedUnlessPaused, t]
  )

  // Edge-independent auto-drain: send the head (and everything queued behind it,
  // as one message) whenever the session is idle and the queue is non-empty, bounding retries so a thrown/rejected onSubmit (e.g.
  // a stale-session 404) can't strand the entry permanently nor spin-loop. The
  // drain lock serializes sends; a remount/reconnect resets the failure counts.
  const autoDrainNext = useCallback(() => {
    // A planned transition of the profile's backend holds the queue like a running turn; it drains once
    // the transition has completed.
    if (backendSwitching || busy || queueParked || drainingQueueRef.current || !activeQueueSessionKey) {
      return
    }

    const entry = pickDrainHead(queuedPrompts)
    const pressed = Boolean(entry && pressedSendRef.current === entry.id)

    // So does its machine being away or asleep: only the user's own Send dials or wakes it.
    if (offline && !pressed) {
      return
    }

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
          durationMs: 0,
          title: t.composer.queueStuckTitle,
          message: t.composer.queueStuckBody
        })
      } else {
        retryTimer = setTimeout(() => setDrainRetryTick(tick => tick + 1), 750 * fails)
      }
    }

    // By id: inside the claim the head may already be gone — sent by another
    // window — which is not a failed send. The wait for the claim may also have outlasted the connection.
    pressedSendRef.current = null
    void runDrain(
      entries =>
        !pressed && queuedChatOffline(activeQueueSessionKey)
          ? undefined
          : entries.find(e => e.id === entry.id && !e.deliveryUnknown),
      sendNowIdRef.current !== entry.id,
      !pressed
    )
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
  }, [activeQueueSessionKey, backendSwitching, busy, offline, pickDrainHead, queueParked, queuedPrompts, runDrain, t])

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

    migrateQueuedPrompts(prev, activeQueueSessionKey)
  }, [activeQueueSessionKey, runtimeKeyed])

  // Queued turns flow whenever the session is idle — on the busy→false settle
  // edge, on mount/reconnect, and after a re-key — so a swallowed edge can't
  // strand them. A park (explicit Stop/Esc) is the one gate: those entries wait
  // for the user. To cancel queued turns, the user deletes them from the panel.
  useEffect(() => {
    // Match the background drainer: preserve the retry budget while session
    // discovery runs at boot, on a gateway/profile switch, or over an empty list.
    // A chat switch is the same window for a different reason: busy/idle still
    // describe the OUTGOING chat until the new runtime resumes, so draining here
    // would send the new chat's queued turn into the old one (HADESK-620).
    if (sessionsLoading || sessionLoading) {
      return
    }

    // A reply paused for an automatic continuation (store/paused-replies.ts) holds the queue like a running turn:
    // the queued send goes after the continuation, not into it.
    if (shouldAutoDrain({ isBusy: busy || replyPaused, parked: queueParked, queueLength: queuedPrompts.length })) {
      return autoDrainNext()
    }
  }, [autoDrainNext, busy, drainRetryTick, queueParked, queuedPrompts.length, replyPaused, sessionLoading, sessionsLoading])

  // Queue-edit cleanup: on session swap the scope effect already stashed the
  // edit snapshot; only restore into the composer when still on the same scope.
  useEffect(() => {
    if (!queueEdit) {
      return
    }

    if (queueEdit.sessionKey === activeQueueSessionKey) {
      // A server row the owner started (or retired) is no longer editable.
      if (editingQueuedPrompt && (!editingQueuedPrompt.serverStatus || editingQueuedPrompt.serverStatus === 'queued')) {
        return
      }

      // Our own replacement may have retired it: the owner's answer (or a retried save) settles it.
      if (serverSaveRef.current?.edit === queueEdit || unconfirmedRef.current?.admissionId === queueEdit.entryId) {
        return
      }

      if (serverEditRef.current === queueEdit.entryId) {
        keepServerEditAsDraft(queueEdit, draftRef.current)

        return
      }

      setQueueEditSnapshot(null)
      loadIntoComposer(queueEdit.draft, queueEdit.attachments)

      return
    }

    setQueueEditSnapshot(null)
  }, [activeQueueSessionKey, editingQueuedPrompt, queueEdit, setQueueEditSnapshot]) // eslint-disable-line react-hooks/exhaustive-deps

  return {
    beginQueuedEdit,
    deliverQueuedNow,
    drainNextQueued,
    editingQueuedPrompt,
    exitQueuedEdit,
    queueCurrentDraft,
    queueEdit,
    queueParked,
    queuedPrompts,
    sendQueuedNow: sendQueuedUnlessPaused,
    steerQueuedNow: steerQueuedUnlessPaused,
    stepQueuedEdit
  }
}
