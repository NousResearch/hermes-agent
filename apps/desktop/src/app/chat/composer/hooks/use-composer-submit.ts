import { SLASH_COMMAND_RE } from '@hermes/shared'
import { type RefObject, useEffect, useLayoutEffect, useRef } from 'react'

import { isUnfinishedCronRun } from '@/app/cron/open-cron-run'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { translateNow, useI18n } from '@/i18n'
import { isSlashCommandText } from '@/lib/chat-runtime'
import { expandComposerQuotes } from '@/lib/composer-quote'
import { isSideTaskSlashCommand, queueSlashPrompt } from '@/lib/desktop-slash-commands'
import { triggerHaptic } from '@/lib/haptics'
import { warnIfTooManyPromptImages } from '@/lib/prompt-image-limit'
import { isTouchInteraction } from '@/lib/touch-interaction'
import { type BackendTransitionKind, changesBackend } from '@/store/backend-transition'
import type { BusyInputMode } from '@/store/busy-input-mode'
import { hasClarifyRequest, skipClarifyRequest } from '@/store/clarify'
import {
  type ComposerAttachment,
  draftKey,
  freezeComposerTransportPayload,
  isFreshDraftScope,
  savedDraftAt,
  type SessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { type ComposerDraftRetry, draftRetry } from '@/store/composer-draft-retry'
import { resetBrowseState } from '@/store/composer-input-history'
import { journalOutgoingSend, type OutgoingSend } from '@/store/composer-outbox'
import { enqueueQueuedPrompt, type QueuedPromptEntry, serverOwnsComposerQueue } from '@/store/composer-queue'
import { hasConnectionRequest, skipConnectionRequest } from '@/store/connection-request'
import { mintSubmissionId } from '@/store/fresh-submission-ids'
import { notify } from '@/store/notifications'
import { isOnboardingChat } from '@/store/onboarding-session'
import { answerParkedCard, skipParkedCards, yieldParkedCardsToMessage } from '@/store/parked-card-answers'
import { isReplyPaused, useReplyPaused } from '@/store/paused-replies'
import { hasBlockingPromptRequest } from '@/store/prompts'
import type { ReplyTarget } from '@/store/reply-target'
import { clearReplyTarget, replyTargetFor, setReplyTarget } from '@/store/reply-target'
import { $setupGuideOnboarding } from '@/store/shell-policy'
import { $signUpRequired } from '@/store/visitor-access'

import { interruptAttachment } from '../busy-submit-state'
import { cloneAttachments, liveComposerDraft, type QueueEditState } from '../composer-utils'
import { onComposerSubmitRequest } from '../focus'
import { holdsLandedWords } from '../land-dictation'
import { pathifyRefs } from '../path-refs'
import { queueableReplyPause } from '../paused-reply'
import { composerPlainText } from '../rich-editor'
import { useComposerScope, useComposerSurfaceId } from '../scope'
import { isRestartRequest, restartFromChat } from '../typed-restart'
import type { ChatBarProps } from '../types'

import { refuseLibraryChipsInQueue } from './library-chip-queue'
import { returnSlashFiles } from './return-slash-files'
import { freezeQueuedDraftText } from './use-composer-queue'

const sameOccurrence = (a: ComposerAttachment, b: ComposerAttachment) =>
  a.id === b.id && a.occurrenceId === b.occurrenceId

// A request another surface sends through the composer (the review pane's ship button, a reply's
// Continue, a preview widget, a plugin) is not taken while the input is off, nor while the profile moves
// to another backend (store/backend-transition.ts): sent or steered now it would run on the backend about
// to go away, and nothing is queued across the change. Like a typed message, it is not sent later by itself.
export const refusesExternalSubmit = (
  disabled: boolean,
  inputDisabled: boolean,
  backendTransition: BackendTransitionKind | null
) =>
  inputDisabled ||
  (backendTransition === 'restarting' ? false : disabled || changesBackend(backendTransition))

// Saved text may still contain rich references that were expanded for transport.
function stashStillHoldsSent(stashed: SessionDraft, text: string, attachments: ComposerAttachment[]): boolean {
  return (
    (stashed.text === text || pathifyRefs(stashed.text) === text) &&
    stashed.attachments.every(attachment => attachments.some(sent => sameOccurrence(sent, attachment)))
  )
}

interface UseComposerSubmitArgs {
  activeQueueSessionKey: string | null
  activeQueueSessionKeyRef: RefObject<string | null>
  attachments: ComposerAttachment[]
  /** The planned transition of the composer's profile, if any (use-composer-connection). */
  backendTransition?: BackendTransitionKind | null
  connectionUnusable?: boolean
  blockPendingPaste?: () => boolean
  hasPendingFiles?: () => boolean
  busy: boolean
  busyInputMode?: BusyInputMode | null
  compacting?: boolean
  clearDraft: () => void
  disabled: boolean
  draftScopeRef: RefObject<string | null>
  draftRef: RefObject<string>
  drainNextQueued: () => Promise<boolean>
  editorRef: RefObject<HTMLDivElement | null>
  exitQueuedEdit: (action: 'cancel' | 'save') => boolean
  focusInput: () => void
  inputDisabled: boolean
  loadIntoComposer: (text: string, attachments: ComposerAttachment[]) => void
  onCancel: ChatBarProps['onCancel']
  onSteer: ChatBarProps['onSteer']
  onSteerHidden: ChatBarProps['onSteerHidden']
  onSubmit: ChatBarProps['onSubmit']
  /** A prompt the user typed just left the composer (sent, steered, queued or answering a card). */
  onPromptSent?: (text: string) => void
  /** This composer's own pre-session send was just given its new session's scope. */
  onSessionCreated?: (scope: string) => void
  /** `submissionId`: the restored send this draft retries, so the owner deduplicates it. `prompt`:
   *  queued in place of the draft's text, with its attachments. */
  queueCurrentDraft: (submissionId?: string, prompt?: string, delivery?: 'interrupt') => boolean | Promise<boolean>
  queueEdit: QueueEditState | null
  queuedPrompts: QueuedPromptEntry[]
  sessionId: string | null | undefined
  setComposerText: (value: string) => void
  /** The routed session is still loading (HADESK-620): its runtime may still belong to the previous
   *  chat, so sends and steers are held until it resumes. The draft stays editable. */
  sessionLoading?: boolean
  stashAt: (scope: string | null, text?: string, attachments?: ComposerAttachment[]) => void
  /** Restored-send identity (see use-composer-draft); absent = every send is a new message. */
  rememberDraftRetry?: (scope: string | null, retry: ComposerDraftRetry) => void
  takeDraftRetry?: (text: string, attachments: ComposerAttachment[]) => ComposerDraftRetry | undefined
}

/** Enter pressed on a running turn before its busy policy was read: that chat and those exact words. */
interface HeldEnter {
  scope: string
  text: string
}

/** A typed prompt leaving the composer (not a queued entry's edit being saved back). A held Enter noted
 *  its words when it was pressed. */
function notePromptSent(
  text: string,
  queueEdit: QueueEditState | null,
  onPromptSent?: (text: string) => void,
  held?: HeldEnter | null
) {
  if (!queueEdit && text.trim() && held?.text !== text) {
    onPromptSent?.(text)
  }
}

/**
 * The composer's submit engine — the orchestration seam where the draft and
 * queue meet. `submitDraft` is the one decision tree (queue-edit save · slash-
 * now-while-busy · queue · drain · send · stop); `dispatchSubmit` is the shared
 * send-with-restore primitive (re-loads + re-stashes the draft if the gateway
 * rejects, so nothing is ever lost); `steerDraft` redirects the live turn. Reads
 * the draft + queue APIs; owns no state of its own beyond the stable
 * external-submit listener ref.
 */
export function useComposerSubmit({
  activeQueueSessionKey,
  activeQueueSessionKeyRef,
  attachments,
  backendTransition = null,
  connectionUnusable = false,
  blockPendingPaste,
  hasPendingFiles,
  busy,
  busyInputMode = 'interrupt',
  compacting = false,
  clearDraft,
  disabled,
  draftScopeRef,
  draftRef,
  drainNextQueued,
  editorRef,
  exitQueuedEdit,
  focusInput,
  inputDisabled,
  loadIntoComposer,
  onCancel,
  onSteer,
  onSteerHidden,
  onSubmit,
  onPromptSent,
  onSessionCreated,
  queueCurrentDraft,
  queueEdit,
  queuedPrompts,
  sessionId,
  setComposerText,
  sessionLoading = false,
  stashAt,
  rememberDraftRetry,
  takeDraftRetry
}: UseComposerSubmitArgs) {
  const paneVisible = usePaneVisible()
  const scope = useComposerScope()
  const surfaceId = useComposerSurfaceId()
  const { t } = useI18n()
  const replyPaused = queueableReplyPause(useReplyPaused(activeQueueSessionKey, sessionId), connectionUnusable, backendTransition)

  const heldEnterRef = useRef<HeldEnter | null>(null)
  const exceedsImageLimit = () =>
    warnIfTooManyPromptImages(attachments, serverOwnsComposerQueue(activeQueueSessionKey ?? sessionId))

  const cannotSendNow = (hold: boolean) => (disabled && !hold) || exceedsImageLimit()

  // Shared send primitive: fire onSubmit, and if the gateway rejects (accepted
  // === false) or throws, re-stash the draft so the words survive. Repaint it
  // only while the same session still owns the visible composer; a late reject
  // must not publish an old session's text into the newly focused one.
  // `target` carries an explicit destination (a canonical queue admission).
  const dispatchSubmit = (
    text: string,
    attachments?: ComposerAttachment[],
    displayKind?: 'hidden',
    target?: Parameters<ChatBarProps['onSubmit']>[1],
    onRejected?: (scope: string | null, submissionId: string) => void,
    onSettled?: (accepted: boolean) => void
  ) => {
    // A new chat rotates the active draft key. Keep the sending chat's key for
    // late results while the submit contract still uses null before session creation.
    const submittedDraftKey = draftKey(target?.storedSessionId ?? draftScopeRef.current)
    const submittedScope = isFreshDraftScope(submittedDraftKey) ? null : submittedDraftKey

    const submittedAt = Date.now()
    let restoreScope = submittedDraftKey
    const submittedAttachments = attachments ?? []

    let outgoing: OutgoingSend | undefined

    // Only this operation's explicit session.create handoff may re-home a
    // pre-session submit. A null → stored render can also be user navigation.
    const assignment =
      submittedScope === null
        ? {
            onComposerScopeAssigned: (scope: string) => {
              if (heldEnterRef.current?.scope === restoreScope) {
                heldEnterRef.current.scope = scope
              }

              restoreScope = scope
              outgoing?.move(scope)
              onSessionCreated?.(scope)
            }
          }
        : {}

    // The composer owns this send's identity: the caller's (a queue entry), the restored draft's
    // (the explicit retry), else a new one. Equal text never inherits an identity, so a new
    // message that repeats an uncertain send, in this pane or another, is its own turn.
    const submissionId = target?.submission_id ?? mintSubmissionId()

    // Journaled before the send chain's first await: closing or reloading the window inside that
    // chain must not take the words with it (see composer-outbox).
    outgoing = displayKind
      ? undefined
      : journalOutgoingSend(submittedDraftKey, draftRetry(submissionId, text, submittedAttachments))

    // The journal now owns this send. Clear its saved draft while we still know
    // which edit it was: by the time it is accepted, the same words may be a new draft.
    if (
      !onRejected &&
      !displayKind &&
      !target?.fromQueue &&
      stashStillHoldsSent(takeSessionDraft(submittedDraftKey), text, submittedAttachments)
    ) {
      stashAt(submittedDraftKey, '', [])
    }

    // A typed send consumes the pending quote. Cleared as the send leaves (the
    // bar is part of the composer's draft state) and put back if the send is
    // rejected, unless the user already picked a newer quote.
    const replyTo = target?.replyTo
    const replyScope = scope.sessionKey ?? activeQueueSessionKeyRef.current

    if (replyTo && replyTargetFor(replyScope) === replyTo) {
      clearReplyTarget(replyScope)
    }

    const restoreReply = () => {
      if (replyTo && !replyTargetFor(replyScope)) {
        setReplyTarget(replyScope, replyTo)
      }
    }

    const restore = () => {
      const loaded = draftKey(draftScopeRef.current) === restoreScope

      const current = loaded
        ? {
            text: editorRef.current ? composerPlainText(editorRef.current) : draftRef.current,
            attachments: scope.attachments.$attachments.get()
          }
        : takeSessionDraft(restoreScope)

      const occupied = current.text.trim() || current.attachments.length || (loaded && hasPendingFiles?.())

      const newerDraft =
        loaded || (savedDraftAt(restoreScope) ?? 0) > submittedAt || !stashStillHoldsSent(current, text, submittedAttachments)

      if (replyTargetFor(replyScope) || (occupied && newerDraft)) {
        // The user already started their next draft. Release the old send to the normal
        // draft recovery path, which offers it under its original id when the scope opens empty.
        outgoing?.defer(submittedAttachments, replyTo)
        outgoing = undefined

        return
      }

      restoreReply()
      stashAt(restoreScope, text, submittedAttachments)
      // Restored with its identity: Enter on this exact draft retries the same send.
      rememberDraftRetry?.(restoreScope, draftRetry(submissionId, text, submittedAttachments))

      if (loaded) {
        loadIntoComposer(text, submittedAttachments)
      }
    }

    // A hidden submit is machine text (a setup note, never something the user
    // typed), so a rejection drops it instead of loading it into the draft. An
    // external request brings its own (it never took the draft, so it must not
    // overwrite it).
    // The callback gets the scope the send ended up in (a new chat's session.create may have
    // re-homed it) and this send's identity, so a re-queued request is the same message.
    const rejected = () => {
      if (onRejected) {
        restoreReply()
        onRejected(restoreScope, submissionId)
      } else if (!displayKind) {
        restore()
      }
    }

    // A synchronous throw takes the rejection path too: the caller has already cleared the
    // composer, so a send that fails while it is being prepared must not take the words with it.
    // The editor keeps the compact `@quote:` chip; the model reads the quoted
    // body. Expanded here (not at the draft) so a restore/journal keeps the chip.
    const submittedText = expandComposerQuotes(text)

    void new Promise<boolean>(resolve =>
      resolve(
        onSubmit(submittedText, {
          ...target,
          submission_id: submissionId,
          ...(attachments ? { attachments } : {}),
          composerScope: submittedScope,
          ...(!sessionId && surfaceId ? { composerScrollSurface: surfaceId } : {}),
          ...assignment,
          ...(isSlashCommandText(text)
            ? {
                onAttachmentsUnconsumed: returnSlashFiles(
                  scope.attachments,
                  () => restoreScope,
                  () => draftScopeRef.current,
                  t.desktop,
                  {
                    get: () => (editorRef.current ? composerPlainText(editorRef.current) : draftRef.current),
                    set: next => loadIntoComposer(next, scope.attachments.$attachments.get())
                  }
                )
              }
            : {}),
          ...(displayKind ? { displayKind } : {})
        })
      )
    )
      .then(accepted => {
        if (accepted === false) {
          rejected()
        }

        onSettled?.(accepted !== false)
      })
      .catch(() => {
        rejected()
        onSettled?.(false)
      })
      .finally(() => outgoing?.retire())
  }

  // External "submit this prompt" requests (e.g. the review pane's agent-ship
  // button) route through the same send path. Match both the composer target
  // and the exact visible surface captured at click time — every tile stays
  // mounted, and a session can be rendered in more than one pane.
  //
  // Busy: a request from a card the user just clicked must not be dropped
  // because the agent is mid-sentence — that gap is exactly when they click.
  // A visible message follows the user's busy-input policy exactly as a typed
  // one does (interrupt / steer / queue); a hidden setup note is steered. If the
  // turn has already ended, or a steer is not possible, it queues and runs next.
  const externalSubmitRef = useRef({ busy, busyInputMode, dispatchSubmit, onSteer, onSteerHidden })
  externalSubmitRef.current = { busy, busyInputMode, dispatchSubmit, onSteer, onSteerHidden }

  useLayoutEffect(
    () =>
      onComposerSubmitRequest(detail => {
        const { surfaceId: requestedSurfaceId, target, text, displayKind } = detail

        if (
          target === scope.target &&
          surfaceId !== null &&
          requestedSurfaceId === surfaceId &&
          paneVisible &&
          !sessionLoading &&
          !refusesExternalSubmit(disabled, inputDisabled, backendTransition)
        ) {
          const current = externalSubmitRef.current
          const queueKey = activeQueueSessionKeyRef.current
          detail.accepted = true

          // External requests contain only text; the unsent draft and its attachments stay in the composer.
          const enqueue = (key: string | null = queueKey, id?: string) =>
            void enqueueQueuedPrompt(key, {
              text,
              attachments: [],
              ...(id ? { id } : {}),
              ...(displayKind ? { displayKind } : {})
            })

          // The chat's reply is paused for its automatic continuation (store/paused-replies.ts), which may
          // already be running as a turn of its own. Like a typed message the request waits in the chat's
          // queue and goes once the continuation has completed: not ahead of it (a send) and not into it
          // (a steer). The store is asked as the request arrives; the pause can be newer than the last render.
          if (isReplyPaused(queueKey, sessionId)) {
            enqueue()

            return
          }

          if (!current.busy) {
            // Explicitly no attachments: the send must not pick up the draft's files. A rejected
            // visible request goes to the queue (sendable, editable), never over the user's draft:
            // under its own submission id (a rejection can follow an uncertain delivery, and the
            // owner dedupes by id) and in the scope the send landed in.
            if (displayKind) {
              detail.accepted = new Promise(resolve =>
                current.dispatchSubmit(text, [], displayKind, undefined, () => {}, resolve)
              )
            } else {
              current.dispatchSubmit(text, [], undefined, undefined, (scope, id) => enqueue(scope ?? queueKey, id))
            }

            return
          }

          // A hidden note never becomes a user turn: it rides session.steer into
          // the model's next tool result, and keeps its kind if it has to queue.
          if (displayKind) {
            const queueHidden = () => {
              // A scheduled run still working refuses whatever waited behind it: say so now.
              if (isUnfinishedCronRun(queueKey)) {
                return false
              }

              enqueue()

              return true
            }

            detail.accepted = current.onSteerHidden
              ? Promise.resolve(current.onSteerHidden(text)).then(accepted => accepted || queueHidden(), queueHidden)
              : queueHidden()

            return
          }

          // Unread policy (null): the queue neither interrupts the turn nor drops the words.
          const mode = current.busyInputMode ?? 'queue'

          if (
            mode !== 'queue' &&
            current.onSteer &&
            !hasBlockingPromptRequest(sessionId) &&
            text.trim() &&
            !SLASH_COMMAND_RE.test(text.trim())
          ) {
            void Promise.resolve(current.onSteer(expandComposerQuotes(text), mode))
              .then(accepted => {
                if (!accepted) {
                  enqueue()
                }
              })
              .catch(() => enqueue())
          } else {
            enqueue()
          }
        }
      }),
    [activeQueueSessionKeyRef, backendTransition, disabled, inputDisabled, paneVisible, scope.target, sessionId, sessionLoading, surfaceId]
  )

  // A phone keyboard the user put away stays down after a send, so the reply
  // is readable; desktop always returns the caret to the composer.
  const editorHasFocus = () => Boolean(editorRef.current?.contains(document.activeElement))

  const refocusAfterSend = (editorHadFocus: boolean) => {
    if (editorHadFocus || !isTouchInteraction()) {
      focusInput()
    }
  }

  // A restored send retried while the session is busy keeps its identity: it is admitted as the next
  // turn under that submission id (never a steer, which carries none), so the owner deduplicates it
  // against the interrupted original. A refused enqueue leaves the draft, and gives it back its id.
  const queueRetry = (retry: ComposerDraftRetry) => {
    const scope = draftScopeRef.current

    void Promise.resolve(queueCurrentDraft(retry.id)).then(queued => {
      if (!queued) {
        rememberDraftRetry?.(scope, retry)
      }
    })
  }

  // A pending paste belongs to this draft, even for slash commands. The empty busy form
  // is Stop, not a submission. During a backend change only a bare slash can still run.
  const staysInComposer = (text: string, payloadPresent: boolean) =>
    payloadPresent &&
    (blockPendingPaste?.() || (changesBackend(backendTransition) && (attachments.length > 0 || !isSlashCommandText(text))))

  // The profile's backend restarts (the same backend and sessions come back): a message waits in the
  // chat's LOCAL queue, also with the connection down, and drains once the backend is back
  // (use-composer-queue). A slash command still runs at once.
  const sendOrHold = (
    text: string,
    sent: ComposerAttachment[],
    retry?: ComposerDraftRetry,
    replyTo?: ReplyTarget
  ) => {
    if (backendTransition !== 'restarting' || isSlashCommandText(text)) {
      dispatchSubmit(text, sent, undefined, {
        ...(retry ? { submission_id: retry.id } : {}),
        ...(replyTo ? { replyTo } : {})
      })

      return
    }

    if (!holdForRestart(text, sent, retry?.id, replyTo)) {
      // Not held (a terminal selection is gone, or no queue yet): nothing went out, so the words come back.
      stashAt(draftScopeRef.current, text, sent)
      loadIntoComposer(text, sent)

      if (retry) {
        rememberDraftRetry?.(draftScopeRef.current, retry)
      }
    }
  }

  const holdForRestart = (text: string, sent: ComposerAttachment[], id?: string, replyTo?: ReplyTarget) => {
    // A Library chip is not held either (its send must recheck the file): the words come back.
    if (refuseLibraryChipsInQueue(sent)) {
      return false
    }

    const frozen = freezeQueuedDraftText(text, t.composer)
    const held = Boolean(
      frozen &&
      enqueueQueuedPrompt(activeQueueSessionKey, {
        ...(id ? { id } : {}),
        text: frozen.text,
        attachments: sent,
        ...(frozen.displayText ? { displayText: frozen.displayText } : {}),
        ...(replyTo ? { replyTo } : {}),
        ...(frozen.frozenTransport ? { frozenTransport: frozen.frozenTransport } : {})
      })
    )

    if (held && replyTo) {
      clearReplyTarget(scope.sessionKey ?? activeQueueSessionKeyRef.current)
    }

    return held
  }

  // Returns false when the submit was refused and must not refocus the input.
  const submitWhileBusy = (text: string, payloadPresent: boolean, blockingPrompt: boolean) => {
    // Slash commands should execute immediately even while the agent is
    // busy — they're client-side operations (/yolo, /skin, /new, /help,
    // etc.) or self-contained gateway RPCs (/status, /compress).  onSubmit
    // routes them to executeSlashCommand, which has its own per-command
    // busy guard for commands that genuinely need an idle session (skill
    // /send directives).  Queuing them would make every slash command wait
    // for the current turn to finish, which is how the TUI never behaves.
    if (isSlashCommandText(text)) {
      if (attachments.length) {
        sendDraftNow(text)

        return true
      }

      const retry = takeDraftRetry?.(text, [])
      triggerHaptic('submit')
      clearDraft()
      dispatchSubmit(text, undefined, undefined, retry && { submission_id: retry.id })

      return true
    }

    const retry = payloadPresent ? takeDraftRetry?.(text, cloneAttachments(attachments)) : undefined

    if (retry) {
      queueRetry(retry)
    } else if (!blockingPrompt && !attachments.length && text.trim()) {
      // Busy Send follows the backend busy-input policy: interrupt redirects
      // the live turn (Cursor-style stop-and-correct), steer injects at the
      // next tool boundary, queue admits it as the next turn. If the turn
      // already ended, steerDraft re-queues so nothing is lost. Compaction is
      // the gateway's call: it answers `queued` under the compression lock.
      // Unloaded policy (null) must not turn an intended queue into an interrupt.
      // A quote-reply cannot ride a steer (the gateway has no correction
      // metadata), so a busy send carrying one queues as the next turn.
      if (busyInputMode === 'queue' || replyTargetFor(scope.sessionKey ?? activeQueueSessionKeyRef.current)) {
        queueCurrentDraft()
      } else if (busyInputMode !== null) {
        steerDraft(busyInputMode)
      } else {
        heldEnterRef.current = { scope: draftKey(draftScopeRef.current), text }
      }
    } else if (interruptAttachment(busyInputMode, attachments.length, blockingPrompt, compacting)) {
      if (serverOwnsComposerQueue(sessionId ?? activeQueueSessionKey) && !backendTransition) {
        // A real send owns a journal identity, including across a lost acknowledgement.
        sendDraftNow(text, true)
      } else {
        void queueCurrentDraft(undefined, undefined, 'interrupt')
      }
    } else if (payloadPresent) {
      // Don't interrupt a parked tool, compaction or a turn the user asked to leave running.
      queueCurrentDraft()
    } else {
      // Stop button (the only way to reach here while busy with an empty
      // composer — empty Enter is short-circuited in the keydown handler).
      triggerHaptic('cancel')
      void Promise.resolve(onCancel())
    }

    return true
  }

  // 'answered': the draft was a parked card's answer. 'yielded': a card closed for it, so it runs as
  // the next turn.
  const answerParkedCardWithDraft = (text: string, payloadPresent: boolean): 'answered' | 'yielded' | null => {
    // A card parked on this session owns the turn: the agent is blocked inside
    // its tool batch, so a steer or queued follow-up would sit undelivered until
    // the card's own timeout. Plain text answers the card instead (a clarify
    // takes it as its next question's answer) and is not sent again.
    //
    // A slash command or attachments cannot be an answer: the card is skipped
    // and the draft routes normally. An onboarding setup card the message
    // moves past instead closes as unanswered and its turn ends there, so the
    // message runs as the next turn. The skip is fire-and-forget, not awaited:
    // it clears the card synchronously and both RPCs ride the same socket in
    // call order, so the gateway resolves the clarify before it sees the
    // follow-up. Awaiting first would leave the draft live for a tick, long
    // enough for a second Enter to send it twice.
    //
    // /btw and /bg run beside the turn (snapshot / separate session) and touch
    // no parked card, including when the side question carries files.
    const isSideQuestion = isSideTaskSlashCommand(text)

    if (!payloadPresent || queueEdit || isSideQuestion) {
      return null
    }

    const slashCommand = SLASH_COMMAND_RE.test(text.trim())

    // Like dispatchSubmit's restore: an answer that never reached the backend gives the words back.
    const answeredScope = draftScopeRef.current

    const restore = () => {
      stashAt(answeredScope, text, [])

      if (draftScopeRef.current === answeredScope) {
        loadIntoComposer(text, [])
      }
    }

    if (!attachments.length && !slashCommand && answerParkedCard(sessionId ?? '', text.trim(), restore)) {
      triggerHaptic('submit')
      resetBrowseState(sessionId)
      clearDraft()

      return 'answered'
    }

    const classicSetup = !$setupGuideOnboarding.get()
    const yielded = classicSetup && !slashCommand && yieldParkedCardsToMessage(sessionId ?? '')

    if (hasClarifyRequest(sessionId)) {
      void skipClarifyRequest(sessionId)
    }

    // Same for a pending connection card: ordinary typing continues the operation.
    if (hasConnectionRequest(sessionId)) {
      void skipConnectionRequest(sessionId)
    }

    // And for the onboarding chat's setup and theme cards.
    if (classicSetup) {
      skipParkedCards(sessionId ?? '')
    }

    return yielded ? 'yielded' : null
  }

  // Slash commands come after setup. Every send action asks here first, so the words stay put and one
  // note (re-shown, never stacked) says why.
  const refusedDuringSetup = (text: string): boolean => {
    if ($setupGuideOnboarding.get() || !isSlashCommandText(text) || !isOnboardingChat(sessionId)) {
      return false
    }

    notify({
      id: 'onboarding-slash-off',
      kind: 'info',
      message: t.firstRun.slashOffBody,
      title: t.firstRun.slashOffTitle
    })
    focusInput()

    return true
  }

  // The reply is paused for an automatic continuation (store/paused-replies.ts), which may already be
  // running as a turn of its own: a message waits in the chat's queue and goes once the continuation has
  // completed, never into it (a steer, or the gateway's interrupt for a plain send). Also while a restart
  // has the backend away and the composer is otherwise disabled: Enter keeps the words.
  const holdsForContinuation = (text: string, payloadPresent: boolean) =>
    replyPaused && !queueEdit && payloadPresent && !isSlashCommandText(text)

  const holdForContinuation = (text: string, editorHadFocus: boolean) => {
    const retry = takeDraftRetry?.(text, cloneAttachments(attachments))

    if (retry) {
      queueRetry(retry)
    } else {
      queueCurrentDraft()
    }

    refocusAfterSend(editorHadFocus)
  }

  // Source the text from the DOM editor, not React state. The AUI composer
  // state (`draft`) and the derived `hasComposerPayload` lag the DOM by a
  // render, so on fast typing or IME composition the final keystroke(s) may
  // not have synced yet — reading state here drops the message (Enter looks
  // like it does nothing; typing a trailing space only "fixes" it because the
  // extra input event forces a state sync). draftRef is updated on every
  // input event; refresh it from the editor once more to also cover an
  // in-flight keystroke that hasn't fired its input event yet.
  const readDraftText = () => {
    const editor = editorRef.current

    if (editor) {
      const domText = composerPlainText(editor)

      if (domText !== draftRef.current) {
        draftRef.current = domText
        setComposerText(domText)
      }
    }

    // A path that never got its committing space (`@apps/desktop/` left by a Tab
    // descend, then Enter) is still the reference the user picked — promote it
    // on the way out so it attaches instead of submitting as inert text.
    return pathifyRefs(draftRef.current)
  }

  // `/restart`, or a phrase that means it, typed by the person as the whole message: the "Restart
  // Hermes" entry, never a message. Only a typed draft comes through here; a voice chat, the queue,
  // a plugin and another agent send on their own paths. Where it cannot restart, the words stay.
  const restartTyped = (text: string): boolean => {
    const scopeKey = draftScopeRef.current

    if (
      !isRestartRequest(text) ||
      attachments.length ||
      queueEdit ||
      $signUpRequired.get() ||
      replyTargetFor(scope.sessionKey ?? activeQueueSessionKeyRef.current) ||
      holdsLandedWords(scopeKey, text.trim())
    ) {
      return false
    }

    void restartFromChat({ sessionId, storedSessionId: activeQueueSessionKey }).then(asked => {
      if (asked && draftScopeRef.current === scopeKey && isRestartRequest(draftRef.current)) {
        clearDraft()
      }
    })

    return true
  }

  const submitDraft = () => {
    if (sessionLoading || (disabled && !replyPaused)) {
      return
    }

    const editorHadFocus = editorHasFocus()
    const text = readDraftText()
    const payloadPresent = text.trim().length > 0 || attachments.length > 0

    // An attached `/queue` goes before the hold: it queues while the reply is paused, like the
    // plain words it carries (the guard above lets a disabled composer through only then).
    if (refusedDuringSetup(text) || staysInComposer(text, payloadPresent) || queuedTypedPrompt(text, editorHadFocus)) {
      return
    }

    if (restartTyped(text)) {
      refocusAfterSend(editorHadFocus)

      return
    }

    const hold = holdsForContinuation(text, payloadPresent)

    if (cannotSendNow(hold)) {
      return
    }

    notePromptSent(text, queueEdit, onPromptSent, heldEnterRef.current)

    // A card parked on the session still takes typed text as its answer.
    const parked = answerParkedCardWithDraft(text, payloadPresent)

    if (parked === 'answered') {
      refocusAfterSend(editorHadFocus)

      return
    }

    // Ahead of `busy`, which would route the message into the running continuation.
    if (hold) {
      holdForContinuation(text, editorHadFocus)

      return
    }

    // Approval / sudo / secret prompts also park the turn inside a tool batch,
    // but typing CANNOT answer them (no message text approves a command or
    // supplies a password), so there is no skip-and-steer path: a steer would
    // sit undelivered behind the blocked prompt, and stopping the turn to force
    // it through resolves the prompt to empty and ends the turn as "Operation
    // interrupted." — the message looks eaten. Queue the words as the next turn
    // instead; the prompt stays answerable and the queue drains on settle. A
    // setup card that just closed for this message ends its turn the same way.
    const blockingPrompt = !queueEdit && (parked === 'yielded' || hasBlockingPromptRequest(sessionId))

    if (queueEdit) {
      exitQueuedEdit('save')
    } else if (busy) {
      if (!submitWhileBusy(text, payloadPresent, blockingPrompt)) {
        return
      }
    } else if (!payloadPresent && queuedPrompts.length > 0) {
      void drainNextQueued()
    } else if (payloadPresent) {
      sendDraftNow(text)
    }

    refocusAfterSend(editorHadFocus)
  }

  // The held Enter runs the normal submit once the policy is read, or once the turn has ended. Another
  // chat, other words, a lost connection or a question that opened meanwhile (the words would answer it)
  // drop it; the draft itself stays. No deps: the draft lives in refs, and every render without a held
  // Enter returns at once.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const held = heldEnterRef.current

    if (!held) {
      return
    }

    const stillMeant =
      !disabled &&
      !hasClarifyRequest(sessionId) &&
      held.scope === draftKey(draftScopeRef.current) &&
      held.text === pathifyRefs(liveComposerDraft(editorRef.current, draftRef.current)) &&
      !attachments.length

    if (stillMeant && (sessionLoading || (busy && busyInputMode === null))) {
      return
    }

    if (stillMeant) {
      submitDraft()
    }

    heldEnterRef.current = null
  })

  const dropHeldEnter = () => {
    heldEnterRef.current = null
  }

  const sendDraftNow = (text: string, interruptTurn = false) => {
    const submittedAttachments = cloneAttachments(attachments)
    const retry = takeDraftRetry?.(text, submittedAttachments)
    const replyTo = replyTargetFor(scope.sessionKey ?? activeQueueSessionKeyRef.current)
    triggerHaptic('submit')
    resetBrowseState(sessionId)
    clearDraft()
    // Keep blob: previews alive for the optimistic bubble; revoke when that
    // consumer is discarded/replaced (not here — clear would race the clone).
    scope.attachments.clear({ retainPreviewUrls: true })
    if (interruptTurn) {
      dispatchSubmit(text, submittedAttachments, undefined, {
        interruptTurn,
        sessionId: sessionId ?? null,
        storedSessionId: activeQueueSessionKey,
        ...(replyTo ? { replyTo } : {})
      })
    } else {
      sendOrHold(text, submittedAttachments, retry, replyTo)
    }
  }

  // A typed `/queue <prompt>` with attachments is the queue action on `<prompt>`: behind a running
  // turn (or a reply paused for its continuation) it is queued with them, the way a busy send with
  // attachments is; with no turn running it goes now, as /queue does then. Returns false when the
  // draft is not one.
  const queuedTypedPrompt = (text: string, editorHadFocus: boolean): boolean => {
    const prompt = attachments.length && !queueEdit ? queueSlashPrompt(text) : null

    if (prompt === null) {
      return false
    }

    if (exceedsImageLimit()) {
      return true
    }

    if (busy || replyPaused) {
      void queueCurrentDraft(undefined, prompt)
    } else {
      sendDraftNow(prompt)
    }

    refocusAfterSend(editorHadFocus)

    return true
  }

  // Redirect the live turn with a correction. The gateway either restarts the
  // active model request with its displayed context or waits for the current
  // tool boundary. If the turn already ended, queue the words instead.
  const steerDraft = (mode: 'interrupt' | 'steer' = 'interrupt') => {
    if (sessionLoading || blockPendingPaste?.()) {
      return
    }

    const text = draftRef.current.trim()

    if (restartTyped(text)) {
      return
    }

    // The Steer action on a restored send: queued under its id like a busy Enter (see queueRetry).
    const retry = attachments.length ? undefined : takeDraftRetry?.(draftRef.current, [])

    if (retry) {
      queueRetry(retry)

      return
    }

    // A quote reply cannot ride a steer: the redirect carries no reply metadata, so the quote would be
    // left behind (and could then attach to the next message). Apply the busy Send policy here too —
    // the draft queues as the next turn WITH its target — so every Steer entry point behaves alike.
    if (replyTargetFor(scope.sessionKey ?? activeQueueSessionKeyRef.current)) {
      void queueCurrentDraft()

      return
    }

    // Guard on live editor state, not the render-lagged `canSteer`: a redirect
    // fired on a fast Enter must not be dropped because state hasn't synced.
    if (!onSteer || !text || attachments.length > 0 || SLASH_COMMAND_RE.test(text)) {
      return
    }

    // Freeze `@terminal:` chips the same way idle submit / queue enqueue do.
    // Steer used to forward the bare token only (#77078).
    const frozen = freezeComposerTransportPayload(text)

    if (frozen.missingLabels.length > 0) {
      notify({
        kind: 'warning',
        title: translateNow('composer.terminalSelectionMissingTitle'),
        message: translateNow('composer.terminalSelectionMissingBody')
      })

      return
    }

    triggerHaptic('submit')
    clearDraft()

    const submittedScope = activeQueueSessionKeyRef.current

    // The draft is already cleared, so a refused or failed redirect must keep
    // the only copy (#68927): the canonical gateway queue when the server owns
    // it, the local queue otherwise, or the composer itself when there is no
    // queue yet (a new chat is busy before its first session exists). Keep the
    // frozen transport for the queue; restoring to the composer keeps the chip
    // form so the user can re-send it as-is.
    const hasTerminalTransport = frozen.displayText !== frozen.transportText
    const canonical = serverOwnsComposerQueue(sessionId ?? activeQueueSessionKey)

    const keep = () => {
      if (!activeQueueSessionKey) {
        loadIntoComposer(frozen.displayText, [])
        stashAt(submittedScope, frozen.displayText, [])
      } else if (canonical) {
        // `fromQueue` skips the submit-side freeze, so hand it the frozen transport.
        dispatchSubmit(frozen.transportText, [], undefined, {
          ...(hasTerminalTransport ? { displayText: frozen.displayText } : {}),
          fromQueue: true,
          sessionId: sessionId ?? null,
          storedSessionId: activeQueueSessionKey
        })
      } else {
        enqueueQueuedPrompt(activeQueueSessionKey, {
          text: frozen.displayText,
          attachments: [],
          ...(hasTerminalTransport ? { displayText: frozen.displayText, frozenTransport: frozen.transportText } : {})
        })
      }
    }

    void Promise.resolve()
      .then(() => onSteer(expandComposerQuotes(frozen.transportText), mode))
      .then(accepted => {
        if (!accepted) {
          keep()
        }
      })
      .catch(keep)
  }

  const queueDraft = () => {
    // A paused reply's chat queues like a busy one (see submitDraft).
    if (sessionLoading || (disabled && !replyPaused) || !(busy || replyPaused) || refusedDuringSetup(draftRef.current)) {
      return
    }

    // Nothing is queued across a backend change either (staysInComposer).
    if (blockPendingPaste?.() || changesBackend(backendTransition) || exceedsImageLimit()) {
      return
    }

    // The draft can stay visible until the queue is acknowledged, so it still matches a held Enter.
    dropHeldEnter()

    const editorHadFocus = editorHasFocus()
    const retry = takeDraftRetry?.(draftRef.current, cloneAttachments(attachments))

    if (retry) {
      queueRetry(retry)
    } else {
      queueCurrentDraft()
    }

    refocusAfterSend(editorHadFocus)
  }

  return { dispatchSubmit, dropHeldEnter, queueDraft, steerDraft, submitDraft }
}
