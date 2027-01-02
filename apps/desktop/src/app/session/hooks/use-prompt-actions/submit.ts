import { gatewayFailureKind, JsonRpcGatewayError, type PromptSubmitResult, randomUuid } from '@hermes/shared'
import { type MutableRefObject, useCallback } from 'react'

import { libraryChips, refuseLibraryChipsInQueue } from '@/app/chat/composer/hooks/library-chip-queue'
import { draftTarget, libraryRevisionsCurrent } from '@/app/library/library-attach'
import { getSession, PROMPT_SUBMIT_REQUEST_TIMEOUT_MS } from '@/hermes'
import { translateNow, type Translations } from '@/i18n'
import { type ChatMessage, finalizeInterruptedMessages, textPart } from '@/lib/chat-messages'
import { sentAttachmentRefs } from '@/lib/chat-runtime'
import { writeClipboardText } from '@/lib/clipboard'
import { sanitizeComposerInput } from '@/lib/composer-input-sanitize'
import { isMediaAttachmentKind } from '@/lib/media-attachments'
import { setMutableRef } from '@/lib/mutable-ref'
import { warnIfTooManyPromptImages } from '@/lib/prompt-image-limit'
import {
  isVoicePlaybackActive,
  markVoicePlaybackInterrupted,
  stopVoicePlayback,
  takeVoicePlaybackInterrupted
} from '@/lib/voice-playback'
import {
  $composerAttachments,
  type ComposerAttachment,
  type ComposerAttachmentPatch,
  freezeComposerTransportPayload,
  mainComposerScope,
  patchMainComposerAttachmentOccurrence,
  revokeDiscardedAttachmentPreviews
} from '@/store/composer'
import { queuePausedOnLostTurn, serverOwnsComposerQueue } from '@/store/composer-queue'
import { takeFreshSubmissionId } from '@/store/fresh-submission-ids'
import { retainGatewayForAgent } from '@/store/gateway'
import { $hudMode } from '@/store/hud'
import { noteSentMessage } from '@/store/ia-first-result'
import { noteDesktopChatSession } from '@/store/native-notifications'
import { clearNotifications, diskFullNotificationKey, isDiskFullError, notify, notifyError } from '@/store/notifications'
import { consumePendingCredentialWarning, requestDesktopOnboarding } from '@/store/onboarding'
import { toSentAttachments, trackPendingSubmission } from '@/store/pending-submissions'
import { draftProjectSettled } from '@/store/portal-project-draft'
import { flushPresenceForSubmit } from '@/store/presence'
import { queuedChatOffline } from '@/store/queued-chat-route'
import { isStoredTranscriptReadOnly } from '@/store/read-only-transcript'
import { replyToWire } from '@/store/reply-target'
import { noteSentSubmission } from '@/store/sent-submissions'
import {
  $activeSessionId,
  $sessions,
  resolveComposerSessionKey,
  setActiveSessionId,
  setAwaitingResponse,
  setBusy,
  setMessages,
  setTurnStartedAt,
  touchSessionActivity
} from '@/store/session'
import { recordSessionSubmitScope } from '@/store/session-live-source'
import { ambientGatewayOwnsEverySession, sessionOwnerIsKnown } from '@/store/session-owner-resolution'
import { isSessionOwnerRoute, profileScopeForSessionOwner, type SessionOwnerScope } from '@/store/session-request-router'
import { $sessionStates, $sessionTiles, knownOwnerForSession, noteSessionEvent } from '@/store/session-states'
import { $failedSendRollsBack } from '@/store/shell-policy'
import { requestScrollToBottom } from '@/store/thread-scroll'
import type { SessionInfo } from '@/types/hermes'

import { cronRunWriteGateApplies, refreshCronRunWriteGate } from '../../../cron/open-cron-run'
import type { ClientSessionState } from '../../../types'
import { routeTargetFromToken, sessionContextDrift } from '../session-context-drift'
import type { CreateBackendSessionForSend } from '../use-session-actions/create-overrides'
import { resolveSessionOwner, resolveSessionProfile } from '../use-session-actions/utils'

import { withFailedSendCard } from './failed-send-card'
import {
  adoptPreparedSubmission,
  journalPreparedSubmission,
  type PreparedSubmission,
  preparedSubmissionKey,
  removePreparedSubmission,
  writePreparedSubmission
} from './prepared-submissions'
import { registerRecoveredRuntime, singleFlightSessionResume, takeRecoveredRuntime } from './single-flight-resume'
import {
  captureSubmissionDestination,
  destinationAfterCreate,
  sameAuthorityPublishedOwner,
  type SubmissionDestination
} from './submission-destination'
import {
  acquireSubmitInFlight,
  agentOnlyTextParam,
  type GatewayRequest,
  isAdmittedSubmissionConflict,
  isDefiniteSendRefusal,
  isForwardedReceipt,
  isNoTurnReceipt,
  isProviderSetupError,
  isSessionBusyError,
  isTargetSessionBusy,
  MachineAwayError,
  refusalDroppedImages,
  releaseSubmitInFlight,
  reportUncertainDelivery,
  SessionRecoveryAborted,
  type SubmitTextOptions,
  submitWithAgentNoteFallback,
  submitWithReplyToFallback,
  withSessionBusyRetry,
  withSessionNotFoundResume
} from './utils'

type StagedAttachments = { attachments: ComposerAttachment[]; sessionId: string }

export interface SubmitPromptDeps {
  activeSessionIdRef: MutableRefObject<string | null>
  busyRef: MutableRefObject<boolean>
  copy: Translations['desktop']
  createBackendSessionForSend: CreateBackendSessionForSend
  getRoutedStoredSessionId: () => null | string
  getRuntimeIdForStoredSession: (storedSessionId: string) => null | string
  getRouteToken: () => string
  onRuntimeRecovered?: (runtimeId: string) => void
  requestGateway: GatewayRequest
  runtimeIdByStoredSessionIdRef: MutableRefObject<Map<string, string>>
  resumeStoredSession: (storedSessionId: string) => Promise<void> | void
  selectedStoredSessionIdRef: MutableRefObject<string | null>
  syncAttachmentsForSubmit: (
    sessionId: string,
    attachments: ComposerAttachment[],
    options?: { updateComposerAttachments?: boolean; storedSessionId?: string | null; requestGateway?: GatewayRequest }
  ) => Promise<StagedAttachments>
  updateSessionState: (
    sessionId: string,
    updater: (state: ClientSessionState) => ClientSessionState,
    storedSessionId?: string | null
  ) => ClientSessionState
  /** Composer-scope seams: the main chat runs on the module-level globals
   *  (defaults); a session tile injects its own so a tile submit never writes
   *  the primary view's $busy/$messages or clears the main attachment chips. */
  scope?: {
    removeAttachments: (attachments: readonly ComposerAttachment[]) => void
    /** Merge `patch` into the chip occurrence `expected` names, if it is still there. */
    patchAttachment: (expected: ComposerAttachment, patch: ComposerAttachmentPatch) => void
    readAttachments: () => ComposerAttachment[]
    setAwaitingResponse: (awaiting: boolean) => void
    setBusy: (busy: boolean) => void
    setMessages: (updater: (current: ChatMessage[]) => ChatMessage[]) => void
  }
}

// #140968: serve unstages the images of a send the gateway owner refused, so the restored chips must
// not claim the session still holds them. Un-stage them (original source path back, no session
// stamp) and the resend uploads them again.
function unstageRefusedImages(
  err: unknown,
  usingComposerAttachments: boolean,
  scope: NonNullable<SubmitPromptDeps['scope']>,
  attachments: readonly ComposerAttachment[]
): void {
  if (!usingComposerAttachments || !refusalDroppedImages(err)) {
    return
  }

  for (const original of attachments) {
    // The chip as staged now (a legacy chip without an occurrence id was replaced by object).
    const current = scope
      .readAttachments()
      .find(item => item.id === original.id && item.occurrenceId === original.occurrenceId)

    if (current && original.kind === 'image' && original.path) {
      scope.patchAttachment(current, {
        attachedSessionId: undefined,
        label: original.label,
        path: original.attachedSessionId ? (original.detail ?? original.path) : original.path
      })
    }
  }
}

// Stable identity — a fresh default object per render would churn the
// useCallback below on every render.
const MAIN_SUBMIT_SCOPE: NonNullable<SubmitPromptDeps['scope']> = {
  removeAttachments: attachments => mainComposerScope.removeOccurrences(attachments),
  patchAttachment: (expected, patch) => void patchMainComposerAttachmentOccurrence(expected, patch),
  readAttachments: () => $composerAttachments.get(),
  setAwaitingResponse,
  setBusy,
  setMessages
}

export interface ResumedRuntimeBindingDeps {
  activeSessionIdRef: MutableRefObject<string | null>
  paneState?: ClientSessionState
  resumedRuntimeId: string
  sessions: SessionInfo[]
  storedSessionId: string
  updateSessionState: SubmitPromptDeps['updateSessionState']
}



// Everything a plain typed send puts in prompt.submit.
const PLAIN_SEND_PARAMS = new Set(['session_id', 'submission_id', 'text'])

/** Whether this send may leave before its prepared-journal entry lands, because a crash in that
 *  window loses nothing: a retried send's entry is already on disk, and a plain typed send is held
 *  whole by the composer's outbox (written synchronously at Enter, retired only on an outcome; the
 *  next load offers it again under the same id, or drops it when the owner already admitted it).
 *  Anything richer (attachments, an agent note, a slash expansion, voice or hidden or HUD sends)
 *  has no such copy, so its entry is written before the send, as it always was. */
function sendSurvivesUnjournaled(
  prepared: Pick<PreparedSubmission, 'params' | 'text'>,
  rawText: string,
  options: SubmitTextOptions | undefined,
  retained: boolean
): boolean {
  if (retained) {
    return true
  }

  return (
    composerRestoresSend(options) &&
    prepared.text === rawText &&
    Object.keys(prepared.params).every(key => PLAIN_SEND_PARAMS.has(key))
  )
}

/** A send the composer stashed and will reload on refusal: typed (not hidden machine text). */
function composerRestoresSend(options: SubmitTextOptions | undefined): boolean {
  return Boolean(options && 'composerScope' in options && options.displayKind !== 'hidden')
}

/** How the thread answers a refused send: rolled back whole (redesign, words back in the composer),
 *  else the bubble stays with an error card. */
function answerRefusedSend(options: SubmitTextOptions | undefined, answer: { rollBack: () => void; card: () => void }) {
  if (options?.keepsWords || ($failedSendRollsBack.get() && composerRestoresSend(options))) {
    answer.rollBack()
  } else {
    answer.card()
  }
}

/** A lost connection the caller's own held words already tell about (`keepsWords`). */
const toldByCaller = (options: SubmitTextOptions | undefined, err: unknown): boolean =>
  Boolean(options?.keepsWords) && !(err instanceof JsonRpcGatewayError) && gatewayFailureKind(err) !== null

const notifySendError = (options: SubmitTextOptions | undefined, ...[err, ...rest]: Parameters<typeof notifyError>) => {
  if (!toldByCaller(options, err)) {
    notifyError(err, ...rest)
  }
}

function handleSubmitCatch(params: {
  acceptedByServer: boolean
  attachments: Parameters<typeof unstageRefusedImages>[3]
  copy: SubmitPromptDeps['copy']
  dropOptimistic: (id: string) => void
  err: unknown
  failedSessionId: string
  options: SubmitTextOptions | undefined
  queueAdmission: boolean
  releaseBusy: () => void
  releaseSubmitLock: () => void
  scope: NonNullable<SubmitPromptDeps['scope']>
  targetIsCurrentView: () => boolean
  targetStoredSessionId: string | null | undefined
  updateSessionState: SubmitPromptDeps['updateSessionState']
  usingComposerAttachments: boolean
}): boolean {
  // Never roll back a user bubble or surface a send-refusal error once the server already
  // admitted the prompt — any error after `acceptedByServer` is local post-accept cleanup.
  if (params.acceptedByServer) {
    console.warn('[submit-post-accept-cleanup]', params.err)
    params.releaseSubmitLock()

    return true
  }

  params.releaseBusy()
  unstageRefusedImages(params.err, params.usingComposerAttachments, params.scope, params.attachments)

  // A queued drain that raced a not-yet-settled turn gets a transient "session busy" (4009).
  if (params.options?.fromQueue && isSessionBusyError(params.err)) {
    params.options.onNotTaken?.()

    return false
  }

  if (params.err instanceof MachineAwayError) {
    params.dropOptimistic(params.failedSessionId)
    params.options?.onNotTaken?.()

    return false
  }

  // A refused send on a full disk replaces the toast that session's terminal failure already
  // raised on its backend, instead of stacking one per retry beside it. An unknown owner falls
  // to notifyError's own backend default.
  const owner = knownOwnerForSession(params.failedSessionId)
  const refusal =
    isSessionOwnerRoute(owner) && isDiskFullError(params.err, params.copy.promptFailed)
      ? { id: diskFullNotificationKey(owner.connectionId, owner.profile) }
      : undefined

  if (params.queueAdmission) {
    notifySendError(params.options, params.err, params.copy.promptFailed, refusal)

    return false
  }

  answerRefusedSend(params.options, {
    rollBack: () => params.dropOptimistic(params.failedSessionId),
    card: () =>
      params.updateSessionState(
        params.failedSessionId,
        state => withFailedSendCard(state, params.err, params.copy.promptFailed),
        params.targetStoredSessionId
      )
  })

  if (params.targetIsCurrentView() && isProviderSetupError(params.err)) {
    requestDesktopOnboarding(params.copy.providerCredentialRequired, owner)

    return false
  }

  if (params.targetIsCurrentView()) {
    notifySendError(params.options, params.err, params.copy.promptFailed, refusal)
  }

  return false
}

// Entry-time consistency check (#64789/#65328): activeSessionId is a
// render-closure value that can already be stale relative to the
// currently selected stored session by the time submit fires (e.g. a
// fast reselect, or a new-chat draft's active ref not yet re-homed).
// The #54527 drift guard only catches divergence that happens AFTER
// this point, so an already-diverged runtime/stored pair sails
// through it. Prove membership from BOTH directions against the same
// cache rather than trusting an absent forward entry as "no
// conflict" — a bare forward miss can't rule out the runtime being
// known to belong to a DIFFERENT stored session (the failure mode a
// one-directional check misses): if either direction disagrees,
// activeSessionId is not trustworthy and the resume-by-stored-id path
// below re-establishes the correct runtime id instead of silently
// sending to the wrong one. No stored target (an explicit runtime id) needs no proof.
function runtimeProvenForTarget(
  sessionId: null | string,
  explicitRuntimeId: null | string | undefined,
  ownershipStoredSessionId: null | string | undefined,
  runtimeIdByStoredSessionId: Map<string, string>
): boolean {
  // No runtime to prove, or an explicit runtime id (authoritative), or no stored target.
  if (!sessionId || explicitRuntimeId || !ownershipStoredSessionId) {
    return true
  }

  // A selected stored session requires positive ownership proof. A cache
  // miss is therefore unsafe too: the active runtime may belong to an
  // entirely different stored session, so resume the selected id instead
  // of sending to an unverified runtime.
  const knownMismatch = runtimeIdByStoredSessionId.get(ownershipStoredSessionId) !== sessionId

  const runtimeOwnedByOtherStored = Array.from(runtimeIdByStoredSessionId.entries()).some(
    ([storedId, runtimeId]) => runtimeId === sessionId && storedId !== ownershipStoredSessionId
  )

  return !knownMismatch && !runtimeOwnedByOtherStored
}

// The draft's Enter clock comes down with its turn, unless a later turn has set its own since.
const clearOwnClock = (enteredAt: number) => (current: null | number) => (current === enteredAt ? null : current)

// Keep the owner's socket through staging until prompt.submit takes its turn
// lease. Eager uploads and polls outside a send, and the queue's own sends, cannot wake the machine.
const captureAmbientDestination = (
  sessionId: null | string | undefined,
  request: GatewayRequest,
  restoredOwner?: { owner: SessionOwnerScope }
) => captureSubmissionDestination(sessionId, request, restoredOwner, { ambient: true })

function retainForStaging(owner: SessionOwnerScope, userTurn: boolean) {
  return isSessionOwnerRoute(owner)
    ? retainGatewayForAgent(owner.connectionId, owner.profile, { userTurn })
    : undefined
}

/** An existing stored session whose owner no synchronous rung knows yet: the
 *  async probe must land BEFORE any bookkeeping that names a scope (retry
 *  journal, optimistic submit scope) or side channel (staging) takes it. */
function needsLateAmbientOwner(destination: SubmissionDestination): boolean {
  return (
    !sessionOwnerIsKnown(destination.owner) &&
    Boolean(destination.sessionId) &&
    !ambientGatewayOwnsEverySession()
  )
}

function shouldSettleAmbientOwner(
  destination: SubmissionDestination,
  provided: SubmissionDestination | undefined
): boolean {
  return !provided && needsLateAmbientOwner(destination)
}

/** Recapture an ambient destination with the owner its lazy probe just proved,
 *  so owner/source/scopeKey/requestGateway all name the same backend. */
async function settleAmbientOwner(
  destination: SubmissionDestination,
  request: GatewayRequest,
  runtimeId: null | string
): Promise<SubmissionDestination> {
  const owner = await destination.assertResolved('prompt.submit', runtimeId)

  if (!sessionOwnerIsKnown(owner)) {
    return destination
  }

  return captureSubmissionDestination(destination.sessionId, request, { owner }, { ambient: true })
}

/** A retained journal entry with no owner predates owner bookkeeping; use the
 *  probe's proof rather than falling back to the ambient host. */
function captureRetainedDestination(
  retained: PreparedSubmission,
  captured: SubmissionDestination,
  sessionId: null | string | undefined,
  request: GatewayRequest
): SubmissionDestination {
  return captureAmbientDestination(sessionId, request, {
    owner: sessionOwnerIsKnown(retained.owner) ? retained.owner : captured.owner
  })
}

function presentComposerAttachments(items: readonly ComposerAttachment[]): ComposerAttachment[] {
  return items.filter((attachments): attachments is ComposerAttachment => Boolean(attachments))
}

function submitHasNothingToSend(
  blocked: boolean,
  visibleText: string,
  attachments: readonly ComposerAttachment[]
): boolean {
  return blocked || (!visibleText && attachments.length === 0)
}

/** Freeze `@terminal:` chips into transport text before send. Queue drains
 *  already carry frozen transport (tokens stripped at enqueue) — re-resolving
 *  against the live selection would inject unrelated output (#77078). */
function prepareSubmitTransport(
  rawText: string,
  options: SubmitTextOptions | undefined
): null | { bubbleOverride: string | undefined; transportRaw: string } {
  if (options?.fromQueue) {
    return { bubbleOverride: options.displayText, transportRaw: rawText }
  }

  const frozen = freezeComposerTransportPayload(rawText)

  if (frozen.missingLabels.length > 0) {
    notify({
      kind: 'warning',
      title: translateNow('composer.terminalSelectionMissingTitle'),
      message: translateNow('composer.terminalSelectionMissingBody')
    })

    return null
  }

  return {
    bubbleOverride:
      options?.displayText ||
      (frozen.displayText !== frozen.transportText ? frozen.displayText : undefined),
    transportRaw: frozen.transportText
  }
}

// Attachments that need no upload: a retry's already-staged ones, or none at all. Answered without
// an await, so a text-only send leaves in the Enter task ahead of the render it queued (an await
// hands React the floor first). Null: something to upload (syncAttachmentsForSubmit).
function attachmentsAlreadyStaged(
  sessionId: string,
  attachments: ComposerAttachment[],
  retained: PreparedSubmission | undefined
): StagedAttachments | null {
  if (retained) {
    return { sessionId, attachments: retained.attachments }
  }

  return attachments.length ? null : { sessionId, attachments }
}

/** Journal a send this window is about to submit, and note it as this window's own: only the window
 *  that typed a reply follows it into the chat it continues in (message-stream.ts). */
function journalOwnSend(session: string, pending: { id: string; text: string; displayText?: string }) {
  trackPendingSubmission(session, pending)
  noteSentSubmission(pending.id)
}

// Only an explicit retry (the caller names the uncertain send's identity) reuses a retained entry; a
// new message with the same text is a new turn. An id the composer just minted has nothing journaled
// under it: no read and no await, so the send stays in the Enter task.
function adoptionForRetry(submissionId: string | undefined, intent: () => string) {
  return submissionId && !takeFreshSubmissionId(submissionId)
    ? adoptPreparedSubmission(intent(), submissionId)
    : undefined
}

// The optimistic turn on a runtime's state, its clock armed at Enter. Idempotent: the bubble is
// appended once. `bubble` null = an off-screen send (no bubble, leftovers still settled).
export function seedSubmitTurn(
  state: ClientSessionState,
  enteredAt: number,
  optimisticId: string,
  bubble: (() => ChatMessage) | null
): ClientSessionState {
  const reserved = state.messages.some(m => m.id === optimisticId)
  return {
    ...state,
    // A legacy agent can fail before message.start, even before the ACK.
    // Only a new foreground reservation opens a slot, not a queue or redirect.
    failedTurnMessageId: reserved ? state.failedTurnMessageId : null,
    heartbeatSettledStreamId: reserved ? state.heartbeatSettledStreamId : null,
    // A fresh user message may never land after a still-pending
    // assistant bubble — settle any leftover (drop it when empty)
    // before appending, or a stale spinner gets stranded
    // mid-transcript above this message forever.
    //
    // Off-screen sends (displayKind 'hidden', widget intents) settle
    // leftovers but append NO bubble: an absent row can't become a
    // dead branch sibling in the runtime repository. The durable row
    // is typed hidden by the gateway, so resume stays bubble-free.
    messages: reserved
      ? state.messages
      : bubble
        ? [...finalizeInterruptedMessages(state.messages, state.streamId), bubble()]
        : finalizeInterruptedMessages(state.messages, state.streamId),
    busy: true,
    awaitingResponse: true,
    pendingBranchGroup: null,
    sawAssistantPayload: false,
    streamId: null,
    // Fresh submit = new turn — clear any leftover interrupt flag, else
    // mutateStream/completeAssistantMessage drop every delta of this turn
    // (what made drained-after-interrupt sends go silent).
    interrupted: false,
    // Arm the turn clock at Enter, not at the backend's message.start —
    // the round trip (submit RPC → gateway accept → WS event) can take
    // seconds under load. message.start keeps this seed (?? Date.now()),
    // and the settle paths clear it as before. `??` on our side too:
    // a queued send that loses the settle race against a still-live
    // turn must not restart that turn's clock.
    turnStartedAt: state.turnStartedAt ?? enteredAt,
    submittedTurnAt: enteredAt
  }
}

export function rebindPaneToResumedRuntime({
  activeSessionIdRef,
  paneState,
  resumedRuntimeId,
  sessions,
  storedSessionId,
  updateSessionState
}: ResumedRuntimeBindingDeps): void {
  if (
    paneState?.messages.length &&
    paneState.storedSessionId &&
    resolveComposerSessionKey(paneState.storedSessionId, sessions) ===
      resolveComposerSessionKey(storedSessionId, sessions)
  ) {
    const carried: ChatMessage[] = paneState.messages

    updateSessionState(
      resumedRuntimeId,
      state => (state.messages.length ? state : { ...state, messages: carried }),
      storedSessionId
    )
  }

  activeSessionIdRef.current = resumedRuntimeId
  setActiveSessionId(resumedRuntimeId)
}

/** The prompt submit pipeline, extracted from usePromptActions. */
/** Canonical admission receipt; `user_row_id` binds the optimistic bubble to its durable row. */
type SubmitReceipt = Pick<PromptSubmitResult, 'forwarded' | 'user_row_id'> & {
  admission_id?: string
  submission_id?: string
  session_id?: string
  status?: string
  /** TUI-26: the owner ended the session's voice chat on a typed stop phrase and admitted nothing. */
  voice_stopped?: boolean
}

/** A refusal the backend issued before admitting anything, so an identityless retry cannot duplicate a turn. */
/** Same composer queue key the queue panel and queue-if-busy read for this target. */
function pausedOnLostTurn(storedSessionId: null | string | undefined, runtimeId: null | string): boolean {
  const stored = storedSessionId ?? (runtimeId ? $sessionStates.get()[runtimeId]?.storedSessionId : null) ?? null
  const queueKey = resolveComposerSessionKey(stored, $sessions.get()) || stored || runtimeId

  return Boolean(queueKey && queuePausedOnLostTurn(queueKey))
}

/** Capture the running turn before uploads. A slow attachment must never stop a successor.
 *  Drains and lost-turn holds are queue admissions, not optimistic turn starts. */
function submissionRoute(
  options: SubmitTextOptions | undefined,
  sessionId: null | string,
  foregroundBusy: boolean,
  selectedStoredSessionId: null | string
) {
  const serverQueue = serverOwnsComposerQueue(options?.storedSessionId ?? sessionId)
  const states = $sessionStates.get()
  const busy = isTargetSessionBusy(states, sessionId, foregroundBusy)
  const interruptId = serverQueue && options?.interruptTurn && sessionId ? states[sessionId]?.turnAdmissionId : null
  // Preserve the running turn while staging, even though the wire requests priority.
  const queueAdmission = serverQueue && Boolean(
    interruptId || options?.fromQueue || busy ||
      pausedOnLostTurn(options?.storedSessionId ?? (options?.sessionId ? null : selectedStoredSessionId), sessionId)
  )

  const delivery = interruptId
    ? { interrupt_admission_id: interruptId }
    : options?.fromQueue || queueAdmission ? { queued: true } : {}

  // The original stream stays live until acceptance. A newer start event wins a late ACK.
  function showAcceptedInterrupt(
    result: SubmitReceipt, id: string, stored: string | null | undefined,
    update: SubmitPromptDeps['updateSessionState'], seed: (state: ClientSessionState) => ClientSessionState
  ) {
    if (interruptId && result.status === 'queued') {
      update(id, state => state.turnAdmissionId === interruptId ? seed(state) : state, stored)
    }
  }

  return { showAcceptedInterrupt, delivery, queueAdmission, serverQueue, blocked: !serverQueue && !options?.fromQueue && busy }
}

/** The gateway already told us this profile has no usable provider (a credential warning arrived with
 *  the session's runtime info, deferred instead of popping onboarding on the mere profile switch). The
 *  user is now actually trying to chat: THIS is the moment to open onboarding, before a send the gateway
 *  said will fail. The draft stays in the composer; once a provider is configured they just hit Enter. */
function opensDeferredOnboarding(options: SubmitTextOptions | undefined, activeSessionId: null | string): boolean {
  const deferredCredentialWarning = options?.fromQueue ? null : consumePendingCredentialWarning()

  if (!deferredCredentialWarning) {
    return false
  }

  requestDesktopOnboarding(deferredCredentialWarning, knownOwnerForSession(options?.sessionId ?? activeSessionId))

  return true
}

/** Only a new send is checked: a retry of a retained submission replays what was already prepared. */
function exceedsImageLimit(
  retained: PreparedSubmission | undefined, attachments: ComposerAttachment[], serverQueue: boolean
): boolean {
  return !retained && warnIfTooManyPromptImages(attachments, serverQueue)
}

function isPreAdmissionRefusal(error: unknown): boolean {
  if (!error || typeof error !== 'object' || !('code' in error)) {
    return false
  }

  const { code, message } = error as { code?: unknown; message?: unknown }

  return code === 4094 || (code === 4000 && typeof message === 'string' && /submission_id/.test(message))
}

// A foreground send can miss its entire event stream. Arm the silence check at
// admission, unless an event or a newer submission already took over the clock.
function noteAcceptedPromptSubmit(
  runtimeId: string,
  enteredAt: number,
  result: SubmitReceipt,
  queueOnly: boolean,
  legacy: boolean
) {
  noteDesktopChatSession(runtimeId)
  const sentFrom = $sessionTiles.get().find(tile => tile.runtimeId === runtimeId)
  noteSentMessage(sentFrom?.workspaceMode ?? 'sessions')

  if (queueOnly || legacy || !result.admission_id || (result.status !== 'queued' && result.status !== 'started')) {
    return
  }

  const pending = $sessionStates.get()[runtimeId]

  if (pending?.submittedTurnAt === enteredAt && pending.awaitingResponse && !pending.turnLive && !pending.sawAssistantPayload) {
    noteSessionEvent(runtimeId, result.admission_id)
  }
}

/** A Library file must still be the revision the user picked when it leaves. Checked for every send,
 *  queue drains included (a row queued before queues refused Library chips): a send that starts now
 *  is rechecked; one the owner admits behind work would run past the check, so it is refused and the
 *  row or draft stays. */
async function libraryChipsStopSend(
  attachments: ComposerAttachment[],
  queueAdmission: boolean,
  sendsTo: () => null | string
): Promise<boolean> {
  return queueAdmission
    ? refuseLibraryChipsInQueue(attachments)
    : !(await libraryRevisionsCurrent(attachments, () => draftTarget(sendsTo())))
}

/** A queue drain for a session other than the one on screen. */
const drainsBackgroundSession = (options: SubmitTextOptions | undefined, selectedStoredSessionId: null | string) =>
  Boolean(options?.fromQueue && options.storedSessionId && options.storedSessionId !== selectedStoredSessionId)

/** Typing barge-in: a new send silences any in-flight spoken reply. */
function silenceSpokenReply(): void {
  if (isVoicePlaybackActive()) {
    markVoicePlaybackInterrupted()
    stopVoicePlayback()
  }
}

/** The prompt text: the attachments' refs, then what the user typed (terminal fences are already
 *  frozen into it), else a question for media sent alone. */
function contextTextFor(atts: ComposerAttachment[], visibleText: string): string {
  // The post-sync array can reintroduce holes; filter before touching a.refText / a.kind.
  const present = atts.filter((a): a is ComposerAttachment => Boolean(a))

  const contextRefs = present
    .map(a => a.refText)
    .filter(Boolean)
    .join('\n')

  return (
    [contextRefs, visibleText].filter(Boolean).join('\n\n') ||
    (present.some(a => a.kind === 'audio' || a.kind === 'video')
      ? "What's in this attachment?"
      : present.some(a => a.kind === 'image')
        ? 'What do you see in this image?'
        : '')
  )
}

/** The first large-paste preview among the attachments (titler input only). */
function firstTitlePreview(attachments: ComposerAttachment[]): string | undefined {
  return attachments.find(a => typeof a.titlePreview === 'string' && a.titlePreview.trim())?.titlePreview
}

/** A dropped reply can leave a running turn off screen. Let the next open attach to it
 *  before waiting for the retry journal, without claiming success or replaying the send. */
async function handleSubmitError(error: unknown, journaled: Promise<string>, send: {
  prepared: PreparedSubmission
  journalSession: string
  sessionId: string
  options: SubmitTextOptions | undefined
  queueAdmission: boolean
  targetStoredSessionId: string | null | undefined
  updateSessionState: SubmitPromptDeps['updateSessionState']
  dropOptimistic: (id: string) => void
  releaseBusy: () => void
  targetIsCurrentView: () => boolean
}): Promise<false> {
  const { id, text, displayText, legacyAttempted } = send.prepared
  const disconnected = !legacyAttempted && !(error instanceof JsonRpcGatewayError) &&
    gatewayFailureKind(error) === 'disconnected'

  if (disconnected) {
    trackPendingSubmission(send.journalSession, { id, text, displayText, unconfirmed: true })
  }

  // The entry an explicit retry adopts must exist before the composer gets its text back.
  const retryKey = await journaled.catch(err => console.warn('[prepared-submission-write]', err))

  // The queue row keeps the message and says why it waits; the user's own Send is then a new send.
  if (legacyAttempted && send.options?.onResendUnsafe) {
    send.options.onResendUnsafe()

    if (retryKey) {
      await removePreparedSubmission(retryKey, id).catch(err => console.warn('[prepared-submission-retire]', err))
    }

    send.dropOptimistic(send.sessionId)
    send.releaseBusy()
    notify({ kind: 'warning', durationMs: 0, message: translateNow('promptNotices.legacySendUnconfirmed') })

    return false
  }

  if (!disconnected) {
    throw error
  }

  const message = translateNow('promptNotices.legacySendUnconfirmed')
  send.releaseBusy()

  // A send no composer gets back keeps its bubble: if it never arrived, that is its only copy.
  if (!send.queueAdmission) {
    answerRefusedSend(send.options, {
      rollBack: () => send.dropOptimistic(send.sessionId),
      card: () =>
        send.updateSessionState(
          send.sessionId,
          state => withFailedSendCard(state, new Error(message), message),
          send.targetStoredSessionId
        )
    })
  }

  if (!send.options?.keepsWords && (send.queueAdmission || send.targetIsCurrentView())) {
    notify({ kind: 'warning', durationMs: 0, message })
  }

  return false
}

// Mark ambiguous transport failures only at the prompt boundary, never during staging, and flush
// presence at most once per user-initiated submit so busy retries do not spam reports.
function createPromptSender(
  requestGateway: SubmitPromptDeps['requestGateway'],
  options?: SubmitTextOptions
): (sent: Record<string, unknown>) => Promise<SubmitReceipt> {
  let presenceFlushed = false

  return async sent => {
    // A tab still moving to a project just picked: go once it is there, not in the old folder.
    const settling = draftProjectSettled(String(sent.session_id ?? ''))

    if (settling) {
      await settling
    }

    if (!presenceFlushed && !options?.fromQueue && options?.displayKind !== 'hidden') {
      presenceFlushed = true
      flushPresenceForSubmit()
    }

    // The turn's lease below dials as the user's own open.
    if (options?.automatic && queuedChatOffline(options.storedSessionId)) {
      throw new MachineAwayError('The queued message was not sent: its machine is away.')
    }

    return requestGateway<SubmitReceipt>('prompt.submit', sent, PROMPT_SUBMIT_REQUEST_TIMEOUT_MS).catch(error => {
      reportUncertainDelivery(error, options)
      throw error
    })
  }
}

export function useSubmitPrompt(deps: SubmitPromptDeps) {
  const {
    activeSessionIdRef,
    busyRef,
    copy,
    createBackendSessionForSend,
    getRoutedStoredSessionId,
    getRuntimeIdForStoredSession,
    getRouteToken,
    onRuntimeRecovered,
    requestGateway: ambientRequestGateway,
    runtimeIdByStoredSessionIdRef,
    resumeStoredSession,
    selectedStoredSessionIdRef,
    syncAttachmentsForSubmit,
    updateSessionState,
    scope = MAIN_SUBMIT_SCOPE
  } = deps

  return useCallback(
    async (rawText: string, options?: SubmitTextOptions) => {
      // The turn clock starts at Enter (client clock), not at session.create's reply or message.start.
      const enteredAt = Date.now()
      const usingComposerAttachments = !options?.attachments

      // Drop undefined/null holes a session switch or draft restore can leave in
      // the attachments array (same bug class as AttachmentList #49624). Without
      // this, the sibling iterations below (a.kind / a.label / a.refText, and the
      // sync step) throw "Cannot read properties of undefined (reading 'refText')"
      // and break the chat surface.
      const attachments = presentComposerAttachments(options?.attachments ?? scope.readAttachments())

      const titlePreview = firstTitlePreview(attachments)

      const preparedTransport = prepareSubmitTransport(rawText, options)

      if (!preparedTransport) {
        return false
      }

      const { transportRaw, bubbleOverride } = preparedTransport
      const visibleText = sanitizeComposerInput(transportRaw).trim()

      // Refs are recomputed after sync (file.attach rewrites @file: refs to
      // workspace-relative paths the remote gateway can resolve). Seed the
      // optimistic message with the pre-sync refs, then rewrite once synced.
      // Images paint a bounded preview and record their resend source (sentAttachmentRefs).
      let attachmentRefs = sentAttachmentRefs(attachments)

      const buildContextText = (atts: ComposerAttachment[]) => contextTextFor(atts, visibleText)

      // Queue drains fire on the busy→false settle edge, where busyRef (synced
      // from $busy by a separate effect) may still read true — honoring it would
      // bounce the drained send. The drain lock serializes them; the user path
      // keeps the guard so a stray Enter mid-turn can't double-submit.
      //
      // The guard reads the TARGET session's busy state (isTargetSessionBusy),
      // not the foreground flag: an explicit target (tile, queue drain) is
      // frequently not the session on screen, so the foreground flag would gate
      // one session's send on another session's turn.
      const { showAcceptedInterrupt, delivery, queueAdmission, serverQueue, blocked } = submissionRoute(
        options, options?.sessionId ?? activeSessionIdRef.current, busyRef.current, selectedStoredSessionIdRef.current
      )

      if (submitHasNothingToSend(blocked, visibleText, attachments)) {
        return false
      }

      // Awaited only when a chip is present, so every other send still leaves in the Enter task.
      const sendsTo = () => options?.storedSessionId ?? selectedStoredSessionIdRef.current

      if (libraryChips(attachments).length > 0 && (await libraryChipsStopSend(attachments, queueAdmission, sendsTo))) {
        return false
      }

      silenceSpokenReply()

      if (opensDeferredOnboarding(options, activeSessionIdRef.current)) {
        return false
      }

      // Barged mid-speech (here or via the voice loop's VAD)? Flag the submit
      // so the backend notes the interruption to the model.
      const interrupted = takeVoicePlaybackInterrupted()

      // Queue drains carry their source session explicitly. A background drain
      // must never inherit the currently selected session after the user moves
      // to another chat.
      let targetStoredSessionId = options?.storedSessionId ?? selectedStoredSessionIdRef.current

      // A cron run's write gate is re-evaluated against its authoritative row
      // right here (#88443): a verdict recorded when the run looked idle
      // must not outlive the run ticking or closing, and a tab restored
      // after a restart (no verdict yet) is gated too. No-op for non-cron
      // sessions. If the user moved to another chat meanwhile, drop the send
      // rather than route it on a stale target — the draft stays.
      if (cronRunWriteGateApplies(targetStoredSessionId)) {
        const viewBeforeGate = selectedStoredSessionIdRef.current

        await refreshCronRunWriteGate(targetStoredSessionId, id =>
          resolveSessionOwner(id).then(owner => getSession(id, profileScopeForSessionOwner(owner)))
        )

        if (selectedStoredSessionIdRef.current !== viewBeforeGate) {
          return false
        }
      }

      // A read-only stored-transcript open (#94724: owner unresolvable under
      // registry topology, or a never-closed cron run the scheduler no longer
      // owns) has no routable live runtime — refuse the send with the
      // explanation rather than minting a prompt on a backend that never owned
      // the session.
      if (isStoredTranscriptReadOnly(targetStoredSessionId)) {
        notify({ kind: 'info', message: copy.readOnlyTranscriptSendBlocked })

        return false
      }

      let targetStartedInCurrentView =
        !targetStoredSessionId || targetStoredSessionId === selectedStoredSessionIdRef.current

      // A queued/background drain whose runtime binding was reaped must NOT
      // inherit the foreground runtime id when its storedSessionId targets a
      // different session — that would land the queued prompt in whichever
      // session the user happens to be viewing (cross-session leak). When the
      // drain is for the current view (no storedSessionId, or it matches the
      // foreground), the foreground runtime is correct and must be kept.
      const isBackgroundQueueDrain = drainsBackgroundSession(options, selectedStoredSessionIdRef.current)

      let sessionId: null | string = options?.sessionId ?? (isBackgroundQueueDrain ? null : activeSessionIdRef.current)

      // A QUEUED runtime id is authoritative ONLY while it still belongs to its
      // stored session. On a session switch the composer's queue key flips with
      // the route while the foreground runtime id lags a resume behind, so a
      // drain can fire with storedSessionId=B but sessionId=A-runtime — and the
      // prompt.submit below would land B's queued prompt (and its whole answer
      // turn) inside A. Verify the pair against the central binding and drop a
      // stale queued id: the targetStoredSessionId resume path below then
      // rebinds the right runtime, exactly as a background drain with an
      // unknown binding does.
      //
      // Scoped to fromQueue on purpose. Only a drain pairs identifiers from two
      // different clocks; every other explicit-target caller resolves both ids
      // in the same tick and is authoritative by construction. A slash skill
      // dispatch into a fresh ⌘T tab (slash.ts) passes exactly this shape —
      // sessionId=tab-runtime, storedSessionId=tab-stored, no central binding
      // recorded yet — so an unscoped check would null the target and silently
      // drop the kickoff.
      //
      // The identity pair (storedSessionId === sessionId) is the fresh-chat
      // fallback — an unpersisted conversation's queue key IS its runtime id,
      // so it has no central binding to check against and is left untouched.
      if (
        options?.fromQueue &&
        options.sessionId &&
        options.storedSessionId &&
        options.storedSessionId !== options.sessionId
      ) {
        const boundRuntimeId = getRuntimeIdForStoredSession(options.storedSessionId)

        if (boundRuntimeId !== options.sessionId) {
          sessionId = boundRuntimeId
        }
      }

      // Pin the foreground session context for the whole async submit pipeline.
      // Without this, a fast session switch during session.resume / file.attach
      // can redirect the user's text into a different chat (#54527). Mutable —
      // not const — because a new-chat submit legitimately re-homes to the
      // session it creates (see the re-pin after createBackendSessionForSend).
      const startingActiveSessionId = activeSessionIdRef.current
      const selectedStoredSessionId = selectedStoredSessionIdRef.current
      const routedStoredSessionId = getRoutedStoredSessionId()

      const routedRuntimeId = routedStoredSessionId ? getRuntimeIdForStoredSession(routedStoredSessionId) : null

      const routedSessionNeedsResume = Boolean(
        routedStoredSessionId &&
        (selectedStoredSessionId !== routedStoredSessionId ||
          !startingActiveSessionId ||
          startingActiveSessionId !== routedRuntimeId)
      )

      // For an ordinary foreground submit, the durable route is the authority
      // when renderer selection publication is stale after reconnect. Pin the
      // operation to that route before any recovery; explicit queue/tile targets
      // remain authoritative and never inherit the foreground route.
      if (!options?.storedSessionId && routedSessionNeedsResume && routedStoredSessionId) {
        targetStoredSessionId = routedStoredSessionId
        targetStartedInCurrentView = true
      }

      let captured = options?.destination ?? captureAmbientDestination(targetStoredSessionId ?? sessionId, ambientRequestGateway)

      const retryKeyForTarget = () =>
        preparedSubmissionKey(
          resolveComposerSessionKey(targetStoredSessionId ?? sessionId, $sessions.get()),
          captured,
          rawText,
          attachments,
          options
        )

      let startingRouteToken = getRouteToken()
      let retained: PreparedSubmission | undefined
      let retainedKey: string | undefined

      try {
        // An existing chat whose owner only the async probe can name must be
        // resolved before the retry journal and optimistic scope are built from
        // its source; known owners and drafts stay synchronous.
        if (shouldSettleAmbientOwner(captured, options?.destination)) {
          captured = await settleAmbientOwner(captured, ambientRequestGateway, sessionId)
        }

        const adoption = adoptionForRetry(options?.submission_id, retryKeyForTarget)
        const adopted = adoption && (await adoption)

        retained = adopted?.entry
        retainedKey = adopted?.key

        // A legacy send has no deduplication identity. After an ambiguous ACK even an upgraded server cannot
        // safely admit it under the saved ID, so the retry is refused once, visibly, and the entry is retired:
        // sending the words again afterwards is the user's informed new turn.
        if (retained?.legacyAttempted && retainedKey) {
          options?.onResendUnsafe?.()
          await removePreparedSubmission(retainedKey, retained.id).catch(error => console.warn('[prepared-submission-retire]', error))
          notify({ kind: 'warning', durationMs: 0, title: copy.promptFailed, message: translateNow('promptNotices.legacySendUnconfirmed') })

          return false
        }
      } catch (err) {
        notifySendError(options, err, copy.promptFailed)

        return false
      }

      if (exceedsImageLimit(retained, attachments, serverQueue)) {
        return false
      }

      let destination = retained
        ? captureRetainedDestination(retained, captured, targetStoredSessionId ?? sessionId, ambientRequestGateway)
        : captured

      const submissionId = retained?.id ?? options?.submission_id ?? randomUuid()

      let startingStoredSessionId = routedSessionNeedsResume
        ? routedStoredSessionId
        : (selectedStoredSessionId ?? routedStoredSessionId)

      // Selection publishes independently from the durable route. Keep its
      // entry snapshot as the drift baseline instead of rewriting history to
      // the routed target: an already-stale ref is not evidence that the user
      // switched chats while this submit was in flight.
      let startingSelectedStoredSessionId = selectedStoredSessionId

      // Reason string (or null) for why the session context genuinely drifted
      // under this in-flight submit. sessionContextDrift ignores the churn a
      // busy gateway produces (selection null-resets on a gateway/profile
      // switch, search/hash-only route changes, background active-ref
      // retargets) so a second-session send doesn't silently abort — it fires
      // only on a real move to a DIFFERENT chat. Reads the live refs/route each
      // call and measures against the (mutable) baseline, which is re-pinned to
      // the created chat after createBackendSessionForSend. submitTargetStoredId
      // is the stored session this submit targets, so a move ONTO it (the
      // pipeline's own re-home) is never counted as drift.
      const sessionDriftReason = (): string | null =>
        targetStartedInCurrentView
          ? sessionContextDrift({
              startRouteToken: startingRouteToken,
              nowRouteToken: getRouteToken(),
              startSelectedStoredId: startingSelectedStoredSessionId,
              nowSelectedStoredId: selectedStoredSessionIdRef.current,
              submitTargetStoredId: startingStoredSessionId,
              composerScope: options?.composerScope,
              // The composer keys drafts/attachments on the durable lineage
              // root (survives auto-compression tip rotation), while
              // startingStoredSessionId is the live tip — resolve the target
              // into the same lineage-root domain before comparing, or every
              // submit into a session that has ever compressed would
              // false-positive-abort.
              submitTargetComposerScope: resolveComposerSessionKey(startingStoredSessionId, $sessions.get())
            })
          : null

      const targetIsCurrentView = (): boolean => targetStartedInCurrentView && !sessionDriftReason()

      // One submit in flight per session — drop any concurrent re-fire so a
      // stalled turn can't stack the same prompt into multiple real turns. The
      // foreground ChatBar and background drainers can briefly overlap during a
      // session switch; this per-session lock makes that safe.
      const submitLockKey = targetStoredSessionId || sessionId || startingActiveSessionId || '__pending_new__'

      if (!acquireSubmitInFlight(submitLockKey)) {
        return false
      }

      let submitLockReleased = false

      const releaseSubmitLock = () => {
        if (!submitLockReleased) {
          submitLockReleased = true
          releaseSubmitInFlight(submitLockKey)
        }
      }

      const optimisticId = `user-${submissionId}`

      // What the bubble shows. A `/skill` send carries the whole expanded
      // skill body as its text — model-facing scaffolding — so the dispatcher
      // hands us the invocation to render instead. Everything else shows what
      // was typed.
      const bubbleText = bubbleOverride ?? visibleText
      // Keep the user-send boundary stable when later ref resolution rewrites
      // the optimistic bubble in place.
      const submittedAt = Date.now() / 1000

      const buildUserMessage = (): ChatMessage => ({
        id: optimisticId,
        role: 'user',
        parts: [textPart(bubbleText || (attachmentRefs.length ? '' : attachments.map(a => a.label).join(', ')))],
        timestamp: submittedAt,
        attachmentRefs,
        submissionId,
        // Said aloud as an aside's follow-up: the row the backend stores carries the same flag.
        ...(options?.voiceAside && { voiceAside: true as const }),
        // The quote header paints immediately; the stored row carries the same metadata.
        ...(options?.replyTo && { replyTo: options.replyTo })
      })

      const releaseBusy = () => {
        releaseSubmitLock()

        if (!queueAdmission && targetIsCurrentView()) {
          setMutableRef(busyRef, false)
          scope.setBusy(false)
          scope.setAwaitingResponse(false)
        }
      }

      const seedTurn = (state: ClientSessionState) =>
        seedSubmitTurn(state, enteredAt, optimisticId, options?.displayKind === 'hidden' ? null : buildUserMessage)

      // Idempotent optimistic insert — re-running with the resolved sessionId
      // after createBackendSessionForSend just overwrites with the same id.
      const seedOptimistic = (sid: string | null, initial = false) => {
        // Once at the user's send, including server queue admission. A pane
        // awaiting resume registers its surface id instead of a live runtime.
        const scrollId = options?.composerScrollSurface ?? sid
        if (initial && scrollId && !options?.fromQueue && options?.displayKind !== 'hidden' && targetIsCurrentView()) {
          requestScrollToBottom(scrollId, 'submit')
        }

        if (queueAdmission) {
          return
        }

        if (!sid) {
          if (targetIsCurrentView()) {
            scope.setMessages(current => [...current, buildUserMessage()])
            setTurnStartedAt(enteredAt)
          }
          return
        }

        // Recents jump on send — not stream start, not turn resolve.
        const activity = bubbleText.trim() ? { preview: bubbleText.trim() } : undefined
        touchSessionActivity(sid, activity)
        // The busy flag below lands before the turn's first event: name its
        // backend now, or the sidebar reads this turn as another gateway's.
        recordSessionSubmitScope(sid, destination.source)
        noteDesktopChatSession(sid)

        if (targetStoredSessionId && targetStoredSessionId !== sid) {
          touchSessionActivity(targetStoredSessionId, activity)
        }

        updateSessionState(sid, seedTurn, targetStoredSessionId)
      }

      // After sync rewrites refs, refresh the optimistic message in place so the
      // transcript shows the resolved @file: ref rather than the local path.
      // Sync replaces blob: previews with workspace-resolvable refs, so any
      // blob: URL the rewritten refs no longer retain is this consumer's last
      // reference — release it (#63682 ownership handoff).
      const rewriteOptimistic = (sid: string, syncedAttachments: ComposerAttachment[] = attachments) => {
        revokeDiscardedAttachmentPreviews(attachments, syncedAttachments)
        updateSessionState(
          sid,
          state => ({
            ...state,
            messages: state.messages.map(message => (message.id === optimisticId ? buildUserMessage() : message))
          }),
          targetStoredSessionId
        )
      }

      const dropOptimistic = (sid: null | string) => {
        if (queueAdmission) {
          return
        }

        // The optimistic bubble is gone, so its blob: previews die with it —
        // unless a rejected-submit restore already re-loaded the attachments
        // into the composer, which re-owns those URLs (#63682 handoff).
        revokeDiscardedAttachmentPreviews(attachments, $composerAttachments.get())

        if (!sid) {
          if (targetIsCurrentView()) {
            scope.setMessages(current => current.filter(m => m.id !== optimisticId))
          }

          setTurnStartedAt(clearOwnClock(enteredAt))

          return
        }

        updateSessionState(
          sid,
          state => ({
            ...state,
            messages: state.messages.filter(m => m.id !== optimisticId),
            busy: false,
            awaitingResponse: false,
            pendingBranchGroup: null,
            // Retire the submit-time clock seed with the turn it belonged to —
            // only when no live stream claimed it (a queued send aborting must
            // not wipe a running turn's clock).
            turnStartedAt: state.streamId || state.sawAssistantPayload ? state.turnStartedAt : null
          }),
          targetStoredSessionId
        )
      }

      // A new chat's view, held until prompt.submit is on the wire; published, or abandoned on a switch.
      let heldCreatedView: { abandon: () => void; publish: () => boolean } | null = null

      const settleCreatedView = (how: 'abandon' | 'publish') => {
        const held = heldCreatedView
        heldCreatedView = null
        held?.[how]()
      }

      const heldViewRouteMoved = () => heldCreatedView !== null && getRouteToken() !== startingRouteToken

      const abortForSessionSwitch = (optimisticSessionId: null | string): false => {
        settleCreatedView('abandon')
        dropOptimistic(optimisticSessionId)
        releaseBusy()

        return false
      }

      // Foreground-only state: a background queue drain must never write the
      // selected view's busy/awaiting flags or clear its notifications.
      if (!queueAdmission && targetIsCurrentView()) {
        setMutableRef(busyRef, true)
        scope.setBusy(true)
        scope.setAwaitingResponse(true)
        clearNotifications()
      }

      // A route whose selected/runtime binding is incomplete or cross-wired
      // outranks a stale render-time runtime id (often from the previous
      // profile): force the full routed resume path below. An explicit queued
      // runtime id (background drain) is authoritative and is left untouched.
      if (!options?.sessionId && routedSessionNeedsResume) {
        sessionId = null
      }

      // An explicit runtime id (options.sessionId) is authoritative; a stored target needs proof.
      if (!runtimeProvenForTarget(sessionId, options?.sessionId, targetStoredSessionId, runtimeIdByStoredSessionIdRef.current)) {
        sessionId = null
      }

      seedOptimistic(sessionId, true)

      // The URL still names a durable conversation, but a profile
      // swap/reconnect left its volatile session binding incomplete or
      // cross-wired. Run the full profile-aware resume path. Creating here
      // would fork a contextless chat against whichever profile is active.
      // Resolves to the adopted runtime id (null when not adopted yet), or
      // false when the submit must stop.
      const resumeRoutedStoredSession = async (routedId: string): Promise<false | null | string> => {
        try {
          await resumeStoredSession(routedId)
        } catch {
          return abortForSessionSwitch(null)
        }

        const routedResumeDrift = sessionDriftReason()

        if (routedResumeDrift) {
          console.warn('[submit-drift-abort]', routedResumeDrift, { phase: 'post-routed-resume' })

          // The high-level resume may have already published a fresh runtime
          // for this durable session. Don't strand it: record it so the next
          // action targeting this stored session reuses it (#91276).
          const publishedRuntimeId = getRuntimeIdForStoredSession(routedId)

          if (publishedRuntimeId) {
            registerRecoveredRuntime(routedId, publishedRuntimeId)
          }

          return abortForSessionSwitch(null)
        }

        const recoveredRuntimeId = activeSessionIdRef.current
        const validatedRuntimeId = getRuntimeIdForStoredSession(routedId)

        // Adopt the high-level resume only after its renderer-side ownership
        // publications agree. Those refs/caches update independently, so a
        // successful resume can legitimately return before they settle. That
        // is not a failed recovery and not evidence of navigation: leave the
        // runtime unresolved and let the direct, profile-aware session.resume
        // rung below return an authoritative id for this exact durable target.
        if (
          recoveredRuntimeId &&
          recoveredRuntimeId === validatedRuntimeId &&
          selectedStoredSessionIdRef.current === routedId
        ) {
          seedOptimistic(recoveredRuntimeId)

          return recoveredRuntimeId
        }

        return null
      }

      if (!options?.storedSessionId && !sessionId && routedStoredSessionId && routedSessionNeedsResume) {
        const routedRuntimeId = await resumeRoutedStoredSession(routedStoredSessionId)

        if (routedRuntimeId === false) {
          return false
        }

        sessionId = routedRuntimeId
        destination = destinationAfterCreate(destination, routedStoredSessionId, ambientRequestGateway)
      }

      // A target stored session exists but its runtime binding is gone (the
      // live session was orphan-reaped, a timeout/reconnect cleared it, or a
      // background queue drain only has the durable id). Continue that target
      // conversation; only a genuine new-chat draft may create a new session.
      // Resolves to the rebound runtime id, or false when the submit must stop.
      const resumeTargetStoredSession = async (storedId: string): Promise<false | string> => {
        let resumedSessionId: null | string = null

        try {
          // Re-register on the session's OWNING profile — resuming on whichever
          // profile is live would fork the conversation into the wrong DB (#67603).
          // A runtime a previous drift-aborted recovery already minted for this
          // exact stored session is reused instead of resuming again.
          const cachedRuntimeId = takeRecoveredRuntime(storedId)

          const resumed = cachedRuntimeId
            ? { session_id: cachedRuntimeId }
            : await singleFlightSessionResume(storedId, async () => {
                const resumeProfile = await resolveSessionProfile(storedId)

                return destination.requestGateway<{ session_id: string }>('session.resume', {
                  session_id: storedId,
                  source: 'desktop',
                  omit_messages: true,
                  ...(resumeProfile ? { profile: resumeProfile } : {})
                })
              })

          const resumeDrift = sessionDriftReason()

          if (resumeDrift) {
            console.warn('[submit-drift-abort]', resumeDrift, { phase: 'post-resume' })

            // Keep the freshly-bound runtime findable for the next action on
            // this stored session instead of stranding it for the reaper.
            if (resumed?.session_id) {
              registerRecoveredRuntime(storedId, resumed.session_id)
            }

            return abortForSessionSwitch(resumedSessionId)
          }

          if (resumed?.session_id) {
            resumedSessionId = resumed.session_id

            if (targetIsCurrentView()) {
              const paneRuntimeId: string | null = $activeSessionId.get()

              // ChatView renders the state slice named by `$activeSessionId`,
              // while the resumed turn lands in a new runtime slice. Carry
              // only a lineage-matched transcript before moving the pane.
              rebindPaneToResumedRuntime({
                activeSessionIdRef,
                paneState:
                  paneRuntimeId && paneRuntimeId !== resumedSessionId ? $sessionStates.get()[paneRuntimeId] : undefined,
                resumedRuntimeId: resumed.session_id,
                sessions: $sessions.get(),
                storedSessionId: storedId,
                updateSessionState
              })
            }
          }
        } catch {
          // A target stored conversation is not a new-chat draft. If its
          // runtime cannot be rebound, stop here rather than silently replacing
          // it with a contextless session (#55578). For a background/queued
          // drain this abort is a no-op on foreground state (both helpers are
          // targetIsCurrentView-guarded) and simply drops the queued send.
          return abortForSessionSwitch(null)
        }

        const resumeSettleDrift = sessionDriftReason()

        if (resumeSettleDrift) {
          console.warn('[submit-drift-abort]', resumeSettleDrift, { phase: 'post-resume-settle' })

          return abortForSessionSwitch(resumedSessionId)
        }

        if (!resumedSessionId) {
          return abortForSessionSwitch(null)
        }

        seedOptimistic(resumedSessionId)

        return resumedSessionId
      }

      if (!sessionId && targetStoredSessionId) {
        const resumedRuntimeId = await resumeTargetStoredSession(targetStoredSessionId)

        if (resumedRuntimeId === false) {
          return false
        }

        sessionId = resumedRuntimeId
        destination = destinationAfterCreate(destination, targetStoredSessionId, ambientRequestGateway)
      }

      // Genuine new-chat draft: create the backend session it submits into.
      // Resolves to the created runtime id, or false when the submit must stop.
      const createSessionForSubmit = async (): Promise<false | string> => {
        let createdId: null | string

        try {
          createdId = await createBackendSessionForSend(bubbleText, {
            onComposerScopeAssigned: options?.onComposerScopeAssigned,
            // Carry the draft's pending turn onto the new runtime before the view moves to it,
            // so the waiting row stays mounted across the handoff instead of blinking out.
            onRuntimeCreated: queueAdmission ? undefined : (sid, stored) => updateSessionState(sid, seedTurn, stored),
            holdViewPublish: (publish, abandon) => {
              heldCreatedView = { publish, abandon }
            }
          })
        } catch (err) {
          dropOptimistic(null)
          releaseBusy()

          if (targetIsCurrentView()) {
            notifySendError(options, err, copy.sessionUnavailable, { askHermes: false })
          }

          return false
        }

        if (!createdId) {
          // createBackendSessionForSend returns null when the user switched
          // sessions mid-create (it closes the orphaned session itself) —
          // abort silently. Anything else is a real failure worth a toast.
          const createNullDrift = sessionDriftReason()

          if (createNullDrift) {
            console.warn('[submit-drift-abort]', createNullDrift, { phase: 'post-create-null' })

            return abortForSessionSwitch(null)
          }

          dropOptimistic(null)
          releaseBusy()

          if (targetIsCurrentView()) {
            notify({
              askHermes: false,
              kind: 'error',
              title: copy.sessionUnavailable,
              message: copy.createSessionFailed,
              // The words went back to the draft they were sent from; once that was replaced, no composer shows it.
              ...(options?.displayKind === 'hidden'
                ? {}
                : { action: { label: translateNow('common.copy'), onClick: () => void writeClipboardText(bubbleText) } })
            })
          }

          return false
        }

        // A successful create re-homes selection and route onto the chat it
        // just minted. A background stream can still retarget the active
        // runtime ref during that window (#47709). That ref mismatch is not
        // a user switch when the route, selection, and stored→runtime map
        // still name this create. A real switch moves route and selection
        // onto a different chat, and that path still aborts. A held view has not navigated yet, so
        // a route that moved since Enter is the user's and gets the same proof.
        if (activeSessionIdRef.current !== createdId || heldViewRouteMoved()) {
          // A background stream retargets only the active runtime (#47709).
          // Route and selection still name the chat create just minted, and
          // that stored id still maps to this runtime. That is not a user
          // switch. A real switch moves the route and selection onto a chat
          // whose runtime is not the id create returned.
          const selection = selectedStoredSessionIdRef.current
          const mapped = selection ? getRuntimeIdForStoredSession(selection) : null
          const routeTarget = routeTargetFromToken(getRouteToken())
          const routeAgrees = routeTarget === null || routeTarget === '__new__' || routeTarget === selection

          if (mapped === createdId && routeAgrees) {
            activeSessionIdRef.current = createdId
          } else {
            return abortForSessionSwitch(createdId)
          }
        }

        // Re-pin the baseline to the created chat for the rest of the
        // pipeline; the closures (seedOptimistic et al) see the new value.
        startingStoredSessionId = selectedStoredSessionIdRef.current
        startingSelectedStoredSessionId = selectedStoredSessionIdRef.current
        startingRouteToken = getRouteToken()
        // The target too: it was captured BEFORE the create (null for a fresh
        // draft) and seedOptimistic hands it to updateSessionState as the
        // stored id, which the state cache reads as a deliberate DETACH — so
        // the freshly bound stored↔runtime mapping was severed the moment the
        // chat existed. Every later session-scoped RPC then failed to
        // translate the runtime id to the stored id, never saw the session's
        // tile route / owner hint / row, probed REST by a runtime id, and fell
        // to the ambient socket — the fresh-chat owner loss behind #94071.
        targetStoredSessionId = selectedStoredSessionIdRef.current

        const held = heldCreatedView

        if (held) {
          heldCreatedView = {
            abandon: held.abandon,
            publish: () => {
              seedOptimistic(createdId) // Either way: the prompt is on the wire, the turn is live.
              const published = held.publish()
              startingRouteToken = getRouteToken() // Where the publication moved to: our own baseline.

              return published
            }
          }
        } else {
          seedOptimistic(createdId)
        }

        return createdId
      }

      if (!sessionId) {
        const createdRuntimeId = await createSessionForSubmit()

        if (createdRuntimeId === false) {
          return false
        }

        sessionId = createdRuntimeId
        destination = destinationAfterCreate(destination, targetStoredSessionId ?? sessionId, ambientRequestGateway)
      }

      let acceptedByServer = false
      let releaseStaging: (() => void) | undefined
      try {
        // Attach may recover a stale runtime before prompt.submit; use the live id it returns.
        let attachResult = attachmentsAlreadyStaged(sessionId, attachments, retained)

        if (!attachResult) {
          settleCreatedView('publish') // Uploads wait; a held new-chat view goes up first.
          releaseStaging = await retainForStaging(destination.owner, !options?.automatic)
          attachResult = await syncAttachmentsForSubmit(sessionId, attachments, {
            updateComposerAttachments: usingComposerAttachments,
            storedSessionId: targetStoredSessionId,
            requestGateway: destination.requestGateway
          })
        }

        const syncedAttachments = attachResult.attachments
        const liveSessionId = attachResult.sessionId

        sessionId = liveSessionId

        const attachmentsDrift = sessionDriftReason()

        if (attachmentsDrift) {
          console.warn('[submit-drift-abort]', attachmentsDrift, { phase: 'post-attachments' })

          return abortForSessionSwitch(liveSessionId)
        }

        // Rewrite the optimistic message + prompt text with the synced refs (@file: paths that resolve
        // in the gateway's workspace; an image's resend source becomes its staged copy).
        attachmentRefs = sentAttachmentRefs(syncedAttachments, true)
        rewriteOptimistic(liveSessionId, syncedAttachments)
        const text = retained?.text ?? buildContextText(syncedAttachments)

        // No pre-send stale-transcript guard (removed on main, fcfc5c66ede):
        // windows on one backend share the live session and turns are
        // serialized, so a send from a window behind its chat cannot fork it.
        const pending = { id: submissionId, text, displayText: options?.displayText, sentAttachments: toSentAttachments(syncedAttachments) }
        const journalSession = targetStoredSessionId ?? liveSessionId

        journalOwnSend(journalSession, pending)

        const imageAttachments = syncedAttachments
          .filter(attachment => (attachment.kind === 'image' || isMediaAttachmentKind(attachment.kind)) && attachment.mime)
          .map(attachment => ({ path: attachment.path!, mime: attachment.mime! }))

        const submitParams = (targetId: string) => ({
          session_id: targetId,
          text,
          submission_id: submissionId,
          ...agentOnlyTextParam(text, options),
          ...(imageAttachments.length && { attachments: imageAttachments }),
          ...(interrupted && { interrupted }),
          // Off-screen widget intent: the gateway types the persisted user
          // row display_kind=hidden so no client renders it as a bubble.
          ...(options?.displayKind === 'hidden' && { display_kind: 'hidden' }),
          ...(options?.goalResume && { goal_resume: options.goalResume }),
          // Typed into the floating HUD, so the user is looking at another app
          // rather than at Hermes. The gateway turns this into a per-turn hint
          // to read the window underneath and work in it.
          ...($hudMode.get() && { surface: 'hud' }),
          // A GPT-Live delegation: the text is a voice transcript and the reply
          // will be spoken by the voice model. Wins over HUD for this turn; `hud_origin` keeps
          // where it was spoken.
          ...(options?.surface && { surface: options.surface }),
          ...(options?.surface && $hudMode.get() && { hud_origin: true }),
          ...(options?.surface && options.voiceContext && { voice_context: options.voiceContext }),
          ...(options?.voiceTurn && { voice_turn: true }),
          ...(options?.voiceAside && { voice_aside: options.voiceAside }),
          // A queue drain is a "run after" message, never a live-turn
          // correction. The flag tells the gateway's busy path to hold it for
          // the next turn untouched — without it, losing the settle race
          // (client saw idle, server still unwinding) redirects or interrupts
          // the live turn with text the user explicitly queued.
          ...delivery,
          ...(options?.replyTo && { reply_to: replyToWire(options.replyTo) }),
          ...(titlePreview && { title_preview: titlePreview })
        })

        const prepared: NonNullable<typeof retained> = retained ?? {
          id: submissionId,
          owner: destination.owner ?? sameAuthorityPublishedOwner(destination, targetStoredSessionId, ambientRequestGateway),
          displayText: options?.displayText,
          attachments: syncedAttachments,
          text,
          params: submitParams(liveSessionId)
        }

        // The journal write rides beside the send instead of ahead of it (journalPreparedSubmission),
        // only where a crash before it lands can lose nothing (sendSurvivesUnjournaled).
        const journaled = journalPreparedSubmission(retainedKey, retryKeyForTarget, prepared)
        if (!sendSurvivesUnjournaled(prepared, rawText, options, Boolean(retained))) { await journaled }

        if (sessionDriftReason()) {
          return abortForSessionSwitch(liveSessionId)
        }

        const sendPrompt = createPromptSender(destination.requestGateway, options)
        let legacyAccepted = false
        // The identity the backend actually accepted: the live runtime id,
        // replaced below when a stale binding was recovered.
        let acceptedRuntimeSessionId = liveSessionId
        // Hoisted out of the recovery call so the acceptance report can name
        // the durable session even when no recovery was needed. The explicit
        // target only: a drain must never recover into the chat on screen.
        const recoverStoredSessionId = targetStoredSessionId

        try {
          const submitted = withSessionNotFoundResume<SubmitReceipt>(
            sessionId,
            recoverStoredSessionId,
            liveId =>
              withSessionBusyRetry(async () => {
                // Recovery can re-enter this callback within the same submit.
                // An identityless write cannot be deduplicated after a lost ACK.
                if (prepared.legacyAttempted) {
                  throw new Error('Legacy submission acknowledgement is unknown; automatic retry is unsafe')
                }

                const params: Record<string, unknown> = { ...prepared.params, session_id: liveId }

                try {
                  return await submitWithAgentNoteFallback(params, sent =>
                    submitWithReplyToFallback(sent, sendPrompt)
                  )
                } catch (error) {
                  // A retry whose payload no longer matches its admitted original (an attachment send
                  // offered back as text) is that original: settled as the dedupe it is, no new turn.
                  if (isAdmittedSubmissionConflict(error)) {
                    return { status: 'terminal', submission_id: submissionId }
                  }

                  // 4094 is an explicit PRE-admission capability refusal; 4000 is the
                  // legacy `hermes serve` contract refusing `submission_id` as an unknown
                  // key (version skew) before any handler ran. Both are pre-admission and
                  // safe to retry identityless. Never downgrade on a timeout, malformed
                  // ACK or an ambiguous retry.
                  if (!isPreAdmissionRefusal(error) || prepared.legacyAttempted) {
                    throw error
                  }

                  prepared.legacyAttempted = true
                  await writePreparedSubmission(await journaled, prepared)
                  const { submission_id: _id, ...legacyParams } = params

                  let result: SubmitReceipt

                  try {
                    result = await submitWithAgentNoteFallback(legacyParams, sent =>
                      submitWithReplyToFallback(sent, sendPrompt)
                    )
                  } catch (legacyError) {
                    // A refusal is an answer: nothing ran under this identityless send, so the busy retry and the
                    // stale-runtime recovery around it may offer it again (a queued message, backend restarted).
                    if (isDefiniteSendRefusal(legacyError)) {
                      prepared.legacyAttempted = false
                      await writePreparedSubmission(await journaled, prepared)
                    }

                    throw legacyError
                  }

                  legacyAccepted = true

                  return result
                }
              }),
            {
              requestGateway: destination.requestGateway,
              driftReason: sessionDriftReason,
              onRecovered: recoveredId => {
                if (onRuntimeRecovered) {
                  onRuntimeRecovered(recoveredId)
                } else {
                  // Publish stored-to-runtime ownership before retrying the
                  // session-scoped request. The window router needs this
                  // binding to keep a recovered remote runtime on the gateway
                  // that owns its durable session.
                  if (recoverStoredSessionId) {
                    updateSessionState(recoveredId, state => state, recoverStoredSessionId)
                  }

                  if (targetIsCurrentView()) {
                    activeSessionIdRef.current = recoveredId
                    setActiveSessionId(recoveredId)
                  }
                }
              }
            },
            // A starved backend loop (#55578 symptom d) rejects the submit even
            // though the stored session is fine — recover it like a dead id
            // instead of erroring out and losing the session binding.
            { alsoTimeout: true }
          )

          settleCreatedView('publish') // The prompt frame left synchronously above.
          const { result, sessionId: receiptSessionId } = await submitted

          // Validate the admission receipt and bind it to the optimistic bubble.
          // Returns false when the receipt is not this send's admission.
          const applySubmitReceipt = (result: SubmitReceipt, receiptSessionId: string): boolean => {
            if (isNoTurnReceipt(legacyAccepted, result)) {
              // A typed voice stop or a stale local goal resume settled without admitting a turn.
              dropOptimistic(receiptSessionId)
              releaseBusy()

              return true
            }

            if (
              !legacyAccepted &&
              ((result?.submission_id ?? result?.admission_id) !== submissionId ||
                (result?.session_id !== undefined && result.session_id !== receiptSessionId) ||
                !['queued', 'started', 'terminal', 'unknown'].includes(result?.status ?? ''))
            ) {
              dropOptimistic(sessionId)
              releaseBusy()

              return false
            }

            if ((result?.submission_id ?? result?.admission_id) === submissionId) {
              trackPendingSubmission(journalSession, { ...pending, status: result.status })

              // Queued is also the initial receipt for an idle session's first
              // turn. Keep its input and any start event that raced this ACK;
              // explicit queue-only sends never inserted an optimistic bubble.
              // An exact retry of an admission the owner lost mid-turn answers `unknown`: it was
              // admitted (never replay it) and no turn will run. Keep the bubble; the pending
              // fanout's lost card offers Discard (prompt.resolve_unknown).
              if (result.status === 'terminal' || result.status === 'unknown') {
                // Deduplication does not start a turn or promise another terminal
                // event. Remove our duplicate bubble, but preserve any live turn
                // that an owner event established while the receipt was in flight.
                const next = updateSessionState(
                  receiptSessionId,
                  state => ({
                    ...state,
                    messages: result.status === 'unknown' ? state.messages : state.messages.filter(message => message.id !== optimisticId),
                    ...(!state.turnLive &&
                      !state.streamId &&
                      !state.sawAssistantPayload && {
                        busy: false,
                        awaitingResponse: false,
                        pendingBranchGroup: null,
                        turnStartedAt: null
                      })
                  }),
                  targetStoredSessionId
                )

                if (!next.busy && !next.awaitingResponse) {
                  releaseBusy()
                }
              }
            }

            // RT-37: forwarded to the gateway owner's FIFO; its queued-row card stands for the send.
            if (isForwardedReceipt(legacyAccepted, result)) {
              abortForSessionSwitch(sessionId)
            }

            const rowId = result?.user_row_id

            if (typeof rowId === 'number' && Number.isSafeInteger(rowId) && rowId > 0) {
              // The worker may finish before this acknowledgement arrives. Bind
              // only this send's optimistic occurrence; never reset live state or
              // assume the newest user row still belongs to this RPC.
              updateSessionState(receiptSessionId, state => {
                const index = state.messages.findIndex(
                  message => message.id === optimisticId && message.role === 'user'
                )

                if (index < 0 || state.messages[index].rowId === rowId) {
                  return state
                }

                return {
                  ...state,
                  messages: state.messages.map((message, i) => (i === index ? { ...message, rowId } : message))
                }
              })
            }

            return true
          }

          if (!applySubmitReceipt(result, receiptSessionId)) {
            options?.onDeliveryUnknown?.()
            return false
          }

          acceptedRuntimeSessionId = receiptSessionId
          acceptedByServer = true
          showAcceptedInterrupt(result, receiptSessionId, targetStoredSessionId, updateSessionState, seedTurn)
          noteAcceptedPromptSubmit(receiptSessionId, enteredAt, result, queueAdmission, legacyAccepted)
        } catch (firstErr) {
          if (firstErr instanceof SessionRecoveryAborted) {
            console.warn('[submit-drift-abort]', firstErr.reason, { phase: 'post-resume-retry' })

            return abortForSessionSwitch(sessionId)
          }

          return await handleSubmitError(firstErr, journaled, {
            prepared, journalSession, sessionId, options, queueAdmission, targetStoredSessionId, updateSessionState,
            dropOptimistic, releaseBusy, targetIsCurrentView
          })
        }

        // The gateway admitted it: a failed journal retirement (ENOSPC/EIO) must not report a
        // delivered prompt as failed and invite a resend. The identity is tombstoned first, so the
        // stale entry is never adopted again — not after a reload either.
        await journaled
          .then(retryKey => removePreparedSubmission(retryKey, prepared.id))
          .catch(error => console.warn('[prepared-submission-retire]', error))

        // The prompt is now accepted. Report the EXACT identity it landed on
        // (recovered id included) so a caller that must prove delivery — the
        // Quick Entry bridge — never guesses the foreground session. Fires
        // before the local cleanup below: acceptance is already true even if a
        // later local step throws.
        options?.onAccepted?.({
          runtimeSessionId: acceptedRuntimeSessionId,
          storedSessionId: recoverStoredSessionId ?? null
        })

        if (usingComposerAttachments) {
          // A submit owns only the occurrences that actually reached the
          // gateway. Tokenized chips match across staging clones; legacy chips
          // match by exact object identity, so a newer same-id replacement is
          // preserved while the staged object for a submitted file is removed.
          scope.removeAttachments(syncedAttachments)
        }

        // Submit landed — the turn now runs (busy stays true), but the submit
        // window is closed, so release the lock for the next (sequential) send.
        releaseSubmitLock()

        return true
      } catch (err) {
        settleCreatedView('publish')

        return handleSubmitCatch({
          acceptedByServer,
          attachments,
          copy,
          dropOptimistic,
          err,
          failedSessionId: sessionId,
          options,
          queueAdmission,
          releaseBusy,
          releaseSubmitLock,
          scope,
          targetIsCurrentView,
          targetStoredSessionId,
          updateSessionState,
          usingComposerAttachments
        })
      } finally {
        releaseStaging?.()
      }
    },
    [
      activeSessionIdRef,
      busyRef,
      copy,
      createBackendSessionForSend,
      getRoutedStoredSessionId,
      getRuntimeIdForStoredSession,
      getRouteToken,
      onRuntimeRecovered,
      ambientRequestGateway,
      runtimeIdByStoredSessionIdRef,
      resumeStoredSession,
      scope,
      selectedStoredSessionIdRef,
      syncAttachmentsForSubmit,
      updateSessionState
    ]
  )
}
