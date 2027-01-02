import { type BillingBlock, mergeUsage, registryBackendScopeKey } from '@hermes/shared'

import { routeSessionId, routeSessionOwnerFromHash, sessionRoute } from '@/app/routes'
import { noteTurnSettled } from '@/app/session/hooks/use-session-actions/settled-turns'
import type { ClientSessionState } from '@/app/types'
import { burstVibeHearts } from '@/components/chat/vibe-hearts'
import { translateNow } from '@/i18n'
import {
  type ChatMessage,
  type GatewayEventPayload,
  markQueuedPromptStarted,
  textPart,
  toChatMessages,
  userTurnAttachmentRefs
} from '@/lib/chat-messages'
import { statedStopReason } from '@/lib/chat-messages/interrupt-reason'
import { coerceGatewayText, coerceThinkingText, splitRuntimeFooter } from '@/lib/chat-runtime'
import { playCompletionSound } from '@/lib/completion-sound'
import { parseErrorSurface } from '@/lib/error-surface'
import { executionAdmission } from '@/lib/execution-authority'
import { triggerHaptic } from '@/lib/haptics'
import {
  billingCtaLabel,
  billingToastId,
  clearBillingBlock,
  runBillingRecovery,
  setBillingBlock
} from '@/store/billing-block'
import { checkBillingRecovery } from '@/store/billing-recovery'
import { clearSettledClarifyRequest } from '@/store/clarify'
import { setSessionCompacting } from '@/store/compaction'
import { refreshBackgroundProcesses } from '@/store/composer-status'
import { noteFreeTierTurnComplete } from '@/store/free-tier-sign-in'
import { notify } from '@/store/notifications'
import { continueReplyPause, endContinuedReplyPause, markReplyPaused } from '@/store/paused-replies'
import { flashPetActivity, markPetUnread, setPetActivity } from '@/store/pet'
import { freeAgentTab } from '@/store/preview-agent-tab'
import { clearAllPrompts } from '@/store/prompts'
import { providerWaitText, setSessionFinishing, setSessionModelThinking, setSessionProviderWait } from '@/store/provider-wait'
import { requestRoute } from '@/store/recovery-requests'
import { takeSentSubmission } from '@/store/sent-submissions'
import { setCurrentUsage, setTurnStartedAt } from '@/store/session'
import { refreshSupportedSessionControlAfterTurn } from '@/store/session-control'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $focusedRuntimeId, $sessionStates } from '@/store/session-states'
import { lightDesktopMessagingCompletion } from '@/store/session-unread'
import { noteTaskFinished } from '@/store/starter-ideas'
import { pruneFinishedSessionSubagents } from '@/store/subagents'
import { clearActiveSessionTodos } from '@/store/todos'

import { continueStoppedReply } from '../interrupted-reply'
import { segmentStamp } from '../segment-identity'
import { sendsWaitingBehind } from '../waiting-sends'

import { oweTurnEndReport } from './turn-end-report'
import type { GatewayEventContext } from './types'

function firstBillingLine(text: string): string {
  return (text || '').split('\n')[0]?.trim() ?? ''
}

/** One turn's identity, the same on its start, its end and every later delivery of either: the owner's admission, else
 * (an older gateway) the frame's own stamp. */
function billingTurnId({ event, sessionId }: GatewayEventContext): null | string {
  const { admission_id, replayEpoch, replay_epoch, seq } = event
  const turn = admission_id ?? (typeof seq === 'number' ? `${replay_epoch ?? replayEpoch ?? ''}:${seq}` : null)

  return turn && `${sessionId}:${turn}`
}

/**
 * A turn failed on a billing wall (out of credits / payment required). The
 * gateway forwards the structured descriptor built by `agent/billing_links.py`;
 * we cache it per-session, which drives the out-of-credits banner above the
 * composer. A wall in a session that is NOT on screen also raises one sticky,
 * billing-specific toast — never the generic "Hermes error" — with a smart CTA
 * (Nous → in-app Settings → Billing, other providers → their billing page); on
 * screen the banner and the turn's card carry it, so no toast repeats them.
 */
function surfaceBillingBlock(ctx: GatewayEventContext, sessionId: string, raw: unknown): void {
  if (!raw || typeof raw !== 'object') {
    return
  }

  const block = raw as BillingBlock

  if (typeof block.provider !== 'string') {
    return
  }

  const backend = registryBackendScopeKey(ctx.event.connectionId ?? null, ctx.event.profile ?? null)

  const raised = setBillingBlock(sessionId, block, {
    backend,
    connectionId: ctx.event.connectionId ?? null,
    failureId: billingTurnId(ctx),
    profile: ctx.event.profile ?? 'default'
  })

  if (!raised) {
    return
  }

  void checkBillingRecovery(sessionId)

  // A chat open in its own tab is in front too: the toast would cover its banner's Dismiss.
  if (ctx.isActiveEvent || sessionId === $focusedRuntimeId.get()) {
    return
  }

  const ctaCopy = {
    addCredits: translateNow('billingBlock.addCredits'),
    openBilling: translateNow('billingBlock.openBilling')
  }

  notify({
    // Collapse repeat walls from the same account into one toast.
    id: billingToastId({ backend, block }),
    kind: 'warning',
    icon: 'credit-card',
    title: block.is_nous
      ? translateNow('billingBlock.titleNous')
      : translateNow('billingBlock.titleProvider', block.provider_label),
    message: firstBillingLine(block.message) || translateNow('billingBlock.fallbackMessage'),
    // Sticky: a credit wall blocks every turn until resolved.
    durationMs: 0,
    action: { label: billingCtaLabel(block, ctaCopy), onClick: () => runBillingRecovery(block) }
  })
}

/** Terminal error frames (status "error") carry the failure in structured
 *  fields: `error` is the message, `partial` marks `text` as streamed output to
 *  keep rather than the error string, and `error_surface` (newer gateways)
 *  names the failing layer for the card. */
function turnFailure(payload: GatewayEventPayload | undefined, finalText: string) {
  if (payload?.status !== 'error') {
    return undefined
  }

  const error = coerceGatewayText(payload.error).trim() || finalText || 'Hermes reported an error'

  return {
    error,
    partial: Boolean(payload.partial),
    surface: parseErrorSurface(payload.error_surface, error)
  }
}

function appendMoaReference(ctx: GatewayEventContext, sessionId: string): void {
  const { deps, payload, occurredAt } = ctx
  const label = coerceGatewayText(payload?.label) || 'reference'
  const idx = typeof payload?.index === 'number' ? payload.index : undefined
  const cnt = typeof payload?.count === 'number' ? payload.count : undefined
  const header = idx && cnt ? `◇ Reference ${idx}/${cnt} — ${label}` : `◇ Reference — ${label}`
  const body = coerceThinkingText(payload?.text)
  const text = `${header}\n${body}\n\n`

  if (idx === undefined || idx <= 1) {
    // First reference: clear any stale reasoning left over from
    // before this turn's references start, same as before.
    deps.appendReasoningDelta(sessionId, text, true, occurredAt)

    return
  }

  // Later references must accumulate, not replace — otherwise
  // each new reference wipes out the ones already shown (#64658).
  // Queue-then-flush (rather than the streamed/batched queue path)
  // applies it immediately, since each reference arrives as one
  // complete block rather than incremental tokens. reasoning.delta
  // cannot be mid-flight here: MoAChatCompletions.reference_callback
  // (agent/moa_loop.py) fires "moa.reference" once per reference's
  // already-complete text, with no concurrent token stream for the
  // reference-gathering phase, so there is no in-flight delta to
  // collide with in the shared queue bucket.
  deps.appendReasoningDelta(sessionId, text, false, occurredAt)
  deps.flushQueuedDeltas(sessionId)
}

/** Keyed by session so only one window beeps when several are open. A turn that ended without a reply is quiet. */
function playTurnSound({ payload }: GatewayEventContext, sessionId: string): void {
  if (!payload?.silent) {
    playCompletionSound(sessionId)
  }
}

/** A turn that ended without a reply is stored hidden: the thought it streamed goes too, its tool rows stay. */
function dropSilentThought({ deps, payload }: GatewayEventContext, sessionId: string): void {
  if (payload?.silent) {
    deps.updateSessionState(sessionId, withoutStreamedThought)
  }
}

/** Only this turn's bubbles: the streaming one (or the one a heartbeat already settled) and, while the turn is live,
 *  those after its `message.start`. A progress note seals a bubble early, so one turn can have several. */
function withoutStreamedThought(state: ClientSessionState): ClientSessionState {
  const streamId = state.streamId ?? state.heartbeatSettledStreamId
  const anchor = state.turnLive ? state.messages.findIndex(message => message.id === state.turnAnchorId) : -1

  const messages = state.messages.flatMap((message, index) => {
    const ofThisTurn = (streamId && message.id === streamId) || (anchor >= 0 && index > anchor)

    if (!ofThisTurn || message.role !== 'assistant') {
      return [message]
    }

    const parts = message.parts.filter(part => part.type !== 'reasoning')

    return parts.length ? [{ ...message, parts }] : []
  })

  return { ...state, messages }
}

/** The message/reasoning/MoA streaming family: message.start → deltas →
 *  interim → complete, thinking/reasoning deltas, moa.* progress, reaction. */
/** The stamped completion of a messaging turn Desktop sent decides its unread dot. */
function lightOwnMessagingTurn(runtimeId: string, admissionId: string | undefined, profile?: string) {
  const storedId = $sessionStates.get()[runtimeId]?.storedSessionId ?? runtimeId
  lightDesktopMessagingCompletion(storedId, admissionId, storedId === $focusedStoredSessionId.get(), profile)
}

// Sessions whose running turn this window sent (its start named a submission `noteSentSubmission` took).
const turnsSentHere = new Set<string>()

/** A reply typed into a scheduled job's chat runs in a new one: the window that typed it follows it
 *  there, once, and only while the job's chat is what it shows. Every other window showing the job
 *  stays put with the pointer note. */
function followContinuedChat(sessionId: string, continuedSessionId: string | null | undefined): void {
  const sentHere = turnsSentHere.delete(sessionId)

  if (sentHere && continuedSessionId && routeSessionId(window.location.hash.replace(/^#/, ''))) {
    requestRoute(sessionRoute(continuedSessionId, routeSessionOwnerFromHash()))
  }
}

/** The stored chat a runtime session shows (store/paused-replies.ts is keyed by it: a backend restart changes the
 *  runtime id between a paused turn and its continuation). */
function chatOf(ctx: GatewayEventContext, runtimeId: string): string {
  return ctx.deps.sessionStateByRuntimeIdRef.current.get(runtimeId)?.storedSessionId || runtimeId
}

/** Background turns have no optimistic prompt. Render their history card before the first tool. */
function startMessages(
  messages: ChatMessage[],
  { payload, occurredAt }: GatewayEventContext,
  beforeContinue: (messages: ChatMessage[]) => ChatMessage[] = messages => messages
) {
  if (payload?.display_kind === 'process_complete' || payload?.display_kind === 'async_delegation_complete') {
    const notice = toChatMessages([
      {
        role: 'user',
        message_uid: payload.turn_id,
        timestamp: occurredAt,
        content: payload.text ?? '',
        display_kind: payload.display_kind,
        display_metadata: payload.display_text ? { display_text: payload.display_text } : undefined
      }
    ])
    const card = notice[0]

    // A card's id is its turn's identity (`history-synthetic-system-uid-<turn_id>`),
    // so a replay of the same turn must not append a second card. A card hydrated
    // from stored history carries `row-<id>` as its renderer id instead, so match
    // the durable `message_uid` (`turn_id`) too. Matching on words would also drop
    // a different turn's card when two delegations share a goal and summary,
    // hiding its content.
    if (
      card &&
      messages.some(
        message => message.id === card.id || (Boolean(card.messageUid) && message.messageUid === card.messageUid)
      )
    ) {
      return messages
    }

    return messages.concat(notice)
  }
  return continueStoppedReply(beforeContinue(markQueuedPromptStarted(messages)), payload)
}

function matchesTailUserBubble(message: ChatMessage, submissionId: string, awaitingLocalStart: boolean): boolean {
  const isProjection = message.id.startsWith('user-queued-') || message.id.startsWith('user-inflight-')

  if (awaitingLocalStart) {
    if (
      submissionId &&
      message.rowId === undefined &&
      !isProjection &&
      message.submissionId &&
      message.submissionId !== submissionId
    ) {
      return false
    }

    return true
  }

  return message.rowId === undefined && (!submissionId || isProjection)
}

function hasExistingTurnPrompt(
  messages: readonly ChatMessage[],
  submissionId: string,
  awaitingLocalStart: boolean
): boolean {
  if (submissionId) {
    const expectedId = `user-${submissionId}`

    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const message = messages[i]

      if (
        message.role === 'user' &&
        (message.id === expectedId ||
          message.submissionId === submissionId ||
          Boolean(message.submissionIds?.includes(submissionId)))
      ) {
        return true
      }
    }
  }

  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i]

    if (message.hidden) {
      continue
    }

    if (message.role === 'user') {
      return matchesTailUserBubble(message, submissionId, awaitingLocalStart)
    }

    if (awaitingLocalStart && message.role === 'system') {
      continue
    }

    return false
  }

  return false
}

function dedupeAttachmentRefs(extracted: readonly string[] | undefined, wireRefs: readonly string[]): string[] {
  const merged: string[] = []
  const seen = new Set<string>()

  for (const ref of [...(extracted ?? []), ...wireRefs]) {
    if (!seen.has(ref)) {
      seen.add(ref)
      merged.push(ref)
    }
  }

  return merged
}

/** Append a visible user bubble when a peer client (e.g. Mobile) starts a turn on a session
 *  already open here, or a message queued here runs. No-op when this window already holds its bubble.
 *  A deferred prompt is drawn too when the start names its text: settle replaces it with the stored row. */
function appendPeerUserPrompt(
  messages: ChatMessage[],
  payload: GatewayEventPayload | undefined,
  alreadyHasPrompt: boolean,
  admissionId: null | string,
  turnId: string,
  occurredAt: number
): ChatMessage[] {
  if (!payload || payload.display_kind || alreadyHasPrompt) {
    return messages
  }

  const rawText = typeof payload.user_text === 'string' ? payload.user_text : ''
  const wireRefs = Array.isArray(payload.user_attachment_refs)
    ? payload.user_attachment_refs.filter((ref): ref is string => typeof ref === 'string' && ref.trim().length > 0)
    : []

  if (!rawText.trim() && wireRefs.length === 0) {
    return messages
  }

  const submissionId = typeof payload.user_submission_id === 'string' ? payload.user_submission_id.trim() : ''
  const extracted = rawText ? userTurnAttachmentRefs(rawText) : { refs: undefined, text: '' }
  const attachmentRefs = dedupeAttachmentRefs(extracted.refs, wireRefs)
  // A real queue drain can have a queued-* submission id. Never give its bubble
  // the user-queued-* namespace reserved for a projected next-turn placeholder.
  const id =
    submissionId && !submissionId.startsWith('queued-')
      ? `user-${submissionId}`
      : `user-peer-${turnId || admissionId || occurredAt}`

  return [
    ...messages,
    {
      id,
      role: 'user',
      parts: [textPart(extracted.text)],
      timestamp: occurredAt,
      ...(submissionId ? { submissionId } : {}),
      ...(attachmentRefs.length ? { attachmentRefs } : {})
    }
  ]
}

/** message.start: arm the session for a new turn, unless it re-sends the current one. */
function handleMessageStart(ctx: GatewayEventContext): boolean {
  const { deps, payload, sessionId, isActiveEvent } = ctx
  const { compactedTurnRef, flushQueuedDeltas, dropQueuedDeltas, nativeSubagentSessionsRef } = deps
  const { sessionStateByRuntimeIdRef, updateSessionState } = deps

  if (!sessionId) {
    return true
  }

  const turnId = typeof payload?.turn_id === 'string' ? payload.turn_id : ''

  // A re-sent start of the turn this session already has (reconnect replay,
  // a superseded attempt) is not a new occurrence: resetting here would let
  // the turn's re-sent segment paint as a second copy (#144609).
  if (turnId && sessionStateByRuntimeIdRef.current.get(sessionId)?.streamTurnId === turnId) {
    return true
  }

  // Whether this window sent the turn (`followContinuedChat`).
  const submissionId = typeof payload?.user_submission_id === 'string' ? payload.user_submission_id.trim() : ''

  const sentHere = Boolean(submissionId) && takeSentSubmission(submissionId)

  if (sentHere) {
    turnsSentHere.add(sessionId)
  } else {
    turnsSentHere.delete(sessionId)
  }

  // Another client's turn that starts ahead of a message sent here is drawn above it.
  const before = sessionStateByRuntimeIdRef.current.get(sessionId)
  const waitingSendIds = sentHere ? [] : sendsWaitingBehind(before, submissionId)

  if (waitingSendIds.length || before?.waitingSendIds?.length) {
    updateSessionState(sessionId, state => ({ ...state, waitingSendIds }))
  }

  // Turn-boundary orphan drop (#119543): when no turn is live, anything
  // still queued belongs to a turn that already ended (a delta reordered
  // behind its own complete or heartbeat). Flushing it would seed a bubble
  // the new turn inherits, painting a stale duplicate of the previous
  // reply. A still-live previous turn (steer) keeps the flush: those bytes
  // are real output of the bubble on screen.
  if (sessionStateByRuntimeIdRef.current.get(sessionId)?.turnLive) {
    flushQueuedDeltas(sessionId)
  } else {
    dropQueuedDeltas(sessionId)
  }

  pruneFinishedSessionSubagents(sessionId)
  freeAgentTab(sessionId)
  // The turn a pause was waiting for (or any other) has started: the reply goes on, and a send still
  // waits for this turn to end (store/paused-replies.ts).
  continueReplyPause(chatOf(ctx, sessionId))
  setSessionCompacting(sessionId, false)
  compactedTurnRef.current.delete(sessionId)
  nativeSubagentSessionsRef.current.delete(sessionId)
  // A fresh turn on this session optimistically clears its billing wall;
  // if credits are still exhausted the next failure re-raises it.
  clearBillingBlock(sessionId, billingTurnId(ctx))

  if (isActiveEvent) {
    triggerHaptic('streamStart')
  }

  // Submit→accept latency: seedOptimistic armed the clock at Enter; this
  // event is the backend accepting the turn. Debug-only visibility into
  // how long the arm actually took (the "no progress box for seconds"
  // complaint) — reads the pre-update cache, costs nothing when clean.
  const seededAt = sessionStateByRuntimeIdRef.current.get(sessionId)?.turnStartedAt

  if (typeof seededAt === 'number') {
    console.debug('[turn-accept-latency]', { sessionId, ms: Date.now() - seededAt })
  }

  updateSessionState(sessionId, state => {
    // If the user clicked Stop (cancelRun set interrupted=true), don't
    // let a stale message.start from a chained turn (goal follow-up,
    // completion drain) or an in-flight LLM response re-arm busy.
    // The interrupt is user intent — the backend's cooperative cancel
    // may not have propagated yet, so its events are stale. The turn's
    // finally block will emit session.info with running=false to clear
    // busy for real once the agent loop actually exits.
    if (state.interrupted) {
      return state
    }

    // A projected queued prompt drawn before this start is this turn's
    // prompt from here on, even while its row is still on screen. A peer
    // client's human prompt arrives here before continueStoppedReply so it
    // keeps any preceding stopped mark intact.
    const admissionId = executionAdmission(ctx.event)
    const startedMessages = markQueuedPromptStarted(state.messages)
    const alreadyHasPrompt =
      (state.adoptedRunningTurn && state.turnLive) ||
      hasExistingTurnPrompt(startedMessages, submissionId, state.awaitingResponse && !state.turnLive)
    const messages = startMessages(state.messages, ctx, messages =>
      appendPeerUserPrompt(messages, payload, alreadyHasPrompt, admissionId, turnId, ctx.occurredAt)
    )
    const serverStartAdmissionId = state.turnStartedAt === null && !ctx.event.replayed ? admissionId : null

    return {
      ...state,
      messages,
      adoptedRunningTurn: state.adoptedRunningTurn || (payload?.user_prompt_deferred === true && !alreadyHasPrompt),
      // A compiled queue batch defers its joined prompt to stored history. This
      // window may still hold an optimistic bubble for the batch's FIRST send,
      // which does not cover the later sends, so settle must hydrate even though
      // a prompt is on screen (`hasMissingReceiptUserRow` alone would skip it).
      deferredBatchPrompt: payload?.user_prompt_deferred === true && payload?.user_prompt_batch === true,
      turnAnchorId: messages.at(-1)?.id ?? null,
      turnAnchorAdmissionId: admissionId,
      failedTurnMessageId: null,
      busy: true,
      awaitingResponse: true,
      sawAssistantPayload: false,
      interrupted: false,
      interruptedByUser: false,
      interimBoundaryPending: false,
      // Backend accepted the turn — the no-payload settle gate below may
      // now treat a running=false heartbeat as a real turn end.
      turnLive: true,
      // A new turn is a new occurrence: the previous turn's late terminal
      // frame (#119569) can no longer claim its heartbeat-settled bubble.
      heartbeatSettledStreamId: null,
      streamTurnId: turnId || null,
      serverTurnStart: serverStartAdmissionId ? { admissionId: serverStartAdmissionId, at: ctx.occurredAt } : null,
      // Keep the submit-time seed (submit.ts seedOptimistic) — resetting
      // here would hide the submit→accept round trip from the timer.
      // Backend-originated turns (queue drain elsewhere, goal follow-up)
      // have no seed and arm here.
      turnStartedAt: state.turnStartedAt ?? Date.now()
    }
  })

  if (isActiveEvent) {
    // Belt-and-suspenders mirror of the ACTIVE session's per-session
    // clock (the load-bearing mirror is the view-sync flush in
    // use-session-state-cache). Mirror the seeded value, not Date.now():
    // resetting to accept-time here would visibly snap the timer back
    // after the submit-time seed above already started it.
    setTurnStartedAt(sessionStateByRuntimeIdRef.current.get(sessionId)?.turnStartedAt ?? Date.now())
  }

  return true
}

// health: allow CC -- usage-window limit: one guard so the error card, not a second billing toast, says it; this event switch was over target on main
/** The text a turn's complete leaves in the chat: its reply, else the system stop reason it states. */
function completedReplyText(payload: GatewayEventPayload | undefined): string {
  return (
    coerceGatewayText(payload?.text) ||
    coerceGatewayText(payload?.rendered) ||
    statedStopReason(payload?.status, coerceGatewayText(payload?.error))
  )
}

export function handleMessageStreamEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, sessionId, isActiveEvent, occurredAt } = ctx

  const {
    appendAssistantDelta,
    appendReasoningDelta,
    compactedTurnRef,
    completeAssistantMessage,
    finalizeInterimAssistantMessage,
    flushQueuedDeltas,
    dropQueuedDeltas,
    nativeSubagentSessionsRef,
    sessionStateByRuntimeIdRef,
    updateSessionState
  } = deps

  if (event.type === 'message.start') {
    return handleMessageStart(ctx)
  }

  if (event.type === 'message.delta') {
    if (sessionId) {
      appendAssistantDelta(sessionId, coerceGatewayText(payload?.text), occurredAt, segmentStamp(payload))
    }

    return true
  }

  if (event.type === 'message.interim') {
    // The agent emitted interim assistant commentary (text alongside tool
    // calls, or the attempted final answer before a verify-on-stop nudge).
    // Finalize it as its own sealed bubble so message.complete doesn't wipe
    // it — the text was already streamed via message.delta and is visible.
    if (sessionId) {
      flushQueuedDeltas(sessionId)
      const text = coerceGatewayText(payload?.text)

      if (text) {
        finalizeInterimAssistantMessage(sessionId, text, occurredAt, segmentStamp(payload))
      }
    }

    return true
  }

  if (event.type === 'thinking.delta') {
    // Most thinking.delta frames are kawaii spinner rewrites and stay out
    // of the transcript. Explained provider waits are different: the core
    // emits them after prolonged silence, so name that wait in the existing
    // bottom-of-thread status row instead of leaving only an unlabeled timer.
    if (sessionId) {
      setSessionProviderWait(sessionId, providerWaitText(coerceGatewayText(payload?.text)))

      // Spinner words open every model step, so the turn is not finishing after all.
      if (payload?.text) {
        setSessionFinishing(sessionId, false)
      }
    }

    return true
  }

  if (event.type === 'reaction') {
    // Core-detected affection (ily / <3 / good bot) on the user's message.
    // Play hearts only for the visible session so background turns stay quiet.
    if (isActiveEvent && (payload?.kind ?? 'vibe') === 'vibe') {
      burstVibeHearts()
    }

    return true
  }

  if (event.type === 'reasoning.started') {
    // A stopped turn can still emit a frame or two before the backend notices.
    if (sessionId && !deps.sessionInterrupted(sessionId)) {
      setSessionModelThinking(sessionId, true)
    }

    return true
  }

  if (event.type === 'turn.finishing') {
    // The model has answered. Words the wait only: the turn ends at message.complete.
    if (sessionId && !deps.sessionInterrupted(sessionId)) {
      setSessionFinishing(sessionId, true)
    }

    return true
  }

  if (event.type === 'reasoning.delta') {
    if (sessionId) {
      appendReasoningDelta(sessionId, coerceThinkingText(payload?.text), false, occurredAt)
    }

    if (isActiveEvent) {
      setPetActivity({ reasoning: true })
    }

    return true
  }

  if (event.type === 'reasoning.available') {
    if (sessionId) {
      appendReasoningDelta(sessionId, coerceThinkingText(payload?.text), true, occurredAt)
    }

    if (isActiveEvent) {
      setPetActivity({ reasoning: true })
    }

    return true
  }

  if (event.type === 'moa.reference') {
    // MoA reference-model output — surface as a labelled thinking chunk
    // (tagged with the source model) before the aggregator's response, so
    // the mixture-of-agents process is visible. Reuses the reasoning
    // disclosure rather than introducing a parallel surface.
    if (sessionId) {
      appendMoaReference(ctx, sessionId)
    }

    if (isActiveEvent) {
      setPetActivity({ reasoning: true })
    }

    return true
  }

  if (event.type === 'moa.aggregating') {
    // Status transition only; the aggregator's reply arrives via the normal
    // message stream. No reasoning/transcript mutation here.
    if (isActiveEvent) {
      setPetActivity({ reasoning: true })
    }

    return true
  }

  if (event.type === 'moa.progress') {
    // Live reference fan-out progress ("refs k/n") — surfaced in the same
    // reasoning disclosure the references land in. These lines arrive
    // BEFORE any moa.reference event (references are only emitted once the
    // whole fan-out completes), and the first moa.reference replaces the
    // block, so the progress trail is self-cleaning.
    if (sessionId && typeof payload?.refs_done === 'number' && typeof payload?.refs_total === 'number') {
      const label = coerceGatewayText(payload?.label)

      const line = label
        ? `◇ MoA refs ${payload.refs_done}/${payload.refs_total} — ${label}\n`
        : `◇ MoA refs ${payload.refs_done}/${payload.refs_total}\n`

      appendReasoningDelta(sessionId, line, payload.refs_done <= 1, occurredAt)
      flushQueuedDeltas(sessionId)
    }

    if (isActiveEvent) {
      setPetActivity({ reasoning: true })
    }

    return true
  }

  if (event.type === 'moa.phase') {
    // Phase transition — currently only phase="aggregator" (fan-out done,
    // aggregator acting). Append a one-line marker; the first
    // moa.reference that follows replaces the whole block.
    if (sessionId && payload?.phase === 'aggregator') {
      appendReasoningDelta(sessionId, '◇ MoA aggregating…\n', false, occurredAt)
      flushQueuedDeltas(sessionId)
    }

    if (isActiveEvent) {
      setPetActivity({ reasoning: true })
    }

    return true
  }

  if (event.type === 'message.complete') {
    if (!sessionId) {
      return true
    }

    // Turn ended — drop any blocking prompt still open for THIS session
    // (e.g. interrupted, or the approval already resolved). Scoped to the
    // session so a background turn finishing can't wipe the active chat's
    // prompt, and vice versa. Folder and site cards stay: the sandbox, not
    // the turn, waits on them.
    clearAllPrompts(sessionId, 'turn-end')
    clearSettledClarifyRequest(sessionId)
    // Turn ended without a final `todo` update — drop a still-unfinished
    // list so "Tasks N/M" doesn't stay pinned above the composer with the
    // last item stuck pending/in_progress. Finished lists keep their linger.
    clearActiveSessionTodos(sessionId)
    setSessionCompacting(sessionId, false)

    flushQueuedDeltas(sessionId)
    dropSilentThought(ctx, sessionId)

    playTurnSound(ctx, sessionId)
    lightOwnMessagingTurn(sessionId, event.admission_id, event.profile)

    const { footer, text: finalText } = splitRuntimeFooter(
      completedReplyText(payload),
      payload?.runtime_footer
    )

    // This turn's end-of-turn report is still to come, and may arrive after the
    // next turn's message.start (turn-end-report.ts).
    deps.updateSessionState(sessionId, state => oweTurnEndReport(state))

    // The view mirrors this runtime only while bound to it (settled-turns.ts).
    noteTurnSettled(sessionId, deps.activeSessionIdRef.current === sessionId)
    completeAssistantMessage(
      sessionId,
      finalText,
      payload?.response_previewed,
      turnFailure(payload, finalText),
      occurredAt,
      payload?.persisted_turn,
      Boolean(payload?.response_transformed),
      typeof payload?.status === 'string' ? payload.status : undefined,
      payload?.response_reused === true,
      typeof payload?.failure_reason === 'string' ? payload.failure_reason : undefined,
      footer
    )

    // The continuation a pause waited for has ended: sends held for it go now. Interrupted to be continued
    // by its interrupter (session.interrupt `resume`, the first pause or another one): paused, not stopped.
    endContinuedReplyPause(chatOf(ctx, sessionId))

    if (payload?.status === 'interrupted' && payload.paused === true) {
      markReplyPaused(chatOf(ctx, sessionId))
    }

    if (payload?.status === 'complete') {
      noteFreeTierTurnComplete()

      // A task finished in this chat (an answer, not an error or a stop): the starter ideas count it.
      if (finalText.trim()) {
        noteTaskFinished($sessionStates.get()[sessionId]?.storedSessionId ?? sessionId)
      }
    }

    // Structured billing wall forwarded by the gateway (out of credits /
    // payment required) — cache it for the banner (toast only off screen). A window
    // plan's limit is said once, by the turn's error card (its buttons are the
    // ways on); a toast and banner would only repeat it.
    const usageWindowWall = parseErrorSurface(payload?.error_surface)?.code === 'usage_window'

    if (payload?.billing && !usageWindowWall) {
      surfaceBillingBlock(ctx, sessionId, payload.billing)
    }

    // History-commit note (e.g. a mid-turn desync) the gateway chose to surface.
    if (typeof payload?.warning === 'string' && payload.warning.trim()) {
      notify({ kind: 'warning', durationMs: 0, message: payload.warning })
    }

    if (isActiveEvent) {
      setTurnStartedAt(null)

      // Pet beat: a finished turn always celebrates — go straight to the
      // jump, never linger on the run/reason pose. One atom update (clears
      // toolRunning/reasoning AND sets celebrate together) so no stray "run"
      // frame leaks to the sprite — including the popped-out overlay, which
      // mirrors each activity change. The jump runs ~2 loops, then settles.
      flashPetActivity({ celebrate: true, reasoning: false, toolRunning: false }, 2200)

      // Light up the pet's mail icon if the user wasn't looking when the turn
      // finished — a glanceable "new message" hint on the popped-out overlay.
      // Cleared when they open the app via the mail icon or refocus the window.
      if (typeof document !== 'undefined' && !document.hasFocus()) {
        markPetUnread()
      }

      followContinuedChat(sessionId, payload?.continued_session_id)
    }

    if (payload?.usage) {
      // Per-session twin FIRST (the statusbar reads it for focused tiles);
      // the primary-only global mirrors the ACTIVE session — ungated it
      // let a background tile's turn overwrite the primary's count.
      updateSessionState(sessionId, state => ({
        ...state,
        usage: mergeUsage({ calls: 0, input: 0, output: 0, total: 0, ...state.usage }, payload.usage)
      }))

      if (isActiveEvent) {
        setCurrentUsage(current => mergeUsage(current, payload.usage))
      }
    }

    // Refresh only the structured-control sessions already proven capable.
    // Initial hydration owns the unknown capability probe.
    void refreshSupportedSessionControlAfterTurn(sessionId)
    void refreshBackgroundProcesses(sessionId)

    return true
  }

  return false
}
