import { type GatewayEvent, registryBackendScopeKey } from '@hermes/shared'

import { isSessionNotOwnedError } from '@/app/session/hooks/use-prompt-actions/utils'
import { runtimeTranslations, translateNow } from '@/i18n'
import { type ChatMessage, textPart } from '@/lib/chat-messages'
import { coerceGatewayText } from '@/lib/chat-runtime'
import { type ErrorSurface, parseErrorSurface } from '@/lib/error-surface'
import { errorCardText } from '@/lib/error-surface-copy'
import { isProviderSetupErrorCode, isProviderSetupErrorMessage } from '@/lib/provider-setup-errors'
import { markReviewArrival } from '@/lib/review-entrance'
import {
  type AgentNoticePayload,
  clearAgentNotice,
  nativeNoticeInput,
  type NoticeEnding,
  type NoticeOwner,
  showAgentNotice
} from '@/store/agent-notices'
import { clearSettledClarifyRequest } from '@/store/clarify'
import { reconcileSessionCompacting, setSessionCompacting, takeCompressDeferred } from '@/store/compaction'
import { refreshBackgroundProcesses } from '@/store/composer-status'
import { applyGoalStatusText } from '@/store/goals'
import { dispatchNativeNotification } from '@/store/native-notifications'
import {
  DISK_FULL_NOTIFICATION_TTL_MS,
  diskFullNotificationKey,
  isDiskFullErrorMessage,
  notify,
  notifyError
} from '@/store/notifications'
import { requestDesktopOnboarding } from '@/store/onboarding'
import { flashPetActivity, setPetActivity } from '@/store/pet'
import { clearAllPrompts } from '@/store/prompts'
import { setTurnStartedAt } from '@/store/session'
import { markSessionUnreadFinished } from '@/store/session-unread'
import { clearActiveSessionTodos } from '@/store/todos'

import type { GatewayEventContext, GatewayEventDeps } from './types'

/** The session a notice frame names (never the routed/focused one), scoped by its (connection, profile) backend. */
function noticeOwner({ event, explicitSid }: GatewayEventContext): NoticeOwner {
  return {
    ...(event.connectionId && event.profile ? { agent: { connectionId: event.connectionId, profile: event.profile } } : {}),
    backend: registryBackendScopeKey(event.connectionId ?? null, event.profile ?? null),
    sessionId: explicitSid || null
  }
}

/** What a scoped clear ended, with the backend and session of the frame that said so; unscoped = undefined. */
function noticeEnding(ctx: GatewayEventContext, cleared: AgentNoticePayload | undefined): NoticeEnding | undefined {
  const scope = cleared?.scope

  return scope === 'session' || scope === 'account' ? { owner: noticeOwner(ctx), scope } : undefined
}

/** Lifecycle text that announces the session left its selected model for a fallback. */
export function isFallbackSwitchStatus(kind: string | undefined, text: string): boolean {
  if (kind === 'fallback') {
    return Boolean(text.trim())
  }

  return /model fallback|provider fallback|switched to fallback|switching to fallback/i.test(text)
}

/** The toast for a gateway `error`, raised only when the card can't fully say it: a session off
 *  screen, or a bare error (no recovered code) whose card copy is generic — the server's own
 *  sentence is often the fix (e.g. which process holds a lock). On screen, a recovered code's
 *  card already explains it (one event, one surface). The stable id collapses the same error
 *  from multiple threads into one toast. For a recovered code the message is the card's glossed sentence with the raw gateway text as the
 *  dimmed detail; otherwise the server copy is the message and there is no detail to repeat.
 *  No Retry action: assistant-ui's reload is per-thread, and for the codes recovered here a
 *  retry would fail identically anyway. */
function toastGatewayError(
  errorMessage: string,
  surface: ErrorSurface | null,
  toastMessage: string,
  onScreen: boolean,
  diskFullToastId: string
): void {
  if (onScreen && surface) {
    return
  }

  if (surface?.code === 'disk_full') {
    notifyError(new Error(errorMessage), translateNow('notifications.errors.diskFull'), { id: diskFullToastId })

    return
  }

  notify({
    detail: surface ? errorMessage : undefined,
    id: `gateway-error:${errorMessage}`,
    kind: 'error',
    message: toastMessage,
    title: translateNow('assistant.thread.errorToastTitle')
  })
}

/** The shared claim for a gateway error that is the disk filling up: one alert
 *  per (connection, profile), however many chats it broke. `alert` is absent
 *  for every other error, so the caller spreads it unconditionally. */
function diskFullErrorClaim(
  ctx: GatewayEventContext,
  surface: ErrorSurface | null,
  errorMessage: string
): { alert?: { coalesceKey: string; coalesceTtlMs: number }; toastId: string } {
  const toastId = diskFullNotificationKey(
    ctx.event.connectionId ?? null,
    ctx.event.profile ?? ctx.deps.activeGatewayProfile
  )

  if (surface?.code !== 'disk_full' && !isDiskFullErrorMessage(errorMessage)) {
    return { toastId }
  }

  return { alert: { coalesceKey: toastId, coalesceTtlMs: DISK_FULL_NOTIFICATION_TTL_MS }, toastId }
}

function recoverGatewayErrorSurface(rawSurface: unknown, errorMessage: string): ErrorSurface | null {
  return (
    parseErrorSurface(rawSurface, errorMessage) ??
    (isSessionNotOwnedError(new Error(errorMessage))
      ? { code: 'SESSION_NOT_OWNED', layer: 'gateway', retryable: false }
      : isDiskFullErrorMessage(errorMessage)
        ? { code: 'disk_full', layer: 'disk', retryable: false }
        : null)
  )
}

/** status.update / review.summary / notification.show / notification.clear /
 *  error — the status-and-notice tail of the dispatcher. */
function markLiveReviewArrival(id: string, replayed?: boolean): void {
  if (!replayed) {
    markReviewArrival(id)
  }
}

/** The frame's identity: the backend stamps `(replay_epoch, seq)` once per event before its fan-out,
 *  so a second copy of the SAME frame (another socket's late replay, a redelivery) keys the same while
 *  a new event with identical text keys differently. Null for an unstamped frame. No `:` in it: the
 *  thread's group signature (`thread/list.tsx::buildGroups`) splits rows on `:`. */
function frameKey({ replayEpoch, replay_epoch, seq }: GatewayEvent): null | string {
  return typeof seq === 'number' && Number.isFinite(seq) ? `${replay_epoch ?? replayEpoch ?? 'seq'}-${seq}` : null
}

/** A notice row's id: its natural key (a task id) when it has one, else the frame's identity, else `last`. */
function noticeId(prefix: string, event: GatewayEvent, natural = '', last: number | string = Date.now()): string {
  return `${prefix}-${natural || frameKey(event) || last}`
}

/** A task result's transcript text, headed by its task id when it has one (the TUI's `[bg <id>]` line). */
function taggedNotice(tag: string, taskId: string, text: string): string {
  return taskId ? `[${tag} ${taskId}]\n${text}` : text
}

/** A copy of a notice already drawn: same id and same text. A reused id with other text is a new event
 *  (a session's seq restarts once it leaves the backend's replay ring) and gets its own row. */
function drawnNotice(messages: ChatMessage[], id: string, text: string): 'copy' | 'new' | 'taken' {
  const row = messages.find(m => m.id === id)
  const part = row?.parts[0]

  return !row ? 'new' : part?.type === 'text' && part.text === text ? 'copy' : 'taken'
}

/** A short stable key for a notice's text (FNV-1a), so a reused id resolves to the same row every time. */
function textKey(text: string): string {
  let hash = 0x811c9dc5

  for (let i = 0; i < text.length; i++) {
    hash = Math.imul(hash ^ text.charCodeAt(i), 0x01000193)
  }

  return (hash >>> 0).toString(36)
}

/** The row id a notice draws under, or null when that row is already drawn. A reused id with other text
 *  moves to an id keyed by the text, so each later copy of that notice finds its row too. */
function noticeRowId(messages: ChatMessage[], id: string, text: string): null | string {
  const drawn = drawnNotice(messages, id, text)
  const rowId = drawn === 'taken' ? `${id}-${textKey(text)}` : id

  return drawn === 'copy' || drawnNotice(messages, rowId, text) === 'copy' ? null : rowId
}

/** Append a transcript notice row once per event, however many times that event reaches the renderer. */
function appendNoticeOnce(
  deps: GatewayEventDeps,
  sessionId: string,
  row: { at: number; entrance?: boolean; id: string; text: string; rowId?: number }
): boolean {
  const { at, text } = row
  const id = noticeRowId(deps.sessionStateByRuntimeIdRef.current.get(sessionId)?.messages ?? [], row.id, text)

  if (!id) {
    return false
  }

  markLiveReviewArrival(id, !row.entrance)
  deps.flushQueuedDeltas(sessionId)
  deps.updateSessionState(sessionId, state =>
    noticeRowId(state.messages, row.id, text) === null
      ? state
      : { ...state, messages: [...state.messages, { id, role: 'system', parts: [textPart(text, at)], timestamp: at, ...(row.rowId !== undefined ? { rowId: row.rowId } : {}) }] }
  )
  return true
}

function appendStatusNotice(ctx: GatewayEventContext, sessionId: string): void {
  const { deps, event, payload, occurredAt } = ctx
  const text = coerceGatewayText(payload?.text).trim()

  // Proposed jobs are not saved until the turn-end card settles.
  if (payload?.kind === 'schedule_outcome') {
    if (text) {
      appendNoticeOnce(deps, sessionId, { at: occurredAt, id: noticeId('schedule-outcome', event), text })
    }
  } else if (isFallbackSwitchStatus(payload?.kind, coerceGatewayText(payload?.text))) {
    appendNoticeOnce(deps, sessionId, {
      at: occurredAt,
      id: noticeId('fallback-switch', event, '', occurredAt),
      text
    })
  }
}

export function handleStatusEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, sessionId, isActiveEvent, occurredAt } = ctx

  const {
    compactedTurnRef,
    failAssistantMessage,
    flushQueuedDeltas,
    hydrateFromStoredSession,
    queryClient,
    sessionStateByRuntimeIdRef,
    updateSessionState
  } = deps

  if (event.type === 'status.update') {
    // `compacting`/`compacted` is auto-compaction's pair. Manual /compress
    // pins `compressing` and always clears it with `ready` (the `finally` in
    // methods_session._compress_live). Both spellings drive the same phase —
    // the TUI has matched the pair since createGatewayEventHandler.ts:904;
    // without `compressing` the desktop showed no progress for /compress.
    if (sessionId && (payload?.kind === 'compacting' || payload?.kind === 'compressing')) {
      setSessionCompacting(sessionId, true)
      compactedTurnRef.current.add(sessionId)
    } else if (sessionId && (payload?.kind === 'compacted' || payload?.kind === 'ready')) {
      reconcileSessionCompacting(sessionId, 'terminal')
      compactedTurnRef.current.delete(sessionId)

      // That same `pending` reply returned before the compress handler could
      // render the summary or flip its "still running in the background"
      // toast, so this edge is the only completion the client ever sees.
      // Without announcing it a deferred /compress finishes in silence: the
      // corner toast merely expires and the transcript changes underneath the
      // user with no acknowledgement it ever ran.
      const deferredCompress = takeCompressDeferred(sessionId)

      const completionText =
        coerceGatewayText(payload?.text).trim() || translateNow('notifications.compressDeferredDone')

      if (deferredCompress) {
        // Reuse the id the compress handler notified under, so this replaces
        // the pending toast in place instead of stacking a second one.
        notify({
          durationMs: 5_000,
          id: `session-compress:${sessionId}`,
          kind: 'success',
          message: completionText
        })
      }

      const announceDeferredCompress = () => {
        if (!deferredCompress) {
          return
        }

        flushQueuedDeltas(sessionId)
        updateSessionState(sessionId, state => ({
          ...state,
          messages: [
            ...state.messages,
            {
              id: `compress-complete-${occurredAt ?? Date.now()}`,
              role: 'system',
              parts: [textPart(completionText, occurredAt)],
              timestamp: occurredAt
            }
          ]
        }))
      }

      // A compress that finished with no live turn (manual /compress whose
      // RPC answered `pending` because the compute host outlived the wait,
      // #97948) has no turn-end hydrate to refresh the transcript — the
      // summarized bubbles would stay on screen forever. Mid-turn compaction
      // still defers to the turn's own settle path. The notice is appended
      // only after that hydrate resolves: it replaces the transcript wholesale
      // and would otherwise drop the line we just added.
      const state = sessionStateByRuntimeIdRef.current.get(sessionId)

      if (isActiveEvent && state && !state.busy && !state.awaitingResponse && !state.streamId) {
        void hydrateFromStoredSession(3, state.storedSessionId, sessionId).then(announceDeferredCompress)
      } else {
        announceDeferredCompress()
      }
    } else if (sessionId && payload?.kind === 'process') {
      // The gateway's notification poller announces background process
      // completions / watch matches here — re-sync the status stack.
      void refreshBackgroundProcesses(sessionId)
    } else if (sessionId && payload?.kind === 'goal') {
      applyGoalStatusText(sessionId, coerceGatewayText(payload?.text))
    } else if (sessionId) {
      appendStatusNotice(ctx, sessionId)
    }

    return true
  }

  if (event.type === 'btw.complete') {
    // prompt.btw answers a side question and emits this on the originating
    // session. Persistent transcript line, matching the TUI's `[btw "q"]`
    // — without it Desktop only ever showed the acknowledgement (#99065).
    const text = coerceGatewayText(payload?.text).trim()

    if (text && sessionId) {
      const taskId = String(payload?.task_id ?? '').trim()
      const question = coerceGatewayText(payload?.question).trim()
      const header = `[btw${question ? ` "${question}"` : ''}${taskId ? ` (${taskId})` : ''}]`

      const id = noticeId('btw-complete', event, taskId)
      appendNoticeOnce(deps, sessionId, { at: occurredAt, id, text: `${header}\n${text}` })
    }

    return true
  }

  if (event.type === 'review.summary') {
    // Self-improvement background review saved something to memory/skills
    // and emitted a persistent summary (Python formats it as
    // "💾 Self-improvement review: …"). The CLI prints this via
    // prompt_toolkit and the Ink TUI renders it as a system line; the
    // desktop has neither, so without this handler the skill/memory
    // change happens silently. Surface it as a persistent system message
    // in the transcript so the user is always informed — it must not be a
    // transient toast that can be missed.
    //
    // Typed here with the `review:` marker (same convention as `steer:` /
    // `slash:`) so SystemMessage can paint it as the memory-write row it
    // is instead of sniffing the backend's prose. The leading 💾 goes with
    // it — the row draws its own glyph.
    const text = coerceGatewayText(payload?.text)
      .trim()
      .replace(/^[^\p{L}\p{N}]+/u, '')

    if (text && sessionId) {
      // Keyed by the frame, not the clock: a second copy of this event keeps its one row.
      const storedId = typeof payload?.stored_session_id === 'string' && payload.stored_session_id ? payload.stored_session_id : undefined
      const structured = typeof payload?.review_id === 'string' && !!payload.review_id
      // An older text-only status follows its original routing contract. A new
      // structured receipt without an owner must never attach to a guessed chat.
      if (structured && !storedId) return true
      const state = sessionStateByRuntimeIdRef.current.get(sessionId)
      const owner = state?.owner
      const provenance = state?.transcriptProvenance
      const stateConnection = (typeof owner === 'object' && owner?.connectionId) || provenance?.connectionId
      const stateProfile = (typeof owner === 'string' ? owner : owner?.targetProfile ?? owner?.profile) || provenance?.profile
      const fromOtherSource = !!(
        (event.connectionId && stateConnection && event.connectionId !== stateConnection) ||
        (event.profile && stateProfile && event.profile !== stateProfile) ||
        (isActiveEvent && !ctx.fromActiveSource())
      )
      const markOwnerUnread = () => {
        // Only exact backend owners can acquire an out-of-band unread marker.
        // Never infer a foreign profile from whichever chat is focused.
        if (!event.replayed && payload?.persisted !== false && storedId && event.connectionId && event.profile) {
          markSessionUnreadFinished(storedId, event.profile, event.connectionId)
        }
      }
      // A late receipt can belong to a durable predecessor after this runtime moved on.
      // Let the owning transcript hydration recover it, never draw it in the successor.
      if (fromOtherSource || (storedId && state?.storedSessionId && storedId !== state.storedSessionId)) {
        markOwnerUnread()
        return true
      }
      const id = typeof payload?.review_id === 'string' && payload.review_id ? `review-summary-${payload.review_id}` : noticeId('review-summary', event)
      const rowId = typeof payload?.row_id === 'number' && Number.isSafeInteger(payload.row_id) && payload.row_id > 0 ? payload.row_id : undefined
      const at = typeof payload?.timestamp === 'number' && Number.isFinite(payload.timestamp) ? payload.timestamp : occurredAt

      // Only this live arrival earns the row's one-shot entrance (HADESK-590);
      // reconnect replays, remounts, chat switches and reloads render it settled.
      const added = appendNoticeOnce(deps, sessionId, { at, entrance: !event.replayed, id, rowId, text: `review:${text}` })
      if (added && !isActiveEvent) {
        markOwnerUnread()
      }
    }

    return true
  }

  if (event.type === 'background.complete') {
    // prompt.background RPC (the TUI's /background path) reports the finished
    // background turn here; the event carries the originating session id, so
    // the result lands in the conversation that started the task. Persistent
    // transcript line (not a toast), mirroring the TUI's `[bg <task_id>]`
    // system line — without it the completion was indistinguishable from a
    // lost task (#97635).
    const text = coerceGatewayText(payload?.text).trim()

    if (text && sessionId) {
      const taskId = String(payload?.task_id ?? '').trim()

      const id = noticeId('background-complete', event, taskId)
      appendNoticeOnce(deps, sessionId, { at: occurredAt, id, text: taggedNotice('bg', taskId, text) })
    }

    return true
  }

  if (event.type === 'notification.show') {
    // Driver-agnostic agent notice (credits usage/grant/depleted/restored
    // from `agent/credits_tracker.py`). The Ink TUI renders these in its
    // status bar; the desktop renders them as toasts. The notice key doubles
    // as the toast id, so the escalating 50→75→90 credits line replaces in
    // place instead of stacking. Account-wide signal — shown regardless of
    // which session is focused.
    const notice = event.payload as AgentNoticePayload | undefined

    showAgentNotice(notice, noticeOwner(ctx))

    // The urgent pair (access paused / restored) also breaks through as a
    // native OS notification when Hermes is backgrounded; dispatch is gated
    // by the user's notification prefs + backgrounded check.
    const native = nativeNoticeInput(notice, translateNow('notifications.native.creditsTitle'))

    if (native) {
      dispatchNativeNotification(native)
    }

    // A credits crossing moves the account balance. Settings → Billing polls
    // `billing.state` every 30s; nudge it so the page reflects the crossing
    // immediately instead of up to 30s late.
    if (notice?.key?.startsWith('credits.')) {
      void queryClient.invalidateQueries({ queryKey: ['billing', 'state'] })
    }

    return true
  }

  if (event.type === 'notification.clear') {
    // Key-matched dismissal (e.g. credits restored clears the depleted
    // notice). A scoped clear withdraws only the claims it ended, so the
    // shared toast stays while another chat or backend still raised it.
    const cleared = event.payload as AgentNoticePayload | undefined

    clearAgentNotice(cleared?.key, noticeEnding(ctx, cleared))

    return true
  }

  if (event.type === 'error') {
    const errorMessage = payload?.message || 'Hermes reported an error'

    // The gateway's own verdict when it sent one (agent init with no usable provider), else the
    // sentence: a blank install must reach onboarding, not a toast it cannot act on.
    const looksLikeProviderSetup = isProviderSetupErrorCode(payload?.code) || isProviderSetupErrorMessage(errorMessage)

    // The gateway's `error` event carries no error_surface (prompt_turn.py
    // emits it for pre-turn refusals). Recover the two codes it CAN mean from
    // the text so the card and toast get the same plain copy + button gating
    // as a classified turn: a live-owner refusal (SESSION_NOT_OWNED, #106217)
    // is deterministic — Retry hits the same wall, only a new chat helps —
    // and disk-full is a machine problem, not a provider one.
    const surface: ErrorSurface | null = recoverGatewayErrorSurface(payload?.error_surface, errorMessage)

    // When a code was recovered, the glossed card sentence explains it better
    // than the raw refusal. When none was, the server's own text IS the plain
    // copy (tui_gateway/user_messages.py writes actionable sentences for
    // pre-turn failures — agent init, resume, cancelled-before-ready), and
    // burying it under a generic "couldn't finish" gloss would hide the one
    // instruction the user needs.
    const card = surface ? errorCardText(runtimeTranslations().assistant.thread, surface) : null
    const toastMessage = card ? `${card.title}. ${card.body}` : errorMessage

    // A turn that errors out has also ended — drop any open blocking prompt
    // for this session so an approval/sudo/secret overlay can't linger past
    // the failed turn (same intent as the message.complete clear).
    if (sessionId) {
      clearAllPrompts(sessionId, 'turn-end')
      clearSettledClarifyRequest(sessionId)
      clearActiveSessionTodos(sessionId)
      reconcileSessionCompacting(sessionId, 'terminal')
      compactedTurnRef.current.delete(sessionId)
    }

    if (isActiveEvent) {
      setPetActivity({ reasoning: false, toolRunning: false })
      flashPetActivity({ error: true })
    }

    // Every session failing on the same full disk describes one problem, so the
    // alert and its toast collapse per (connection, profile) instead of stacking.
    const { alert, toastId } = diskFullErrorClaim(ctx, surface, errorMessage)

    dispatchNativeNotification({
      body: toastMessage,
      ...alert,
      kind: 'turnError',
      sessionId,
      title: translateNow('notifications.native.turnErrorTitle')
    })

    if (looksLikeProviderSetup) {
      requestDesktopOnboarding(errorMessage)
    } else {
      toastGatewayError(errorMessage, surface, toastMessage, isActiveEvent, toastId)
    }

    if (sessionId) {
      flushQueuedDeltas(sessionId)
      failAssistantMessage(sessionId, errorMessage, occurredAt, surface)
    }

    if (isActiveEvent) {
      setTurnStartedAt(null)
    }

    return true
  }

  return false
}
