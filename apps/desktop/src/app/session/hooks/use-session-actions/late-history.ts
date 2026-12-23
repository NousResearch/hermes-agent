/**
 * A resume that answered while the chat's history read is still out.
 *
 * On a saturated host `session.resume` answers in seconds while a long chat's
 * history page can outlast its 30 s timeout, attempt after attempt. A chat
 * whose rows are already on screen does not need that page to be live again:
 * it binds with those rows, and a page read afterwards is merged into the bound
 * runtime. A chat with nothing painted still waits for its history.
 *
 * A page is merged only if no turn finished on that runtime since its read
 * started; otherwise it can lack the finished rows, so it is dropped and read
 * again.
 */

import { extendRefreshPageToOverlap, graftRefreshedTailOntoBackfill, olderPageReader } from '@/app/chat/transcript-backfill'
import {
  type ActiveTranscriptRefreshDeps,
  hydrateStoredSessionTranscript,
  tileRuntimeOwnsLiveState
} from '@/app/contrib/hooks/use-background-sync'
import { getLatestSessionMessages, type ProfileScope } from '@/hermes'
import { type ChatMessage, chatMessageText, preserveLocalAssistantErrors, toChatMessages } from '@/lib/chat-messages'
import type { OwnerPendingTurns } from '@/lib/inflight-turn-journal'
import { $sessionStates } from '@/store/session-states'
import type { SessionMessagesResponse, SessionResumeResult } from '@/types/hermes'

import type { ClientSessionState } from '../../../types'

import { resumeRetryDelayMs } from './resume-latches'
import { createPersistedDisplayTranscriptProvenance } from './transcript-provenance'
import { appendLiveSessionProjection, removeRepresentedLocalLiveProjection } from './utils'

/** How long an answered resume waits for its page, so a healthy host still binds and paints once. */
export const LATE_HISTORY_GRACE_MS = 2_000

type HistoryRead = Promise<SessionMessagesResponse | null>

const delay = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms))

/** The page to bind with, or `late` when a painted chat should bind without one. An unanswered or refused
 *  resume never makes the page late: there is nothing to bind yet. */
export async function historyBeforeBind(
  history: HistoryRead | null,
  resume: Promise<unknown>,
  painted: boolean
): Promise<{ late: boolean; page: SessionMessagesResponse | null }> {
  const landed = (history ?? Promise.resolve(null)).then(
    page => ({ late: painted && history !== null && page === null, page }),
    () => ({ late: painted, page: null })
  )

  if (!painted) {
    return landed
  }

  const overdue = resume.then(
    () => delay(LATE_HISTORY_GRACE_MS).then(() => ({ late: true, page: null })),
    () => landed
  )

  return Promise.race([landed, overdue])
}

/** With no page read, a finished turn's reply may be missing: its journal still stands in for it. */
export const ownerWithoutHistory = (owner: OwnerPendingTurns | undefined, late: boolean) =>
  late && owner ? { ...owner, replyUnread: true } : owner

/** The painted rows plus the running turn the resume reported, each drawn once. */
export function paintedWithLiveTurn(painted: ChatMessage[], resumed: SessionResumeResult): ChatMessage[] {
  return appendLiveSessionProjection(removeRepresentedLocalLiveProjection(painted, resumed), resumed)
}

const promptText = (message: ChatMessage) => chatMessageText(message).replace(/\s+/g, ' ').trim()

/** Where the running turn's unstored rows start on screen, or null when its prompt is not the first of them. */
function runningTurn(state: ClientSessionState | undefined) {
  const messages = state?.messages ?? []
  const start = messages.findLastIndex(message => message.rowId !== undefined) + 1
  const prompt = messages.slice(start).find(message => message.role !== 'system')

  return state && prompt?.role === 'user'
    ? { key: JSON.stringify([prompt.id, state.turnStartedAt, state.transcriptAuthorityEpoch]), prompt, start }
    : null
}

/** The page's rows from before the running turn. Null when its prompt is not on the page although later rows are:
 *  those may be the turn itself, stored in another form than the one on screen. */
function rowsBeforeTurn(
  page: ChatMessage[],
  { messages, turnStartedAt }: ClientSessionState,
  { prompt, start }: { prompt: ChatMessage; start: number }
) {
  const shown = new Set(messages.slice(0, start).map(message => message.rowId))
  const samePrompt = (message: ChatMessage) => message.role === 'user' && promptText(message) === promptText(prompt)
  const stored = page.flatMap((message, index) => (samePrompt(message) && !shown.has(message.rowId) ? [index] : []))
  const cut = stored.at(-messages.slice(start).filter(samePrompt).length)

  if (cut !== undefined) {
    return page.slice(0, cut)
  }

  const storedSinceStart = (message: ChatMessage) =>
    turnStartedAt !== null && !shown.has(message.rowId) && (message.timestamp ?? Infinity) * 1000 >= turnStartedAt

  return page.some(storedSinceStart) ? null : page
}

interface LateHistory {
  first: HistoryRead | null
  /** The same resume still owns the view and its runtime is still the bound one. */
  isCurrent: () => boolean
  late: boolean
  lineageRootId: null | string
  runtimeId: string
  scope: ProfileScope
  storedSessionId: string
  updateSessionState: ActiveTranscriptRefreshDeps['updateSessionState']
}

/** Merge a page around a turn that keeps running: that turn's rows stay exactly as streamed. `unaligned` means the
 *  page cannot be split at the running turn, so only an idle chat can take it. */
async function mergeBesideRunningTurn(
  { isCurrent, runtimeId, scope, updateSessionState }: LateHistory,
  storedSessionId: string
): Promise<'merged' | 'stale' | 'unaligned'> {
  const atRead = $sessionStates.get()[runtimeId]
  const turn = runningTurn(atRead)

  if (!atRead || !turn) {
    return 'unaligned'
  }

  const page = await getLatestSessionMessages(storedSessionId, scope)
  const older = olderPageReader(storedSessionId, scope, page)
  const rows = await extendRefreshPageToOverlap(toChatMessages(page.messages), atRead.messages, older)
  const now = $sessionStates.get()[runtimeId]
  const current = runningTurn(now)

  if (!isCurrent() || !now || !tileRuntimeOwnsLiveState(runtimeId) || current?.key !== turn.key) {
    return 'stale'
  }

  const before = rowsBeforeTurn(rows, now, current)

  if (!before) {
    return 'unaligned'
  }

  const shown = now.messages.slice(0, current.start)
  const merged = before.length ? preserveLocalAssistantErrors(graftRefreshedTailOntoBackfill(before, shown), shown) : shown
  updateSessionState(
    runtimeId,
    state => ({ ...state, messages: [...merged, ...now.messages.slice(current.start)] }),
    storedSessionId
  )

  return 'merged'
}

/** For a chat bound without its history: read the page again until one is merged into the bound runtime, one read
 *  at a time with backoff. The resume's own read may predate the bind, so it is only waited out, never merged. */
export async function mergeLateHistory(history: LateHistory): Promise<void> {
  const { first, isCurrent, late, lineageRootId, runtimeId, scope, updateSessionState } = history

  if (!late) {
    return
  }

  await first?.catch(() => null)

  let aligned = true

  for (let attempt = 0; isCurrent(); attempt += 1) {
    // Compaction can move the bound runtime to a new stored id while a read is out.
    const storedSessionId = $sessionStates.get()[runtimeId]?.storedSessionId ?? history.storedSessionId
    let merged = false

    if (!tileRuntimeOwnsLiveState(runtimeId)) {
      const target = { runtimeSessionId: runtimeId, storedProfile: scope, storedSessionId }
      merged = await hydrateStoredSessionTranscript({ ...target, attempts: 1, updateSessionState })
    } else if (aligned) {
      const outcome = await mergeBesideRunningTurn(history, storedSessionId).catch(() => 'stale')
      merged = outcome === 'merged'
      aligned = outcome !== 'unaligned'
    }

    if (merged) {
      const transcriptProvenance = createPersistedDisplayTranscriptProvenance({ lineageRootId, scope, storedSessionId })
      updateSessionState(runtimeId, state => ({ ...state, transcriptProvenance }), storedSessionId)

      return
    }

    await delay(resumeRetryDelayMs(attempt))
  }
}
