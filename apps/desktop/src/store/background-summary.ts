import { atom, computed } from 'nanostores'

import { pendingSnapshotFence } from '@/store/pending-submissions'
import type { SessionRuntimeInfo } from '@/types/hermes'

/**
 * Chats whose earlier messages are being summarized beside their turns, by runtime id: when that started, in epoch
 * ms. The gateway owns this (`session.info` `background_summary_started_at`) and says when it ends, so neither the
 * live turn's events nor closing the chat's tab touch it. `$compactingSessions` is the phase OF a live turn.
 */
export const $backgroundSummaries = atom<Record<string, number>>({})

/** Where in its session's event order the last report was read: the order of arrival can be another one. */
const reportedAt = new Map<string, ReturnType<typeof pendingSnapshotFence>>()

export function sessionBackgroundSummary(sessionId: null | string) {
  return computed($backgroundSummaries, summaries => (sessionId ? summaries[sessionId] : undefined))
}

/** Another gateway's runtime ids can name other chats. */
export function clearBackgroundSummaries(): void {
  reportedAt.clear()
  $backgroundSummaries.set({})
}

/** `startedAt` as the wire has it: epoch seconds, or nothing while no summary runs. */
function report(sessionId: string, startedAt: null | number | undefined, epoch: unknown, sequence: unknown): void {
  const position = pendingSnapshotFence(epoch, sequence)
  const last = reportedAt.get(sessionId)

  // A snapshot read before the last event: the summary ended while the chat was opening.
  if (position && last?.epoch === position.epoch && last.sequence > position.sequence) {
    return
  }

  reportedAt.set(sessionId, position)
  const { [sessionId]: current, ...rest } = $backgroundSummaries.get()
  const next = startedAt ? startedAt * 1000 : undefined

  if (current !== next) {
    $backgroundSummaries.set(next === undefined ? rest : { ...rest, [sessionId]: next })
  }
}

interface SessionInfoFrame {
  payload?: unknown
  replay_epoch?: unknown
  seq?: unknown
}

/** A `session.info` event. Partial ones leave the field out and say nothing about a summary. */
export function applyBackgroundSummaryEvent(sessionId: null | string | undefined, event: SessionInfoFrame): void {
  const startedAt = (event.payload as SessionRuntimeInfo | undefined)?.background_summary_started_at

  if (sessionId && startedAt !== undefined) {
    report(sessionId, startedAt, event.replay_epoch, event.seq)
  }
}

/** A whole snapshot, or none while the gateway no longer covers the chat's events. One that names no summary ends
 *  one this window still shows: its gateway restarted. */
export function applyBackgroundSummarySnapshot(sessionId: string, info: SessionRuntimeInfo | undefined): void {
  report(sessionId, info?.background_summary_started_at, info?.replay_epoch, info?.last_sequence)
}
