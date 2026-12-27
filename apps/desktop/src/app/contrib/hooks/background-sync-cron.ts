import { isResumableCronRun } from '@/app/cron/open-cron-run'
import { getSession, type ProfileScope } from '@/hermes'
import { $activeSessionId, $busy, $selectedStoredSessionId } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

export interface CronTranscriptWatch {
  current: (runtimeId: string, storedId: string, busy: boolean) => boolean
  synced: () => void
}

interface CronBackstopParams {
  runtimeSessionId: string
  storedSessionId: string
  resolveOwner: () => { key: string; scope: ProfileScope } | undefined
  refreshActiveTranscript: (watch: CronTranscriptWatch) => unknown
  tileRuntimeOwnsLiveState: (id: string) => boolean
  visiblePoll: (intervalMs: number, tick: () => void) => () => void
}

// A scheduler turn can be busy on resume without sending this viewer any deltas.
// Read the owner's session row first; fetch history only when its revision changes.
export function attachCronTranscriptBackstop({
  runtimeSessionId,
  storedSessionId,
  resolveOwner,
  refreshActiveTranscript,
  tileRuntimeOwnsLiveState,
  visiblePoll
}: CronBackstopParams): () => void {
  let disposed = false
  let reading = false
  let lastPage: string | undefined
  const poll = async () => {
    const owner = resolveOwner()
    if (!owner || reading || disposed) {
      return
    }

    const key = owner.key
    const initial = $sessionStates.get()[runtimeSessionId]
    const current = (runtimeId: string, storedId: string, busy = $busy.get()) => {
      if (
        disposed ||
        runtimeId !== runtimeSessionId ||
        storedId !== storedSessionId ||
        $activeSessionId.get() !== runtimeId ||
        $selectedStoredSessionId.get() !== storedId
      ) {
        return false
      }
      const target = resolveOwner()
      const state = $sessionStates.get()[runtimeId]
      if (!target || target.key !== key || state?.needsInput || state?.interrupted) {
        return false
      }

      // The exception is for an adopted turn only. Never replace a local
      // submit, a subsequent turn, or a stream that advanced during the read.
      return (
        (!busy && !$busy.get() && !tileRuntimeOwnsLiveState(runtimeId)) ||
        Boolean(
          initial?.adoptedRunningTurn &&
          state?.adoptedRunningTurn &&
          state.storedSessionId === storedId &&
          state.turnAdmissionId === initial.turnAdmissionId &&
          state.streamTurnId === initial.streamTurnId &&
          state.messages === initial.messages
        )
      )
    }

    if (!current(runtimeSessionId, storedSessionId)) {
      return
    }

    reading = true
    try {
      const row = await getSession(storedSessionId, owner.scope)
      if (!current(runtimeSessionId, storedSessionId)) {
        return
      }
      if (row.source !== 'cron' || row.id !== storedSessionId || !isResumableCronRun(row)) {
        stop()
        return
      }

      // An already closed run opened from history needs no periodic reads.
      if (row.ended_at != null && !lastPage && !initial?.adoptedRunningTurn) {
        stop()
        return
      }

      const stamp = JSON.stringify([key, row.message_count, row.last_active, row.ended_at])
      if (stamp !== lastPage) {
        await refreshActiveTranscript({
          current,
          synced: () => {
            lastPage = stamp
            if (row.ended_at != null) {
              stop()
            }
          }
        })
      }
    } catch {
      // Retry transient failures without acknowledging an unread page.
    } finally {
      reading = false
    }
  }
  const stop = visiblePoll(2_000, () => void poll())

  return () => {
    disposed = true
    stop()
  }
}
