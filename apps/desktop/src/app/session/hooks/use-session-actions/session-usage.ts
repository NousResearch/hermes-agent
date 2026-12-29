import { setCurrentBranch, setCurrentUsage, setSessionStartedAt } from '@/store/session'
import type { SessionRuntimeInfo, UsageStats } from '@/types/hermes'

import type { ClientSessionState } from '../../../types'

// The primary statusbar reads one global usage atom; each session keeps its own copy in its runtime
// state. A switch publishes the switched-to session's copy wholesale: a merge kept the previously
// viewed session's cache-hit / t/s wherever the new one had no reading yet.
export function publishSessionUsage(usage: null | UsageStats | undefined) {
  setCurrentUsage(usage ?? { calls: 0, input: 0, output: 0, total: 0 })
}

type StoredTotals = { input_tokens?: null | number; output_tokens?: null | number } | null | undefined

// No reading yet (agentless since a gateway restart): the resolved stored row's token totals (Recents,
// cron, messaging or project rows alike), the same ones a cold open paints, rather than zeros.
function storedTotals(row: StoredTotals): null | UsageStats {
  if (!row) {
    return null
  }

  const input = row.input_tokens || 0
  const output = row.output_tokens || 0

  return { calls: 0, input, output, total: input + output }
}

/** Warm switch: the cached runtime is this conversation's own truth, so its branch, clock and last
 *  usage reading paint at once instead of after its next turn. */
export function publishWarmSessionRuntime(state: ClientSessionState, stored?: StoredTotals) {
  setCurrentBranch(state.branch)
  setSessionStartedAt(state.runtimeStartedAt)
  publishSessionUsage(state.usage ?? storedTotals(stored))
}

// Reflect a stored row's persisted token counts into the live usage atom
// (total is derived, so callers can't drift it out of sync with input/output).
export function applyStoredUsage(stored: { input_tokens?: number | null; output_tokens?: number | null }) {
  const input = stored.input_tokens || 0
  const output = stored.output_tokens || 0

  setCurrentUsage(current => ({ ...current, input, output, total: input + output }))
}

/** Usage a session with no agent reports from its stored row: no API-call count, so no runtime readings. */
export function storedRowUsage(info: SessionRuntimeInfo): boolean {
  return info.lazy === true && info.usage !== undefined && info.usage.calls === undefined
}

/** A runtime info snapshot's usage. A complete one is authoritative: an omitted compression count clears a stale
 *  tile value, and a full zero snapshot clears everything. A lazy session's stored-row usage (counts only) overlays
 *  that session's own usage (`own`: context, rates) instead of zeroing it; another session's never enters. */
export function runtimeInfoUsage(info: SessionRuntimeInfo, own: null | Partial<UsageStats> | undefined): UsageStats {
  const usage = info.usage ?? {}
  const base: Partial<UsageStats> = storedRowUsage(info) ? { ...own } : {}

  return {
    ...base,
    ...usage,
    calls: usage.calls ?? base.calls ?? 0,
    compressions: usage.compressions,
    input: usage.input ?? base.input ?? 0,
    output: usage.output ?? base.output ?? 0,
    total: usage.total ?? base.total ?? 0
  }
}
