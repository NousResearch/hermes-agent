/**
 * The bot-relay failure ledger (incident 8939 follow-up).
 *
 * Every bot_relay RPC in relay.ts sits in a try/catch that keeps the loop
 * alive — correct, but until now it read EVERY failure as "older backend
 * without the relay RPCs". A CURRENT backend refusing with 4001
 * `invalid_params` / `profile_mismatch` looked identical to an old backend
 * predating the method, and a 93%-error-rate `bot_relay.roster.sync` ran for a
 * day unseen (the gateway logged each refusal only at debug; Desktop said
 * nothing at all).
 *
 * Three classes, read from the error frame:
 *  - `method-missing`: JSON-RPC -32601 — the backend predates the RPC. The
 *    original heuristic stays legitimate; noted once per connection+method,
 *    never escalated.
 *  - `refused`: a structured error the backend itself answered (a frame code
 *    other than -32601, or a `data.reason`) — a CURRENT backend saying no.
 *    One line on the first sighting, a STANDING REFUSAL line once every
 *    attempt has been refused for a run, then a throttled repeat.
 *  - `transport`: everything else (socket not up, connection lost). Routine
 *    during connect/disconnect churn, so it writes nothing until a full run
 *    of failures says the connection is persistently down.
 *
 * The ledger NEVER changes retry semantics: relay.ts's loops retry every class
 * (the roster loop intentionally retries). This module only counts and speaks
 * through the change-only `traceIdentityChange` door, so desktop.log carries
 * one readable line per standing problem instead of silence or a flood.
 */

import { rpcMethodMissing } from './rpc-errors'

/** Consecutive same-class failures after which a repeating problem is loud.
 *  On the 60s roster tick that is ten minutes of standing failure; a single
 *  retry blip can never reach it. */
export const RELAY_REFUSAL_ESCALATE_AFTER = 10
/** While a problem stays standing, it repeats at most once per this many
 *  further failures — visible in a log tail, never a flood. */
export const RELAY_REFUSAL_REPEAT_EVERY = 60

export type RelayFailureClass =
  | { kind: 'method-missing' }
  | { kind: 'refused'; reason: string }
  | { kind: 'transport' }

/** Which kind of failure one relay-RPC rejection is. The frame code wins over
 *  the message: only -32601 (or the message fallback for frames that lost
 *  their code across the IPC bridge, see rpc-errors) means "old backend".
 *  Anything the backend answered with a code or a typed `data.reason` is a
 *  refusal by a CURRENT backend; only bare transport errors are neither. */
export function classifyRelayFailure(error: unknown): RelayFailureClass {
  if (rpcMethodMissing(error)) {
    return { kind: 'method-missing' }
  }

  const record = error && typeof error === 'object' ? (error as { code?: unknown; data?: unknown }) : null
  const data = record?.data && typeof record.data === 'object' ? (record.data as { reason?: unknown }) : null
  const dataReason = typeof data?.reason === 'string' && data.reason.trim() ? data.reason.trim() : ''

  if (typeof record?.code !== 'number' && !dataReason) {
    return { kind: 'transport' }
  }

  const message = error instanceof Error ? error.message.trim() : ''

  return {
    kind: 'refused',
    reason: dataReason || message || `code ${String(record?.code)}`
  }
}

export interface RelayFailureLedger {
  /** Count one failed relay call; writes a dev-readable line when the class
   *  or the streak says a human should see it. */
  noteFailure: (connectionId: string, method: string, error: unknown) => void
  /** Count one answered relay call; resolves an open line with `resolved …`. */
  noteSuccess: (connectionId: string, method: string) => void
}

interface LedgerEntry {
  /** `refused:<reason>` | `method-missing` | `transport` — a changed reason is
   *  a NEW problem, so the count restarts and the first-sighting line re-arms. */
  classKey: string
  kind: RelayFailureClass['kind']
  count: number
}

/** Per connection+method failure counters. `trace(key, value)` goes to the
 *  change-only desktop.log door (host.traceIdentityChange); each emitted
 *  value carries its own count, so the throttling lives here, not in the
 *  sink's dedupe. */
export function createRelayFailureLedger(trace: (key: string, value: string) => void): RelayFailureLedger {
  const entries = new Map<string, LedgerEntry>()
  const lineKey = (connectionId: string, method: string) => `${connectionId}\u0000${method}`

  const repeating = (count: number) =>
    count >= RELAY_REFUSAL_ESCALATE_AFTER &&
    (count === RELAY_REFUSAL_ESCALATE_AFTER || (count - RELAY_REFUSAL_ESCALATE_AFTER) % RELAY_REFUSAL_REPEAT_EVERY === 0)

  return {
    noteFailure(connectionId, method, error) {
      const failure = classifyRelayFailure(error)
      const classKey = failure.kind === 'refused' ? `refused:${failure.reason}` : failure.kind
      const key = lineKey(connectionId, method)
      const previous = entries.get(key)
      const count = previous?.classKey === classKey ? previous.count + 1 : 1

      entries.set(key, { classKey, count, kind: failure.kind })

      if (failure.kind === 'method-missing') {
        if (count === 1) {
          trace(`${connectionId} ${method}`, 'class=method-missing note=backend predates the bot_relay RPCs; relay skips this connection')
        }

        return
      }

      if (failure.kind === 'transport') {
        if (repeating(count)) {
          trace(`${connectionId} ${method}`, `class=transport count=${count} note=relay calls are failing to reach this gateway`)
        }

        return
      }

      if (count === 1 || repeating(count)) {
        trace(
          `${connectionId} ${method}`,
          `class=refused reason=${failure.reason} count=${count}` +
            (repeating(count)
              ? ' STANDING REFUSAL — a current backend refuses every attempt; this is not an older backend missing the RPC'
              : '')
        )
      }
    },

    noteSuccess(connectionId, method) {
      const key = lineKey(connectionId, method)
      const entry = entries.get(key)

      if (!entry) {
        return
      }

      entries.delete(key)

      // One refusal can be a race; a run of them was a problem worth naming,
      // and its end is worth naming too.
      if (entry.kind === 'refused' && entry.count >= 2) {
        trace(`${connectionId} ${method}`, `resolved ${entry.classKey} after ${entry.count} refusals`)
      } else if (entry.kind === 'transport' && entry.count >= RELAY_REFUSAL_ESCALATE_AFTER) {
        trace(`${connectionId} ${method}`, `resolved transport after ${entry.count} failures`)
      }
    }
  }
}
