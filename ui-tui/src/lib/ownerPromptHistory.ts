// The TUI's prompt history: an in-memory ring that holds only what the owner kept.
//
// `<profile home>/.hermes_history` belongs to the owner. Its `prompt.history.add` and `.list` keep a prompt
// that carries a credential shape out of the file (the redactor decides, plugin patterns included), keep
// the file owner-only, and filter what an older file holds. The TUI used to append to the file itself with
// no filter. It now asks the owner, as Desktop does, and never opens the file.
//
// One rule: a prompt is recalled only after the owner answered `remembered: true` (or listed it), and only an
// owner that advertises `prompt-history-filter-v1` is asked at all. A refusal, an error, a silent owner, an
// older owner (it has the methods and no filter: it stores every prompt and serves the whole file) and no
// owner at all leave a prompt out of the ring, so nothing that a filtering owner did not judge is ever on the
// Up arrow, and nothing is sent to an owner that would store it.

export const PROMPT_HISTORY_MAX = 1000

export interface HistoryGateway {
  /** True only for an attached owner that advertises `prompt-history-filter-v1` (see `GatewayClient`). */
  readonly promptHistoryFilter: boolean
  request<T = unknown>(method: string, params?: Record<string, unknown>): Promise<T>
}

export interface OwnerPromptHistory {
  /** Oldest first, unique, at most PROMPT_HISTORY_MAX. The same array for the life of the object: callers hold it in a ref. */
  readonly ring: string[]
  /** Replace the ring with the owner's list. Safe to call again on every `gateway.ready`. */
  load: () => Promise<void>
  push: (text: string) => void
}

export function createOwnerPromptHistory(gw: HistoryGateway): OwnerPromptHistory {
  const ring: string[] = []
  // Kept by the owner since the read in flight began: the list it returns may not hold them yet. Null: no read in flight.
  let keptDuringRead: null | string[] = null

  const keep = (text: string) => {
    const at = ring.lastIndexOf(text)

    if (at >= 0) {
      ring.splice(at, 1)
    }

    ring.push(text)

    if (ring.length > PROMPT_HISTORY_MAX) {
      ring.shift()
    }

    if (keptDuringRead) {
      keptDuringRead = [...keptDuringRead.filter(kept => kept !== text), text]
    }
  }

  const load = async () => {
    // A dropped link rejects the read, so a later `gateway.ready` is never shut out by a read that cannot end.
    if (!gw.promptHistoryFilter || keptDuringRead) {
      return
    }

    keptDuringRead = []

    try {
      const { entries } = await gw.request<{ entries: string[] }>('prompt.history.list')
      const fresh = keptDuringRead ?? []

      // The owner lists newest first; the ring runs oldest first, and what was kept meanwhile is newest.
      // Only strings: the ring is read as text (Desktop filters its list the same way).
      ring.splice(
        0,
        ring.length,
        ...entries.toReversed().filter(text => typeof text === 'string' && !fresh.includes(text)),
        ...fresh
      )
    } catch {
      // No owner answer (an older owner, a dropped link): the ring stays as it is. Every entry in it was kept.
    } finally {
      keptDuringRead = null
    }
  }

  const push = (line: string) => {
    const text = line.trim()

    if (!text || !gw.promptHistoryFilter) {
      return
    }

    void gw
      .request<{ remembered?: boolean }>('prompt.history.add', { text })
      .then(result => {
        if (result?.remembered === true) {
          keep(text)
        }
      })
      .catch(() => {})
  }

  return { load, push, ring }
}

const perGateway = new WeakMap<object, OwnerPromptHistory>()

/**
 * The one history of a gateway client. The composer reads and pushes it, and the app's `gateway.ready`
 * handler reloads it, so neither has to be wired to the other.
 */
export function ownerPromptHistory(gw: HistoryGateway): OwnerPromptHistory {
  let history = perGateway.get(gw)

  if (!history) {
    history = createOwnerPromptHistory(gw)
    perGateway.set(gw, history)
  }

  return history
}
