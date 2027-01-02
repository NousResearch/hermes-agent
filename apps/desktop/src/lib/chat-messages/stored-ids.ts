import type { SessionMessage } from '@/types/hermes'

// Gateway resume names the physical row `row_id`; REST sends a numeric `id`.
export const storedRowId = (message: SessionMessage) =>
  message.row_id ?? (typeof message.id === 'number' ? message.id : undefined)

// Compaction can leave two visible rows with one logical uid. Prefer the physical
// row when available, and keep the renderer id synthetic for rewind.
export function storedRendererId(message: SessionMessage, kind: string): string | undefined {
  const row = storedRowId(message)

  if (row !== undefined) {
    return `history-synthetic-${kind}-row-${row}`
  }

  // Thread signatures use colons, tabs and newlines as separators.
  const uid = message.message_uid

  return typeof uid === 'string' && uid ? `history-synthetic-${kind}-uid-${encodeURIComponent(uid)}` : undefined
}

// Without a physical row, two compaction rows that share a logical uid resolve
// to the same renderer id, and duplicate React keys are the remount class
// stable ids exist to stop. (The timestamp fallback in hydration already
// includes the page index, so UID-only rows are the demonstrated collision.)
// Later repeats get a deterministic `-dup-N` suffix in transcript order, so a
// re-read of the same page yields the same ids and the first keeps its own.
export function withUniqueMessageIds<T extends { id: string }>(messages: T[]): T[] {
  const taken = new Set(messages.map(message => message.id))
  const seen = new Set<string>()

  return messages.map(message => {
    if (!seen.has(message.id)) {
      seen.add(message.id)

      return message
    }

    let n = 1

    while (taken.has(`${message.id}-dup-${n}`)) {
      n++
    }

    const id = `${message.id}-dup-${n}`
    taken.add(id)
    seen.add(id)

    return { ...message, id }
  })
}
