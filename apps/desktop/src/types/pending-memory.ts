// Pending memory writes (`/memory pending`): the write-approval queue as the
// desktop review dialog reads it. Backend shapes live in
// `hermes_cli/web_routers/ops.py`; re-exported from `@/types/hermes`.

/** One staged memory write, resolved against the live entry it edits. */
export interface PendingMemoryOperation {
  /** `add` | `patch` | `replace` | `remove` (older payloads may use other tokens). */
  action: string
  /** `memory` (MEMORY.md) or `user` (USER.md). */
  target: string
  /** Full entry before the edit; null for an add. */
  before: null | string
  /** Full entry after the edit; null for a remove. */
  after: null | string
  /** Span inside `before` that the edit replaces. */
  old_text: null | string
  /** Replacement span or added content; null for a remove. */
  new_text: null | string
  /** The target entry is on disk. */
  pinned: boolean
  /** The target entry changed since the write was staged. */
  stale: boolean
}

/** One pending memory write (a single op or a batch involving several). */
export interface PendingMemoryItem {
  id: string
  /** `background_review` when Hermes proposed it; `foreground` for a chat write. */
  origin: string
  target: string
  /** List-level action; `batch` when `operations` holds the detail. */
  action: string
  created_at: number
  /** Free-form backend summary; not shown verbatim in the dialog. */
  summary: string
  stale: boolean
  unpinned: boolean
  operations: PendingMemoryOperation[]
}

/** `GET /api/memory/pending?profile=` — the queue plus the gate state. */
export interface PendingMemoryResponse {
  write_approval: boolean
  items: PendingMemoryItem[]
}

/** `POST /api/memory/pending/{id}/approve?profile=`. */
export interface PendingMemoryApproveResponse {
  ok: boolean
  applied: number
  failed: { id: string; error: string }[]
  warnings: string[]
  remaining: number
}

/** `POST /api/memory/pending/{id}/discard?profile=`. */
export interface PendingMemoryDiscardResponse {
  ok: boolean
  discarded: number
  failed?: { id: string; error: string }[]
  remaining: number
}
