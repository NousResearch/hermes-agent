import { atom } from 'nanostores'

import type { ProfileScope } from '@/api/client'
import type { PendingMemoryResponse } from '@/types/hermes'

export interface PendingMemoryDialogState {
  /** Bumped on every open so a reopen remounts the body with fresh data. */
  nonce: number
  open: boolean
  profile?: ProfileScope
  /** Already-fetched queue. Opening with it paints at once, with no second read. */
  initialData?: PendingMemoryResponse
}

/** The review dialog is one per window; every entry point opens this same state. */
export const $pendingMemoryDialog = atom<PendingMemoryDialogState>({ nonce: 0, open: false })

/**
 * `initialData` is the caller's successful `GET /api/memory/pending`, so the
 * `/memory pending` probe paints the dialog without a duplicate request.
 */
export function openPendingMemoryDialog(profile?: ProfileScope, initialData?: PendingMemoryResponse): void {
  $pendingMemoryDialog.set({ initialData, nonce: $pendingMemoryDialog.get().nonce + 1, open: true, profile })
}

export function closePendingMemoryDialog(): void {
  $pendingMemoryDialog.set({ nonce: $pendingMemoryDialog.get().nonce, open: false })
}
