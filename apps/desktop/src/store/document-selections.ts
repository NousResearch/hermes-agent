/**
 * Document selection chips waiting in a chat's composer.
 *
 * A chip is a `DocumentSelectionAnchor` (lib/document-anchor.ts) the user
 * picked in that chat's preview rail. Chips are keyed by the session that owns
 * the preview tab, and the composer only ever reads its own session's chips, so
 * a selection made beside one chat can never ride another chat's message.
 *
 * The list is bounded (`DOCUMENT_SELECTION_CHIP_LIMIT`) and every chip carries
 * only the bounded excerpt the user saw in the chip, never file text.
 */

import { atom } from 'nanostores'

import { documentAnchorKey, type DocumentSelectionAnchor } from '@/lib/document-anchor'

/** Most selections one message may reference. */
export const DOCUMENT_SELECTION_CHIP_LIMIT = 4

export interface DocumentSelectionChip {
  anchor: DocumentSelectionAnchor
  key: string
  /** Session that owned the preview tab the selection was made in. */
  owner: string
}

export const $documentSelections = atom<Record<string, DocumentSelectionChip[]>>({})

export type AddDocumentSelectionResult = 'added' | 'duplicate' | 'full' | 'no-owner'

export function addDocumentSelection(
  owner: null | string | undefined,
  anchor: DocumentSelectionAnchor
): AddDocumentSelectionResult {
  if (!owner) {
    return 'no-owner'
  }

  const current = $documentSelections.get()[owner] ?? []
  const key = documentAnchorKey(anchor)

  if (current.some(chip => chip.key === key)) {
    return 'duplicate'
  }

  if (current.length >= DOCUMENT_SELECTION_CHIP_LIMIT) {
    return 'full'
  }

  setChips(owner, [...current, { anchor, key, owner }])

  return 'added'
}

export function documentSelectionsFor(owner: null | string | undefined): DocumentSelectionChip[] {
  return owner ? ($documentSelections.get()[owner] ?? []) : []
}

export function removeDocumentSelection(owner: null | string | undefined, key: string): void {
  if (owner) {
    setChips(
      owner,
      documentSelectionsFor(owner).filter(chip => chip.key !== key)
    )
  }
}

export function clearDocumentSelections(owner: string): void {
  setChips(owner, [])
}

/** Put chips back after a send that never went out (rejected, failed). */
export function restoreDocumentSelections(owner: string, chips: readonly DocumentSelectionChip[]): void {
  const current = documentSelectionsFor(owner)
  const merged = [...chips.filter(chip => chip.owner === owner), ...current]
  const seen = new Set<string>()

  setChips(
    owner,
    merged.filter(chip => !seen.has(chip.key) && seen.add(chip.key)).slice(0, DOCUMENT_SELECTION_CHIP_LIMIT)
  )
}

function setChips(owner: string, chips: DocumentSelectionChip[]): void {
  const next = { ...$documentSelections.get() }

  if (chips.length > 0) {
    next[owner] = chips
  } else {
    delete next[owner]
  }

  $documentSelections.set(next)
}
