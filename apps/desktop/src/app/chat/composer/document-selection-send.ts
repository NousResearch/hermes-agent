/**
 * Send-time gate for document selection chips (store/document-selections.ts).
 *
 * The message that goes out is the user's own words followed by one bounded
 * reference block per chip (`describeDocumentAnchor`): where the selection is,
 * which byte version it was made on, and the excerpt the chip showed. Nothing
 * is read from the file into the message; the file is only re-read to hash it.
 *
 * A chip whose file changed on disk or cannot be read, or one owned by another
 * chat, blocks the whole send: the draft and the chips stay so the user can
 * re-select, instead of the agent editing whatever now sits at the old spot.
 *
 * Limitations (deliberate, so nothing is guessed):
 * - PDFs render in the native viewer, which exposes no page or text selection
 *   to the page, so no PDF chip is captured; `anchorFromPdfSelection` stays
 *   for a viewer that can report a real page. PDF anchors default to annotate.
 * - Chips ride only an ordinary send to an idle chat with typed words; a busy
 *   chat, a paused reply, a queued-entry edit, a backend change or a slash
 *   command keeps the draft and chips and says so (no steer or queue carriage).
 * - The send journal (composer-outbox) records the composed text, so a window
 *   closed mid-send restores that text rather than the bare draft + chips.
 * - Chips live in memory per session: a reload drops them (re-select).
 * - The bytes the gate hashes are read through the same file bridge as the
 *   preview; a size-refused read counts as unreadable and blocks the send.
 */

import { readDesktopFileDataUrl } from '@/lib/desktop-fs'
import {
  dataUrlBytes,
  describeDocumentAnchor,
  DocumentAnchorStaleError,
  type DocumentSelectionAnchor,
  requireCurrentDocumentAnchors
} from '@/lib/document-anchor'
import type { DocumentSelectionChip } from '@/store/document-selections'

export type DocumentSelectionGate =
  | { ok: true; text: string }
  | { files: string[]; ok: false; reason: 'stale' | 'wrong-owner' }

export type ReadDocumentBytes = (path: string) => Promise<Uint8Array | null>

/** Fresh bytes of `path` through the owning session's file bridge (never a cached preview). */
export function readDocumentBytesFor(owner: string): ReadDocumentBytes {
  return async path => dataUrlBytes(await readDesktopFileDataUrl(path, { sessionId: owner }))
}

const fileName = (path: string) => path.split(/[\\/]/).pop() || path

// Control, line/paragraph separator and invisible format characters (bidi overrides, zero-width).
const UNSEEN_CHARACTERS = /[\p{Cc}\p{Cf}\u2028\u2029]/gu

/**
 * `value` with every unseen character spelled as a `\uXXXX` escape. Paths, sheet names and other
 * document metadata come from the file, so they must neither start a new line of the message (a
 * forged "File version …" or instruction line) nor carry text the chip does not visibly show.
 */
export function visibleDocumentText(value: string): string {
  return value.replace(UNSEEN_CHARACTERS, char => `\\u${char.codePointAt(0)!.toString(16).padStart(4, '0')}`)
}

function visibleAnchor(anchor: DocumentSelectionAnchor): DocumentSelectionAnchor {
  const location = Object.fromEntries(
    Object.entries(anchor.location).map(([key, value]) => [
      key,
      typeof value === 'string' ? visibleDocumentText(value) : value
    ])
  ) as DocumentSelectionAnchor['location']

  return {
    ...anchor,
    excerpt: visibleDocumentText(anchor.excerpt),
    location,
    path: visibleDocumentText(anchor.path)
  }
}

/** The model-facing message: the typed words, then each chip's reference block. */
export function composeDocumentSelectionMessage(text: string, chips: readonly DocumentSelectionChip[]): string {
  return [text.trim() ? text : '', ...chips.map(chip => describeDocumentAnchor(visibleAnchor(chip.anchor)))]
    .filter(Boolean)
    .join('\n\n')
}

export async function gateDocumentSelectionSend(
  text: string,
  owner: string,
  chips: readonly DocumentSelectionChip[],
  read: ReadDocumentBytes
): Promise<DocumentSelectionGate> {
  const foreign = chips.filter(chip => chip.owner !== owner)

  if (foreign.length > 0) {
    return { files: [...new Set(foreign.map(chip => fileName(chip.anchor.path)))], ok: false, reason: 'wrong-owner' }
  }

  try {
    await requireCurrentDocumentAnchors(
      chips.map(chip => chip.anchor),
      read
    )
  } catch (error) {
    if (error instanceof DocumentAnchorStaleError) {
      return {
        files: [...new Set(error.stale.map(check => fileName(check.anchor.path)))],
        ok: false,
        reason: 'stale'
      }
    }

    throw error
  }

  return { ok: true, text: composeDocumentSelectionMessage(text, chips) }
}
