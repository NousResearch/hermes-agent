/**
 * Preview selection — the contribution area that hands a file-preview selection
 * to plugins.
 *
 *   data kind (`data`):  preview.selection  (PreviewSelectionContribution)
 *
 * Core owns the reading. The preview pane already shows a file, so when the user
 * selects text in it, core resolves which file that body belongs to and which
 * source lines the selection covers, and hands every contribution the same four
 * fields. The area has no opinion about what a plugin does with them — a comment
 * tool, a citation tool and a search tool read the same payload — and core stores
 * nothing a plugin records.
 *
 * The field names are the anchor key a plugin stores by, so they stay snake_case:
 * they are what a plugin's own backend keys on, and renaming them here would
 * break every plugin that already reads them.
 */

import { registry } from './registry'

export const PREVIEW_SELECTION_AREA = 'preview.selection'

/** What a plugin receives for one settled selection. */
export interface PreviewSelection {
  /** The file the preview is showing, as the preview names it. */
  file: string
  /** Source line the selection's start came from (1-based). */
  line_start: number
  /** Source line the selection's end came from; equal to `line_start` when the
   *  selection sits inside one line. */
  line_end: number
  /** The text as the user selected it. */
  excerpt: string
}

/** Payload of a `preview.selection` data contribution. */
export interface PreviewSelectionContribution {
  onSelection: (selection: PreviewSelection) => void
}

const warned = new Set<string>()

function warn(contributionId: string, error: unknown): void {
  if (warned.has(contributionId)) {
    return
  }

  warned.add(contributionId)
  console.warn(`[${PREVIEW_SELECTION_AREA}] ${contributionId} onSelection() threw; its selection is not retried`, error)
}

/** Hand one selection to every contribution in the area, in registry order. A
 *  handler that throws — or returns a rejected promise — is logged once and
 *  cannot stop the others: a broken plugin must not eat the selection. */
export function dispatchPreviewSelection(selection: PreviewSelection): void {
  for (const contribution of registry.getArea(PREVIEW_SELECTION_AREA)) {
    const handler = (contribution.data as Partial<PreviewSelectionContribution> | undefined)?.onSelection

    if (typeof handler !== 'function') {
      continue
    }

    try {
      const result: unknown = handler(selection)

      if (result instanceof Promise) {
        result.catch(error => warn(contribution.id, error))
      }
    } catch (error) {
      warn(contribution.id, error)
    }
  }
}
