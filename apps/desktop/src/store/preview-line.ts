import type { LineRange } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'

/** The lines a file link points at. `openPreview` takes them off, so no tab ever holds or saves them. */
export interface LinkedLine {
  line?: LineRange
}

/** A file link's line, asked of one open tab. Memory only: it is never saved with the tab. */
export interface PreviewLineRequest extends LineRange {
  /** The reader has moved on (scrolled, clicked, began editing): the view is theirs again. */
  done?: true
  /** Changes on every click, so the same link asks again. */
  seq: number
}

export const $previewLines = atom<Readonly<Record<string, PreviewLineRequest>>>({})

let lastSeq = 0

/** Take the line off a target that is opening in `tabId` and ask the tab to go there. `page` is what the
 *  tab keeps. `leftLine`: a plain link to a file a line link had turned to its source, so it opens
 *  rendered again. */
export function requestPreviewLine<T extends LinkedLine>(tabId: string, target: T) {
  const { line, ...page } = target
  const { [tabId]: current, ...others } = $previewLines.get()

  if (line) {
    $previewLines.set({ ...others, [tabId]: { end: line.end, seq: ++lastSeq, start: line.start } })
  } else if (current) {
    $previewLines.set(others)
  }

  return { leftLine: Boolean(current && !line), page }
}

/** The request `seq` is over. A newer one for the same tab stays. */
export function finishPreviewLine(tabId: string, seq: number): void {
  const all = $previewLines.get()
  const request = all[tabId]

  if (request?.seq === seq && !request.done) {
    $previewLines.set({ ...all, [tabId]: { ...request, done: true } })
  }
}

export function usePreviewLine(tabId: string | undefined): PreviewLineRequest | undefined {
  const all = useStore($previewLines)

  return tabId ? all[tabId] : undefined
}
