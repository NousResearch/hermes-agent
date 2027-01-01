import { type RefObject, useEffect, useRef, useState } from 'react'

export interface SaveRequest {
  force?: boolean
  stayOpen: boolean
}

interface QueuedSaveOptions {
  conflict: boolean
  editing: boolean
  saveError: null | string
  savingRef: RefObject<boolean>
}

/** Remembers the last save asked for while one is still writing, and runs it when that one has landed.
 *  Dropped when that one failed or met a conflict, the editor was left, or another file is shown. */
export function useQueuedSave(
  filePath: string,
  { conflict, editing, saveError, savingRef }: QueuedSaveOptions,
  save: (request: SaveRequest) => void
) {
  const ready = editing && !conflict && !saveError
  const queued = useRef<null | { filePath: string; stayOpen: boolean }>(null)
  // Counts answered saves. A quick one can start and land between two renders, so `saving` may never change.
  const [settled, setSettled] = useState(0)
  const latest = useRef({ filePath, ready, save })
  latest.current = { filePath, ready, save }

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- takes a one-time save request, copies no reactive state
  useEffect(() => {
    // One that started meanwhile runs what is queued when it lands.
    if (savingRef.current) {
      return
    }

    const next = queued.current
    queued.current = null

    // Never forced: Overwrite answered the text that was on disk then, not what is there now.
    if (next && latest.current.ready && next.filePath === latest.current.filePath) {
      latest.current.save({ stayOpen: next.stayOpen })
    }
  }, [savingRef, settled])

  return {
    queueSave: ({ stayOpen }: SaveRequest) => {
      queued.current = { filePath, stayOpen }
    },
    saveSettled: () => setSettled(count => count + 1)
  }
}
