import { useEffect, useRef } from 'react'

export interface SaveRequest {
  force?: boolean
  stayOpen: boolean
}

/** Remembers the last save asked for while one is still writing, and runs it when that one has landed.
 *  Dropped when that one failed or met a conflict, the editor was left, or another file is shown. */
export function useQueuedSave(
  filePath: string,
  { conflict, editing, saveError, saving }: { conflict: boolean; editing: boolean; saveError: null | string; saving: boolean },
  save: (request: SaveRequest) => void
) {
  const ready = editing && !conflict && !saveError
  const queued = useRef<null | { filePath: string; stayOpen: boolean }>(null)
  const saveRef = useRef(save)
  saveRef.current = save

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- takes a one-time save request, copies no reactive state
  useEffect(() => {
    if (saving) {
      return
    }

    const next = queued.current
    queued.current = null

    // Never forced: Overwrite answered the text that was on disk then, not what is there now.
    if (next && ready && next.filePath === filePath) {
      saveRef.current({ stayOpen: next.stayOpen })
    }
  }, [filePath, ready, saving])

  return ({ stayOpen }: SaveRequest) => {
    queued.current = { filePath, stayOpen }
  }
}
