import { type RefObject, useCallback, useRef, useState } from 'react'

import { getApiRequestConnection } from '@/api/client'
import type { CodeEditorApi } from '@/components/chat/code-editor'
import { DiskChangedNotice } from '@/components/chat/disk-changed-notice'
import { desktopFsCacheKey, desktopFsRequestRouteKey } from '@/lib/desktop-fs'
import { mergeText } from '@/lib/merge-text'

import { useLocalFileAutoRefresh } from './preview-file-watch'

/** A read of the file on disk; null when there was nothing to read. */
export type DiskText = null | { binary?: boolean; byteSize?: number; text?: string; truncated?: boolean }

/** Whether the disk's changes and the draft's can both be kept, or the user must choose one text. */
type DiskConflict = 'choose' | 'mergeable'

// A file can also hold U+FFFD itself. Its text then still encodes to the size on disk.
export function lostBytes({ byteSize, text }: { byteSize?: number; text: string }): boolean {
  return text.includes('\uFFFD') && new TextEncoder().encode(text).length !== byteSize
}

function mergeWithDisk(baseline: string, draft: string, disk: DiskText): null | string {
  if (
    disk?.text === undefined ||
    disk.binary ||
    disk.truncated ||
    lostBytes({ byteSize: disk.byteSize, text: disk.text })
  ) {
    return null
  }

  const merged = mergeText(baseline, draft, disk.text)

  // An editor opened on a file without CRs does not keep them, so it could not show this text faithfully.
  return merged?.includes('\r') && !draft.includes('\r') ? null : merged
}

interface EditState {
  baseline: string
  draft: string
}

export function fileEditScopeKey() {
  // The REST wrapper has its own routing authority. Include it while the
  // resolved connection descriptor is catching up with an activation.
  return JSON.stringify([desktopFsCacheKey(), getApiRequestConnection()])
}

/** What the open editor does when its file changes on disk: the notice, and "Keep both". */
export function useDiskConflict(options: {
  autoReloadKey: number
  baselineRef: RefObject<string>
  draftRef: RefObject<string>
  editingRef: RefObject<boolean>
  editorScopeRef: RefObject<string>
  filePath: string
  filePathRef: RefObject<string>
  readText: (filePath: string, sessionId?: string) => Promise<NonNullable<DiskText>>
  sessionId?: string
  setSelfReload: (updater: (n: number) => number) => void
}) {
  const { autoReloadKey, baselineRef, draftRef, editingRef, editorScopeRef, filePath, filePathRef } = options
  const { readText, sessionId, setSelfReload } = options
  const [conflict, setConflict] = useState<DiskConflict | null>(null)
  const editorRef = useRef<CodeEditorApi>(null)
  const mergesRef = useRef<{ after: EditState; before: EditState }[]>([])
  /** Set by the owner while a save is writing. */
  const savingRef = useRef(false)

  const raiseConflict = useCallback(
    (disk: DiskText) =>
      setConflict(mergeWithDisk(baselineRef.current, draftRef.current, disk) === null ? 'choose' : 'mergeable'),
    [baselineRef, draftRef]
  )

  useLocalFileAutoRefresh(
    autoReloadKey,
    filePath,
    sessionId,
    editingRef,
    savingRef,
    baselineRef,
    raiseConflict,
    setSelfReload,
    readText
  )

  // Brings the disk's changes into the open editor as an edit the user can undo and still has to save.
  // The file is read again now, because it may have changed since the notice went up.
  const keepBoth = async () => {
    const route = () => desktopFsRequestRouteKey({ sessionScope: { sessionId } })
    const startRoute = route()
    const baseline = baselineRef.current
    const disk = await readText(filePath, sessionId).catch(() => null)

    // A save, a rename or a machine switch came first: this read is not about the open edit any more.
    const outdated =
      savingRef.current ||
      baselineRef.current !== baseline ||
      filePathRef.current !== filePath ||
      fileEditScopeKey() !== editorScopeRef.current ||
      route() !== startRoute

    if (outdated || !editorRef.current) {
      return
    }

    const merged = mergeWithDisk(baseline, draftRef.current, disk)

    if (merged === null) {
      setConflict('choose')

      return
    }

    const next = { baseline: disk?.text ?? '', draft: merged }

    // The other program may have written exactly this text: then there is no edit to undo.
    if (merged !== draftRef.current) {
      mergesRef.current.push({ after: next, before: { baseline, draft: draftRef.current } })
    }

    // Before the edit: its change event compares the draft with the baseline.
    baselineRef.current = next.baseline
    editorRef.current.applyText(merged)
    editorRef.current.focus()
    setConflict(null)
  }

  // Undoing a merge takes the disk's changes out of the text again, so the baseline goes back with it (and
  // forward on redo). Otherwise the next save would drop those changes without asking.
  const trackMerges = (onChange: (value: string) => void) => (value: string) => {
    for (const { after, before } of mergesRef.current) {
      if (value === before.draft && baselineRef.current === after.baseline) {
        baselineRef.current = before.baseline
      } else if (value === after.draft && baselineRef.current === before.baseline) {
        baselineRef.current = after.baseline
      }
    }

    onChange(value)
  }

  const forgetMerges = () => {
    mergesRef.current = []
  }

  return { conflict, editorRef, forgetMerges, keepBoth, raiseConflict, savingRef, setConflict, trackMerges }
}

export function DiskConflictNotice({
  conflict,
  onDiscard,
  onKeepBoth,
  onOverwrite
}: {
  conflict: DiskConflict | null
  onDiscard: () => void
  onKeepBoth: () => Promise<void>
  onOverwrite: () => void
}) {
  return (
    conflict && (
      <DiskChangedNotice
        onDiscard={onDiscard}
        onKeepBoth={conflict === 'mergeable' ? () => void onKeepBoth() : undefined}
        onOverwrite={onOverwrite}
      />
    )
  )
}
