import { useEffect, useMemo, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { dismissNotification, notify } from '@/store/notifications'

import { sameSet } from '../derive-tools'
import type { ToolRowModel, ToolsEditorStatus } from '../types'
import type { SaveResult } from '../use-tools-editor'

import type { ConnectionsCopy } from './connections-copy'

/** A write the page could not complete, with the action that finishes it. */
export interface ConnectionToolsNotice {
  kind: 'conflict' | 'error'
  retry?: () => void
  text: string
}

export interface ConnectionToolsEditor {
  isOn: (slug: string) => boolean
  notice: ConnectionToolsNotice | null
  pending: boolean
  status: ToolsEditorStatus | null
  toggle: (slug: string) => void
  turnArea: (tools: readonly ToolRowModel[], on: boolean) => void
}

export interface ConnectionToolsEditorOptions {
  copy: ConnectionsCopy
  /** Re-read the list after a policy conflict (the sheet's own reload). */
  onConflict: () => void
  onSave: (disabled: string[]) => Promise<SaveResult>
  savedDisabled: readonly string[]
  status: ToolsEditorStatus | null
  /**
   * Changes when the authoritative policy revision changes. A conflict can return the same tool
   * set under a new revision, so this token makes the list reconcile even when `savedKey` matches.
   */
  syncToken?: string | null
  tools: readonly ToolRowModel[]
}

/**
 * The Tools page's immediate-save editor: every switch and every area bulk action writes the
 * complete disabled-tool list through the sheet's own save path, one write at a time.
 *
 * A write is serialized: `pending` marks every switch and bulk action busy until the policy
 * mutation settles, so two revisions can never race each other. The optimistic list paints the
 * new state at once; a failure or conflict reconciles to the latest authoritative list, and a
 * conflict reloads and says so.
 */
export function useConnectionToolsEditor({
  copy,
  onConflict,
  onSave,
  savedDisabled,
  status,
  syncToken,
  tools
}: ConnectionToolsEditorOptions): ConnectionToolsEditor {
  const { t } = useI18n()
  const strings = t.connectorsPage.tools
  const [local, setLocal] = useState<string[]>(() => [...savedDisabled])
  const [baseline, setBaseline] = useState<string[]>(() => [...savedDisabled])
  const [pending, setPending] = useState(false)
  const [notice, setNotice] = useState<ConnectionToolsNotice | null>(null)

  // A refetch that lands while a write is pending, remembered until the write settles.
  const pendingSyncRef = useRef(false)
  const pendingRef = useRef(false)
  // The latest authoritative list, readable after an await even when the prop has just changed.
  const savedDisabledRef = useRef<readonly string[]>(savedDisabled)
  savedDisabledRef.current = savedDisabled
  // What the backend last confirmed (or the page last adopted); an echo of our own write must not
  // look like an outside edit and dismiss the Undo offer.
  const acceptedRef = useRef<string[]>([...savedDisabled])
  const undoToastIdRef = useRef<null | string>(null)
  const generationRef = useRef(0)
  const mountedRef = useRef(true)
  const handlers = useRef({ onConflict, onSave })
  handlers.current = { onConflict, onSave }
  const stringsRef = useRef(strings)
  stringsRef.current = strings
  const copyRef = useRef(copy)
  copyRef.current = copy

  // Any newer edit (or a real outside change) retires the previous Undo offer: a stale restore
  // must never overwrite the edit the user made after it.
  const invalidateUndo = () => {
    generationRef.current += 1

    const toastId = undoToastIdRef.current

    undoToastIdRef.current = null

    if (toastId !== null) {
      dismissNotification(toastId)
    }
  }

  const adoptSaved = (saved: string[]) => {
    pendingSyncRef.current = false
    acceptedRef.current = saved
    setLocal(saved)
    setBaseline(saved)
  }

  const notePendingSync = () => {
    pendingSyncRef.current = true
  }

  const unmount = () => {
    mountedRef.current = false
    invalidateUndo()
  }

  const lifecycle = () => {
    // StrictMode runs setup -> cleanup -> setup; the second setup must re-arm unmount guards.
    mountedRef.current = true

    return unmount
  }

  useEffect(lifecycle, [])

  const savedKey = [...savedDisabled].sort((a, b) => a.localeCompare(b)).join('\u0000')

  useEffect(() => {
    // A refetch can land while a later write is in flight (the previous write's invalidation), and
    // its older list must not paint over the optimistic one. The write reconciles when it settles.
    if (pendingRef.current) {
      notePendingSync()

      return
    }

    const saved = [...savedDisabledRef.current]

    if (!sameSet(saved, acceptedRef.current)) {
      invalidateUndo()
    }

    adoptSaved(saved)
  }, [savedKey, syncToken])

  const bySlug = useMemo(() => new Map(tools.map(tool => [tool.slug, tool])), [tools])
  const disabledSet = useMemo(() => new Set(local), [local])

  const write = async (next: string[], previous: string[]): Promise<SaveResult | 'busy'> => {
    if (pendingRef.current) {
      return 'busy'
    }

    invalidateUndo()
    pendingRef.current = true
    setPending(true)
    setNotice(null)

    const attempted = [...new Set(next)]

    setLocal(attempted)

    const result = await handlers.current.onSave(attempted)

    pendingRef.current = false
    setPending(false)

    if (result === 'saved') {
      pendingSyncRef.current = false
      acceptedRef.current = attempted
      setBaseline(attempted)

      return result
    }

    // A failed write restores the last confirmed set unless a real refetch landed while it was
    // pending. Without that refetch, the stale prop is older than our previous successful write.
    adoptSaved(pendingSyncRef.current ? [...savedDisabledRef.current] : [...acceptedRef.current])

    if (result === 'conflict') {
      handlers.current.onConflict()
      setNotice({ kind: 'conflict', text: stringsRef.current.conflictTitle })
    } else {
      setNotice({
        kind: 'error',
        retry: () => void write(attempted, previous),
        text: stringsRef.current.saveFailed
      })
    }

    return result
  }

  const toggle = (slug: string) => {
    if (pendingRef.current || bySlug.get(slug)?.lockedBy) {
      return
    }

    void write(local.includes(slug) ? local.filter(value => value !== slug) : [...local, slug], baseline)
  }

  const turnArea = (areaTools: readonly ToolRowModel[], on: boolean) => {
    if (pendingRef.current) {
      return
    }

    const previous = local
    const next = new Set(previous)
    let changed = 0

    for (const tool of areaTools) {
      if (tool.lockedBy !== null) {
        continue
      }

      if (on && next.has(tool.slug)) {
        next.delete(tool.slug)
        changed += 1
      } else if (!on && !next.has(tool.slug)) {
        next.add(tool.slug)
        changed += 1
      }
    }

    if (changed === 0) {
      return
    }

    const target = [...next]
    const startedAt = generationRef.current

    void (async () => {
      // Undo restores the set this action replaced; a failed undo falls back to the applied set.
      const result = await write(target, previous)

      // A newer write, an outside sync, or unmounting since this action started owns the toast.
      if (result !== 'saved' || !mountedRef.current || pendingRef.current) {
        return
      }

      if (generationRef.current !== startedAt + 1) {
        return
      }

      const generation = generationRef.current
      const currentCopy = copyRef.current
      const toastId = notify({
        action: {
          label: currentCopy.bulk.undo,
          onClick: () => {
            if (!mountedRef.current || pendingRef.current || generationRef.current !== generation) {
              return
            }

            undoToastIdRef.current = null
            void write(previous, target)
          }
        },
        durationMs: 8_000,
        kind: 'success',
        message: on ? currentCopy.toast.toolsOn(changed) : currentCopy.toast.toolsOff(changed)
      })

      undoToastIdRef.current = toastId
    })()
  }

  const isOn = (slug: string) => bySlug.get(slug)?.lockedBy === null && !disabledSet.has(slug)

  return { isOn, notice, pending, status, toggle, turnArea }
}
