import { useEffect, useMemo, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { notify } from '@/store/notifications'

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
  tools: readonly ToolRowModel[]
}

/**
 * The Tools page's immediate-save editor: every switch and every area bulk action writes the
 * complete disabled-tool list through the sheet's own save path, one write at a time.
 *
 * A write is serialized: `pending` disables every switch and bulk action until the policy
 * mutation settles, so two revisions can never race each other. The optimistic list paints the
 * new state at once; a failure restores the last accepted list, a conflict reloads and says so.
 */
export function useConnectionToolsEditor({
  copy,
  onConflict,
  onSave,
  savedDisabled,
  status,
  tools
}: ConnectionToolsEditorOptions): ConnectionToolsEditor {
  const { t } = useI18n()
  const strings = t.connectorsPage.tools
  const [local, setLocal] = useState<string[]>(() => [...savedDisabled])
  const [baseline, setBaseline] = useState<string[]>(() => [...savedDisabled])
  const [pending, setPending] = useState(false)
  const [notice, setNotice] = useState<ConnectionToolsNotice | null>(null)

  const pendingRef = useRef(false)
  const handlers = useRef({ onConflict, onSave })
  handlers.current = { onConflict, onSave }
  const stringsRef = useRef(strings)
  stringsRef.current = strings
  const copyRef = useRef(copy)
  copyRef.current = copy

  const savedKey = [...savedDisabled].sort().join('\u0000')

  useEffect(() => {
    // A refetch can land while a later write is in flight (the previous write's invalidation), and
    // its older list must not paint over the optimistic one. The write owns the list until it settles.
    if (pendingRef.current) {
      return
    }

    const saved = [...savedDisabled]

    setLocal(saved)
    setBaseline(saved)
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the list's identity is its content
  }, [savedKey])

  const bySlug = useMemo(() => new Map(tools.map(tool => [tool.slug, tool])), [tools])
  const disabledSet = useMemo(() => new Set(local), [local])

  const write = async (next: string[], previous: string[]): Promise<SaveResult | 'busy'> => {
    if (pendingRef.current) {
      return 'busy'
    }

    pendingRef.current = true
    setPending(true)
    setNotice(null)

    const attempted = [...new Set(next)]

    setLocal(attempted)

    const result = await handlers.current.onSave(attempted)

    pendingRef.current = false
    setPending(false)

    if (result === 'saved') {
      setBaseline(attempted)

      return result
    }

    // Restore what the backend still has: the switch (or switches) snap back before the notice.
    setLocal(previous)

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

    void (async () => {
      // Undo restores the set this action replaced; a failed undo falls back to the applied set.
      const result = await write(target, previous)

      if (result !== 'saved') {
        return
      }

      const currentCopy = copyRef.current

      notify({
        action: {
          label: currentCopy.bulk.undo,
          onClick: () => void write(previous, target)
        },
        durationMs: 8_000,
        kind: 'success',
        message: on ? currentCopy.toast.toolsOn(changed) : currentCopy.toast.toolsOff(changed)
      })
    })()
  }

  const isOn = (slug: string) => bySlug.get(slug)?.lockedBy === null && !disabledSet.has(slug)

  return { isOn, notice, pending, status, toggle, turnArea }
}
