import { useCallback, useEffect, useMemo, useState } from 'react'

import type { HermesHandoffTargets } from '@/global'
import { useI18n } from '@/i18n'
import { displayPath, pathLeaf } from '@/lib/display-path'
import { canRehomeSession, handoffTargetsFor, openHandoff } from '@/store/worktree-handoff'

import type { StatusbarMenuItem } from '../statusbar-controls'

interface HandoffItemOptions {
  busy: boolean
  currentCwd: string
  /** Hidden for a chat on another gateway or a remote workspace: git runs on this computer. */
  unavailable: boolean
  targetId: null | string | undefined
}

/**
 * The workspace menu's hand-off item: in a linked worktree, "Move work to main
 * checkout"; in the main checkout holding a branch that came from a worktree,
 * "Move work back to <worktree>". Both open the preview dialog; nothing moves
 * from the menu itself. `refresh` re-reads git (call it when the menu opens).
 */
export function useWorktreeHandoffItem({ busy, currentCwd, unavailable, targetId }: HandoffItemOptions): {
  item: StatusbarMenuItem
  refresh: () => void
} {
  const copy = useI18n().t.sidebar.projects.handoff
  const [targets, setTargets] = useState<HermesHandoffTargets | null>(null)
  const [generation, setGeneration] = useState(0)
  const refresh = useCallback(() => setGeneration(value => value + 1), [])

  useEffect(() => {
    let live = true
    setTargets(null)

    if (!unavailable && currentCwd && targetId !== null && canRehomeSession()) {
      void handoffTargetsFor(currentCwd).then(next => live && setTargets(next))
    }

    return () => {
      live = false
    }
  }, [currentCwd, generation, targetId, unavailable])

  const destination = targets ? (targets.isMain ? targets.back?.path : targets.mainRoot) : undefined

  const select = useCallback(() => {
    if (!targets || !destination) {
      return
    }

    openHandoff({
      backName: targets.isMain ? pathLeaf(destination) : undefined,
      cwd: currentCwd,
      from: targets.root,
      sessionId: targetId ?? undefined,
      to: destination
    })
  }, [currentCwd, destination, targetId, targets])

  const item = useMemo<StatusbarMenuItem>(
    () => ({
      disabled: busy,
      hidden: !destination,
      id: 'workspace-handoff',
      label: targets?.isMain && destination ? copy.moveBack(pathLeaf(destination)) : copy.moveToMain,
      onSelect: select,
      title: destination ? displayPath(destination) : undefined
    }),
    [busy, copy, destination, select, targets?.isMain]
  )

  return { item, refresh }
}
