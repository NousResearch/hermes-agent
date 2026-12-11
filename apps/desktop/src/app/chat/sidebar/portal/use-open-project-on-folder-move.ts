import { useEffect, useState } from 'react'

import { $portalProjectExpanded, setPortalProjectExpanded } from '@/store/portal-projects'

/** Where the chat on screen sits in one agent's sidebar block. */
export interface OpenChatPlacement {
  cwd: string
  key: string
  /** The project its row is filed into; null while it is listed under the agent. */
  projectId: null | string
}

const NOWHERE: OpenChatPlacement = { cwd: '', key: '', projectId: null }

/**
 * A folder change on the chat on screen (the status-bar folder chip, Change workspace) can
 * file its row into a collapsed project, which renders none of its chats: the open chat would
 * then have no row anywhere. Open that project, as a move through the project menu does
 * (`moveSessionToPortalProject`). Only the move does it: a project the user collapses
 * afterwards, or one the chat already sat in, stays as it is.
 */
export function useOpenProjectOnFolderMove(placement: null | OpenChatPlacement): void {
  const { cwd, key, projectId } = placement ?? NOWHERE
  const [seen, setSeen] = useState<OpenChatPlacement>({ cwd, key, projectId })
  const [moved, setMoved] = useState<null | { projectId: string }>(null)

  if (seen.cwd !== cwd || seen.key !== key || seen.projectId !== projectId) {
    setSeen({ cwd, key, projectId })
    setMoved(
      key && projectId && seen.key === key && seen.cwd !== cwd && seen.projectId !== projectId ? { projectId } : null
    )
  }

  useEffect(() => {
    if (moved && !$portalProjectExpanded.get()[moved.projectId]) {
      setPortalProjectExpanded(moved.projectId, true)
    }
  }, [moved])
}
