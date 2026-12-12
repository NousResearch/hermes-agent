import { useCallback, useEffect } from 'react'

import { $workspaceFilesFolders } from '@/app/right-sidebar/files/workspace-cwd'
import { usePaneGroup, usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { findGroup } from '@/components/pane-shell/tree/model'
import { $layoutTree, $newSessionTabAction, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { setWorkspaceScope } from '@/components/pane-shell/workspace-scope'

/** Share this workspace's folder with Files while its pane is visible. Call the returned callback
 *  when an embedded frame receives focus, so Files follows this pane's group. */
export function useWorkspaceFilesFolder(cwd: string): () => void {
  const groupId = usePaneGroup()
  const visible = usePaneVisible()

  useEffect(() => {
    if (!visible || !cwd) {
      return
    }

    const tree = $layoutTree.get()
    const pane = tree && findGroup(tree, groupId)?.active

    if (!pane) {
      return
    }

    $workspaceFilesFolders.setKey(pane, cwd)

    return () => {
      if ($workspaceFilesFolders.get()[pane] === cwd) {
        $workspaceFilesFolders.setKey(pane, undefined)
      }
    }
  }, [cwd, groupId, visible])

  return useCallback(() => {
    noteActiveTreeGroup(groupId)
  }, [groupId])
}

/** Open a blank session tab with the project's workspace already bound to it. */
export async function openProjectChat(cwd: string, profile?: string): Promise<void> {
  const openTab = $newSessionTabAction.get()

  if (!openTab) {
    throw new Error('The session workspace is not ready.')
  }

  setWorkspaceScope('sessions')

  await openTab({ cwd, profile })
}
