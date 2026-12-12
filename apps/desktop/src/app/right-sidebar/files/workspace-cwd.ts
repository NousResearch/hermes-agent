import { computed, map } from 'nanostores'

import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { $registryVersion, registry } from '@/contrib/registry'
import { $lastFilesContentPane } from '@/store/session-focus'
import { $focusedWorkspaceCwd } from '@/store/session-states'

export const $workspaceFilesFolders = map<Record<string, string | undefined>>({})

export const $filesWorkspaceCwd = computed(
  [$layoutTree, $lastFilesContentPane, $registryVersion, $workspaceFilesFolders, $focusedWorkspaceCwd],
  (tree, lastPane, _registryVersion, folders, sessionCwd) => {
    const pane =
      tree && lastPane && findGroupOfPane(tree, lastPane)
        ? lastPane
        : tree && findGroupOfPane(tree, 'workspace')?.active

    if (pane && folders[pane]) {
      return folders[pane]
    }

    if (pane?.startsWith('plugin-workspace:')) {
      const data = registry.getArea('panes').find(entry => entry.id === pane)?.data as { filesCwd?: string } | undefined

      return data?.filesCwd || sessionCwd
    }

    return sessionCwd
  }
)
