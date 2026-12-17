import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
  noteActiveTreeGroup,
  registerPaneCloser,
  removeTreePane,
  revealTreePane,
  setTreeSideCollapsed
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import type { PluginWorkspaceOptions } from '@/contrib/types'
import { openOverviewPane, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $portalShell } from '@/store/shell-variant'
import {
  prepareRegisteredToolPanel,
  registerToolPanelPane,
  unregisterToolPanelPane
} from '@/store/tool-panel-panes'

/** Open (or re-front) a plugin-rendered workspace tile, or dock it into the redesign's right-hand
 *  tool panel when `surface === 'tool-panel'` (HADESK-194). */
export function openPluginWorkspace(id: string, options: PluginWorkspaceOptions): () => void {
  const key = (id ?? '').trim()

  if (!key || typeof options?.render !== 'function') {
    throw new Error('openWorkspace: an id and a render function are required')
  }

  const paneId = `plugin-workspace:${key}`
  const inToolPanel = options.surface === 'tool-panel' && $portalShell.get()

  if (inToolPanel) {
    registerToolPanelPane(paneId)
  }

  const dispose = registry.register({
    area: 'panes',
    data: {
      approvalScope: options.approvalScope,
      dock:
        options.dock ??
        (inToolPanel ? { pane: OVERVIEW_PANE_ID, pos: 'center' } : { pane: 'workspace', pos: 'center' }),
      filesCwd: options.filesCwd?.trim(),
      headerVeto: options.headerVeto,
      minWidth: options.minWidth ?? '22rem',
      placement: inToolPanel ? 'right' : 'main',
      tabLead: options.tabLead,
      uncloseable: options.uncloseable
    },
    id: paneId,
    render: options.render,
    title: options.title ?? key
  })

  const close = () => {
    registerPaneCloser(paneId)
    unregisterToolPanelPane(paneId)
    dispose()
    removeTreePane(paneId)
    options.onClose?.()
  }

  registerPaneCloser(paneId, close)

  if (inToolPanel) {
    openOverviewPane()
    setTreeSideCollapsed('right', false)
    prepareRegisteredToolPanel(paneId)
  }

  revealTreePane(paneId)

  // Files follows the focused group's active pane: front this one so Files shows its folder.
  if (options.filesCwd) {
    const tree = $layoutTree.get()
    const group = tree && findGroupOfPane(tree, paneId)

    if (group) {
      noteActiveTreeGroup(group.id)
    }
  }

  return close
}
