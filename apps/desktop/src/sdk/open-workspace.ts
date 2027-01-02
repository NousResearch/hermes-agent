import { createElement } from 'react'

import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
  noteActiveTreeGroup,
  registerPaneCloser,
  removeTreePane,
  revealTreePane,
  setTreeSideCollapsed
} from '@/components/pane-shell/tree/store'
import { contributionById, registry } from '@/contrib/registry'
import type { PluginWorkspaceOptions } from '@/contrib/types'
import { openOverviewPane, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $portalShell } from '@/store/shell-variant'
import {
  prepareRegisteredToolPanel,
  registerToolPanelPane,
  unregisterToolPanelPane
} from '@/store/tool-panel-panes'

/** Rename an open workspace's tab where it is: nothing is fronted, focused or drawn anew. */
export function setWorkspaceTitle(paneId: string, title: string): void {
  const pane = paneId.startsWith('plugin-workspace:') && contributionById(registry.getArea('panes'), paneId)

  if (pane && pane.title !== title) {
    registry.register({ ...pane, title })
  }
}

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
      conversation: options.conversation,
      dock:
        options.dock ??
        (inToolPanel ? { pane: OVERVIEW_PANE_ID, pos: 'center' } : { pane: 'workspace', pos: 'center' }),
      headerVeto: options.headerVeto,
      minWidth: options.minWidth ?? '22rem',
      placement: inToolPanel ? 'right' : 'main',
      tabLead: options.tabLead,
      uncloseable: options.uncloseable
    },
    id: paneId,
    render: options.headerVeto
      ? () =>
          createElement(
            'div',
            { className: 'flex h-full min-h-0 w-full flex-col', 'data-plugin-page': '' },
            createElement('div', { className: 'relative flex min-h-0 w-full flex-1 flex-col' }, options.render())
          )
      : options.render,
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

  if (options.conversation) {
    const tree = $layoutTree.get()
    noteActiveTreeGroup((tree && findGroupOfPane(tree, paneId)?.id) ?? null)
  }

  return close
}
