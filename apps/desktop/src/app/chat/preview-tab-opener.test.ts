// @vitest-environment jsdom
import { beforeAll, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

import '@/store/session-states'

import { findGroup, group, split } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
  activateTreePane,
  declareDefaultTree,
  moveTreePane,
  noteActiveTreeGroup,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $rightRailActiveTabId, selectRightRailTab } from '@/store/layout'
import { $previewTabs, closeRightRailTab, openPreview, type PreviewTarget } from '@/store/preview'
import { $selectedStoredSessionId } from '@/store/session'

import { watchPreviewTiles } from './preview-tile'

const file = (name: string): PreviewTarget => ({
  kind: 'file',
  label: name,
  path: `/w/${name}.md`,
  previewKind: 'text',
  source: `/w/${name}.md`,
  url: `file:///w/${name}.md`
})

const tabId = (name: string) => $previewTabs.get().find(tab => tab.id.endsWith(`/w/${name}.md`))!.id
const paneOf = (name: string) => `preview-tile:${tabId(name)}`

beforeAll(() => {
  watchContributedPanes()
  watchPreviewTiles()
})

// The real stores plus the preview-tile watchers: closing the tab lets the tree
// pick (its opener rule, else its neighbour), and the store's re-select and its
// reveal must follow that pick instead of choosing the slot neighbour itself.
it('closing a preview opened from A in [A, B, C] selects and fronts A; once forgotten, the tree and store agree', () => {
  for (const id of ['workspace', 'tool']) {
    registry.register({ area: 'panes', data: { placement: 'main' }, id, render: () => null, title: id })
  }

  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  $selectedStoredSessionId.set('primary')

  for (const name of ['a', 'b', 'c', 'd', 'e']) {
    openPreview(file(name))
  }

  const panel = () => findGroup($layoutTree.get()!, 'panel')!
  // The wide portal's side panel: every preview is one of its tabs.
  $layoutTree.set(
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'main' }),
      group([paneOf('a'), paneOf('b'), paneOf('c'), 'tool'], { active: paneOf('a'), id: 'panel' }),
      group([paneOf('d'), paneOf('e')], { active: paneOf('d'), id: 'parked' })
    ])
  )
  noteActiveTreeGroup('panel')
  selectRightRailTab(tabId('a'))

  // D opens from A: appended to the panel and fronted.
  moveTreePane(paneOf('d'), { groupId: 'panel', pos: 'center' })
  selectRightRailTab(tabId('d'))
  closeRightRailTab(tabId('d'))

  expect($rightRailActiveTabId.get()).toBe(tabId('a'))
  expect(panel().active).toBe(paneOf('a'))

  // E opens from A, the user visits the tool tab and comes back: the store keeps no opener of
  // its own, so it cannot pick a tab the tree did not.
  moveTreePane(paneOf('e'), { groupId: 'panel', pos: 'center' })
  selectRightRailTab(tabId('e'))
  activateTreePane('panel', 'tool')
  activateTreePane('panel', paneOf('e'))
  closeRightRailTab(tabId('e'))

  // Whatever the tree fronted, the selection names that same tab (no reveal overriding it).
  expect(`preview-tile:${$rightRailActiveTabId.get()}`).toBe(panel().active)
})
