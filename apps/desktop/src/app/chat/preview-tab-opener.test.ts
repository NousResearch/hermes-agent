// @vitest-environment jsdom
import { beforeAll, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

import '@/store/session-states'

import { findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
  activateTreePane,
  declareDefaultTree,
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

// The real stores plus the preview-tile watchers on the wide portal: `openPreview` docks the
// tab in the side panel and its reveal fronts the Overview on the way to the preview. Closing
// the tab must return to the tab it was opened from, and the store's re-select (and its
// reveal) must follow what the tree fronted rather than choosing the slot neighbour.
it('closing a preview opened from A in [A, B, C] selects and fronts A; once forgotten, the tree and store agree', () => {
  for (const id of ['workspace', 'portal-overview', 'tool']) {
    registry.register({ area: 'panes', data: { placement: 'main' }, id, render: () => null, title: id })
  }

  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  $selectedStoredSessionId.set('primary')

  for (const name of ['a', 'b', 'c']) {
    openPreview(file(name))
  }

  const panel = () => findGroupOfPane($layoutTree.get()!, paneOf('a'))!
  $layoutTree.set(
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'main' }),
      group(['portal-overview', paneOf('a'), paneOf('b'), paneOf('c'), 'tool'], { active: paneOf('a'), id: 'panel' })
    ])
  )
  noteActiveTreeGroup('panel')
  selectRightRailTab(tabId('a'))

  openPreview(file('d'))
  expect(panel().panes).toContain(paneOf('d'))
  expect(panel().active).toBe(paneOf('d'))
  closeRightRailTab(tabId('d'))

  expect($rightRailActiveTabId.get()).toBe(tabId('a'))
  expect(panel().active).toBe(paneOf('a'))

  // E opens from A, the user visits the tool tab and comes back: the opener is forgotten, and
  // the selection names whatever the tree fronted.
  openPreview(file('e'))
  activateTreePane(panel().id, 'tool')
  activateTreePane(panel().id, paneOf('e'))
  closeRightRailTab(tabId('e'))

  expect(`preview-tile:${$rightRailActiveTabId.get()}`).toBe(panel().active)
})
