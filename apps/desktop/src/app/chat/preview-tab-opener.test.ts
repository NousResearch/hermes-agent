// @vitest-environment jsdom
import { beforeAll, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

import '@/store/session-states'

import { findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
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

// The real stores plus the preview-tile watchers: closing the tab lets the tree
// move the selection first, and the store's own re-select (and its reveal) must
// still land on the opener rather than the tab that slid into the slot.
it('closing a preview opened from A in [A, B, C] selects and fronts A, not C', () => {
  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'workspace'
  })
  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  $selectedStoredSessionId.set('primary')
  noteActiveTreeGroup('main')

  for (const name of ['a', 'b', 'c']) {
    openPreview(file(name))
  }

  $layoutTree.set(
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'main' }),
      group([paneOf('a'), paneOf('b'), paneOf('c')], { active: paneOf('a'), id: 'panel' })
    ])
  )
  noteActiveTreeGroup('panel')
  selectRightRailTab(tabId('a'))

  openPreview(file('d'))
  expect($rightRailActiveTabId.get()).toBe(tabId('d'))
  closeRightRailTab(tabId('d'))

  expect($rightRailActiveTabId.get()).toBe(tabId('a'))
  expect(findGroupOfPane($layoutTree.get()!, paneOf('a'))?.active).toBe(paneOf('a'))
})
