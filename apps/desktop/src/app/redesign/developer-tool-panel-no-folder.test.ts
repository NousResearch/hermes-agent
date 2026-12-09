// @vitest-environment jsdom
// Own file: the tool-panel tests bind Files straight to $fileBrowserOpen, and those bindings outlive
// their tests (a store listener has no unbind), so any later open of Files would unhide it there.
import { atom, computed } from 'nanostores'
import { afterEach, expect, it } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import {
  $hiddenTreePanes,
  $layoutTree,
  bindPaneVisibility,
  isPaneVisible,
  registerPaneCloser
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $fileBrowserOpen, setFileBrowserOpen } from '@/store/layout'
import { closeOverviewPane } from '@/store/overview-pane'
import { $shellChoice } from '@/store/shell-variant'
import { registerToolOpenState } from '@/store/tool-panel-panes'

import { toggleDeveloperToolPanel } from './developer-tool-panel'

afterEach(() => {
  $layoutTree.set(null)
  $hiddenTreePanes.set(new Set())
  $shellChoice.set(null)
  closeOverviewPane()
})

// A chat with no folder keeps Files open but hidden. Hide and Show must keep it open (it shows once
// the chat gets a folder) without forcing an empty tree on screen meanwhile.
it('keeps Files open but hidden across Hide and Show in a chat with no folder', () => {
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  $layoutTree.set(
    split('row', [group(['sessions']), group(['workspace']), group(['portal-overview', 'files'], { active: 'files' })])
  )
  const $folder = atom(false)
  setFileBrowserOpen(true)
  registerToolOpenState('files', () => $fileBrowserOpen.get())
  bindPaneVisibility(
    'files',
    computed([$folder, $fileBrowserOpen], (folder, open) => folder && open),
    () => setFileBrowserOpen(false),
    () => setFileBrowserOpen(true)
  )

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($fileBrowserOpen.get()).toBe(false)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($fileBrowserOpen.get()).toBe(true)
  expect($hiddenTreePanes.get().has('files')).toBe(true)
  expect(isPaneVisible('portal-overview')).toBe(true)

  $folder.set(true)
  expect($hiddenTreePanes.get().has('files')).toBe(false)

  registerPaneCloser('files')
  setFileBrowserOpen(false)
  stopOverview()
})
