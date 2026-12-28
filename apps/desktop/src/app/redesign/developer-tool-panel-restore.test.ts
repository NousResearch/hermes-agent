// @vitest-environment jsdom
// Own file: this binds Files and Terminal to their real stores, and those bindings, openers and
// readers outlive the test (a store listener has no unbind), so they would steer later tests' trees.
import { atom } from 'nanostores'
import { afterEach, expect, it } from 'vitest'

import { findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $hiddenTreePanes,
  $layoutTree,
  bindPaneVisibility,
  bindToolPaneCollapse,
  registerPaneCloser,
  revealTreePane
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $fileBrowserOpen, setFileBrowserOpen } from '@/store/layout'
import { closeOverviewPane } from '@/store/overview-pane'
import { $shellChoice } from '@/store/shell-variant'
import { registerToolOpenState } from '@/store/tool-panel-panes'

import { $terminalTakeover } from '../right-sidebar/store'

import { toggleDeveloperToolPanel } from './developer-tool-panel'

afterEach(() => {
  $layoutTree.set(null)
  $hiddenTreePanes.set(new Set())
  $shellChoice.set(null)
  closeOverviewPane()
})

it('brings back every open tab the toggle closed, through the tools’ own stores', () => {
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  $layoutTree.set(
    split('row', [
      group(['sessions']),
      group(['workspace']),
      group(['portal-overview', 'files', 'terminal'], { active: 'files' })
    ])
  )
  setFileBrowserOpen(true)
  $terminalTakeover.set(true)
  registerToolOpenState('files', () => $fileBrowserOpen.get())
  registerToolOpenState('terminal', () => $terminalTakeover.get())
  bindPaneVisibility(
    'files',
    $fileBrowserOpen,
    () => setFileBrowserOpen(false),
    () => setFileBrowserOpen(true)
  )
  bindToolPaneCollapse(
    'terminal',
    $terminalTakeover,
    () => $terminalTakeover.set(false),
    () => $terminalTakeover.set(true),
    atom(false)
  )
  revealTreePane('files')

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($fileBrowserOpen.get()).toBe(false)
  expect($terminalTakeover.get()).toBe(false)

  // Terminal was open behind Files: it comes back too, and both stores say so (what the chat records).
  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($fileBrowserOpen.get()).toBe(true)
  expect($terminalTakeover.get()).toBe(true)
  expect(findGroupOfPane($layoutTree.get()!, 'files')?.active).toBe('files')

  registerPaneCloser('files')
  registerPaneCloser('terminal')
  $terminalTakeover.set(false)
  setFileBrowserOpen(false)
  stopOverview()
})
