// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, expect, it } from 'vitest'

import { closeFilesPane } from '@/app/contrib/close-files-pane'
import { DEFAULT_TREE } from '@/app/contrib/layout-presets'
import { allPaneIds, findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import { applyLayoutPreset, deleteUserPreset, saveCurrentLayoutAs } from '@/components/pane-shell/tree/presets'
import {
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  $userPlacedPanes,
  bindPaneVisibility,
  bindToolPaneCollapse,
  closeTabPane,
  dismissTreePane,
  displayedPaneInGroup,
  isPaneVisible,
  moveTreePane,
  registerPaneCloser,
  registerPaneOpener,
  revealTreePane,
  setTreePaneHidden
} from '@/components/pane-shell/tree/store'
import {
  $workspaceMode,
  $workspaceOwnerKey,
  forgetActivePane,
  rememberActivePane,
  workspaceScopeKey
} from '@/components/pane-shell/workspace-scope'
import { registry } from '@/contrib/registry'
import { $modeShadowed, setInterfaceMode } from '@/store/interface-mode'
import { $fileBrowserOpen, $revealInTreeRequest, revealFileInTree, setFileBrowserOpen } from '@/store/layout'
import { closeOverviewPane } from '@/store/overview-pane'
import { $paneStates, clearAllPaneSizeOverrides, clearPaneWidthOverride, setPaneWidthOverride } from '@/store/panes'
import { closeRightRail } from '@/store/preview'
import { $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { registerToolOpenState } from '@/store/tool-panel-panes'

import { $terminalTakeover } from '../right-sidebar/store'

import {
  $developerToolPanelWidth,
  $developerToolShown,
  evacuateToolsFromSessions,
  hideDeveloperToolPanel,
  installDeveloperToolPanelWidth,
  prepareDeveloperToolPanel,
  toggleDeveloperToolPanel
} from './developer-tool-panel'

afterEach(() => {
  $layoutTree.set(null)
  $collapsedTreeSides.set(new Set())
  $dismissedPanes.set(new Set())
  $hiddenTreePanes.set(new Set())
  $userPlacedPanes.set(new Set())
  $narrowViewport.set(false)
  $shellChoice.set(null)
  closeOverviewPane()
  closeRightRail()
  setInterfaceMode('advanced')
})

it('turns the legacy bottom-right tools into one side panel without losing chats or plugins', () => {
  $shellChoice.set(true)
  $layoutTree.set(split('row', [DEFAULT_TREE, group(['plugin:notes', 'session-tile:other'])]))
  const before = allPaneIds($layoutTree.get()!)
  prepareDeveloperToolPanel('terminal')
  const tree = $layoutTree.get()!
  const panel = findGroupOfPane(tree, 'terminal')!
  expect(panel.panes).toEqual(['files', 'review', 'terminal'])
  // The app gathered them; only a drag is the user's placement.
  expect($userPlacedPanes.get().size).toBe(0)
  expect(allPaneIds(tree).sort()).toEqual(before.sort())
  expect(panel.active).toBe('terminal')
  expect(isPaneVisible('terminal')).toBe(true)
  expect(isPaneVisible('files')).toBe(false)
  prepareDeveloperToolPanel('files')
  expect($layoutTree.get()).toBe(tree)
  revealTreePane('files')
  expect(isPaneVisible('files')).toBe(true)
  expect(isPaneVisible('terminal')).toBe(false)
  expect(hideDeveloperToolPanel('files')).toBe(true)
  expect(isPaneVisible('files')).toBe(false)
  expect(isPaneVisible('terminal')).toBe(false)
  revealTreePane('terminal')
  expect(isPaneVisible('terminal')).toBe(true)
})

it('does not count topping up the panel as the user placing a tool', () => {
  $shellChoice.set(true)
  $layoutTree.set(
    split('row', [group(['workspace']), group(['portal-overview', 'files'], { id: 'panel' }), group(['review'])])
  )
  prepareDeveloperToolPanel('review')
  expect(findGroupOfPane($layoutTree.get()!, 'review')?.id).toBe('panel')
  expect($userPlacedPanes.get().size).toBe(0)
})

it('leaves a Browser the user dragged into a chat strip there on reveal', () => {
  $shellChoice.set(true)
  $layoutTree.set(
    split('row', [DEFAULT_TREE, group(['session-tile:other'], { id: 'chat' }), group(['preview-tile:browser'])])
  )
  moveTreePane('preview-tile:browser', { groupId: 'chat', pos: 'center' })
  prepareDeveloperToolPanel('terminal')
  const panel = findGroupOfPane($layoutTree.get()!, 'terminal')!
  prepareDeveloperToolPanel('preview-tile:browser')
  const chat = findGroupOfPane($layoutTree.get()!, 'session-tile:other')!
  expect(chat.id).not.toBe(panel.id)
  expect(chat.panes).toContain('preview-tile:browser')
  const withBrowser = $layoutTree.get()
  prepareDeveloperToolPanel('terminal')
  expect($layoutTree.get()).toBe(withBrowser)
  expect(hideDeveloperToolPanel('preview-tile:browser')).toBe(false)
  expect(isPaneVisible('terminal')).toBe(true)
  expect(isPaneVisible('preview-tile:browser')).toBe(true)
})

it.each(['files', 'review', 'terminal', 'preview-tile:browser'])('preserves a moved %s through panel toggles and independent resizes', id => {
  $shellChoice.set(true)
  $layoutTree.set(split('row', [group(['workspace'], { id: 'main' }), group(['portal-overview', id], { id: 'panel' })]))
  moveTreePane(id, { groupId: 'main', pos: 'right' })
  const zone = findGroupOfPane($layoutTree.get()!, id)!
  expect(zone.id).not.toBe('panel')
  const stop = installDeveloperToolPanelWidth(document.createElement('div'))

  try {
    setPaneWidthOverride('portal-overview', 410)
    setPaneWidthOverride(id, 530)
    expect($developerToolPanelWidth.get()).toBe(410)
    expect($paneStates.get()[id]?.widthOverride).toBe(530)
    for (const shown of [false, true]) {
      toggleDeveloperToolPanel()
      expect($developerToolShown.get()).toBe(shown)
      expect(isPaneVisible(id)).toBe(true)
    }
    prepareDeveloperToolPanel(id)
    expect(findGroupOfPane($layoutTree.get()!, id)?.id).toBe(zone.id)

    const panel = findGroupOfPane($layoutTree.get()!, 'portal-overview')!
    moveTreePane(id, { groupId: panel.id, pos: 'center' })
    expect($paneStates.get()[id]?.widthOverride).toBeUndefined()
    expect($developerToolPanelWidth.get()).toBe(410)
    expect(hideDeveloperToolPanel(id)).toBe(true)
    expect(isPaneVisible(id)).toBe(false)
  } finally {
    setPaneWidthOverride(id, undefined)
    $developerToolPanelWidth.set(null)
    stop()
  }
})

it('restores a detached Files width separately from Overview when the saved layout is reapplied', () => {
  $shellChoice.set(true)
  const initial = split('row', [group(['workspace'], { id: 'main' }), group(['portal-overview', 'files'])])
  $layoutTree.set(initial)
  moveTreePane('files', { groupId: 'main', pos: 'left' })
  const saved = $layoutTree.get()!
  const stop = installDeveloperToolPanelWidth(document.createElement('div'))

  try {
    setPaneWidthOverride('portal-overview', 410)
    setPaneWidthOverride('files', 530)
    saveCurrentLayoutAs('Detached')
    applyLayoutPreset('default', initial)
    setPaneWidthOverride('portal-overview', 350)
    applyLayoutPreset('user-detached', saved)
    prepareDeveloperToolPanel('files')

    expect(findGroupOfPane($layoutTree.get()!, 'files')?.panes).toEqual(['files'])
    expect($paneStates.get().files?.widthOverride).toBe(530)
    expect($developerToolPanelWidth.get()).toBe(410)
  } finally {
    deleteUserPreset('user-detached')
    clearAllPaneSizeOverrides()
    $developerToolPanelWidth.set(null)
    stop()
  }
})

it('hides only the built-in tools: a plugin pane stacked into the panel stays shown, with its panel', () => {
  $shellChoice.set(true)
  $layoutTree.set(DEFAULT_TREE)
  prepareDeveloperToolPanel('terminal')
  const panel = findGroupOfPane($layoutTree.get()!, 'terminal')!
  moveTreePane('plugin:notes', { groupId: panel.id, pos: 'center' })
  revealTreePane('terminal')

  expect(hideDeveloperToolPanel('terminal')).toBe(true)

  for (const tool of ['files', 'review', 'terminal']) {
    expect(isPaneVisible(tool)).toBe(false)
  }

  expect($hiddenTreePanes.get().has('plugin:notes')).toBe(false)
  expect(isPaneVisible('plugin:notes')).toBe(true)
  // A tool tile still brings its tool back beside the plugin pane.
  revealTreePane('files')
  expect(isPaneVisible('files')).toBe(true)
  expect(findGroupOfPane($layoutTree.get()!, 'plugin:notes')?.id).toBe(panel.id)
})

it.each(['classic', 'narrow'])('keeps the %s layout unchanged', mode => {
  $shellChoice.set(mode !== 'classic')
  $narrowViewport.set(mode === 'narrow')
  $layoutTree.set(DEFAULT_TREE)
  prepareDeveloperToolPanel('terminal')
  expect($layoutTree.get()).toBe(DEFAULT_TREE)
  expect(hideDeveloperToolPanel('terminal')).toBe(false)
})

it('folds a resize of whichever tool shows into the one width every tool panel shares', () => {
  $shellChoice.set(true)
  const root = document.createElement('div')
  const stop = installDeveloperToolPanelWidth(root)

  setPaneWidthOverride('terminal', 480)

  expect($developerToolPanelWidth.get()).toBe(480)
  expect($paneStates.get().terminal?.widthOverride).toBeUndefined()
  expect(root.style.getPropertyValue('--developer-tool-panel-width')).toBe('480px')

  // Classic keeps sizing each pane on its own.
  $shellChoice.set(false)
  setPaneWidthOverride('files', 300)
  expect($paneStates.get().files?.widthOverride).toBe(300)
  expect($developerToolPanelWidth.get()).toBe(480)

  stop()
  setPaneWidthOverride('files', undefined)
  $developerToolPanelWidth.set(null)
})

it('resets the shared tool-panel width when a tool pane or all panes clear width overrides in Portal', () => {
  $shellChoice.set(true)
  const root = document.createElement('div')
  const stop = installDeveloperToolPanelWidth(root)

  try {
    setPaneWidthOverride('portal-overview', 520)
    expect($developerToolPanelWidth.get()).toBe(520)
    expect(root.style.getPropertyValue('--developer-tool-panel-width')).toBe('520px')

    // Clearing a non-tool pane keeps the shared tool-panel width intact.
    clearPaneWidthOverride('sessions')
    expect($developerToolPanelWidth.get()).toBe(520)

    // Clearing a tool pane (e.g. sash double-click) resets back to token default.
    clearPaneWidthOverride('portal-overview')
    expect($developerToolPanelWidth.get()).toBeNull()
    expect(root.style.getPropertyValue('--developer-tool-panel-width')).toBe('')

    // Classic shell clearing a tool pane does not touch Portal's remembered width.
    setPaneWidthOverride('files', 490)
    expect($developerToolPanelWidth.get()).toBe(490)
    $shellChoice.set(false)
    clearPaneWidthOverride('files')
    expect($developerToolPanelWidth.get()).toBe(490)

    // Layout reset in Portal clears the shared tool-panel width as well.
    $shellChoice.set(true)
    clearAllPaneSizeOverrides()
    expect($developerToolPanelWidth.get()).toBeNull()
    expect(root.style.getPropertyValue('--developer-tool-panel-width')).toBe('')
  } finally {
    stop()
    $developerToolPanelWidth.set(null)
  }
})

it('hides store-bound tools through their stores, so a later Show brings them back', () => {
  $shellChoice.set(true)
  $layoutTree.set(DEFAULT_TREE)
  const $files = atom(true)
  const $terminal = atom(true)
  bindPaneVisibility('files', $files, () => $files.set(false), () => $files.set(true))
  bindToolPaneCollapse('terminal', $terminal, () => $terminal.set(false), () => $terminal.set(true), atom(false))
  prepareDeveloperToolPanel('terminal')
  revealTreePane('terminal')

  expect(hideDeveloperToolPanel('terminal')).toBe(true)
  expect($files.get()).toBe(false)
  expect($terminal.get()).toBe(false)
  expect(isPaneVisible('files')).toBe(false)
  expect(isPaneVisible('terminal')).toBe(false)

  // "Show files" (view.showFiles) writes the store.
  $files.set(true)
  expect(isPaneVisible('files')).toBe(true)

  registerPaneCloser('files')
  registerPaneCloser('terminal')
})

// A Browser tab is a main surface to the pane tree; the panel it joins is still the side to Files' closer.
it('keeps one panel when it is closed and reopened with a Browser tab in it', () => {
  $shellChoice.set(true)
  $layoutTree.set(DEFAULT_TREE)
  const browser = 'preview-tile:browser'

  const unregister = [
    registry.register({ id: 'workspace', area: 'panes', data: { placement: 'main' }, render: () => null }),
    registry.register({ id: browser, area: 'panes', data: { placement: 'main' }, render: () => null })
  ]

  setFileBrowserOpen(true)
  bindPaneVisibility('files', $fileBrowserOpen, closeFilesPane, () => setFileBrowserOpen(true))

  prepareDeveloperToolPanel('files')
  const panel = findGroupOfPane($layoutTree.get()!, 'files')!
  moveTreePane(browser, { groupId: $layoutTree.get() ? findGroupOfPane($layoutTree.get()!, 'workspace')!.id : '', pos: 'right' })
  prepareDeveloperToolPanel(browser)
  expect(findGroupOfPane($layoutTree.get()!, browser)?.id).toBe(panel.id)

  expect(hideDeveloperToolPanel(browser)).toBe(true)
  expect(findGroupOfPane($layoutTree.get()!, 'files')?.id).toBe(panel.id)

  // Reopening any tool brings it back in that panel, not in a new one.
  revealTreePane('review')
  prepareDeveloperToolPanel('review')
  expect(findGroupOfPane($layoutTree.get()!, 'review')?.id).toBe(panel.id)
  expect(findGroupOfPane($layoutTree.get()!, browser)?.id).toBe(panel.id)

  registerPaneCloser('files')
  unregister.forEach(stop => stop())
})

it('brings back a detached Files tab the user closed when a file is revealed in it', () => {
  $shellChoice.set(true)

  const unregister = [
    registry.register({ id: 'workspace', area: 'panes', data: { placement: 'main' }, render: () => null }),
    registry.register({
      id: 'files',
      area: 'panes',
      data: { dock: { pane: 'workspace', pos: 'right' }, placement: 'right' },
      render: () => null
    })
  ]

  $layoutTree.set(split('row', [group(['workspace'], { id: 'main' }), group(['portal-overview', 'files'])]))
  setFileBrowserOpen(true)
  bindPaneVisibility('files', $fileBrowserOpen, closeFilesPane, () => setFileBrowserOpen(true))
  moveTreePane('files', { groupId: 'main', pos: 'right' })
  closeTabPane('files')
  expect($dismissedPanes.get().has('files')).toBe(true)

  // Showing the side alone leaves the closed tab closed.
  setFileBrowserOpen(true)
  expect($dismissedPanes.get().has('files')).toBe(true)

  revealFileInTree('/repo/src/index.ts')
  expect(isPaneVisible('files')).toBe(true)

  $revealInTreeRequest.set(null)
  registerPaneCloser('files')
  unregister.forEach(stop => stop())
})

// Files can still leave the tree (its tab's Close, from a layout where it stands beside main). The
// tools that remain are still the panel: the next tool joins them.
it('gathers into the panel that is left when Files has been dismissed', () => {
  $shellChoice.set(true)
  $layoutTree.set(DEFAULT_TREE)
  prepareDeveloperToolPanel('terminal')
  const panel = findGroupOfPane($layoutTree.get()!, 'terminal')!
  dismissTreePane('files')
  moveTreePane('chat-items', { groupId: findGroupOfPane($layoutTree.get()!, 'workspace')!.id, pos: 'right' })

  prepareDeveloperToolPanel('chat-items')

  expect(findGroupOfPane($layoutTree.get()!, 'chat-items')?.id).toBe(panel.id)
  expect(hideDeveloperToolPanel('chat-items')).toBe(true)
})

// A zone the user tiled with Browser tabs is theirs, however many tabs it holds.
it('never takes a zone of Browser tabs for the panel', () => {
  $shellChoice.set(true)
  $layoutTree.set(
    split('row', [DEFAULT_TREE, group(['preview-tile:a', 'preview-tile:b', 'preview-tile:c', 'preview-tile:d'])])
  )
  prepareDeveloperToolPanel('terminal')
  const panel = findGroupOfPane($layoutTree.get()!, 'terminal')!
  const browsers = findGroupOfPane($layoutTree.get()!, 'preview-tile:a')!
  expect(browsers.id).not.toBe(panel.id)

  moveTreePane('review', { groupId: findGroupOfPane($layoutTree.get()!, 'workspace')!.id, pos: 'left' })
  prepareDeveloperToolPanel('review')

  expect(findGroupOfPane($layoutTree.get()!, 'review')?.id).toBe(panel.id)
  // And hiding from a Browser zone is that tab's own toggle, not the panel's.
  expect(hideDeveloperToolPanel('preview-tile:a')).toBe(false)
})

// HADESK-82: Simple mode rests every built-in tool closed (SIMPLE_POLICY shadows them), so the
// panel's reveal used to surface only Files and a Browser the user had open stayed away — with no
// developer rail in Simple (Advanced chrome, by design) to bring it back.
it('opens Overview from the panel toggle in Simple mode, without surfacing Files or writing a preference', () => {
  $shellChoice.set(true)
  setInterfaceMode('simple')
  const stop = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })

  $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['portal-overview', 'files'])]))
  setTreePaneHidden('portal-overview', true)
  setTreePaneHidden('files', true)
  $collapsedTreeSides.set(new Set(['right']))

  expect(toggleDeveloperToolPanel()).toBe(true)

  expect(isPaneVisible('portal-overview')).toBe(true)
  // The mode still decides what rests: no developer instrumentation was turned on.
  expect(isPaneVisible('files')).toBe(false)
  expect($modeShadowed('fileBrowserOpen').get()).toBe(true)
  expect($fileBrowserOpen.get()).toBe(false)
  expect($collapsedTreeSides.get().has('right')).toBe(false)

  stop()
})

it('defaults to Overview when no Browser is open in Advanced mode', () => {
  $shellChoice.set(true)
  const stop = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['portal-overview', 'files'])]))
  setTreePaneHidden('portal-overview', true)
  setTreePaneHidden('files', true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible('portal-overview')).toBe(true)
  stop()
})
it('docks tool-panel plugin panes (e.g. Bot Screen) into the right-hand tool panel in Portal and main workspace in Classic', async () => {
  const { openPluginWorkspace } = await import('@/sdk/open-workspace')
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['portal-overview', 'files'])]))

  const closePortal = openPluginWorkspace('hermes-bots:screen:ops', {
    render: () => null,
    surface: 'tool-panel',
    title: 'Ops · Screen'
  })

  const registeredPortal = registry.getArea('panes').find(p => p.id === 'plugin-workspace:hermes-bots:screen:ops')
  expect((registeredPortal?.data as { placement?: string })?.placement).toBe('right')
  expect((registeredPortal?.data as { dock?: { pane: string } })?.dock?.pane).toBe('portal-overview')
  closePortal()

  $shellChoice.set(false)
  const closeClassic = openPluginWorkspace('hermes-bots:screen:ops', {
    render: () => null,
    surface: 'tool-panel',
    title: 'Ops · Screen'
  })
  const registeredClassic = registry.getArea('panes').find(p => p.id === 'plugin-workspace:hermes-bots:screen:ops')
  expect((registeredClassic?.data as { placement?: string })?.placement).toBe('main')
  expect((registeredClassic?.data as { dock?: { pane: string } })?.dock?.pane).toBe('workspace')
  closeClassic()
  stopOverview()
})

it('leaves the classic tree alone', () => {
  $shellChoice.set(false)
  $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['files'])]))
  const tree = $layoutTree.get()

  expect(toggleDeveloperToolPanel()).toBe(false)
  expect($layoutTree.get()).toBe(tree)
})

// HADESK-194 follow-up: a tool-panel plugin pane (Bot Screen) has no rail tile, so the side toggle
// hid its tab along with the built-in tools and left it mounted but unreachable.
it('restores a tool-panel plugin pane (Bot Screen) when the side is hidden and shown again', async () => {
  const { openPluginWorkspace } = await import('@/sdk/open-workspace')
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['portal-overview', 'files'])]))

  const paneId = 'plugin-workspace:hermes-bots:screen:a'
  const close = openPluginWorkspace('hermes-bots:screen:a', {
    render: () => null,
    surface: 'tool-panel',
    tabLead: () => null,
    title: 'A · Screen'
  })

  expect(findGroupOfPane($layoutTree.get()!, paneId)?.id).toBe(findGroupOfPane($layoutTree.get()!, 'portal-overview')?.id)
  expect(isPaneVisible(paneId)).toBe(true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible(paneId)).toBe(false)
  expect($hiddenTreePanes.get().has(paneId)).toBe(true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($hiddenTreePanes.get().has(paneId)).toBe(false)
  expect(isPaneVisible(paneId)).toBe(true)
  expect((registry.getArea('panes').find(p => p.id === paneId)?.data as { tabLead?: unknown })?.tabLead).toBeTypeOf(
    'function'
  )

  close()
  stopOverview()
})

it('shows the panel again as the toggle hid it, with the same tab in front', () => {
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  // Files in front of the panel, Review standing in a zone of its own beside it. Terminal is a closed tab
  // in the panel; its store says so, as the controller registers it. Files gets its own opener and
  // closer here, so Show's restore through the opener does not lean on what an earlier test bound.
  registerToolOpenState('terminal', () => $terminalTakeover.get())
  registerPaneOpener('files', () => setFileBrowserOpen(true))
  registerPaneCloser('files', () => setFileBrowserOpen(false))
  setFileBrowserOpen(true)
  $layoutTree.set(
    split('row', [
      group(['sessions']),
      group(['workspace']),
      group(['portal-overview', 'files', 'terminal'], { active: 'files' }),
      group(['review'])
    ])
  )
  expect(isPaneVisible('files')).toBe(true)
  expect(isPaneVisible('review')).toBe(true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible('files')).toBe(false)
  expect(isPaneVisible('review')).toBe(false)

  // Both come back into the one panel, Files in front again rather than Overview or Review.
  expect(toggleDeveloperToolPanel()).toBe(true)
  const panel = findGroupOfPane($layoutTree.get()!, 'files')!
  expect(panel.active).toBe('files')
  expect(isPaneVisible('files')).toBe(true)
  expect(panel.panes).toContain('review')
  expect($hiddenTreePanes.get().has('review')).toBe(false)
  registerPaneCloser('files')
  setFileBrowserOpen(false)
  stopOverview()
})

// Visiting another chat that shows its own tools must not cost the first chat its hidden panel.
it('keeps a chat’s hidden panel while another chat shows its tools', () => {
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  $layoutTree.set(
    split('row', [group(['sessions']), group(['workspace']), group(['portal-overview', 'files', 'review'], { active: 'review' })])
  )
  $selectedStoredSessionId.set('chat-a')
  expect(toggleDeveloperToolPanel()).toBe(true)

  // Chat B shows Overview, then chat A comes back with nothing on screen.
  $selectedStoredSessionId.set('chat-b')
  revealTreePane('portal-overview')
  expect($developerToolShown.get()).toBe(true)
  setTreePaneHidden('portal-overview', true)
  $selectedStoredSessionId.set('chat-a')

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible('review')).toBe(true)

  $selectedStoredSessionId.set(null)
  stopOverview()
})

it('does not bring one chat’s hidden panel back in another chat', () => {
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  $layoutTree.set(
    split('row', [group(['sessions']), group(['workspace']), group(['portal-overview', 'files', 'review'], { active: 'review' })])
  )
  $selectedStoredSessionId.set('chat-a')
  expect(toggleDeveloperToolPanel()).toBe(true)

  $selectedStoredSessionId.set('chat-b')
  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible('portal-overview')).toBe(true)
  expect(isPaneVisible('review')).toBe(false)

  $selectedStoredSessionId.set(null)
  stopOverview()
})

// A chat with no folder hides Files. With Files in front the strip paints Overview in its place, and
// the toggle read the panel as empty, so its first press only re-showed it.
it('hides a panel whose front tab is hidden while the strip paints another one', () => {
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
  setTreePaneHidden('files', true)
  expect(isPaneVisible('portal-overview')).toBe(false)
  expect($developerToolShown.get()).toBe(true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($hiddenTreePanes.get().has('portal-overview')).toBe(true)
  expect($developerToolShown.get()).toBe(false)
  stopOverview()
})

it('brings Overview back in front when it was, with the tabs behind it restored', () => {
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
      group(['portal-overview', 'review'], { active: 'portal-overview' })
    ])
  )

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($hiddenTreePanes.get().has('review')).toBe(true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($hiddenTreePanes.get().has('review')).toBe(false)
  expect(findGroupOfPane($layoutTree.get()!, 'review')?.active).toBe('portal-overview')
  stopOverview()
})

// Hide closes every tool in each zone it hides, not only the side panel's.
// The panel's Files is hidden (no folder), so its strip paints Overview; a Terminal zone stands before
// it in the tree. Overview, the tab on screen, is what Show must bring back in front.
it('records the tab the panel paints as its front, not the first tool in the tree', () => {
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  const stopTerminal = registry.register({ id: 'terminal', area: 'panes', data: { placement: 'right' }, render: () => null })
  $layoutTree.set(
    split('row', [
      group(['sessions']),
      group(['workspace']),
      group(['terminal']),
      group(['portal-overview', 'review'], { active: 'review' })
    ])
  )
  setTreePaneHidden('review', true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible('terminal')).toBe(false)
  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(displayedPaneInGroup(findGroupOfPane($layoutTree.get()!, 'portal-overview')!)).toBe('portal-overview')
  stopTerminal()
  stopOverview()
})

// Two zones each paint a stand-in for a hidden active tab, so each needs its own painted tab: Hide must
// take Terminal (Review's stand-in) along with the panel, not read Overview for both zones.
it('hides every zone that paints a stand-in, each with its own painted tab', () => {
  $shellChoice.set(true)
  const stops = ['portal-overview', 'review', 'terminal'].map(id =>
    registry.register({ id, area: 'panes', data: { placement: 'right' }, render: () => null })
  )
  $layoutTree.set(
    split('row', [
      group(['sessions']),
      group(['workspace']),
      group(['portal-overview', 'files'], { active: 'files' }),
      group(['review', 'terminal'], { active: 'review' })
    ])
  )
  setTreePaneHidden('files', true)
  setTreePaneHidden('review', true)
  const zone = () => findGroupOfPane($layoutTree.get()!, 'terminal')
  expect(displayedPaneInGroup(zone()!)).toBe('terminal')

  expect(toggleDeveloperToolPanel()).toBe(true)
  const after = zone()
  expect(after ? displayedPaneInGroup(after) : '').not.toBe('terminal')
  stops.forEach(stop => stop())
})

it('brings back a tab behind the front one in another zone too', () => {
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
      // The side panel is the first zone (the most built-in tools, first on a tie); Review waits behind
      // Terminal in the other. (Not Files: an earlier test's Files opener outlives it.)
      split('column', [
        group(['portal-overview', 'files'], { active: 'portal-overview' }),
        group(['terminal', 'review'], { active: 'terminal' })
      ])
    ])
  )

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($hiddenTreePanes.get().has('review')).toBe(true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($hiddenTreePanes.get().has('review')).toBe(false)
  stopOverview()
})

// An unregistered active tab (a plugin not loaded) is skipped by the strip just like a hidden one.
it('hides a panel whose front tab is an unregistered plugin while the strip paints Overview', () => {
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
      group(['plugin:gone', 'portal-overview'], { active: 'plugin:gone' })
    ])
  )
  expect($developerToolShown.get()).toBe(true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect($hiddenTreePanes.get().has('portal-overview')).toBe(true)
  stopOverview()
})

// The strip stands the workspace's remembered tab in for a hidden front one, not always the first.
it('records the tab the strip paints in place of a hidden front one', () => {
  $shellChoice.set(true)
  const stops = ['portal-overview', 'review'].map(id =>
    registry.register({ id, area: 'panes', data: { placement: 'right', uncloseable: true }, render: () => null })
  )
  $layoutTree.set(
    split('row', [
      group(['sessions']),
      group(['workspace']),
      group(['portal-overview', 'review', 'files'], { active: 'files' })
    ])
  )
  setTreePaneHidden('files', true)
  rememberActivePane(workspaceScopeKey($workspaceMode.get(), $workspaceOwnerKey.get()), 'review')

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(findGroupOfPane($layoutTree.get()!, 'review')?.active).toBe('review')

  forgetActivePane(workspaceScopeKey($workspaceMode.get(), $workspaceOwnerKey.get()))
  stops.forEach(stop => stop())
})

it('forgets what the toggle hid once a tool is shown another way', () => {
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  $layoutTree.set(
    split('row', [group(['sessions']), group(['workspace']), group(['portal-overview', 'files', 'review'], { active: 'review' })])
  )
  expect(toggleDeveloperToolPanel()).toBe(true)

  // The rail shows Files, then its closer hides it again: the hidden Review is no longer the last panel.
  revealTreePane('files')
  expect(isPaneVisible('files')).toBe(true)
  setTreePaneHidden('files', true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible('portal-overview')).toBe(true)
  expect(isPaneVisible('review')).toBe(false)
  stopOverview()
})

it('evacuates tools trapped in the left sessions group to the right of workspace without uncollapsing left', () => {
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { dock: { pane: 'workspace', pos: 'right' }, placement: 'right', uncloseable: true },
    render: () => null
  })
  const stopSessions = registry.register({
    id: 'sessions',
    area: 'panes',
    data: { placement: 'left' },
    render: () => null
  })
  const stopWorkspace = registry.register({
    id: 'workspace',
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    render: () => null
  })

  $layoutTree.set(
    split('row', [
      group(['sessions', 'portal-overview', 'files', 'review', 'terminal', 'preview-tile:stuck'], {
        active: 'sessions',
        id: 'grp-sessions'
      }),
      group(['workspace'], { active: 'workspace', id: 'grp-main' })
    ])
  )
  setTreePaneHidden('portal-overview', true)
  setTreePaneHidden('files', true)
  setTreePaneHidden('review', true)
  setTreePaneHidden('terminal', true)
  setTreePaneHidden('preview-tile:stuck', true)
  $collapsedTreeSides.set(new Set(['left', 'right']))

  expect(toggleDeveloperToolPanel()).toBe(true)

  const tree = $layoutTree.get()!
  const sessionsGroup = findGroupOfPane(tree, 'sessions')!
  const overviewGroup = findGroupOfPane(tree, 'portal-overview')!

  expect(sessionsGroup.panes).toEqual(['sessions'])
  expect(overviewGroup.id).not.toBe(sessionsGroup.id)
  expect(overviewGroup.panes).toEqual(
    expect.arrayContaining(['portal-overview', 'files', 'review', 'terminal', 'preview-tile:stuck'])
  )
  expect(isPaneVisible('portal-overview')).toBe(true)
  expect($collapsedTreeSides.get().has('right')).toBe(false)
  expect($collapsedTreeSides.get().has('left')).toBe(true)

  expect(tree.type).toBe('split')
  const row = tree as Extract<typeof tree, { type: 'split' }>
  const mainIndex = row.children.findIndex(child => allPaneIds(child).includes('workspace'))
  const panelIndex = row.children.findIndex(child => allPaneIds(child).includes('portal-overview'))
  expect(panelIndex).toBeGreaterThan(mainIndex)

  stopWorkspace()
  stopSessions()
  stopOverview()
})

it('re-docks a standalone tool panel standing left of workspace onto the right of workspace', () => {
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { dock: { pane: 'workspace', pos: 'right' }, placement: 'right', uncloseable: true },
    render: () => null
  })

  $layoutTree.set(
    split('row', [
      group(['sessions'], { id: 'grp-sessions' }),
      group(['portal-overview', 'files'], { active: 'portal-overview', id: 'grp-left-tools' }),
      group(['workspace'], { id: 'grp-main' })
    ])
  )
  setTreePaneHidden('portal-overview', true)
  setTreePaneHidden('files', true)

  expect(toggleDeveloperToolPanel()).toBe(true)

  const tree = $layoutTree.get()!
  expect(tree.type).toBe('split')
  const row = tree as Extract<typeof tree, { type: 'split' }>
  const mainIndex = row.children.findIndex(child => allPaneIds(child).includes('workspace'))
  const panelIndex = row.children.findIndex(child => allPaneIds(child).includes('portal-overview'))

  expect(panelIndex).toBeGreaterThan(mainIndex)
  expect(findGroupOfPane(tree, 'sessions')?.panes).toEqual(['sessions'])
  expect(isPaneVisible('portal-overview')).toBe(true)

  stopOverview()
})

it('evacuateToolsFromSessions preserves the active visible tab of an existing right panel', () => {
  $shellChoice.set(true)
  $layoutTree.set(
    split('row', [
      group(['sessions', 'terminal'], { active: 'sessions', id: 'grp-sessions' }),
      group(['workspace'], { active: 'workspace', id: 'grp-main' }),
      group(['portal-overview', 'files'], { active: 'portal-overview', id: 'grp-right' })
    ])
  )
  setTreePaneHidden('terminal', true)

  expect(evacuateToolsFromSessions()).toBe(true)

  const tree = $layoutTree.get()!
  expect(findGroupOfPane(tree, 'sessions')?.panes).toEqual(['sessions'])
  const right = findGroupOfPane(tree, 'portal-overview')!
  expect(right.panes).toContain('terminal')
  expect(right.active).toBe('portal-overview')
})

it('evacuateToolsFromSessions preserves a single visible tool already standing right of chat', () => {
  $shellChoice.set(true)
  $layoutTree.set(
    split('row', [
      group(['sessions', 'portal-overview'], { active: 'portal-overview', id: 'grp-sessions' }),
      group(['workspace'], { active: 'workspace', id: 'grp-main' }),
      group(['files'], { active: 'files', id: 'grp-files' })
    ])
  )

  expect(evacuateToolsFromSessions()).toBe(true)

  const tree = $layoutTree.get()!
  expect(findGroupOfPane(tree, 'sessions')?.panes).toEqual(['sessions'])
  const right = findGroupOfPane(tree, 'files')!
  expect(right.panes).toContain('portal-overview')
  expect(right.active).toBe('files')
})

it('evacuateToolsFromSessions preserves a visible non-tool plugin tab in the confirmed right panel', () => {
  $shellChoice.set(true)
  $layoutTree.set(
    split('row', [
      group(['sessions', 'terminal'], { active: 'sessions', id: 'grp-sessions' }),
      group(['workspace'], { active: 'workspace', id: 'grp-main' }),
      group(['portal-overview', 'files', 'plugin:notes'], { active: 'plugin:notes', id: 'grp-right' })
    ])
  )
  setTreePaneHidden('terminal', true)

  expect(evacuateToolsFromSessions()).toBe(true)

  const tree = $layoutTree.get()!
  expect(findGroupOfPane(tree, 'sessions')?.panes).toEqual(['sessions'])
  const right = findGroupOfPane(tree, 'plugin:notes')!
  expect(right.panes).toContain('terminal')
  expect(right.active).toBe('plugin:notes')
})

it('evacuateToolsFromSessions leaves a user-tiled Browser zone untouched when repairing sessions', () => {
  $shellChoice.set(true)
  $layoutTree.set(
    split('row', [
      group(['sessions', 'portal-overview'], { active: 'portal-overview', id: 'grp-sessions' }),
      group(['workspace'], { active: 'workspace', id: 'grp-main' }),
      group(['preview-tile:web'], { active: 'preview-tile:web', id: 'grp-browser' })
    ])
  )

  expect(evacuateToolsFromSessions()).toBe(true)

  const tree = $layoutTree.get()!
  expect(findGroupOfPane(tree, 'sessions')?.panes).toEqual(['sessions'])
  expect(findGroupOfPane(tree, 'preview-tile:web')?.panes).toEqual(['preview-tile:web'])
  expect(findGroupOfPane(tree, 'portal-overview')?.id).not.toBe(findGroupOfPane(tree, 'preview-tile:web')?.id)
})
