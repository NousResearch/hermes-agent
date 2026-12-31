// @vitest-environment jsdom
import { computed } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { LayoutNode } from '@/components/pane-shell/tree/model'

beforeEach(() => {
  window.localStorage.clear()
  vi.resetModules()
})

afterEach(() => {
  vi.resetModules()
})

async function bootHarness(portal: boolean) {
  window.localStorage.setItem('hermes.desktop.agentShell.v1', portal ? 'true' : 'false')
  window.localStorage.setItem('hermes.desktop.interfaceMode.v1', 'advanced')

  const model = await import('@/components/pane-shell/tree/model')
  const tree = await import('@/components/pane-shell/tree/store')
  const presets = await import('@/components/pane-shell/tree/presets')
  const editMode = await import('@/components/pane-shell/edit-mode')
  const layoutPresets = await import('@/app/contrib/layout-presets')
  const layoutSides = await import('@/app/contrib/layout-sides')
  const rightSidebar = await import('@/app/right-sidebar/store')
  const revealFocus = await import('@/app/right-sidebar/terminal/reveal-focus')
  const devPanel = await import('@/app/redesign/developer-tool-panel')
  const layout = await import('@/store/layout')
  const review = await import('@/store/review')
  const overview = await import('@/store/overview-pane')
  const mode = await import('@/store/interface-mode')
  const shell = await import('@/store/shell-variant')
  const { registry } = await import('@/contrib/registry')

  registry.registerMany([
    {
      area: 'panes',
      data: { dock: { pane: 'workspace', pos: 'left' }, placement: 'left' },
      id: 'sessions',
      render: () => null,
      title: 'Sessions'
    },
    {
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'Workspace'
    },
    {
      area: 'panes',
      data: { dock: { pane: 'workspace', pos: 'right' }, placement: 'right', uncloseable: true },
      id: overview.OVERVIEW_PANE_ID,
      render: () => null,
      title: 'Overview'
    },
    {
      area: 'panes',
      data: { dock: { pane: 'workspace', pos: 'right' }, placement: 'right' },
      id: 'files',
      render: () => null,
      title: 'Files'
    },
    {
      area: 'panes',
      data: { placement: 'right' },
      id: 'review',
      render: () => null,
      title: 'Review'
    },
    {
      area: 'panes',
      data: { lifecycleKeepAlive: true, placement: 'bottom' },
      id: 'terminal',
      render: () => null,
      title: 'Terminal'
    }
  ])

  layoutPresets.registerLayoutPresets()
  tree.declareDefaultTree(layoutPresets.DEFAULT_TREE, layoutPresets.BASIC_TREE)
  tree.hydrateContributedPanes()
  layoutSides.bindLayoutSides()
  tree.bindPaneVisibility(
    'files',
    layout.$fileBrowserOpen,
    () => layout.setFileBrowserOpen(false),
    () => layout.setFileBrowserOpen(true)
  )
  tree.bindPaneVisibility('review', review.$reviewOpen, review.closeReview, () => review.openReview())
  tree.bindPaneVisibility(
    overview.OVERVIEW_PANE_ID,
    computed([overview.$overviewOpen, shell.$portalShell], (open, isPortal) => open && isPortal),
    overview.closeOverviewPane,
    overview.openOverviewPane
  )
  tree.bindToolPaneCollapse(
    'terminal',
    rightSidebar.$terminalTakeover,
    () => rightSidebar.setTerminalTakeover(false),
    () => rightSidebar.setTerminalTakeover(true),
    rightSidebar.$terminalCollapsedRail
  )

  tree.$narrowViewport.set(false)
  shell.$shellChoice.set(portal)
  mode.setInterfaceMode('advanced')

  const presetTree = (id: string): LayoutNode => {
    const entry = registry.getArea(presets.LAYOUTS_AREA).find(item => item.id === id)

    if (!entry || !model.isLayoutNode(entry.data)) {
      throw new Error(`Missing preset ${id}`)
    }

    return entry.data
  }

  const applyPreset = (id: string) => presets.applyLayoutPreset(id, presetTree(id))

  return {
    applyPreset,
    devPanel,
    editMode,
    layout,
    layoutPresets,
    mode,
    model,
    overview,
    presetTree,
    presets,
    revealFocus,
    review,
    rightSidebar,
    shell,
    tree
  }
}

describe('Terminal deck and multi-zone presets (HADESK-461)', () => {
  it.each([true, false])(
    'keeps the full-width bottom terminal visible after picking Terminal deck and clicking Done (portal=%s)',
    async portal => {
      const app = await bootHarness(portal)

      app.editMode.$layoutEditMode.set(true)
      app.applyPreset('terminal-deck')
      app.editMode.$layoutEditMode.set(false)

      const root = app.tree.$layoutTree.get()!
      const terminalGroup = app.model.findGroupOfPane(root, 'terminal')!
      const sessionsGroup = app.model.findGroupOfPane(root, 'sessions')!
      const overviewGroup = app.model.findGroupOfPane(root, app.overview.OVERVIEW_PANE_ID)!

      expect(app.tree.$activePresetId.get()).toBe('terminal-deck')
      expect(app.rightSidebar.$terminalTakeover.get()).toBe(true)
      expect(app.tree.$hiddenTreePanes.get().has('terminal')).toBe(false)
      expect(app.tree.isPaneVisible('terminal')).toBe(true)
      expect(terminalGroup.minimized).toBeFalsy()
      expect(root.type).toBe('split')

      if (root.type === 'split') {
        expect(root.orientation).toBe('column')
        expect(app.model.allPaneIds(root.children[1]!)).toEqual(['terminal'])
      }

      expect(app.tree.isPaneVisible('files')).toBe(false)
      expect(app.tree.isPaneVisible('review')).toBe(false)
      expect(sessionsGroup.panes).not.toContain(app.overview.OVERVIEW_PANE_ID)
      expect(overviewGroup.panes).toContain('files')
    }
  )

  it('toggles Terminal in place in Terminal deck without ripping it into the right sidebar or resetting the preset', async () => {
    const app = await bootHarness(true)
    app.applyPreset('terminal-deck')

    expect(app.tree.isPaneVisible('terminal')).toBe(true)

    app.revealFocus.toggleTerminalPane()

    const collapsedTree = app.tree.$layoutTree.get()!
    expect(app.tree.isPaneVisible('terminal')).toBe(false)
    expect(app.rightSidebar.$terminalTakeover.get()).toBe(false)
    expect(app.tree.$hiddenTreePanes.get().has('terminal')).toBe(false)
    expect(app.model.findGroupOfPane(collapsedTree, 'terminal')?.minimized).toBe(true)
    expect(app.tree.$activePresetId.get()).toBe('terminal-deck')

    app.revealFocus.toggleTerminalPane()

    const reopenedTree = app.tree.$layoutTree.get()!
    expect(app.tree.isPaneVisible('terminal')).toBe(true)
    expect(app.tree.$activePresetId.get()).toBe('terminal-deck')
    expect(reopenedTree.type).toBe('split')

    if (reopenedTree.type === 'split') {
      expect(reopenedTree.orientation).toBe('column')
      expect(app.model.allPaneIds(reopenedTree.children[1]!)).toEqual(['terminal'])
    }

    expect(app.model.findGroupOfPane(reopenedTree, 'terminal')?.id).not.toBe(
      app.model.findGroupOfPane(reopenedTree, app.overview.OVERVIEW_PANE_ID)?.id
    )
  })

  it('opens and hides the right sidebar in Terminal deck without closing or stealing the bottom terminal', async () => {
    const app = await bootHarness(true)
    app.applyPreset('terminal-deck')

    expect(app.tree.isPaneVisible('terminal')).toBe(true)
    expect(app.devPanel.$developerToolShown.get()).toBe(false)

    expect(app.devPanel.toggleDeveloperToolPanel()).toBe(true)

    const withRightOpen = app.tree.$layoutTree.get()!
    expect(app.tree.isPaneVisible(app.overview.OVERVIEW_PANE_ID)).toBe(true)
    expect(app.tree.isPaneVisible('terminal')).toBe(true)
    expect(app.devPanel.$developerToolShown.get()).toBe(true)
    expect(app.tree.$activePresetId.get()).toBe('terminal-deck')
    expect(app.model.findGroupOfPane(withRightOpen, 'terminal')?.id).not.toBe(
      app.model.findGroupOfPane(withRightOpen, app.overview.OVERVIEW_PANE_ID)?.id
    )

    expect(app.devPanel.toggleDeveloperToolPanel()).toBe(true)

    expect(app.tree.isPaneVisible(app.overview.OVERVIEW_PANE_ID)).toBe(false)
    expect(app.tree.isPaneVisible('terminal')).toBe(true)
    expect(app.devPanel.$developerToolShown.get()).toBe(false)
    expect(app.tree.$activePresetId.get()).toBe('terminal-deck')
  })

  it('preserves Quad bottom zones across terminal and right-sidebar toggles without stranding portal-overview in sessions', async () => {
    const app = await bootHarness(true)
    app.applyPreset('quad')

    const initial = app.tree.$layoutTree.get()!
    expect(app.model.findGroupOfPane(initial, 'sessions')?.panes).not.toContain(app.overview.OVERVIEW_PANE_ID)
    expect(app.model.findGroupOfPane(initial, 'workspace')?.panes).not.toContain(app.overview.OVERVIEW_PANE_ID)
    expect(app.tree.isPaneVisible('terminal')).toBe(true)
    expect(app.devPanel.portalPreviewHostPane()).not.toBe('terminal')
    expect(app.devPanel.portalPreviewHostPane()).not.toBe('review')

    app.revealFocus.toggleTerminalPane()
    expect(app.tree.isPaneVisible('terminal')).toBe(false)
    expect(app.tree.$hiddenTreePanes.get().has('terminal')).toBe(false)

    app.revealFocus.toggleTerminalPane()
    const afterTerminalToggle = app.tree.$layoutTree.get()!
    expect(app.tree.isPaneVisible('terminal')).toBe(true)
    expect(app.tree.$activePresetId.get()).toBe('quad')
    expect(afterTerminalToggle.type).toBe('split')

    if (afterTerminalToggle.type === 'split') {
      expect(afterTerminalToggle.orientation).toBe('column')
      expect(app.model.allPaneIds(afterTerminalToggle.children[1]!)).toEqual(
        expect.arrayContaining(['terminal', 'review'])
      )
    }

    expect(app.devPanel.toggleDeveloperToolPanel()).toBe(true)
    const afterRightPanel = app.tree.$layoutTree.get()!
    expect(app.tree.isPaneVisible(app.overview.OVERVIEW_PANE_ID)).toBe(true)
    expect(app.tree.isPaneVisible('terminal')).toBe(true)
    expect(app.model.findGroupOfPane(afterRightPanel, 'terminal')?.id).not.toBe(
      app.model.findGroupOfPane(afterRightPanel, app.overview.OVERVIEW_PANE_ID)?.id
    )
  })

  it('never drops standalone portal-overview into sessions when applying bundled presets, and keeps DEMO_TREE solo', async () => {
    for (const presetId of ['default', 'basic', 'focus', 'terminal-deck', 'quad']) {
      vi.resetModules()
      window.localStorage.clear()
      const app = await bootHarness(true)

      app.applyPreset(presetId)

      const root = app.tree.$layoutTree.get()!
      const overviewGroup = app.model.findGroupOfPane(root, app.overview.OVERVIEW_PANE_ID)

      expect(overviewGroup, `preset=${presetId}`).not.toBeNull()
      expect(overviewGroup?.panes, `preset=${presetId}`).not.toContain('sessions')
      expect(overviewGroup?.panes, `preset=${presetId}`).not.toContain('workspace')
    }

    vi.resetModules()
    window.localStorage.clear()
    const quadFromConsolidated = await bootHarness(true)
    quadFromConsolidated.devPanel.prepareDeveloperToolPanel('terminal')
    quadFromConsolidated.applyPreset('quad')
    const quadRoot = quadFromConsolidated.tree.$layoutTree.get()!
    expect(quadFromConsolidated.model.findGroupOfPane(quadRoot, 'sessions')?.panes).not.toContain(
      quadFromConsolidated.overview.OVERVIEW_PANE_ID
    )
    expect(quadFromConsolidated.model.findGroupOfPane(quadRoot, 'review')?.panes).not.toContain(
      quadFromConsolidated.overview.OVERVIEW_PANE_ID
    )
    expect(quadFromConsolidated.model.findGroupOfPane(quadRoot, 'terminal')?.panes).not.toContain(
      quadFromConsolidated.overview.OVERVIEW_PANE_ID
    )

    vi.resetModules()
    window.localStorage.clear()
    const demoApp = await bootHarness(true)
    demoApp.presets.applyLayoutPreset(demoApp.layoutPresets.DEMO_LAYOUT_ID, demoApp.layoutPresets.DEMO_TREE)
    expect(demoApp.tree.$layoutTree.get()?.type).toBe('group')
  })

  it('hides the closed terminal rail in Simple mode and in the consolidated Portal side panel', async () => {
    const app = await bootHarness(true)
    app.applyPreset('terminal-deck')
    expect(app.rightSidebar.$terminalCollapsedRail.get()).toBe(true)

    app.mode.setInterfaceMode('simple')
    expect(app.rightSidebar.$terminalCollapsedRail.get()).toBe(false)
    expect(app.tree.$hiddenTreePanes.get().has('terminal')).toBe(true)

    app.mode.setInterfaceMode('advanced')
    app.applyPreset('default')
    app.devPanel.prepareDeveloperToolPanel('terminal')
    app.revealFocus.toggleTerminalPane()
    expect(app.tree.isPaneVisible('terminal')).toBe(false)
    expect(app.rightSidebar.$terminalCollapsedRail.get()).toBe(false)
    expect(app.tree.$hiddenTreePanes.get().has('terminal')).toBe(true)
  })
})

// #169656: every pick keeps the chat the user sees, whatever the layout's own active tab says.
describe('picking a layout keeps the chat on screen', () => {
  const LAPTOP = 'session-tile:laptop'
  const PICKS = ['default', 'basic', 'focus', 'terminal-deck', 'quad']

  /** "No Review": Focus, with Review opened over the chat and closed again, then saved. */
  async function bootWithSaved() {
    const app = await bootHarness(true)
    const scope = await import('@/components/pane-shell/workspace-scope')
    const { registry } = await import('@/contrib/registry')
    registry.register({ area: 'panes', data: { placement: 'main' }, id: LAPTOP, render: () => null, title: 'Laptop' })
    app.applyPreset('focus')
    const main = app.model.findGroupOfPane(app.tree.$layoutTree.get()!, 'workspace')!
    const behind = app.model.setActivePane(app.tree.$layoutTree.get()!, main.id, 'review')
    app.presets.saveLayoutPresetTree('No Review', behind, ['review', 'terminal'])

    const zone = (pane: string) => app.model.findGroupOfPane(app.tree.$layoutTree.get()!, pane)!
    const seen = (pane: string) => app.tree.displayedPaneInGroup(zone(pane))

    return { app, scope, seen, zone }
  }

  it.each([LAPTOP, 'workspace'])('through No Review and each built-in layout (%s)', async chat => {
    const { app, scope, seen, zone } = await bootWithSaved()
    const { group, split } = app.model

    for (const start of [
      group(['workspace', LAPTOP], { active: chat }),
      split('row', [group(['workspace']), group([LAPTOP])])
    ]) {
      app.tree.$layoutTree.set(split('row', [group(['sessions']), start]))
      app.tree.noteActiveTreeGroup(zone(chat).id)

      for (const pick of PICKS.flatMap(id => ['user-no-review', id])) {
        // TreeGroups of other zones write the same tab memory.
        scope.rememberActivePane('sessions', 'sessions')
        app.applyPreset(pick)
        expect([pick, seen(chat)]).toEqual([pick, chat])
      }
    }
  })

  it('when a closed tool is the tab the chat stands in for', async () => {
    const { app, scope, seen, zone } = await bootWithSaved()
    const { group, split } = app.model

    for (const pick of PICKS) {
      app.review.closeReview()
      const stack = group(['workspace', LAPTOP, 'review'], { active: 'review' })
      scope.rememberActivePane('sessions', LAPTOP)
      app.tree.$layoutTree.set(split('row', [group(['sessions']), stack]))
      expect(seen(LAPTOP)).toBe(LAPTOP)
      app.applyPreset(pick)
      expect([pick, zone(LAPTOP).active]).toEqual([pick, LAPTOP])
    }
  })

  it('and opening the layout editor does not lose it', async () => {
    const { app, scope, seen } = await bootWithSaved()
    const { createElement } = await import('react')
    const { act, cleanup, render } = await import('@testing-library/react')
    const { stubMenuDomApis, stubResizeObserver } = await import('@/test/jsdom')
    const { TreeGroup } = await import('@/components/pane-shell/tree/renderer/tree-group')
    stubResizeObserver()
    stubMenuDomApis()
    vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
    app.review.closeReview()
    const node = app.model.group(['workspace', LAPTOP, 'review'], { active: 'review' })
    app.tree.$layoutTree.set(node)
    scope.rememberActivePane('sessions', LAPTOP)
    render(createElement(TreeGroup, { node }))
    act(() => app.editMode.$layoutEditMode.set(true))
    act(() => app.editMode.$layoutEditMode.set(false))
    expect(seen(LAPTOP)).toBe(LAPTOP)
    cleanup()
  })
})
