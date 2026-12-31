// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// ⌘W / ⌘T / ⌘⇧T / the strip "+" used to hardcode the workspace's zone while
// ⌘1…⌘9 followed the interacted zone — so every tab verb missed a SECOND chat
// zone the user was working in. They now resolve the same focused zone.

describe('focused chat zone drives the tab verbs', () => {
  beforeEach(() => {
    window.localStorage.clear()
    window.sessionStorage.clear()
    vi.resetModules()
  })

  afterEach(() => {
    vi.resetModules()
  })

  async function setup() {
    const tree = await import('@/components/pane-shell/tree/store')
    const { closeFocusedTreeTab } = await import('@/components/pane-shell/tree/close-focused-tab')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')

    for (const id of ['workspace', 'files', 'session-tile:a', 'session-tile:b']) {
      registry.register({
        area: 'panes',
        data: id === 'workspace' ? { placement: 'main', uncloseable: true } : { placement: 'main' },
        id,
        render: () => null,
        title: id
      })
    }

    // Two chat zones side by side: main holds the workspace, the second holds
    // its own session tabs (a split-off stack).
    tree.declareDefaultTree(
      model.split('row', [
        model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        model.group(['session-tile:a', 'session-tile:b'], { active: 'session-tile:b', id: 'grp-side' })
      ])
    )

    return { closeFocusedTreeTab, model, tree }
  }

  it('⌘T anchors the new tab to the focused zone, not always the workspace', async () => {
    const { tree } = await setup()

    tree.noteActiveTreeGroup('grp-side')
    expect(tree.focusedSessionTabAnchor()).toBe('session-tile:b')

    tree.noteActiveTreeGroup('grp-main')
    expect(tree.focusedSessionTabAnchor()).toBe('workspace')
  })

  it('⌘T falls back to workspace from a non-chat zone, while ⌘W closes a selected right pane', async () => {
    const { closeFocusedTreeTab, model, tree } = await setup()
    const { registry } = await import('@/contrib/registry')
    const closed: string[] = []

    registry.register({ area: 'panes', data: { placement: 'right' }, id: 'files', render: () => null, title: 'files' })
    tree.registerPaneCloser('files', () => {
      closed.push('files')
      tree.setTreePaneHidden('files', true)
    })

    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        model.group(['files'], { active: 'files', id: 'grp-files' })
      ])
    )
    tree.noteActiveTreeGroup('grp-files')

    expect(tree.focusedSessionTabAnchor()).toBe('workspace')
    expect(closeFocusedTreeTab()).toBe(true)
    expect(closed).toEqual(['files'])
    expect(model.allPaneIds(tree.$layoutTree.get()!)).toContain('workspace')
  })

  it('⌘W closes the focused zone active tab and leaves the workspace alone', async () => {
    const { closeFocusedTreeTab, model, tree } = await setup()

    tree.noteActiveTreeGroup('grp-side')
    expect(closeFocusedTreeTab()).toBe(true)
    expect(model.allPaneIds(tree.$layoutTree.get()!)).not.toContain('session-tile:b')

    // Back on main: the uncloseable workspace is a no-op (the caller promotes
    // a stacked session instead of closing the window).
    tree.noteActiveTreeGroup('grp-main')
    expect(closeFocusedTreeTab()).toBe(false)
    expect(model.allPaneIds(tree.$layoutTree.get()!)).toContain('workspace')
  })

  // Preview/page tiles share `placement: 'main'` but not the session-tile id
  // prefix — the generic tab verbs must serve their zones too, or ⌘W over a
  // lone Browser tile falls through and empties MAIN instead.
  it('⌘W and ⌃Tab serve a zone of preview/page tiles like any tab strip', async () => {
    const tree = {
      ...(await import('@/components/pane-shell/tree/store')),
      ...(await import('@/components/pane-shell/tree/tab-zone-target'))
    }
    const { closeFocusedTreeTab } = await import('@/components/pane-shell/tree/close-focused-tab')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')

    for (const id of ['workspace', 'preview-tile:url:x', 'route-tile:/capabilities']) {
      registry.register({
        area: 'panes',
        data: id === 'workspace' ? { placement: 'main', uncloseable: true } : { placement: 'main' },
        id,
        render: () => null,
        title: id
      })
    }

    const closed: string[] = []

    tree.registerPaneCloser('preview-tile:url:x', () => closed.push('preview-tile:url:x'))
    tree.declareDefaultTree(
      model.split('row', [
        model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        model.group(['preview-tile:url:x', 'route-tile:/capabilities'], {
          active: 'preview-tile:url:x',
          id: 'grp-view'
        })
      ])
    )
    tree.noteActiveTreeGroup('grp-view')

    // ⌃Tab cycles within the preview zone, not main's.
    expect(tree.cycleTreeTabInFocusedZone(1)).toBe('route-tile:/capabilities')
    expect(tree.$layoutTree.get() && model.findGroup(tree.$layoutTree.get()!, 'grp-view')?.active).toBe(
      'route-tile:/capabilities'
    )

    // ⌘W closes the zone's active tab through its registered closer.
    tree.cycleTreeTabInFocusedZone(1)
    expect(closeFocusedTreeTab()).toBe(true)
    expect(closed).toEqual(['preview-tile:url:x'])
  })

  it('⌘W over a selected right side panel closes each selected right pane (including pinned Overview) before touching main', async () => {
    const tree = await import('@/components/pane-shell/tree/store')
    const { closeFocusedTreeTab } = await import('@/components/pane-shell/tree/close-focused-tab')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')

    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'Chat'
    })
    registry.register({
      area: 'panes',
      data: { placement: 'main' },
      id: 'session-tile:a',
      render: () => null,
      title: 'Other chat'
    })
    registry.register({
      area: 'panes',
      data: { placement: 'right', uncloseable: true },
      id: 'portal-overview',
      render: () => null,
      title: 'Overview'
    })
    registry.register({ area: 'panes', data: { placement: 'right' }, id: 'files', render: () => null, title: 'Files' })

    const closed: string[] = []

    tree.registerPaneCloser('files', () => {
      closed.push('files')
      tree.setTreePaneHidden('files', true)
    })
    tree.registerPaneCloser('portal-overview', () => {
      closed.push('portal-overview')
      tree.setTreePaneHidden('portal-overview', true)
    })

    // Main even has a stacked closeable session tab active — ⌘W on the focused
    // right side panel must NOT steal it from main.
    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace', 'session-tile:a'], { active: 'session-tile:a', id: 'grp-main' }),
        model.group(['portal-overview', 'files'], { active: 'files', id: 'grp-right' })
      ])
    )
    tree.noteActiveTreeGroup('grp-right')

    // 1st ⌘W closes the selected Files tab.
    expect(closeFocusedTreeTab()).toBe(true)
    expect(closed).toEqual(['files'])
    expect(model.allPaneIds(tree.$layoutTree.get()!)).toContain('session-tile:a')

    // 2nd ⌘W closes the now-displayed pinned Overview tab (hiding the right panel).
    expect(closeFocusedTreeTab()).toBe(true)
    expect(closed).toEqual(['files', 'portal-overview'])
    expect(model.allPaneIds(tree.$layoutTree.get()!)).toContain('session-tile:a')

    // 3rd ⌘W: the right panel is now completely hidden, so ⌘W falls through to main.
    expect(closeFocusedTreeTab()).toBe(true)
    expect(model.allPaneIds(tree.$layoutTree.get()!)).not.toContain('session-tile:a')
  })

  it('⌘W skips a collapsed right side and never closes hideOnly left sidebar chrome', async () => {
    const tree = await import('@/components/pane-shell/tree/store')
    const { closeFocusedTreeTab } = await import('@/components/pane-shell/tree/close-focused-tab')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')

    registry.register({
      area: 'panes',
      data: { hideOnly: true, placement: 'left' },
      id: 'sessions',
      render: () => null,
      title: 'Chats'
    })
    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'Chat'
    })
    registry.register({ area: 'panes', data: { placement: 'right' }, id: 'files', render: () => null, title: 'Files' })

    const closed: string[] = []
    tree.registerPaneCloser('sessions', () => closed.push('sessions'))
    tree.registerPaneCloser('files', () => closed.push('files'))

    tree.$layoutTree.set(
      model.split('row', [
        model.group(['sessions'], { active: 'sessions', id: 'grp-sessions' }),
        model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        model.group(['files'], { active: 'files', id: 'grp-right' })
      ])
    )

    // Left sidebar focused: never closes sessions.
    tree.noteActiveTreeGroup('grp-sessions')
    expect(closeFocusedTreeTab()).toBe(false)
    expect(closed).toEqual([])

    // Main chat focused while right panel is open: never reaches across to close files.
    tree.noteActiveTreeGroup('grp-main')
    expect(closeFocusedTreeTab()).toBe(false)
    expect(closed).toEqual([])

    // Stale focus on a collapsed right side: skipped so main handles ⌘W.
    tree.noteActiveTreeGroup('grp-right')
    tree.setTreeSideCollapsed('right', true)
    expect(closeFocusedTreeTab()).toBe(false)
    expect(closed).toEqual([])

    // Layout edit mode reveals collapsed sides: ⌘W can close a visible pane there.
    const { $layoutEditMode } = await import('@/components/pane-shell/edit-mode')
    $layoutEditMode.set(true)
    expect(closeFocusedTreeTab()).toBe(true)
    expect(closed).toEqual(['files'])
    $layoutEditMode.set(false)
  })

  it('hovering workspace claims ⌘W for main instead of closing a previously focused split chat', async () => {
    const { closeFocusedTreeTab, model, tree } = await setup()

    tree.noteActiveTreeGroup('grp-side')
    tree.noteHoveredTreeGroup('grp-main')

    // Hovered workspace yields to closeWorkspaceTab() — split chat stays open.
    expect(closeFocusedTreeTab()).toBe(false)
    expect(model.allPaneIds(tree.$layoutTree.get()!)).toContain('session-tile:b')
  })

  it('skips minimized side and bottom zones even when still recorded as active or hovered', async () => {
    const tree = await import('@/components/pane-shell/tree/store')
    const { closeFocusedTreeTab } = await import('@/components/pane-shell/tree/close-focused-tab')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')

    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'Chat'
    })
    registry.register({
      area: 'panes',
      data: { placement: 'main' },
      id: 'session-tile:a',
      render: () => null,
      title: 'Other chat'
    })
    registry.register({ area: 'panes', data: { placement: 'right' }, id: 'files', render: () => null, title: 'Files' })
    registry.register({ area: 'panes', data: { placement: 'bottom' }, id: 'logs', render: () => null, title: 'Logs' })

    const closed: string[] = []
    tree.registerPaneCloser('files', () => closed.push('files'))
    tree.markCollapsePane('logs')
    tree.registerPaneCloser('logs', () => closed.push('logs'))

    tree.$layoutTree.set(
      model.split('column', [
        model.split('row', [
          model.group(['workspace', 'session-tile:a'], { active: 'session-tile:a', id: 'grp-main' }),
          model.group(['files'], { active: 'files', id: 'grp-right' })
        ]),
        model.group(['logs'], { active: 'logs', id: 'grp-tools' })
      ])
    )

    // Minimized right zone in $activeTreeGroup + minimized bottom zone in $hoveredTreeGroup:
    // both are skipped and ⌘W targets the visible chat tab instead.
    tree.setTreeGroupMinimized('grp-right', true)
    tree.setTreeGroupMinimized('grp-tools', true)
    tree.noteActiveTreeGroup('grp-right')
    tree.noteHoveredTreeGroup('grp-tools')

    expect(closeFocusedTreeTab()).toBe(true)
    expect(closed).toEqual([])
    expect(model.allPaneIds(tree.$layoutTree.get()!)).not.toContain('session-tile:a')
  })

  it('keeps the side expanded when closing Files leaves Overview shown in the same zone', async () => {
    const tree = await import('@/components/pane-shell/tree/store')
    const { closeFocusedTreeTab } = await import('@/components/pane-shell/tree/close-focused-tab')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')

    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'Chat'
    })
    registry.register({
      area: 'panes',
      data: { placement: 'right', uncloseable: true },
      id: 'portal-overview',
      render: () => null,
      title: 'Overview'
    })
    registry.register({ area: 'panes', data: { placement: 'right' }, id: 'files', render: () => null, title: 'Files' })

    const closed: string[] = []
    // Simulate real bindLayoutSides + closeFilesPane: closing Files hides Files
    // AND collapses the right side column.
    tree.registerPaneCloser('files', () => {
      closed.push('files')
      tree.setTreePaneHidden('files', true)
      tree.setTreeSideCollapsed('right', true)
    })
    tree.registerPaneCloser('portal-overview', () => {
      closed.push('portal-overview')
      tree.setTreePaneHidden('portal-overview', true)
    })

    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        model.group(['portal-overview', 'files'], { active: 'files', id: 'grp-right' })
      ])
    )
    tree.noteActiveTreeGroup('grp-right')

    // 1st ⌘W closes Files; right side stays expanded because Overview is still shown.
    expect(closeFocusedTreeTab()).toBe(true)
    expect(closed).toEqual(['files'])
    expect(tree.$collapsedTreeSides.get().has('right')).toBe(false)

    // 2nd ⌘W closes Overview instead of falling through to the chat.
    expect(closeFocusedTreeTab()).toBe(true)
    expect(closed).toEqual(['files', 'portal-overview'])
  })

  it('keeps the side expanded when closing Files leaves Overview shown in another zone on the same side', async () => {
    const tree = await import('@/components/pane-shell/tree/store')
    const { closeFocusedTreeTab } = await import('@/components/pane-shell/tree/close-focused-tab')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')

    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'Chat'
    })
    registry.register({
      area: 'panes',
      data: { placement: 'right', uncloseable: true },
      id: 'portal-overview',
      render: () => null,
      title: 'Overview'
    })
    registry.register({ area: 'panes', data: { placement: 'right' }, id: 'files', render: () => null, title: 'Files' })

    const closed: string[] = []
    tree.registerPaneCloser('files', () => {
      closed.push('files')
      tree.setTreePaneHidden('files', true)
      tree.setTreeSideCollapsed('right', true)
    })

    // Split right column: Files sits above Overview in two separate zones.
    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        model.split('column', [
          model.group(['files'], { active: 'files', id: 'grp-files' }),
          model.group(['portal-overview'], { active: 'portal-overview', id: 'grp-overview' })
        ])
      ])
    )
    tree.noteActiveTreeGroup('grp-files')

    expect(closeFocusedTreeTab()).toBe(true)
    expect(closed).toEqual(['files'])
    expect(tree.$collapsedTreeSides.get().has('right')).toBe(false)
  })

  it('preserves a user-collapsed side when closing a tab in layout edit mode', async () => {
    const tree = await import('@/components/pane-shell/tree/store')
    const { closeFocusedTreeTab } = await import('@/components/pane-shell/tree/close-focused-tab')
    const { $layoutEditMode } = await import('@/components/pane-shell/edit-mode')
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')

    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id: 'workspace',
      render: () => null,
      title: 'Chat'
    })
    registry.register({
      area: 'panes',
      data: { placement: 'right', uncloseable: true },
      id: 'portal-overview',
      render: () => null,
      title: 'Overview'
    })
    registry.register({ area: 'panes', data: { placement: 'right' }, id: 'files', render: () => null, title: 'Files' })

    const closed: string[] = []
    tree.registerPaneCloser('files', () => {
      closed.push('files')
      tree.setTreePaneHidden('files', true)
    })

    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
        model.group(['portal-overview', 'files'], { active: 'files', id: 'grp-right' })
      ])
    )
    tree.noteActiveTreeGroup('grp-right')
    tree.setTreeSideCollapsed('right', true)
    $layoutEditMode.set(true)

    try {
      expect(closeFocusedTreeTab()).toBe(true)
      expect(closed).toEqual(['files'])
      // The side was already collapsed before ⌘W — must stay collapsed.
      expect(tree.$collapsedTreeSides.get().has('right')).toBe(true)
    } finally {
      $layoutEditMode.set(false)
    }
  })
})
