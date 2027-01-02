// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// ⌃Tab / ⌃⇧Tab and ⌘1…⌘9 share one target ladder (hovered → focused →
// workspace) and one zone-visibility owner with ⌘W. ⌃Tab used to serve only
// main-placement strips, so over the right side panel (Overview | Files |
// Review) or the bottom tools (Terminal | Logs) it switched CHAT tabs while
// ⌘2 switched the panel's. Neither checked visibility either: a stale focus on
// a minimized zone or a collapsed side switched tabs nobody could see.

describe('⌃Tab and ⌘1…⌘9 serve every visible zone', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.resetModules()
  })

  afterEach(() => {
    vi.resetModules()
  })

  async function setup() {
    const tree = await import('@/components/pane-shell/tree/store')
    const tabs = await import('@/components/pane-shell/tree/tab-zone-target')
    const model = await import('@/components/pane-shell/tree/model')
    const { $layoutEditMode } = await import('@/components/pane-shell/edit-mode')
    const { registry } = await import('@/contrib/registry')

    const placements: Record<string, Record<string, unknown>> = {
      bots: { hideOnly: true, placement: 'left' },
      files: { placement: 'right' },
      logs: { placement: 'bottom' },
      overview: { placement: 'right', uncloseable: true },
      review: { placement: 'right' },
      'session-tile:a': { placement: 'main' },
      sessions: { hideOnly: true, placement: 'left' },
      terminal: { placement: 'bottom' },
      workspace: { placement: 'main', uncloseable: true }
    }

    for (const [id, data] of Object.entries(placements)) {
      registry.register({ area: 'panes', data, id, render: () => null, title: id })
    }

    tree.$layoutTree.set(
      model.split('column', [
        model.split('row', [
          model.group(['sessions', 'bots'], { active: 'sessions', id: 'grp-left' }),
          model.group(['workspace', 'session-tile:a'], { active: 'workspace', id: 'grp-main' }),
          model.group(['overview', 'files', 'review'], { active: 'overview', id: 'grp-right' })
        ]),
        model.group(['terminal', 'logs'], { active: 'terminal', id: 'grp-tools' })
      ])
    )
    tree.noteActiveTreeGroup(null)
    tree.noteHoveredTreeGroup(null)

    const activeOf = (id: string) => model.findGroup(tree.$layoutTree.get()!, id)?.active ?? null

    return { $layoutEditMode, activeOf, tabs, tree }
  }

  it('⌃Tab / ⌃⇧Tab cycle a focused right side panel without touching main chat', async () => {
    const { activeOf, tabs, tree } = await setup()

    tree.noteActiveTreeGroup('grp-right')

    expect(tabs.cycleTreeTabInFocusedZone(1)).toBe('files')
    expect(tabs.cycleTreeTabInFocusedZone(1)).toBe('review')
    expect(tabs.cycleTreeTabInFocusedZone(1)).toBe('overview')
    expect(tabs.cycleTreeTabInFocusedZone(-1)).toBe('review')
    expect(activeOf('grp-right')).toBe('review')
    expect(activeOf('grp-main')).toBe('workspace')
  })

  it('⌃Tab cycles a hovered bottom tool panel without touching main chat', async () => {
    const { activeOf, tabs, tree } = await setup()

    tree.noteActiveTreeGroup('grp-main')
    tree.noteHoveredTreeGroup('grp-tools')

    expect(tabs.cycleTreeTabInFocusedZone(1)).toBe('logs')
    expect(tabs.cycleTreeTabInFocusedZone(-1)).toBe('terminal')
    expect(activeOf('grp-main')).toBe('workspace')
  })

  it('⌃Tab pressed in a page cycles the zone of that page, wherever the focus and the pointer were last', async () => {
    const { activeOf, tabs, tree } = await setup()

    tree.noteActiveTreeGroup('grp-main')
    tree.noteHoveredTreeGroup('grp-tools')

    expect(tabs.cycleTreeTabInFocusedZone(1, 'grp-right')).toBe('files')
    expect(activeOf('grp-main')).toBe('workspace')
    expect(activeOf('grp-tools')).toBe('terminal')
  })

  it('⌃Tab keeps hideOnly sidebar chrome (sessions / Bots) out — it falls through to main', async () => {
    const { activeOf, tabs, tree } = await setup()

    tree.noteActiveTreeGroup('grp-left')

    expect(tabs.cycleTreeTabInFocusedZone(1)).toBe('session-tile:a')
    expect(activeOf('grp-left')).toBe('sessions')
  })

  it('⌘1…⌘9 and ⌃Tab skip a minimized zone and fall back to main', async () => {
    const { activeOf, tabs, tree } = await setup()

    tree.setTreeGroupMinimized('grp-tools', true)
    tree.noteHoveredTreeGroup('grp-tools')

    expect(tabs.treeTabSlotTarget()?.id).toBe('grp-main')
    expect(tabs.activateTreeTabSlot(2)).toBe('session-tile:a')
    expect(tabs.cycleTreeTabInFocusedZone(1)).toBe('workspace')
    expect(activeOf('grp-tools')).toBe('terminal')
  })

  it('⌘1…⌘9 and ⌃Tab skip a collapsed side unless layout edit mode reveals it', async () => {
    const { $layoutEditMode, activeOf, tabs, tree } = await setup()

    tree.noteActiveTreeGroup('grp-right')
    tree.setTreeSideCollapsed('right', true)

    expect(tabs.treeTabSlotTarget()?.id).toBe('grp-main')
    expect(tabs.activateTreeTabSlot(2)).toBe('session-tile:a')
    expect(tabs.cycleTreeTabInFocusedZone(1)).toBe('workspace')
    expect(activeOf('grp-right')).toBe('overview')

    $layoutEditMode.set(true)
    expect(tabs.treeTabSlotTarget()?.id).toBe('grp-right')
    expect(tabs.cycleTreeTabInFocusedZone(1)).toBe('files')
    $layoutEditMode.set(false)
  })

  it('⌃Tab steps from the displayed tab when group.active is hidden', async () => {
    const { tabs, tree } = await setup()
    const scope = await import('@/components/pane-shell/workspace-scope')

    // Active Files is hidden; the zone paints the workspace's remembered tab
    // (Review) in its place, so ⌃Tab steps on to Overview — not from the first
    // shown chip, which would "advance" onto the Review already on screen.
    tree.activateTreePane('grp-right', 'files')
    tree.setTreePaneHidden('files', true)
    scope.rememberActivePane(
      scope.workspaceScopeKey(scope.$workspaceMode.get(), scope.$workspaceOwnerKey.get()),
      'review'
    )
    tree.noteActiveTreeGroup('grp-right')

    expect(tree.displayedPaneInGroup({ active: 'files', panes: ['overview', 'files', 'review'] })).toBe('review')
    expect(tabs.cycleTreeTabInFocusedZone(1)).toBe('overview')
  })
})
