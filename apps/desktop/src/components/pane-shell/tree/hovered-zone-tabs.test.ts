// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// The tab verbs (⌘1…⌘9, ⌃Tab, ⌘W / ⌘T) target the panel under the POINTER when
// there is one, so hovering it and hitting ⌘2 lands there without clicking in
// first. Between two chats the one in use wins: the pointer never closes or
// switches a chat the user is not typing in.

describe('hovered zone retargets the tab verbs', () => {
  beforeEach(() => {
    window.localStorage.clear()
    window.sessionStorage.clear()
    vi.resetModules()
  })

  afterEach(() => {
    vi.resetModules()
  })

  async function setup() {
    const tree = {
      ...(await import('@/components/pane-shell/tree/store')),
      ...(await import('@/components/pane-shell/tree/tab-zone-target'))
    }
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')

    for (const id of ['workspace', 'session-tile:a', 'session-tile:b', 'session-tile:c']) {
      registry.register({
        area: 'panes',
        data: id === 'workspace' ? { placement: 'main', uncloseable: true } : { placement: 'main' },
        id,
        render: () => null,
        title: id
      })
    }

    // Two chat zones side by side, each a real strip (≥2 shown tabs).
    tree.declareDefaultTree(
      model.split('row', [
        model.group(['workspace', 'session-tile:a'], { active: 'workspace', id: 'grp-main' }),
        model.group(['session-tile:b', 'session-tile:c'], { active: 'session-tile:b', id: 'grp-side' })
      ])
    )

    const activeOf = (id: string) => model.findGroup(tree.$layoutTree.get()!, id)?.active ?? null

    return { activeOf, model, tree }
  }

  it('⌘2 stays in the chat in use while the pointer rests on another chat', async () => {
    const { activeOf, tree } = await setup()

    tree.noteActiveTreeGroup('grp-main')
    tree.noteHoveredTreeGroup('grp-side')

    expect(tree.activateTreeTabSlot(2)).toBeTruthy()
    expect(activeOf('grp-main')).toBe('session-tile:a')
    expect(activeOf('grp-side')).toBe('session-tile:b')

    // Clicked into: now the other chat's slot 2.
    tree.noteActiveTreeGroup('grp-side')
    expect(tree.activateTreeTabSlot(2)).toBeTruthy()
    expect(activeOf('grp-side')).toBe('session-tile:c')
  })

  it('pointer off every zone falls back to the focused one', async () => {
    const { activeOf, tree } = await setup()

    tree.noteActiveTreeGroup('grp-side')
    tree.noteHoveredTreeGroup('grp-main')
    tree.noteHoveredTreeGroup(null)

    expect(tree.activateTreeTabSlot(2)).toBeTruthy()
    expect(activeOf('grp-side')).toBe('session-tile:c')
    expect(activeOf('grp-main')).toBe('workspace')
  })

  it('⌃Tab and the ⌘T / ⌘W family stay in the chat in use too', async () => {
    const { activeOf, model, tree } = await setup()

    tree.noteActiveTreeGroup('grp-side')
    tree.noteHoveredTreeGroup('grp-main')

    expect(tree.cycleTreeTabInFocusedZone(1)).toBeTruthy()
    expect(activeOf('grp-side')).toBe('session-tile:c')
    expect(activeOf('grp-main')).toBe('workspace')

    expect(tree.focusedSessionTabAnchor()).toBe('session-tile:c')

    const { closeFocusedTreeTab } = await import('@/components/pane-shell/tree/close-focused-tab')
    expect(closeFocusedTreeTab()).toBe(true)
    expect(model.allPaneIds(tree.$layoutTree.get()!)).not.toContain('session-tile:c')
    expect(model.allPaneIds(tree.$layoutTree.get()!)).toContain('workspace')
  })

  // #163609: a ⌘W typed inside a focused <webview> guest reaches the host only
  // via main's guest hook, so it must close THAT page's tab — not the zone the
  // pointer happens to rest over.
  it('⌘W from a focused <webview> guest closes its own zone, not the hovered one', async () => {
    const { activeOf, model, tree } = await setup()
    const { registry } = await import('@/contrib/registry')

    registry.register({ area: 'panes', data: { placement: 'main' }, id: 'preview:x', render: () => null, title: 'x' })
    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace', 'preview:x'], { active: 'preview:x', id: 'grp-main' }),
        model.group(['session-tile:b', 'session-tile:c'], { active: 'session-tile:b', id: 'grp-side' })
      ])
    )

    const zone = document.createElement('div')
    zone.dataset.treeGroup = 'grp-main'
    const guest = document.createElement('webview')
    guest.tabIndex = 0
    zone.append(guest)
    document.body.append(zone)

    try {
      tree.noteActiveTreeGroup('grp-main')
      tree.noteHoveredTreeGroup('grp-side')

      const { closeFocusedTreeTab } = await import('@/components/pane-shell/tree/close-focused-tab')

      // Without guest focus the hovered zone still wins (unchanged ladder)…
      guest.focus()
      guest.blur()
      expect(closeFocusedTreeTab()).toBe(true)
      expect(model.allPaneIds(tree.$layoutTree.get()!)).not.toContain('session-tile:b')

      // …but with the guest focused, its own tab closes and the hovered zone is untouched.
      guest.focus()
      expect(document.activeElement).toBe(guest)
      expect(closeFocusedTreeTab()).toBe(true)
      expect(model.allPaneIds(tree.$layoutTree.get()!)).not.toContain('preview:x')
      expect(activeOf('grp-side')).toBe('session-tile:c')
      expect(model.allPaneIds(tree.$layoutTree.get()!)).toContain('workspace')
    } finally {
      zone.remove()
    }
  })

  // Nothing interacted with yet (fresh boot) or focus parked somewhere that
  // can't serve the verb: main is the last rung, so ⌘2 still works.
  it('falls through to the workspace zone with neither hover nor focus', async () => {
    const { activeOf, tree } = await setup()

    tree.noteActiveTreeGroup(null)
    tree.noteHoveredTreeGroup(null)

    expect(tree.activateTreeTabSlot(2)).toBeTruthy()
    expect(activeOf('grp-main')).toBe('session-tile:a')
    expect(activeOf('grp-side')).toBe('session-tile:b')
  })

  // The ladder is per-rung eligible, not "first rung wins": a hovered zone that
  // ISN'T a tab strip must hand the keys to the next rung, not swallow them.
  it('an ineligible hovered zone hands off instead of swallowing the key', async () => {
    const { activeOf, model, tree } = await setup()
    const { registry } = await import('@/contrib/registry')

    registry.register({ area: 'panes', data: { placement: 'right' }, id: 'files', render: () => null, title: 'files' })

    // Replace the tree outright — declareDefaultTree only ADOPTS into an
    // existing one, so the lone-files zone has to be set directly.
    tree.$layoutTree.set(
      model.split('row', [
        model.group(['workspace', 'session-tile:a'], { active: 'workspace', id: 'grp-main' }),
        model.group(['files'], { active: 'files', id: 'grp-files' })
      ])
    )

    // Pointer resting on the lone file tree, focus nowhere.
    tree.noteActiveTreeGroup(null)
    tree.noteHoveredTreeGroup('grp-files')

    expect(tree.activateTreeTabSlot(2)).toBeTruthy()
    expect(activeOf('grp-main')).toBe('session-tile:a')
    // ⌘W must not close the file tree from a rung that can't serve it.
    expect(activeOf('grp-files')).toBe('files')
    expect(model.allPaneIds(tree.$layoutTree.get()!)).toContain('files')
  })
})
