// @vitest-environment jsdom
import { atom, computed } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// ⌘⇧T used to only know closed CHAT tiles: closing Files / Review / Overview /
// Terminal / Logs with ⌘W or × left no trace, so the very next ⌘⇧T reopened an
// older chat instead of the pane just closed. One LIFO now holds both.

const tilePane = (id: string) => `session-tile:${id}`

describe('⌘⇧T reopens closed side/tool panes in LIFO order with chat tiles', () => {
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
    const model = await import('@/components/pane-shell/tree/model')
    const { registry } = await import('@/contrib/registry')
    const session = await import('@/store/session')
    const states = await import('@/store/session-states')
    const { $focusedStoredSessionId } = await import('@/store/session-focus')

    const panes = [
      ['workspace', { placement: 'main', uncloseable: true }],
      ['sessions', { hideOnly: true, placement: 'left' }],
      ['files', { placement: 'right' }],
      ['review', { placement: 'right' }],
      ['overview', { placement: 'right' }],
      ['terminal', { placement: 'bottom' }]
    ] as const

    for (const [id, data] of panes) {
      registry.register({ area: 'panes', data, id, render: () => null, title: id })
    }

    const { paneMirror } = await import('@/app/chat/pane-mirror')
    paneMirror({
      source: states.$sessionTiles,
      key: tile => tile.storedSessionId,
      prefix: 'session-tile',
      dir: tile => tile.dir,
      anchor: tile => tile.anchor,
      before: tile => tile.before,
      minWidth: '10rem',
      title: id => id,
      render: () => null,
      close: states.closeSessionTile
    })()
    tree.watchContributedPanes()
    session.$selectedStoredSessionId.set('primary')

    tree.$layoutTree.set(
      model.split('row', [
        model.group(['sessions'], { active: 'sessions', id: 'g-left' }),
        model.split('column', [
          model.group(['workspace'], { active: 'workspace', id: 'grp-main' }),
          model.group(['terminal'], { active: 'terminal', id: 'g-tools' })
        ]),
        model.group(['files', 'review', 'overview'], { active: 'files', id: 'g-right' })
      ])
    )

    // Each pane's owning store, bound through the real production binders.
    const open = {
      files: atom(true),
      logs: atom(true),
      overview: atom(true),
      review: atom(true),
      terminal: atom(true)
    }

    // Files and Review need a workspace folder, as in app/contrib/controller.tsx.
    const hasWorkspace = atom(true)

    for (const id of ['files', 'review', 'overview'] as const) {
      tree.bindPaneVisibility(
        id,
        id === 'overview' ? open[id] : computed([open[id], hasWorkspace], (o, w) => o && w),
        () => open[id].set(false),
        () => open[id].set(true)
      )
    }

    tree.bindToolPaneCollapse(
      'terminal',
      open.terminal,
      () => open.terminal.set(false),
      () => open.terminal.set(true)
    )

    // Logs exactly like the controller: the contribution exists only while $logsOpen is on.
    let unregisterLogs: (() => void) | null = null

    const syncLogs = (isOpen: boolean) => {
      if (isOpen) {
        unregisterLogs ??= registry.register({
          area: 'panes',
          data: { placement: 'bottom' },
          id: 'logs',
          render: () => null,
          title: 'logs'
        })
        tree.revealTreePane('logs')
      } else {
        unregisterLogs?.()
        unregisterLogs = null
        tree.removeTreePane('logs')
      }
    }

    tree.markCollapsePane('logs')
    tree.registerPaneCloser('logs', () => open.logs.set(false))
    tree.registerPaneOpener('logs', () => open.logs.set(true))
    syncLogs(true)
    open.logs.listen(syncLogs)

    const sessionsClose = vi.fn()
    tree.registerPaneCloser('sessions', sessionsClose)

    states.openSessionTile('chat-a', 'center', 'workspace')
    states.focusOpenSession('chat-a')
    tree.noteActiveTreeGroup('grp-main')

    const front = (paneId: string) => {
      const group = model.findGroupOfPane(tree.$layoutTree.get()!, paneId)!
      tree.activateTreePane(group.id, paneId)
    }

    const tiles = () => states.$sessionTiles.get().map(t => t.storedSessionId)

    return { $focusedStoredSessionId, front, hasWorkspace, model, open, registry, sessionsClose, states, tiles, tree }
  }

  it('reopens Files, Review, Overview, Terminal and Logs in LIFO order interleaved with a closed chat', async () => {
    const { $focusedStoredSessionId, front, open, states, tree } = await setup()

    tree.closeTabPane('files')
    tree.closeTabPane(tilePane('chat-a'))
    front('review')
    tree.closeTabPane('review')
    front('overview')
    tree.closeTabPane('overview')
    tree.closeTabPane('terminal')
    tree.closeTabPane('logs')

    expect(Object.values(open).every(o => !o.get())).toBe(true)
    expect(states.$sessionTiles.get()).toEqual([])

    for (const id of ['logs', 'terminal', 'overview', 'review'] as const) {
      states.reopenLastClosedTile()
      expect(open[id].get()).toBe(true)
      expect(tree.isPaneVisible(id)).toBe(true)
    }

    expect(states.$sessionTiles.get()).toEqual([])
    states.reopenLastClosedTile()
    expect(states.$sessionTiles.get().map(t => t.storedSessionId)).toEqual(['chat-a'])
    expect($focusedStoredSessionId.get()).toBe('chat-a')
    expect(open.files.get()).toBe(false)

    states.reopenLastClosedTile()
    expect(open.files.get()).toBe(true)
    expect(tree.isPaneVisible('files')).toBe(true)
  })

  it('records a closed session or preview tile once, never as a duplicate pane entry', async () => {
    const { open, registry, states, tree } = await setup()
    const previewClose = vi.fn()
    const disposePreview = registry.register({
      area: 'panes',
      data: { placement: 'main' },
      id: 'preview-tile:p1',
      render: () => null,
      title: 'preview'
    })
    tree.registerPaneCloser('preview-tile:p1', () => {
      previewClose()
      disposePreview()
    })

    tree.closeTabPane('files')
    tree.closeTabPane('preview-tile:p1')
    tree.closeTabPane(tilePane('chat-a'))
    expect(previewClose).toHaveBeenCalledOnce()

    // chat-a once, then straight to Files — no pane twin of chat-a, nothing for the preview.
    states.reopenLastClosedTile()
    expect(states.$sessionTiles.get().map(t => t.storedSessionId)).toEqual(['chat-a'])
    expect(open.files.get()).toBe(false)

    states.reopenLastClosedTile()
    expect(open.files.get()).toBe(true)
    expect(states.$sessionTiles.get().map(t => t.storedSessionId)).toEqual(['chat-a'])

    // Stack is drained: a further ⌘⇧T is a no-op.
    tree.closeTabPane(tilePane('chat-a'))
    states.reopenLastClosedTile()
    states.reopenLastClosedTile()
    expect(states.$sessionTiles.get().map(t => t.storedSessionId)).toEqual(['chat-a'])
  })

  it('never records hide-only chrome or the workspace', async () => {
    const { open, sessionsClose, states, tree } = await setup()

    tree.closeTabPane('files')
    tree.closeTabPane('sessions')
    expect(sessionsClose).toHaveBeenCalledOnce()

    states.reopenLastClosedTile()
    expect(open.files.get()).toBe(true)
  })

  it('skips a pane the user already reopened and reopens the next closed item', async () => {
    const { front, open, states, tree } = await setup()

    tree.closeTabPane(tilePane('chat-a'))
    tree.closeTabPane('files')
    front('review')
    tree.closeTabPane('review')
    tree.closeTabPane('terminal')

    // Manually back via their own toggles before ⌘⇧T.
    open.terminal.set(true)
    tree.restoreTreePane('terminal')
    open.review.set(true)
    tree.revealTreePane('review')
    expect(tree.isPaneVisible('terminal')).toBe(true)
    expect(tree.isPaneVisible('review')).toBe(true)

    states.reopenLastClosedTile()
    expect(open.files.get()).toBe(true)
    expect(states.$sessionTiles.get()).toEqual([])

    states.reopenLastClosedTile()
    expect(states.$sessionTiles.get().map(t => t.storedSessionId)).toEqual(['chat-a'])
  })

  it('moves a pane closed twice to the top instead of stacking a duplicate', async () => {
    const { open, states, tree } = await setup()

    tree.closeTabPane('files')
    tree.closeTabPane(tilePane('chat-a'))
    open.files.set(true)
    tree.closeTabPane('files')

    states.reopenLastClosedTile()
    expect(open.files.get()).toBe(true)
    states.reopenLastClosedTile()
    expect(states.$sessionTiles.get().map(t => t.storedSessionId)).toEqual(['chat-a'])

    tree.closeTabPane('files')
    states.reopenLastClosedTile()
    expect(open.files.get()).toBe(true)
    // No stale second Files entry left behind.
    tree.closeTabPane(tilePane('chat-a'))
    states.reopenLastClosedTile()
    expect(states.$sessionTiles.get().map(t => t.storedSessionId)).toEqual(['chat-a'])
  })

  it('reopens Logs although its Close unregistered the pane, before the older chat', async () => {
    const { open, registry, states, tiles, tree } = await setup()

    tree.closeTabPane(tilePane('chat-a'))
    tree.closeTabPane('logs')
    expect(registry.getArea('panes').some(c => c.id === 'logs')).toBe(false)

    states.reopenLastClosedTile()
    expect(open.logs.get()).toBe(true)
    expect(tree.isPaneVisible('logs')).toBe(true)
    expect(tiles()).toEqual([])

    states.reopenLastClosedTile()
    expect(tiles()).toEqual(['chat-a'])
  })

  it('re-enables a single-pane plugin its tab Close disabled, but not one disabled elsewhere since', async () => {
    const { registry, states, tiles, tree } = await setup()
    const plugins = await import('@/contrib/plugins-store')
    let dispose: (() => void) | null = null

    const activate = () => {
      dispose = registry.register({
        area: 'panes',
        data: { placement: 'right' },
        id: 'demo-pane',
        render: () => null,
        source: 'plugin:demo',
        title: 'demo'
      })
    }

    plugins.publishPlugin(
      { id: 'demo', kind: 'runtime', name: 'demo', status: 'loaded' },
      {
        activate,
        deactivate: () => {
          dispose?.()
          dispose = null
        }
      }
    )
    activate()
    tree.revealTreePane('demo-pane')
    const registered = () => registry.getArea('panes').some(c => c.id === 'demo-pane')

    tree.closeTabPane(tilePane('chat-a'))
    tree.closeTabPane('demo-pane')
    expect(registered()).toBe(false)

    states.reopenLastClosedTile()
    await vi.waitFor(() => expect(tree.isPaneVisible('demo-pane')).toBe(true))
    expect(plugins.$pluginDecisions.get().demo).toBe(true)
    expect(tiles()).toEqual([])

    states.reopenLastClosedTile()
    expect(tiles()).toEqual(['chat-a'])

    // Closed by its tab, then re-enabled and disabled again from Capabilities: that disable isn't ours.
    tree.closeTabPane(tilePane('chat-a'))
    tree.closeTabPane('demo-pane')
    await plugins.setPluginEnabled('demo', true)
    await plugins.setPluginEnabled('demo', false)

    states.reopenLastClosedTile()
    expect(plugins.$pluginDecisions.get().demo).toBe(false)
    expect(tiles()).toEqual(['chat-a'])
  })

  it.each([
    ['fronting another tab', 'files'],
    ['toggling it off again', 'off']
  ])('a pane reopened by its own toggle then %s leaves ⌘⇧T for the closed chat', async (_, after) => {
    const { $focusedStoredSessionId, front, open, states, tiles, tree } = await setup()

    tree.closeTabPane(tilePane('chat-a'))
    front('review')
    tree.closeTabPane('review')
    tree.closeTabPane('terminal')

    tree.togglePaneVisible('review') // ⌘G
    tree.togglePaneVisible('terminal') // ⌃`

    if (after === 'files') {
      front('files')
    } else {
      tree.togglePaneVisible('review')
      tree.togglePaneVisible('terminal')
    }

    expect(tree.isPaneVisible('review')).toBe(false)
    expect(tree.isPaneVisible('terminal')).toBe(after === 'files')

    states.reopenLastClosedTile()
    expect(tiles()).toEqual(['chat-a'])
    expect($focusedStoredSessionId.get()).toBe('chat-a')
    expect(open.review.get()).toBe(after === 'files')
  })

  it('a chat reopened by hand leaves the history, so it never pushes a still-closed chat past the cap', async () => {
    const { states, tiles, tree } = await setup()
    const { CLOSED_TAB_LIMIT } = await import('@/store/closed-tabs')

    tree.closeTabPane(tilePane('chat-a'))

    for (let i = 0; i < CLOSED_TAB_LIMIT; i++) {
      states.openSessionTile(`x${i}`, 'center', 'workspace')
      tree.closeTabPane(tilePane(`x${i}`))
      states.openSessionTile(`x${i}`, 'center', 'workspace')
    }

    states.reopenLastClosedTile()
    expect(tiles()).toContain('chat-a')
  })

  it('skips a pane its visibility gate keeps hidden and leaves its store closed', async () => {
    const { hasWorkspace, open, states, tiles, tree } = await setup()

    tree.closeTabPane(tilePane('chat-a'))
    tree.closeTabPane('files')
    hasWorkspace.set(false) // a chat with no folder

    states.reopenLastClosedTile()
    expect(tiles()).toEqual(['chat-a'])
    expect(open.files.get()).toBe(false)

    hasWorkspace.set(true) // back in a project chat: Files doesn't pop up on its own
    expect(tree.isPaneVisible('files')).toBe(false)
  })

  it('returns a user-moved Terminal to its slot instead of its default zone', async () => {
    const { model, states, tree } = await setup()
    const groupOf = (id: string) => model.findGroupOfPane(tree.$layoutTree.get()!, id)!

    tree.moveTreePane('terminal', { before: 'review', groupId: 'g-right', pos: 'center' })
    expect(groupOf('terminal').panes).toEqual(['files', 'terminal', 'review', 'overview'])

    tree.closeTabPane('terminal')
    expect(groupOf('files').panes).toEqual(['files', 'review', 'overview'])

    states.reopenLastClosedTile()
    expect(groupOf('terminal').id).toBe('g-right')
    expect(groupOf('terminal').panes).toEqual(['files', 'terminal', 'review', 'overview'])
    expect(tree.isPaneVisible('terminal')).toBe(true)
  })

  it('keeps closed panes in one stack shared by every profile; chats stay per profile', async () => {
    const { open, states, tiles, tree } = await setup()
    const closed = await import('@/store/closed-tabs')
    let scope = 'p2'
    closed.bindClosedTabScope(() => scope, states.$sessionTiles)

    states.openSessionTile('chat-b', 'center', 'workspace')
    tree.closeTabPane(tilePane('chat-b')) // p2's chat
    scope = 'p1'
    tree.closeTabPane(tilePane('chat-a')) // p1's chat
    tree.closeTabPane('terminal') // the shared layout
    scope = 'p2' // profile switch

    states.reopenLastClosedTile()
    expect(open.terminal.get()).toBe(true)
    expect(tiles()).toEqual([])

    states.reopenLastClosedTile()
    expect(tiles()).toEqual(['chat-b'])

    states.reopenLastClosedTile() // p1's chat never surfaces in p2
    expect(tiles()).toEqual(['chat-b'])

    // Deleting a profile drops its chats only.
    scope = 'p1'
    tree.closeTabPane('files')
    closed.dropClosedTabs('p1')
    states.reopenLastClosedTile()
    expect(open.files.get()).toBe(true)
    expect(tiles()).toEqual(['chat-b'])
  })
})
