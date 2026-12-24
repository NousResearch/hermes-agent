// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// ⌘⇧T used to only know closed CHAT tiles: closing Files / Review / Overview /
// Terminal / Logs with ⌘W or × left no trace, so the very next ⌘⇧T reopened an
// older chat instead of the pane just closed. One LIFO now holds both.

const tilePane = (id: string) => `session-tile:${id}`

describe('⌘⇧T reopens closed side/tool panes in LIFO order with chat tiles', () => {
  beforeEach(() => {
    window.localStorage.clear()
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
      ['terminal', { placement: 'bottom' }],
      ['logs', { placement: 'bottom' }]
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
          model.group(['terminal', 'logs'], { active: 'terminal', id: 'g-tools' })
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

    for (const id of ['files', 'review', 'overview'] as const) {
      tree.bindPaneVisibility(
        id,
        open[id],
        () => open[id].set(false),
        () => open[id].set(true)
      )
    }

    for (const id of ['terminal', 'logs'] as const) {
      tree.bindToolPaneCollapse(
        id,
        open[id],
        () => open[id].set(false),
        () => open[id].set(true)
      )
    }

    const sessionsClose = vi.fn()
    tree.registerPaneCloser('sessions', sessionsClose)

    states.openSessionTile('chat-a', 'center', 'workspace')
    states.focusOpenSession('chat-a')
    tree.noteActiveTreeGroup('grp-main')

    const front = (paneId: string) => {
      const group = model.findGroupOfPane(tree.$layoutTree.get()!, paneId)!
      tree.activateTreePane(group.id, paneId)
    }

    return { $focusedStoredSessionId, front, open, registry, sessionsClose, states, tree }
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
})
