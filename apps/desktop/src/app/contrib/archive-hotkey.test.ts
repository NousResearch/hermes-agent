// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest'

import { paneMirror } from '@/app/chat/pane-mirror'
import * as model from '@/components/pane-shell/tree/model'
import * as tree from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import * as session from '@/store/session'
import * as states from '@/store/session-states'

import { resolveArchiveHotkeyTarget } from './archive-hotkey'

// Same app-lifetime watcher pattern as store/session-pane-focus.test.ts: the
// workspace pane and the tile mirror have no unsubscribe API, so install once
// per isolated file graph.
beforeAll(() => {
  const disposeWorkspace = registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'Chat'
  })

  tree.watchContributedPanes()
  paneMirror({
    source: states.$sessionTiles,
    key: tile => tile.storedSessionId,
    prefix: 'session-tile',
    dir: () => 'center',
    minWidth: '20rem',
    title: id => id,
    render: () => null,
    close: states.closeSessionTile
  })()

  return disposeWorkspace
})

function resetState() {
  // Empty the source while the mirror is live so it also disposes its pane.
  states.discardSessionTile('chat-b')
  states.discardSessionTile('canonical-chat')
  tree.$layoutTree.set(null)
  tree.$activeTreeGroup.set(null)
  tree.$activePresetId.set('default')
  session.$sessions.set([])
  session.$selectedStoredSessionId.set(null)
  window.localStorage.clear()
}

/** Focus whatever group holds `paneId`, activating the pane as its tab. */
function focusPane(paneId: string) {
  const current = tree.$layoutTree.get()!
  const group = model.findGroupOfPane(current, paneId)

  expect(group).not.toBeNull()
  tree.$layoutTree.set(model.setActivePane(current, group!.id, paneId))
  tree.$activeTreeGroup.set(group!.id)
  expect(tree.isPaneVisible(paneId)).toBe(true)
}

beforeEach(() => {
  resetState()
  tree.declareDefaultTree(model.group(['workspace'], { active: 'workspace', id: 'main' }))
  session.$selectedStoredSessionId.set('chat-a')
})

afterEach(resetState)

describe('resolveArchiveHotkeyTarget', () => {
  it('archives the focused tile, not the main selection', () => {
    states.openSessionTile('chat-b', 'center', 'workspace')
    focusPane('session-tile:chat-b')

    // Main still points at chat A; the focused tile is chat B.
    expect(session.$selectedStoredSessionId.get()).toBe('chat-a')
    expect(resolveArchiveHotkeyTarget()).toEqual({ kind: 'archive', sessionId: 'chat-b' })
  })

  it('falls back to the main selection when main has focus', () => {
    states.openSessionTile('chat-b', 'center', 'workspace')
    focusPane('workspace')

    expect(resolveArchiveHotkeyTarget()).toEqual({ kind: 'archive', sessionId: 'chat-a' })
  })

  it('no-ops on a focused canonical Bot Chat', () => {
    const scope = {
      ownerRoute: { connectionId: 'remote-a', mode: 'remote' as const, profile: 'writer' },
      workspaceMode: 'bots' as const,
      workspaceOwnerKey: 'remote-a::writer',
      workspaceTabTitle: 'Bot Chat'
    }

    states.openSessionTile('canonical-chat', 'center', 'workspace', undefined, scope)
    focusPane('session-tile:canonical-chat')

    expect(resolveArchiveHotkeyTarget()).toEqual({ kind: 'noop', reason: 'canonical-bot-chat' })
  })

  it('no-ops on a hidden canonical row even without a bot scope', () => {
    session.$sessions.set([{ hidden: true, id: 'canonical-chat', title: 'Untitled' } as never])
    session.$selectedStoredSessionId.set('canonical-chat')

    expect(resolveArchiveHotkeyTarget()).toEqual({ kind: 'noop', reason: 'canonical-bot-chat' })
  })

  it('archives an ordinary non-canonical chat', () => {
    session.$sessions.set([
      { id: 'chat-a', title: 'Another chat' },
      { id: 'chat-b', title: 'Unrelated work' }
    ] as never)
    session.$selectedStoredSessionId.set('chat-b')

    expect(resolveArchiveHotkeyTarget()).toEqual({ kind: 'archive', sessionId: 'chat-b' })
  })
})
