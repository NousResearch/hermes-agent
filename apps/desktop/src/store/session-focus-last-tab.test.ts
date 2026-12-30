// @vitest-environment jsdom
import { afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest'

import { paneMirror } from '@/app/chat/pane-mirror'
import { syncWorkspaceRoute } from '@/app/routes'
import * as model from '@/components/pane-shell/tree/model'
import * as tree from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import * as session from '@/store/session'
import {
  $focusedStoredSessionId,
  $lastChatTabPane,
  lastChatTabSessionId
} from '@/store/session-focus'
import * as states from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

// These app-lifetime watchers have no unsubscribe API. Install them once in
// Vitest's isolated file graph, not once per case (which accumulates listeners).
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
    dir: tile => tile.dir,
    anchor: tile => tile.anchor,
    before: tile => tile.before,
    minWidth: '20rem',
    title: id => id,
    render: () => null,
    close: states.closeSessionTile
  })()

  return disposeWorkspace
})

function resetState() {
  states.$sessionTiles.get().forEach(tile => states.discardSessionTile(tile.storedSessionId))
  $shellChoice.set(null)
  tree.$layoutTree.set(null)
  tree.$activeTreeGroup.set(null)
  tree.$activePresetId.set('default')
  session.$selectedStoredSessionId.set(null)
  $lastChatTabPane.set(null)
  window.localStorage.clear()
}

describe('the chat tab the user was last in', () => {
  const tilePane = 'session-tile:middle'

  beforeEach(() => {
    resetState()
    $shellChoice.set(true)
    tree.declareDefaultTree(
      model.split('row', [model.group(['sessions'], { id: 'sidebar' }), model.group(['workspace'], { id: 'main' })])
    )
    session.$selectedStoredSessionId.set('primary')
    // A session tile in the same tab strip as the main chat.
    states.openSessionTile('middle', 'center', 'workspace')
  })

  afterEach(resetState)

  /** A click on a tab in the workspace strip: focus its zone, then front the pane. */
  function clickTab(paneId: string) {
    tree.noteActiveTreeGroup('main')
    tree.activateTreePane('main', paneId)
  }

  /** Mirrors the Chats rail click: focus the chat tab the user was last in. */
  function restoreLastChatTab() {
    const lastTab = lastChatTabSessionId()

    if (lastTab) {
      states.focusOpenSession(lastTab)
    }
  }

  it('returns to the session tab the user was in after a workspace page fronted the main chat', () => {
    clickTab(tilePane)
    expect($lastChatTabPane.get()).toBe(tilePane)

    syncWorkspaceRoute('/artifacts')
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, 'workspace')?.active).toBe('workspace')

    expect(lastChatTabSessionId()).toBe('middle')
    restoreLastChatTab()
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, 'workspace')?.active).toBe(tilePane)
    expect($focusedStoredSessionId.get()).toBe('middle')
  })

  it('keeps the main chat when that was the tab in use', () => {
    clickTab('workspace')
    expect($lastChatTabPane.get()).toBe('workspace')

    syncWorkspaceRoute('/artifacts')
    expect(lastChatTabSessionId()).toBe('primary')

    restoreLastChatTab()
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, 'workspace')?.active).toBe('workspace')
    expect($focusedStoredSessionId.get()).toBe('primary')
  })

  it('falls back to the main chat when the remembered tile closes', () => {
    clickTab(tilePane)
    states.closeSessionTile('middle')

    // Closing the tab fronts its neighbour — the main chat — now the tab in use.
    expect(lastChatTabSessionId()).toBe('primary')
    restoreLastChatTab()
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, 'workspace')?.active).toBe('workspace')
    expect($focusedStoredSessionId.get()).toBe('primary')
  })

  it('remembers the main chat when a sidebar pick changes the selected session', () => {
    clickTab(tilePane)
    syncWorkspaceRoute('/artifacts')

    // A sidebar pick focuses the sessions zone (chrome, not a chat tab), then the
    // route resume selects the picked session, which fronts the workspace pane.
    tree.noteActiveTreeGroup('sidebar')
    session.$selectedStoredSessionId.set('other')

    expect($focusedStoredSessionId.get()).toBe('other')
    expect(lastChatTabSessionId()).toBe('other')

    restoreLastChatTab()
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, 'workspace')?.active).toBe('workspace')
    expect($focusedStoredSessionId.get()).toBe('other')
  })

  it('remembers the main chat when a sidebar pick targets the session main already holds', () => {
    clickTab(tilePane)
    syncWorkspaceRoute('/artifacts')

    // The selection does not change, so the pick fronts main through focusOpenSession.
    expect(states.focusOpenSession('primary')).toBe('main')
    expect(lastChatTabSessionId()).toBe('primary')

    restoreLastChatTab()
    expect(model.findGroupOfPane(tree.$layoutTree.get()!, 'workspace')?.active).toBe('workspace')
  })
})
