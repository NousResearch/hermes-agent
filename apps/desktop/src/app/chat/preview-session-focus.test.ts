// @vitest-environment jsdom
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

import '@/store/session-states'

import { findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
  activateTreePane,
  declareDefaultTree,
  noteActiveTreeGroup,
  revealTreePane,
  treePanesWithPrefix,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $previewTabs, $visiblePreviewTabs, openBrowserTab, openPreview, previewTabsFor } from '@/store/preview'
import { $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId, $visibleChatSessions } from '@/store/session-focus'
import { $sessionTiles } from '@/store/session-states'

import { paneMirror } from './pane-mirror'
import { watchPreviewTiles } from './preview-tile'

beforeAll(() => {
  watchContributedPanes()
  paneMirror({
    source: $sessionTiles,
    key: tile => tile.storedSessionId,
    prefix: 'session-tile',
    title: id => id,
    minWidth: '22vw',
    dir: () => 'center',
    anchor: () => 'workspace',
    render: () => null,
    close: () => undefined
  })()
  watchPreviewTiles()
})

afterEach(() => {
  noteActiveTreeGroup(null)
  $previewTabs.set([])
  $sessionTiles.set([])
  $layoutTree.set(null)
  $selectedStoredSessionId.set(null)
})

it('keeps chat ownership when a session-owned preview settles in the side panel', () => {
  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'workspace'
  })
  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  $selectedStoredSessionId.set('primary')
  $sessionTiles.set([{ storedSessionId: 'tile-a' }, { storedSessionId: 'tile-b' }])

  let focusChanges = 0

  const stop = $focusedStoredSessionId.listen(() => {
    if (++focusChanges > 20) {
      throw new Error('Session/preview focus did not settle')
    }
  })

  try {
    revealTreePane('session-tile:tile-a')
    noteActiveTreeGroup('main')
    openPreview({ kind: 'url', label: 'Browser', source: 'about:blank', url: 'about:blank' })
    const tabId = $previewTabs.get()[0]!.id
    $layoutTree.set(
      group(['workspace', 'session-tile:tile-a', 'session-tile:tile-b', `preview-tile:${tabId}`], {
        active: 'session-tile:tile-a',
        id: 'main'
      })
    )
    openPreview({ kind: 'url', label: 'Browser', source: 'about:blank', url: 'about:blank' })
    expect($focusedStoredSessionId.get()).toBe('tile-a')
    expect($visiblePreviewTabs.get().map(tab => tab.id)).toContain(tabId)

    const tree = $layoutTree.get()!
    const previewPane = `preview-tile:${tabId}`
    const previewGroup = findGroupOfPane(tree, previewPane)!
    const chatGroup = findGroupOfPane(tree, 'workspace')!

    // HADESK-409 hosts every wide-redesign page in the side panel, so the page
    // no longer lives in the chat's own group. What must not change with the
    // move is ownership: the chat group stays on the tile the open came from,
    // and the gathered page is fronted where it landed.
    expect(previewGroup.id).not.toBe(chatGroup.id)
    expect(previewGroup.panes).not.toContain('workspace')
    expect(previewGroup.active).toBe(previewPane)
    expect(chatGroup.active).toBe('session-tile:tile-a')

    for (let index = 0; index < 3; index++) {
      activateTreePane('main', 'session-tile:tile-b')
      expect($focusedStoredSessionId.get()).toBe('tile-b')
      expect($visiblePreviewTabs.get()).toEqual([])
      activateTreePane('main', 'session-tile:tile-a')
      expect($focusedStoredSessionId.get()).toBe('tile-a')
      expect($visiblePreviewTabs.get().map(tab => tab.id)).toContain(tabId)
    }
  } finally {
    stop()
  }
})

const htmlTarget = (path: string) => ({
  kind: 'file' as const,
  label: path.split('/').pop() ?? path,
  path,
  previewKind: 'html' as const,
  source: path,
  url: `file://${path}`
})

it('keeps every visible split chat preview mounted while focus moves between them (HADESK-1349)', () => {
  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'workspace'
  })
  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  $selectedStoredSessionId.set('tile-home')
  $sessionTiles.set([{ storedSessionId: 'tile-a' }, { storedSessionId: 'tile-b' }, { storedSessionId: 'tile-c' }])
  // Two chats side by side: both are on screen at once.
  $layoutTree.set(
    split(
      'row',
      [group(['session-tile:tile-a'], { id: 'chat-a' }), group(['session-tile:tile-b'], { id: 'chat-b' })],
      undefined,
      'split-chats'
    )
  )
  noteActiveTreeGroup('chat-a')

  openPreview(htmlTarget('/work/page.html'))

  const tabId = $previewTabs.get()[0]!.id
  const pane = `preview-tile:${tabId}`
  const previewGroup = findGroupOfPane($layoutTree.get()!, pane)!

  expect($visibleChatSessions.get()).toEqual({ primaryVisible: false, sessionIds: ['tile-a', 'tile-b'] })
  expect($visiblePreviewTabs.get().map(tab => tab.id)).toEqual([tabId])
  expect(previewTabsFor('tile-b')).toEqual([])

  // Focus moving between the two visible chats is not a session switch: the
  // page stays mounted in the same zone, so a live HTML page never reloads
  // and the split does not shift.
  for (const focus of ['chat-b', 'chat-a', 'chat-b']) {
    noteActiveTreeGroup(focus)
    expect($visiblePreviewTabs.get().map(tab => tab.id)).toEqual([tabId])
    expect(treePanesWithPrefix('preview-tile:')).toEqual([pane])
    expect(findGroupOfPane($layoutTree.get()!, pane)?.id).toBe(previewGroup.id)
  }

  // Focus is on chat B, yet chat A's page is still legitimately on screen.
  expect($focusedStoredSessionId.get()).toBe('tile-b')
  expect($visiblePreviewTabs.get().map(tab => tab.id)).toContain(tabId)
  // ...and it stays private: another chat's agent tool still cannot reach it.
  expect(previewTabsFor('tile-b')).toEqual([])

  // Switching chat A's own zone to chat C hides A: its page leaves the tree.
  $layoutTree.set(
    split(
      'row',
      [
        group(['session-tile:tile-c'], { id: 'chat-a' }),
        group(['session-tile:tile-b'], { id: 'chat-b' }),
        group(previewGroup.panes, { id: previewGroup.id, active: previewGroup.active })
      ],
      undefined,
      'split-chats'
    )
  )
  noteActiveTreeGroup('chat-a')

  expect($visiblePreviewTabs.get()).toEqual([])
  expect(treePanesWithPrefix('preview-tile:')).toEqual([])
  expect($previewTabs.get().map(tab => tab.id)).toEqual([tabId])
  expect(previewTabsFor('tile-b')).toEqual([])
})

it('keeps primaryVisible true when a preview covers workspace beside a split tile, and scopes openBrowserTab to the focused chat', () => {
  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'workspace'
  })
  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([{ storedSessionId: 'tile-a' }, { storedSessionId: 'tile-b' }])

  // Focus workspace first so $lastContentPane remembers 'workspace', then stack
  // a preview over workspace while a split tile is visible beside it.
  $layoutTree.set(
    split('row', [group(['workspace'], { active: 'workspace', id: 'main' }), group(['session-tile:tile-b'], { id: 'side' })])
  )
  noteActiveTreeGroup('main')
  $layoutTree.set(
    split('row', [
      group(['workspace', 'preview-tile:p1'], { active: 'preview-tile:p1', id: 'main' }),
      group(['session-tile:tile-b'], { id: 'side' })
    ])
  )
  expect($visibleChatSessions.get().primaryVisible).toBe(true)

  // In a split of tile-a and tile-b where tile-a owns a Browser tab, calling
  // openBrowserTab while focused on tile-b must open a blank Browser for tile-b
  // rather than cloning tile-a's URL.
  $layoutTree.set(
    split('row', [group(['session-tile:tile-a'], { id: 'chat-a' }), group(['session-tile:tile-b'], { id: 'chat-b' })])
  )
  noteActiveTreeGroup('chat-a')
  openPreview({ kind: 'url', label: 'A', source: 'https://a.example', url: 'https://a.example' })

  noteActiveTreeGroup('chat-b')
  openBrowserTab()

  const bTabs = previewTabsFor('tile-b')
  expect(bTabs).toHaveLength(1)
  expect(bTabs[0]?.target.url).toBe('about:blank')
  expect(previewTabsFor('tile-a').map(tab => tab.target.url)).toEqual(['https://a.example'])
})
