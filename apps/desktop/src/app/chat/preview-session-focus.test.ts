// @vitest-environment jsdom
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

import '@/store/session-states'

import { findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  activateTreePane,
  declareDefaultTree,
  isPaneVisible,
  noteActiveTreeGroup,
  revealTreePane,
  treePanesWithPrefix,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $rightRailActiveTabId, selectRightRailTab } from '@/store/layout'
import {
  $mountedPreviewTabs,
  $previewTabs,
  $previewTabSources,
  $previewTarget,
  $visiblePreviewTabs,
  closePreviewForSource,
  markBrowserTabPopped,
  newBrowserTab,
  openBrowserTab,
  openPreview,
  previewTabsFor,
  setPreviewTabPinned,
  toggleBrowserTab
} from '@/store/preview'
import { previewTabComposerTarget } from '@/store/preview-ownership'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId, $visibleChatSessions } from '@/store/session-focus'
import { $sessionTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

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
  $hiddenTreePanes.set(new Set())
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $shellChoice.set(null)
  selectRightRailTab(null)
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
  $sessionTiles.set([{ storedSessionId: 'tile-a' }, { storedSessionId: 'tile-b' }])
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
  expect($mountedPreviewTabs.get().map(tab => tab.id)).toEqual([tabId])
  expect(previewTabsFor('tile-b')).toEqual([])

  // Focus moving between the two visible chats is not a session switch: each
  // drawer shows only its own chat's tabs, while the mounted union keeps the
  // page in the same zone. A live HTML page never reloads, the split does not
  // shift, and B's empty drawer never re-fronts A's page over B.
  const visibleByChat: Record<string, string[]> = { 'chat-a': [tabId], 'chat-b': [] }

  for (const focus of ['chat-b', 'chat-a', 'chat-b']) {
    noteActiveTreeGroup(focus)
    expect($visiblePreviewTabs.get().map(tab => tab.id)).toEqual(visibleByChat[focus])
    expect($mountedPreviewTabs.get().map(tab => tab.id)).toEqual([tabId])
    expect(treePanesWithPrefix('preview-tile:')).toEqual([pane])
    expect(findGroupOfPane($layoutTree.get()!, pane)?.id).toBe(previewGroup.id)
  }

  // Focus is on chat B, yet chat A's page is still legitimately mounted.
  expect($focusedStoredSessionId.get()).toBe('tile-b')
  expect($mountedPreviewTabs.get().map(tab => tab.id)).toContain(tabId)
  // ...and it stays private: another chat's agent tool still cannot reach it.
  expect(previewTabsFor('tile-b')).toEqual([])

  // Switching chat A's zone to chat C unmounts only A's page: B has none.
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
  expect($mountedPreviewTabs.get()).toEqual([])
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
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'main' }),
      group(['session-tile:tile-b'], { id: 'side' })
    ])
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

it('never re-fronts a popped-out Browser when a split chat comes back', () => {
  mountSplitChats()
  noteActiveTreeGroup('chat-a')
  openPreview({ kind: 'url', label: 'One', source: 'https://one.example', url: 'https://one.example' }, 'tile-a')
  const one = previewTabsFor('tile-a')[0]!.id

  newBrowserTab()
  const two = previewTabsFor('tile-a').find(tab => tab.id !== one)!.id
  expect($rightRailActiveTabId.get()).toBe(two)

  markBrowserTabPopped(two, true)
  noteActiveTreeGroup('chat-b')
  noteActiveTreeGroup('chat-a')

  // The popped tab is still focused-drawer visible, but its pane left the
  // docked tree: re-home must front the remaining docked tab instead.
  expect($visiblePreviewTabs.get().map(tab => tab.id)).toEqual([one, two])
  expect($rightRailActiveTabId.get()).toBe(one)

  markBrowserTabPopped(two, false)
})

const mountSplitChats = () => {
  for (const [id, placement] of [
    ['workspace', 'main'],
    ['portal-overview', 'right'],
    ['files', 'right'],
    ['review', 'right']
  ] as const) {
    registry.register({
      area: 'panes',
      data: { placement, uncloseable: id === 'workspace' },
      id,
      render: () => null,
      title: id
    })
  }

  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([{ storedSessionId: 'tile-a' }, { storedSessionId: 'tile-b' }])
  $layoutTree.set(
    split(
      'row',
      [
        group(['workspace'], { active: 'workspace', id: 'main' }),
        group(['session-tile:tile-a'], { id: 'chat-a' }),
        group(['session-tile:tile-b'], { id: 'chat-b' }),
        group(['portal-overview', 'files', 'review'], { active: 'portal-overview', id: 'panel' })
      ],
      undefined,
      'split-chats'
    )
  )
}

it("fronts each split chat's own preview on focus change without remounting either", () => {
  mountSplitChats()
  noteActiveTreeGroup('chat-a')
  openPreview(htmlTarget('/shared/a.html'), 'tile-a')
  const tabA = previewTabsFor('tile-a')[0]!.id
  const paneA = `preview-tile:${tabA}`
  const zone = findGroupOfPane($layoutTree.get()!, paneA)!

  noteActiveTreeGroup('chat-b')
  openPreview(htmlTarget('/shared/b.html'), 'tile-b')
  const tabB = previewTabsFor('tile-b')[0]!.id
  const paneB = `preview-tile:${tabB}`

  expect(findGroupOfPane($layoutTree.get()!, paneB)?.id).toBe(zone.id)
  expect(treePanesWithPrefix('preview-tile:').sort()).toEqual([paneA, paneB].sort())

  for (const [focus, expected] of [
    ['chat-b', tabB],
    ['chat-a', tabA],
    ['chat-b', tabB]
  ] as const) {
    noteActiveTreeGroup(focus)
    expect($rightRailActiveTabId.get()).toBe(expected)
    expect(findGroupOfPane($layoutTree.get()!, paneA)?.id).toBe(zone.id)
    expect(findGroupOfPane($layoutTree.get()!, paneB)?.id).toBe(zone.id)
  }

  expect(
    $mountedPreviewTabs
      .get()
      .map(tab => tab.id)
      .sort()
  ).toEqual([tabA, tabB].sort())
})

it('scopes $previewTabSources and closePreviewForSource to the focused split chat', () => {
  mountSplitChats()
  noteActiveTreeGroup('chat-a')
  openPreview(htmlTarget('/work/same.html'), 'tile-a')
  const tabA = previewTabsFor('tile-a')[0]!.id

  noteActiveTreeGroup('chat-b')
  openPreview(htmlTarget('/work/same.html'), 'tile-b')
  const tabB = previewTabsFor('tile-b')[0]!.id

  expect(tabA).not.toBe(tabB)
  expect($previewTabSources.get()).toEqual(['/work/same.html'])
  expect(closePreviewForSource('/work/same.html')).toBe(true)

  // B's copy closed; A's copy in the sibling split is untouched.
  expect($previewTabs.get().map(tab => tab.id)).toEqual([tabA])
  expect(previewTabsFor('tile-a').map(tab => tab.id)).toEqual([tabA])
  expect($visiblePreviewTabs.get()).toEqual([])

  noteActiveTreeGroup('chat-a')
  expect($visiblePreviewTabs.get().map(tab => tab.id)).toEqual([tabA])
  expect(closePreviewForSource('/work/same.html')).toBe(true)
  expect($previewTabs.get()).toEqual([])
})

it('remembering a tab picked from another split never overwrites the focused chat', () => {
  mountSplitChats()
  noteActiveTreeGroup('chat-b')
  openPreview(htmlTarget('/work/b1.html'), 'tile-b')
  openPreview(htmlTarget('/work/b2.html'), 'tile-b')

  const tabsB = previewTabsFor('tile-b')
  const b1 = tabsB.find(tab => tab.target.path === '/work/b1.html')!.id
  const b2 = tabsB.find(tab => tab.target.path === '/work/b2.html')!.id

  expect($rightRailActiveTabId.get()).toBe(b2)

  noteActiveTreeGroup('chat-a')
  openPreview(htmlTarget('/work/a1.html'), 'tile-a')
  const a1 = previewTabsFor('tile-a')[0]!.id

  // B is focused and B's b2 is its remembered tab. The user picks A's mounted
  // a1 from the strip: that must remember a1 under A, never under B.
  noteActiveTreeGroup('chat-b')
  expect($rightRailActiveTabId.get()).toBe(b2)
  selectRightRailTab(a1)
  expect($rightRailActiveTabId.get()).toBe(a1)

  noteActiveTreeGroup('chat-a')
  expect($visiblePreviewTabs.get().map(tab => tab.id)).toEqual([a1])
  noteActiveTreeGroup('chat-b')

  // B comes back to the tab it was showing, not its first tab.
  expect(
    $visiblePreviewTabs
      .get()
      .map(tab => tab.id)
      .sort()
  ).toEqual([b1, b2].sort())
  expect($rightRailActiveTabId.get()).toBe(b2)
})

it('reopens a pending runtime Browser tab instead of minting a duplicate', () => {
  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'workspace'
  })
  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  $selectedStoredSessionId.set(null)
  $activeSessionId.set('runtime-draft')
  noteActiveTreeGroup('main')

  openBrowserTab()

  const [pending] = $previewTabs.get()
  expect(pending?.target.url).toBe('about:blank')
  expect(pending?.sessionId).toBeUndefined()
  const pane = `preview-tile:${pending!.id}`
  expect(isPaneVisible(pane)).toBe(true)

  toggleBrowserTab()
  expect(isPaneVisible(pane)).toBe(false)
  expect($previewTabs.get().map(tab => tab.id)).toEqual([pending!.id])

  toggleBrowserTab()
  expect($previewTabs.get()).toHaveLength(1)
  expect($previewTabs.get()[0]?.id).toBe(pending!.id)
  expect($previewTabs.get()[0]?.target.url).toBe('about:blank')
  expect(isPaneVisible(pane)).toBe(true)
})

it('excludes a minimized chat but keeps a chat painted under a hidden tool', () => {
  registry.register({
    area: 'panes',
    data: { placement: 'right' },
    id: 'files',
    render: () => null,
    title: 'files'
  })
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([{ storedSessionId: 'tile-a' }, { storedSessionId: 'tile-b' }, { storedSessionId: 'tile-m' }])
  // First open A's preview while A is focused so it is on screen, then stack
  // hidden Files as active over A and focus B: the zone still paints A under
  // hidden Files, so A's preview stays mounted (minimized tile-m never counts).
  $layoutTree.set(
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'main' }),
      group(['session-tile:tile-m'], { id: 'minimized', minimized: true }),
      group(['session-tile:tile-a'], { id: 'files-chat' }),
      group(['session-tile:tile-b'], { id: 'chat-b' })
    ])
  )
  noteActiveTreeGroup('files-chat')
  openPreview(htmlTarget('/work/under-files.html'))
  const tabId = previewTabsFor('tile-a')[0]!.id

  $hiddenTreePanes.set(new Set(['files']))
  $layoutTree.set(
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'main' }),
      group(['session-tile:tile-m'], { id: 'minimized', minimized: true }),
      group(['files', 'session-tile:tile-a'], { active: 'files', id: 'files-chat' }),
      group(['session-tile:tile-b'], { id: 'chat-b' }),
      group([`preview-tile:${tabId}`], { id: 'preview-zone' })
    ])
  )
  noteActiveTreeGroup('chat-b')
  expect($visibleChatSessions.get().sessionIds).toContain('tile-a')
  expect($visibleChatSessions.get().sessionIds).toContain('tile-b')
  expect($visibleChatSessions.get().sessionIds).not.toContain('tile-m')
  expect($mountedPreviewTabs.get().map(tab => tab.id)).toEqual([tabId])
  expect(treePanesWithPrefix('preview-tile:')).toEqual([`preview-tile:${tabId}`])
})

it("parks a background split chat's first preview until its owner is focused (redesign hidden panel and classic)", () => {
  $shellChoice.set(true)
  const wasNarrow = $narrowViewport.get()
  $narrowViewport.set(false)

  try {
    for (const id of ['workspace', 'files', 'review'] as const) {
      registry.register({
        area: 'panes',
        data: { placement: id === 'workspace' ? 'main' : 'right' },
        id,
        render: () => null,
        title: id
      })
    }

    declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
    $sessionTiles.set([{ storedSessionId: 'tile-a' }, { storedSessionId: 'tile-b' }])
    $layoutTree.set(
      split(
        'row',
        [
          group(['workspace'], { active: 'workspace', id: 'main' }),
          group(['session-tile:tile-a'], { id: 'chat-a' }),
          group(['session-tile:tile-b'], { id: 'chat-b' }),
          group(['files', 'review'], { active: 'files', id: 'panel' })
        ],
        undefined,
        'split-chats'
      )
    )
    noteActiveTreeGroup('chat-b')

    // A's agent opens its first preview while B is focused: stay parked (neither
    // interrupting Files nor popping open a hidden panel / classic column).
    openPreview(htmlTarget('/work/background-a.html'), 'tile-a', 'runtime-a')
    const bgTabId = previewTabsFor('tile-a')[0]!.id
    const bgPane = `preview-tile:${bgTabId}`

    const panel = findGroupOfPane($layoutTree.get()!, 'files')!
    expect(panel.active).toBe('files')
    expect(treePanesWithPrefix('preview-tile:')).toEqual([])
    expect(isPaneVisible(bgPane)).toBe(false)

    // Focusing A mounts and fronts its preview, and moving back to B keeps it mounted.
    noteActiveTreeGroup('chat-a')
    expect($mountedPreviewTabs.get().map(tab => tab.id)).toEqual([bgTabId])
    expect(treePanesWithPrefix('preview-tile:')).toEqual([bgPane])
    expect(isPaneVisible(bgPane)).toBe(true)

    noteActiveTreeGroup('chat-b')
    expect(treePanesWithPrefix('preview-tile:')).toEqual([bgPane])

    // Classic shell: a fresh background chat's first preview also stays offscreen
    // until its owner comes into focus.
    $previewTabs.set([])
    $shellChoice.set(false)
    $layoutTree.set(
      split('row', [group(['session-tile:tile-a'], { id: 'chat-a' }), group(['session-tile:tile-b'], { id: 'chat-b' })])
    )
    noteActiveTreeGroup('chat-b')
    openPreview(htmlTarget('/work/classic-bg-a.html'), 'tile-a', 'runtime-a')
    const classicBgId = previewTabsFor('tile-a')[0]!.id
    const classicBgPane = `preview-tile:${classicBgId}`
    expect(treePanesWithPrefix('preview-tile:')).toEqual([])
    expect(isPaneVisible(classicBgPane)).toBe(false)

    noteActiveTreeGroup('chat-a')
    expect(treePanesWithPrefix('preview-tile:')).toEqual([classicBgPane])
    expect(isPaneVisible(classicBgPane)).toBe(true)
  } finally {
    $narrowViewport.set(wasNarrow)
    $shellChoice.set(null)
  }
})

it('resolves $previewTarget for a selected sibling preview and routes unpinned annotations to its owner composer', () => {
  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  $sessionTiles.set([{ storedSessionId: 'tile-a' }, { storedSessionId: 'tile-b' }])
  $layoutTree.set(
    split('row', [group(['session-tile:tile-a'], { id: 'chat-a' }), group(['session-tile:tile-b'], { id: 'chat-b' })])
  )

  noteActiveTreeGroup('chat-a')
  openPreview(htmlTarget('/work/a1.html'))
  const a1 = previewTabsFor('tile-a')[0]!.id

  noteActiveTreeGroup('chat-b')
  openPreview(htmlTarget('/work/b1.html'))

  // With B focused, clicking A's mounted tab updates $previewTarget to A's file
  // (so Cmd+L quotes A's filename) and unpinned annotations target A's composer.
  selectRightRailTab(a1)
  expect($previewTarget.get()?.path).toBe('/work/a1.html')
  expect(previewTabComposerTarget($previewTabs.get(), a1)).toBe('tile:tile-a')

  // Pinned shared tabs continue targeting the active composer.
  setPreviewTabPinned(a1, true)
  expect(previewTabComposerTarget($previewTabs.get(), a1)).toBe('active')
})
