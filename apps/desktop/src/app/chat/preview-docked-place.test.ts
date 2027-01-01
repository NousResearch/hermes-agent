// @vitest-environment jsdom
// Own file: the preview mirror and its listeners outlive the test (a store listener has no unbind).
import { afterAll, beforeAll, beforeEach, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

import { $developerToolShown, toggleDeveloperToolPanel } from '@/app/redesign/developer-tool-panel'
import {
  findGroupOfPane,
  findParentSplit,
  group,
  type LayoutNode,
  setSplitWeights,
  split
} from '@/components/pane-shell/tree/model'
import {
  $collapsedTreeSides,
  $hiddenTreePanes,
  $layoutTree,
  $userPlacedPanes,
  closeTabPane,
  isPaneVisible,
  moveTreePane,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { closeOverviewPane } from '@/store/overview-pane'
import {
  $previewTabs,
  closeRightRailTab,
  markBrowserTabPopped,
  openPreview,
  prunePreviewTabsForSession
} from '@/store/preview'
import { $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { watchPreviewTiles } from './preview-tile'

const stops: (() => void)[] = []
const zoneOf = (id: string) => findGroupOfPane($layoutTree.get()!, id)

/** The arrangement alone: ids and sizes are new after a pane left and came back. */
const shape = (node: LayoutNode): unknown =>
  node.type === 'group' ? node.panes : { [node.orientation]: node.children.map(shape) }

/** The arrangement with each zone's share of its row or column. */
const sized = (node: LayoutNode): unknown => {
  if (node.type === 'group') {
    return node.panes
  }

  const total = node.weights.reduce((a, b) => a + b, 0)

  return {
    [node.orientation]: node.children.map((child, i) => [Math.round((node.weights[i]! / total) * 1000), sized(child)])
  }
}

const dock = (pane: string, beside: string, pos: 'bottom' | 'left' | 'right', weights: number[]) => {
  moveTreePane(pane, { groupId: zoneOf(beside)!.id, pos })
  const tree = $layoutTree.get()!
  $layoutTree.set(setSplitWeights(tree, findParentSplit(tree, zoneOf(pane)!.id)!.id, weights))
}

const open = (url: string) => {
  openPreview({ kind: 'url', label: url, source: url, url })

  return `preview-tile:${$previewTabs.get().at(-1)!.id}`
}

const visitAnotherChat = () => {
  $selectedStoredSessionId.set('chat-b')
  $selectedStoredSessionId.set('chat-a')
}

beforeAll(() => {
  $shellChoice.set(true)

  for (const [id, placement] of [
    ['sessions', 'left'],
    ['workspace', 'main'],
    ['portal-overview', 'right'],
    ['notes', 'right'],
    ['tasks', 'right']
  ] as const) {
    stops.push(registry.register({ area: 'panes', data: { placement, uncloseable: true }, id, render: () => null }))
  }

  watchContributedPanes()
  watchPreviewTiles()
})

beforeEach(() => {
  $previewTabs.set([])
  $userPlacedPanes.set(new Set())
  $collapsedTreeSides.set(new Set())
  $hiddenTreePanes.set(new Set())
  $selectedStoredSessionId.set('chat-a')
  $layoutTree.set(
    split('row', [group(['sessions']), group(['workspace']), group(['portal-overview', 'notes', 'tasks'])])
  )
})

afterAll(() => {
  stops.forEach(stop => stop())
  $previewTabs.set([])
  $layoutTree.set(null)
  $selectedStoredSessionId.set(null)
  $shellChoice.set(null)
  closeOverviewPane()
})

it.each([
  ['below the chat', 'workspace', 'bottom'],
  ['in a column of its own', 'portal-overview', 'right'],
  ['in the chat strip', 'workspace', 'center']
] as const)('brings a page docked %s back there after another chat and after its own window', (_name, anchor, pos) => {
  const page = open('https://example.com/')
  moveTreePane(page, { groupId: zoneOf(anchor)!.id, pos })
  toggleDeveloperToolPanel()
  const docked = shape($layoutTree.get()!)

  visitAnotherChat()
  expect(shape($layoutTree.get()!)).toEqual(docked)
  expect(isPaneVisible(page)).toBe(true)
  expect($developerToolShown.get()).toBe(false)

  const tabId = page.slice('preview-tile:'.length)
  markBrowserTabPopped(tabId, true)
  expect(zoneOf(page)).toBeNull()
  markBrowserTabPopped(tabId, false)
  expect(shape($layoutTree.get()!)).toEqual(docked)
  expect($developerToolShown.get()).toBe(false)
})

it('brings two pages of one zone back together, in their order', () => {
  const [first, second] = [open('https://one.example/'), open('https://two.example/')]
  moveTreePane(first, { groupId: zoneOf('workspace')!.id, pos: 'bottom' })
  moveTreePane(second, { groupId: zoneOf(first)!.id, pos: 'center' })
  const docked = shape($layoutTree.get()!)

  visitAnotherChat()
  expect(shape($layoutTree.get()!)).toEqual(docked)
})

it('forgets the place of a closed page: the next one opens in the side panel', () => {
  const page = open('https://example.com/')
  moveTreePane(page, { groupId: zoneOf('workspace')!.id, pos: 'bottom' })
  visitAnotherChat()
  closeTabPane(page)

  expect(zoneOf(open('https://example.com/'))!.panes).toContain('portal-overview')
})

it('brings a page below two split chats back below both, at its height', () => {
  const page = open('https://example.com/')
  dock(page, 'workspace', 'bottom', [3, 2])
  // The chat's zone splits. With the page gone, the two halves join the row around them.
  dock('notes', 'workspace', 'right', [2, 1])
  const docked = sized($layoutTree.get()!)

  visitAnotherChat()
  expect(sized($layoutTree.get()!)).toEqual(docked)

  const tabId = page.slice('preview-tile:'.length)
  markBrowserTabPopped(tabId, true)
  markBrowserTabPopped(tabId, false)
  expect(sized($layoutTree.get()!)).toEqual(docked)
})

it('brings a full-height page back between two stacked columns, at its width', () => {
  const page = open('https://example.com/')
  dock(page, 'portal-overview', 'left', [1, 4, 2, 1])
  dock('notes', 'workspace', 'bottom', [3, 1])
  dock('tasks', 'portal-overview', 'bottom', [1, 1])
  const docked = sized($layoutTree.get()!)

  visitAnotherChat()
  expect(sized($layoutTree.get()!)).toEqual(docked)
})

it('brings a page back beside the zone that is left of its neighbour', () => {
  const page = open('https://example.com/')
  dock(page, 'workspace', 'bottom', [1, 1])
  dock('notes', 'workspace', 'right', [1, 1])

  $selectedStoredSessionId.set('chat-b')
  moveTreePane('notes', { groupId: zoneOf('portal-overview')!.id, pos: 'center' })
  $selectedStoredSessionId.set('chat-a')

  expect(shape(findParentSplit($layoutTree.get()!, zoneOf(page)!.id)!)).toEqual({ column: [['workspace'], [page]] })
})

it('hides and shows a page stacked below Overview with the sidebar, in place', () => {
  const page = open('https://example.com/')
  dock(page, 'portal-overview', 'bottom', [1, 2])
  moveTreePane('notes', { groupId: zoneOf(page)!.id, pos: 'center' })
  const docked = sized($layoutTree.get()!)

  for (let press = 0; press < 2; press++) {
    toggleDeveloperToolPanel()
    expect($developerToolShown.get()).toBe(false)
    expect(['portal-overview', page, 'notes', 'tasks'].filter(isPaneVisible)).toEqual([])
    expect($collapsedTreeSides.get().has('right')).toBe(true)

    toggleDeveloperToolPanel()
    expect($developerToolShown.get()).toBe(true)
    expect(isPaneVisible('portal-overview')).toBe(true)
    expect([page, 'notes'].some(isPaneVisible)).toBe(true)
    expect(sized($layoutTree.get()!)).toEqual(docked)
  }
})

it.each([
  ['closed', (tabId: string) => closeRightRailTab(tabId)],
  ['closed with its chat', () => prunePreviewTabsForSession('chat-a')]
])('forgets the place of a file %s while another chat is in front', (_how, close) => {
  const file = () => {
    openPreview({
      kind: 'file',
      label: 'plan.md',
      path: '/work/plan.md',
      source: '/work/plan.md',
      url: 'file:///work/plan.md'
    })

    return `preview-tile:${$previewTabs.get().at(-1)!.id}`
  }

  const first = file()
  moveTreePane(first, { groupId: zoneOf('workspace')!.id, pos: 'bottom' })
  $selectedStoredSessionId.set('chat-b')
  close(first.slice('preview-tile:'.length))
  expect($previewTabs.get()).toEqual([])
  $selectedStoredSessionId.set('chat-a')

  const again = file()
  expect(again).toBe(first)
  expect(zoneOf(again)!.panes).toContain('portal-overview')
})
