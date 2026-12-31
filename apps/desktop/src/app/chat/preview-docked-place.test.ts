// @vitest-environment jsdom
// Own file: the preview mirror and its listeners outlive the test (a store listener has no unbind).
import { afterAll, beforeAll, beforeEach, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

import { $developerToolShown, toggleDeveloperToolPanel } from '@/app/redesign/developer-tool-panel'
import { findGroupOfPane, group, type LayoutNode, split } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
  $userPlacedPanes,
  closeTabPane,
  isPaneVisible,
  moveTreePane,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { closeOverviewPane } from '@/store/overview-pane'
import { $previewTabs, markBrowserTabPopped, openPreview } from '@/store/preview'
import { $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { watchPreviewTiles } from './preview-tile'

const stops: (() => void)[] = []
const zoneOf = (id: string) => findGroupOfPane($layoutTree.get()!, id)

/** The arrangement alone: ids and sizes are new after a pane left and came back. */
const shape = (node: LayoutNode): unknown =>
  node.type === 'group' ? node.panes : { [node.orientation]: node.children.map(shape) }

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
    ['portal-overview', 'right']
  ] as const) {
    stops.push(registry.register({ area: 'panes', data: { placement, uncloseable: true }, id, render: () => null }))
  }

  watchContributedPanes()
  watchPreviewTiles()
})

beforeEach(() => {
  $previewTabs.set([])
  $userPlacedPanes.set(new Set())
  $selectedStoredSessionId.set('chat-a')
  $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), group(['portal-overview'])]))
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
