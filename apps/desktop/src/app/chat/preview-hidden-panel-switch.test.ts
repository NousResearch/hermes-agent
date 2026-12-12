// @vitest-environment jsdom
// Own file: the preview mirror and its listeners outlive the test (a store listener has no unbind).
import { afterAll, beforeAll, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

import { toggleDeveloperToolPanel } from '@/app/redesign/developer-tool-panel'
import { group, split } from '@/components/pane-shell/tree/model'
import { $hiddenTreePanes, $layoutTree, isPaneVisible, watchContributedPanes } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { closeOverviewPane } from '@/store/overview-pane'
import { $previewTabs, $visiblePreviewTabs, openPreview } from '@/store/preview'
import { $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { watchPreviewTiles } from './preview-tile'

const stops: (() => void)[] = []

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

afterAll(() => {
  stops.forEach(stop => stop())
  $previewTabs.set([])
  $layoutTree.set(null)
  $selectedStoredSessionId.set(null)
  $shellChoice.set(null)
  closeOverviewPane()
})

it('keeps the side hidden on return to a chat whose file tab the toggle hid, until Show', () => {
  $layoutTree.set(split('row', [group(['sessions']), group(['workspace'], { id: 'main' }), group(['portal-overview'])]))
  $selectedStoredSessionId.set('chat-a')
  openPreview({ kind: 'file', label: 'notes.md', source: '/work/notes.md', url: 'file:///work/notes.md' })

  const pane = `preview-tile:${$previewTabs.get()[0]!.id}`

  expect(isPaneVisible(pane)).toBe(true)

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible(pane)).toBe(false)

  $selectedStoredSessionId.set('chat-b')
  expect($visiblePreviewTabs.get()).toEqual([])
  $selectedStoredSessionId.set('chat-a')

  // Back in chat A: its file tab is still open, and the side stays as the toggle left it.
  expect($visiblePreviewTabs.get().map(tab => `preview-tile:${tab.id}`)).toEqual([pane])
  expect(isPaneVisible(pane)).toBe(false)

  // Show brings the same tab back in front.
  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible(pane)).toBe(true)
})

it('lets classic reopen a file the redesign toggle hid in that chat', () => {
  $shellChoice.set(true)
  $layoutTree.set(split('row', [group(['sessions']), group(['workspace'], { id: 'main' }), group(['portal-overview'])]))
  $selectedStoredSessionId.set('chat-c')
  const plan = { kind: 'file', label: 'plan.md', source: '/work/plan.md', url: 'file:///work/plan.md' } as const
  openPreview(plan)

  const pane = `preview-tile:${$previewTabs.get().find(tab => tab.target.url === plan.url)!.id}`

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible(pane)).toBe(false)

  // Classic lays out its own tree; the reopen must lift the hide the redesign toggle left.
  $shellChoice.set(false)
  openPreview(plan)

  expect($hiddenTreePanes.get().has(pane)).toBe(false)
  $shellChoice.set(true)
})
