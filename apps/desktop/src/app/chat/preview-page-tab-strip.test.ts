// @vitest-environment jsdom
import { beforeAll, beforeEach, expect, it, vi } from 'vitest'

vi.mock('./right-rail/preview', () => ({ PreviewTilePane: () => null }))
vi.mock('./right-rail/preview-console-store', () => ({ forgetPreviewConsole: () => undefined }))

import '@/store/session-states'

import { findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
  declareDefaultTree,
  noteActiveTreeGroup,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import {
  $previewTabs,
  closeRightRail,
  openPreview,
  openUrlInNewBrowserTab,
  setPreviewTabPinned
} from '@/store/preview'
import { openTabFromPage, pageIsInFront } from '@/store/preview-page-tab'
import { $selectedStoredSessionId } from '@/store/session'

import { watchPreviewTiles } from './preview-tile'

const page = (url: string) => ({ kind: 'url' as const, label: url, source: url, url })
const idOf = (url: string) => $previewTabs.get().find(tab => tab.target.url === url)!.id
const strip = (url: string) => findGroupOfPane($layoutTree.get()!, `preview-tile:${idOf(url)}`)

/** The strip holding `url` as the user sees it: page addresses in order, the one in front starred. */
const shown = (url: string) =>
  strip(url)!
    .panes.filter(pane => pane.startsWith('preview-tile:'))
    .map(pane => {
      const { target } = $previewTabs.get().find(tab => `preview-tile:${tab.id}` === pane)!

      return target.url + (strip(url)!.active === pane ? '*' : '')
    })

beforeAll(() => {
  watchContributedPanes()
  watchPreviewTiles()

  for (const id of ['workspace', 'portal-overview']) {
    registry.register({ area: 'panes', data: { placement: 'main' }, id, render: () => null, title: id })
  }

  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
})

beforeEach(() => {
  $selectedStoredSessionId.set('a')
  closeRightRail()
  // The app's shape: the chat, and the side panel every page docks into.
  $layoutTree.set(
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'main' }),
      group(['portal-overview'], { active: 'portal-overview', id: 'panel' })
    ])
  )
  noteActiveTreeGroup('main')
})

it('puts the new tab beside the page that opened it, in front', () => {
  openPreview(page('https://a.test/'))
  openUrlInNewBrowserTab('https://last.test/', 'last')

  openTabFromPage(idOf('https://a.test/'), 'https://a.test/item')

  expect(shown('https://a.test/')).toEqual(['https://a.test/', 'https://a.test/item*', 'https://last.test/'])
})

it('a background chat’s own pinned page opens its tab quietly, and it is there when that chat returns', () => {
  openPreview(page('https://a.test/'))
  setPreviewTabPinned(idOf('https://a.test/'), true)
  $selectedStoredSessionId.set('b')
  openUrlInNewBrowserTab('https://b.test/', 'b')

  expect(pageIsInFront(idOf('https://a.test/'))).toBe(false)
  openTabFromPage(idOf('https://a.test/'), 'https://a.test/item')

  expect(shown('https://b.test/')).toEqual(['https://a.test/', 'https://a.test/item', 'https://b.test/*'])
})

it('an unpinned page of a background chat keeps its place for that chat’s return', () => {
  openPreview(page('https://a.test/'))
  openUrlInNewBrowserTab('https://last.test/', 'last')
  const opener = idOf('https://a.test/')
  $selectedStoredSessionId.set('b')
  openPreview(page('https://b.test/'))

  openTabFromPage(opener, 'https://a.test/item')
  expect(shown('https://b.test/')).toEqual(['https://b.test/*'])

  $selectedStoredSessionId.set('a')
  expect(shown('https://a.test/')).toEqual(['https://a.test/', 'https://a.test/item*', 'https://last.test/'])
})

it('in a split, a page on screen in the chat not being worked in opens beside itself', () => {
  openPreview(page('https://a.test/'))
  const pane = `preview-tile:${idOf('https://a.test/')}`
  $layoutTree.set(
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'main' }),
      group(['session-tile:b'], { active: 'session-tile:b', id: 'side' }),
      group(['portal-overview', pane], { active: pane, id: 'panel' })
    ])
  )
  noteActiveTreeGroup('side')

  expect(pageIsInFront(idOf('https://a.test/'))).toBe(true)
  openTabFromPage(idOf('https://a.test/'), 'https://a.test/item')

  expect(shown('https://a.test/')).toEqual(['https://a.test/', 'https://a.test/item*'])
})
