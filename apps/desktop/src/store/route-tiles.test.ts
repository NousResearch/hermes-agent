// @vitest-environment jsdom
// "Open in split → Right" on a page already docked LEFT of the chat used to do
// nothing: the open path was idempotent and the tile kept its first edge.
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { allPaneIds, group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, moveTreePanes } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'

import { $routeTiles, closeRouteTile, openRouteTile, watchOnePagePerSide } from './route-tiles'

const PAGE = '/connections'
const PAGE_PANE = `route-tile:${PAGE}`
const OTHER = '/agents'
const OTHER_PANE = `route-tile:${OTHER}`
const disposers: (() => void)[] = []

beforeEach(() => {
  window.localStorage.clear()

  for (const [id, data] of [
    ['workspace', { placement: 'main', uncloseable: true }],
    [PAGE_PANE, { minWidth: '22rem' }],
    [OTHER_PANE, { minWidth: '22rem' }]
  ] as const) {
    disposers.push(
      registry.register({
        area: 'panes',
        data,
        id,
        render: () => null,
        title: id
      })
    )
  }

  // What adoption produced for `openRouteTile(PAGE, 'left')`: the page, then the chat.
  $routeTiles.set([{ dir: 'left', path: PAGE }])
  $layoutTree.set(split('row', [group([PAGE_PANE], { id: 'grp-page' }), group(['workspace'], { id: 'grp-main' })]))
})

afterEach(() => {
  closeRouteTile(PAGE)
  closeRouteTile(OTHER)
  disposers.splice(0).forEach(dispose => dispose())
})

const rowOrder = () => allPaneIds($layoutTree.get()!)

describe('openRouteTile on an open page', () => {
  it('moves a page docked left to the right when Right is chosen', () => {
    expect(rowOrder()).toEqual([PAGE_PANE, 'workspace'])

    openRouteTile(PAGE, 'right')

    expect(rowOrder()).toEqual(['workspace', PAGE_PANE])
    expect($routeTiles.get()).toEqual([{ dir: 'right', path: PAGE }])
  })

  it('leaves the page where it is when the same edge is chosen again', () => {
    const before = $layoutTree.get()

    openRouteTile(PAGE, 'left')

    expect($layoutTree.get()).toBe(before)
    expect($routeTiles.get()).toEqual([{ dir: 'left', path: PAGE }])
  })

  it('reads where the page is now: one dragged right moves back when Left is chosen', () => {
    $layoutTree.set(split('row', [group(['workspace'], { id: 'grp-main' }), group([PAGE_PANE], { id: 'grp-page' })]))

    openRouteTile(PAGE, 'left')

    expect(rowOrder()).toEqual([PAGE_PANE, 'workspace'])
  })
})

// One page per side of the chat: a second page asked for an occupied side replaces it.
describe('openRouteTile on a side another page holds', () => {
  it('closes the page on that side and opens the new one in its place', () => {
    openRouteTile(OTHER, 'left')

    expect($routeTiles.get()).toEqual([{ dir: 'left', path: OTHER }])
  })

  it('moving an open page onto an occupied side closes the occupant, read from the live tree', () => {
    // The page's hint says left, but it was dragged right of the chat.
    $routeTiles.set([
      { dir: 'left', path: PAGE },
      { dir: 'left', path: OTHER }
    ])
    $layoutTree.set(
      split('row', [
        group([OTHER_PANE], { id: 'grp-other' }),
        group(['workspace'], { id: 'grp-main' }),
        group([PAGE_PANE], { id: 'grp-page' })
      ])
    )

    openRouteTile(PAGE, 'left')

    expect($routeTiles.get()).toEqual([{ dir: 'left', path: PAGE }])
    expect(rowOrder().indexOf(PAGE_PANE)).toBeLessThan(rowOrder().indexOf('workspace'))
  })
})

// The same rule holds where openRouteTile is not the path: the tab drag and a restored layout.
describe('watchOnePagePerSide', () => {
  const pageRow = (...ids: string[]) =>
    split(
      'row',
      ids.map(id => group([id], { id: `grp-${id}` }))
    )
  const savedPaths = () =>
    (JSON.parse(localStorage.getItem('hermes.desktop.routeTiles.v1') ?? '[]') as { path: string }[]).map(t => t.path)

  it('a page tab dragged onto a side another page holds closes the occupant', () => {
    $routeTiles.set([
      { dir: 'left', path: PAGE },
      { dir: 'right', path: OTHER }
    ])
    $layoutTree.set(pageRow(PAGE_PANE, 'workspace', OTHER_PANE))
    disposers.push(watchOnePagePerSide())

    // What the tab strip's drop commits: the right edge of the chat's zone.
    moveTreePanes([PAGE_PANE], { groupId: 'grp-workspace', pos: 'right' }, PAGE_PANE)

    expect($routeTiles.get().map(t => t.path)).toEqual([PAGE])
    expect(savedPaths()).toEqual([PAGE])
  })

  it('a saved layout with two pages on one side restores with the one nearest the chat', () => {
    $routeTiles.set([
      { dir: 'right', path: PAGE },
      { dir: 'right', path: OTHER }
    ])
    $layoutTree.set(pageRow('workspace', OTHER_PANE, PAGE_PANE))
    disposers.push(watchOnePagePerSide())

    expect($routeTiles.get()).toEqual([{ dir: 'right', path: OTHER }])
    expect(savedPaths()).toEqual([OTHER])
  })
})
