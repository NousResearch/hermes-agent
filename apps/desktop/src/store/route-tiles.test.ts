// @vitest-environment jsdom
// "Open in split → Right" on a page already docked LEFT of the chat used to do
// nothing: the open path was idempotent and the tile kept its first edge.
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { allPaneIds, group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'

import { $routeTiles, closeRouteTile, openRouteTile } from './route-tiles'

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

// Pages are not capped per edge: a second page docks beside the first.
describe('openRouteTile on a side another page holds', () => {
  it('opens a second page on that side without closing the first', () => {
    openRouteTile(OTHER, 'left')

    expect($routeTiles.get()).toEqual([
      { dir: 'left', path: PAGE },
      { dir: 'left', path: OTHER }
    ])
  })

  it('moving an open page onto an occupied side moves only that page', () => {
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

    expect($routeTiles.get()).toEqual([
      { dir: 'left', path: PAGE },
      { dir: 'left', path: OTHER }
    ])
    expect(rowOrder().indexOf(PAGE_PANE)).toBeLessThan(rowOrder().indexOf('workspace'))
  })
})
