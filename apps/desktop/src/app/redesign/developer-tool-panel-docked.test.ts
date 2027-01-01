// @vitest-environment jsdom
/** Where the user docks a tool is where it stays: the side panel's toggle neither hides nor gathers it. */
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { findGroupOfPane, group, type LayoutNode, split } from '@/components/pane-shell/tree/model'
import {
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  $userPlacedPanes,
  bindTreeSideVisibility,
  dismissTreePane,
  isPaneVisible,
  moveTreePane,
  moveTreePanes,
  registerPaneCloser,
  registerPaneOpener,
  revealTreePane
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { closeOverviewPane } from '@/store/overview-pane'
import { $shellChoice } from '@/store/shell-variant'

import {
  $developerToolShown,
  openInDeveloperToolPanel,
  prepareDeveloperToolPanel,
  toggleDeveloperToolPanel
} from './developer-tool-panel'

const OVERVIEW = 'portal-overview'
const zoneOf = (id: string) => findGroupOfPane($layoutTree.get()!, id)!
const pane = (id: string, data: Record<string, unknown>) =>
  registry.register({ area: 'panes', data, id, render: () => null })
let stops: (() => void)[] = []

const panelTree = (): LayoutNode =>
  split('row', [group(['sessions']), group(['workspace']), group([OVERVIEW, 'files', 'review', 'terminal'])])

beforeEach(() => {
  $shellChoice.set(true)
  stops = [
    pane('workspace', { placement: 'main', uncloseable: true }),
    pane('sessions', { placement: 'left' }),
    pane(OVERVIEW, { dock: { pane: 'workspace', pos: 'right' }, placement: 'right', uncloseable: true }),
    pane('files', { dock: { pane: 'workspace', pos: 'right' }, placement: 'right' }),
    pane('review', { placement: 'right' }),
    pane('terminal', { placement: 'bottom' })
  ]
  $layoutTree.set(panelTree())
})

afterEach(() => {
  stops.forEach(stop => stop())
  $layoutTree.set(null)
  $collapsedTreeSides.set(new Set())
  $dismissedPanes.set(new Set())
  $hiddenTreePanes.set(new Set())
  $userPlacedPanes.set(new Set())
  $narrowViewport.set(false)
  $shellChoice.set(null)
  closeOverviewPane()
})

it.each([
  ['below the chat', 'workspace', 'bottom'],
  ['in the chat strip', 'workspace', 'center'],
  ['in its own column', OVERVIEW, 'right']
] as const)('keeps a tool docked %s on screen and in place while the panel hides and shows', (_name, anchor, pos) => {
  // Files' store owns the whole right side, as in the app: closing it folds that side.
  const $files = atom(true)
  bindTreeSideVisibility('right', $files, open => $files.set(open))
  registerPaneCloser('files', () => $files.set(false))
  registerPaneOpener('files', () => $files.set(true))
  moveTreePane('review', { groupId: zoneOf(anchor).id, pos })
  const home = zoneOf('review').id
  expect($developerToolShown.get()).toBe(true)

  toggleDeveloperToolPanel()
  expect($developerToolShown.get()).toBe(false)
  expect(isPaneVisible('review')).toBe(true)
  expect(isPaneVisible(OVERVIEW)).toBe(false)

  toggleDeveloperToolPanel()
  prepareDeveloperToolPanel('review')
  expect(isPaneVisible(OVERVIEW)).toBe(true)
  expect(isPaneVisible('review')).toBe(true)
  expect(zoneOf('review').id).toBe(home)
  expect(zoneOf('files').id).toBe(zoneOf(OVERVIEW).id)
})

it('hides a tool stacked under Overview with the sidebar, and shows it in the same spot', () => {
  moveTreePane('files', { groupId: zoneOf(OVERVIEW).id, pos: 'bottom' })
  const docked = $layoutTree.get()!
  const column = (tree: LayoutNode) => tree.type === 'split' && tree.children.at(-1)

  toggleDeveloperToolPanel()
  expect(isPaneVisible('files')).toBe(false)

  toggleDeveloperToolPanel()
  expect(isPaneVisible('files')).toBe(true)
  expect(column($layoutTree.get()!)).toEqual(column(docked))
})

it('takes a tool back into the panel once it is dropped beside Overview, or closed and opened again', () => {
  moveTreePane('terminal', { groupId: zoneOf('workspace').id, pos: 'bottom' })
  moveTreePane('terminal', { groupId: zoneOf(OVERVIEW).id, pos: 'center' })
  toggleDeveloperToolPanel()
  expect(isPaneVisible('terminal')).toBe(false)
  toggleDeveloperToolPanel()

  moveTreePane('terminal', { groupId: zoneOf('workspace').id, pos: 'bottom' })
  dismissTreePane('terminal')
  revealTreePane('terminal')
  prepareDeveloperToolPanel('terminal')
  expect(zoneOf('terminal').id).toBe(zoneOf(OVERVIEW).id)
})

it('gathers Overview into a panel saved with every other tool, whatever those are marked', () => {
  $layoutTree.set(
    split('row', [group(['sessions']), group(['workspace']), group(['files', 'review', 'terminal']), group([OVERVIEW])])
  )
  $userPlacedPanes.set(new Set(['files', 'review', 'terminal']))

  toggleDeveloperToolPanel()
  toggleDeveloperToolPanel()
  expect(zoneOf(OVERVIEW).panes).toEqual(expect.arrayContaining(['files', 'review', 'terminal']))
})

it.each([OVERVIEW, 'files'])(
  'keeps a plugin tab with an enforced dock beside %s when the panel is shown again',
  anchor => {
    stops.push(pane('notes:pane', { dock: { enforce: true, pane: anchor, pos: 'center' }, placement: 'right' }))
    $layoutTree.set(
      split('row', [
        group(['sessions']),
        group(['workspace']),
        group(anchor === OVERVIEW ? [OVERVIEW, 'notes:pane'] : [OVERVIEW]),
        group(anchor === OVERVIEW ? ['files'] : ['files', 'notes:pane']),
        group(['review'])
      ])
    )

    toggleDeveloperToolPanel()
    toggleDeveloperToolPanel()
    expect(zoneOf('notes:pane').panes).toEqual(expect.arrayContaining([OVERVIEW, 'files', 'review']))
  }
)

it.each([OVERVIEW, 'notes:pane'])(
  'hides and shows the panel with a plugin tab in it and Files elsewhere, %s in front',
  front => {
    stops.push(pane('notes:pane', { dock: { enforce: true, pane: OVERVIEW, pos: 'center' }, placement: 'right' }))
    // Files' store owns the right side, as in the app: with Files out, closing the panel no longer folds it.
    const $files = atom(true)
    bindTreeSideVisibility('right', $files, open => $files.set(open))
    registerPaneCloser('files', () => $files.set(false))
    moveTreePane('notes:pane', { groupId: zoneOf(OVERVIEW).id, pos: 'center' })
    moveTreePane('files', { groupId: zoneOf('workspace').id, pos: 'bottom' })
    revealTreePane(front)

    for (let press = 0; press < 2; press++) {
      expect($developerToolShown.get()).toBe(true)
      toggleDeveloperToolPanel()
      expect($developerToolShown.get()).toBe(false)
      expect(zoneOf(OVERVIEW).panes.some(isPaneVisible)).toBe(false)
      expect(isPaneVisible('files')).toBe(true)
      expect(zoneOf('notes:pane').id).toBe(zoneOf(OVERVIEW).id)

      toggleDeveloperToolPanel()
      expect(isPaneVisible(front)).toBe(true)
      expect($hiddenTreePanes.get().has('notes:pane')).toBe(false)
    }
  }
)

it.each([
  ['below the chat', 'workspace', 'bottom'],
  ['in a column of their own', OVERVIEW, 'right']
] as const)('keeps all three tools together %s, dragged one by one or at once', (_name, anchor, pos) => {
  const check = () => {
    const home = zoneOf('files').id
    toggleDeveloperToolPanel()
    expect($developerToolShown.get()).toBe(false)
    expect(zoneOf('files').panes.some(isPaneVisible)).toBe(true)
    toggleDeveloperToolPanel()
    expect(['files', 'review', 'terminal'].map(id => zoneOf(id).id)).toEqual([home, home, home])
    expect(zoneOf(OVERVIEW).panes).toEqual([OVERVIEW])
  }

  moveTreePane('files', { groupId: zoneOf(anchor).id, pos })
  moveTreePane('terminal', { groupId: zoneOf('files').id, pos: 'center' })
  moveTreePane('review', { groupId: zoneOf('files').id, pos: 'center' })
  check()

  $userPlacedPanes.set(new Set())
  $layoutTree.set(panelTree())
  moveTreePanes(['files', 'review', 'terminal'], { groupId: zoneOf(anchor).id, pos })
  check()
})

it('opens a tool closed elsewhere in the panel when the panel is asked for it', () => {
  const $review = atom(true)
  registerPaneCloser('review', () => $review.set(false))
  moveTreePane('review', { groupId: zoneOf('workspace').id, pos: 'bottom' })

  openInDeveloperToolPanel('review', () => $review.set(true))
  expect(zoneOf('review').id).toBe(zoneOf(OVERVIEW).id)
})
