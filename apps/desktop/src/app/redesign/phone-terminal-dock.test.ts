// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it } from 'vitest'

import { allPaneIds, group, type LayoutNode, split } from '@/components/pane-shell/tree/model'
import {
  $activePresetId,
  $hiddenTreePanes,
  $layoutTree,
  $userPlacedPanes,
  applyTree
} from '@/components/pane-shell/tree/store'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $shellChoice } from '@/store/shell-variant'

import { $widthClass } from './breakpoints'
import { bindPhoneTerminalDock } from './phone-terminal-dock'

/** The split joining the chat and the terminal: a row means the terminal stands beside the chat. */
function joining(node: LayoutNode): LayoutNode | null {
  if (node.type !== 'split') {
    return null
  }

  const inner = node.children.find(child => ['workspace', 'terminal'].every(id => allPaneIds(child).includes(id)))

  return inner ? (joining(inner) ?? inner) : node
}

const besideChat = (tree: LayoutNode | null) => {
  const node = tree && joining(tree)

  return node?.type === 'split' && node.orientation === 'row'
}

/** Every layout tree the store wrote to storage. */
const savedTrees = () =>
  Array.from({ length: window.localStorage.length }, (_, i) => window.localStorage.key(i)).flatMap(key => {
    try {
      const parsed: unknown = JSON.parse(String(key && window.localStorage.getItem(key)))

      return parsed && typeof parsed === 'object' && 'type' in parsed ? [parsed as LayoutNode] : []
    } catch {
      return []
    }
  })

const SIDE_COLUMN = split('row', [
  group(['workspace'], { id: 'main' }),
  group([OVERVIEW_PANE_ID, 'terminal'], { id: 'tools' })
])

let unbind = () => {}

beforeEach(() => {
  $shellChoice.set(true)
  $widthClass.set('wide')
  $hiddenTreePanes.set(new Set())
  $activePresetId.set('default')
  $userPlacedPanes.set(new Set())
})

afterEach(() => {
  unbind()
  $widthClass.set('wide')
  $hiddenTreePanes.set(new Set())
})

// Wherever a layout puts the terminal, a phone shows it above or below the chat, never in a row
// beside it, where its column's width crushed the chat to a sliver (HADESK-665).
it.each([
  ['a side column', SIDE_COLUMN],
  [
    'a row nested in a column',
    split('row', [
      group(['sessions'], { id: 'side' }),
      split('column', [
        split('row', [group(['workspace'], { id: 'main' }), group(['terminal'], { id: 'tools' })]),
        group(['review'], { id: 'band' })
      ])
    ])
  ],
  [
    'a preset band below the chat row',
    split('column', [
      split('row', [group(['workspace'], { id: 'main' }), group([OVERVIEW_PANE_ID], { id: 'tools' })]),
      group(['terminal', 'review'], { id: 'deck' })
    ])
  ]
])('never leaves a terminal in %s beside the chat on a phone', (_name, layout) => {
  $layoutTree.set(layout)
  unbind = bindPhoneTerminalDock()
  $widthClass.set('compact')

  expect(besideChat($layoutTree.get())).toBe(false)
  expect(allPaneIds($layoutTree.get()!).sort()).toEqual(allPaneIds(layout).sort())
})

// A preset's own band already keeps the terminal clear of the chat: it is left as the layout has it.
it('leaves a terminal that is not beside the chat exactly where it is', () => {
  const deck = split('column', [
    split('row', [group(['workspace'], { id: 'main' }), group([OVERVIEW_PANE_ID], { id: 'tools' })]),
    group(['terminal', 'review'], { id: 'deck' })
  ])

  $layoutTree.set(deck)
  unbind = bindPhoneTerminalDock()
  $widthClass.set('compact')

  expect($layoutTree.get()).toBe(deck)
})

// The phone placement is the viewport's, not a layout edit: nothing is saved, the preset and the
// user-placed pins stay, and a window that widens again gets back the layout it had.
it('docks on a phone without saving, and gives the layout back when the window widens', () => {
  applyTree(SIDE_COLUMN, 'default')
  const mine = $layoutTree.get()

  unbind = bindPhoneTerminalDock()
  $widthClass.set('compact')

  expect(besideChat($layoutTree.get())).toBe(false)
  expect($activePresetId.get()).toBe('default')
  expect($userPlacedPanes.get().has('terminal')).toBe(false)
  // Storage still holds the user's layout, terminal beside the chat, and no docked one.
  expect(savedTrees().some(besideChat)).toBe(true)
  expect(savedTrees().some(tree => allPaneIds(tree).includes('terminal') && !besideChat(tree))).toBe(false)

  $widthClass.set('medium')

  expect($layoutTree.get()).toBe(mine)
})

// A medium (half-screen) window is not a phone: the side panel keeps its terminal.
it('leaves the layout alone at medium width', () => {
  $layoutTree.set(SIDE_COLUMN)
  unbind = bindPhoneTerminalDock()
  $widthClass.set('medium')

  expect($layoutTree.get()).toBe(SIDE_COLUMN)
})

// A reload on a phone with the terminal open places it again, and a hidden terminal is not moved.
it('places an already open terminal when bound on a phone, and leaves a hidden one', () => {
  $widthClass.set('compact')
  $hiddenTreePanes.set(new Set(['terminal']))
  $layoutTree.set(SIDE_COLUMN)
  unbind = bindPhoneTerminalDock()

  expect($layoutTree.get()).toBe(SIDE_COLUMN)

  $hiddenTreePanes.set(new Set())

  expect(besideChat($layoutTree.get())).toBe(false)
})
