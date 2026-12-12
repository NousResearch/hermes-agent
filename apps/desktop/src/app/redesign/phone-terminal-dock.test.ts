// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it } from 'vitest'

import { allPaneIds, findGroupOfPane, group, type LayoutNode, split } from '@/components/pane-shell/tree/model'
import {
  $activePresetId,
  $hiddenTreePanes,
  $layoutTree,
  $userPlacedPanes,
  applyTree,
  restoreTreePane,
  setPaneCollapsed
} from '@/components/pane-shell/tree/store'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $shellChoice } from '@/store/shell-variant'

import { $widthClass } from './breakpoints'
import { $workspaceLayoutView, phoneTerminalView } from './phone-terminal-dock'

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

const SIDE_COLUMN = split('row', [group(['workspace'], { id: 'main' }), group(['terminal'], { id: 'tools' })])

const NONE = new Set<string>()

beforeEach(() => {
  $shellChoice.set(true)
  $widthClass.set('wide')
  $hiddenTreePanes.set(new Set())
  $activePresetId.set('default')
  $userPlacedPanes.set(new Set())
})

afterEach(() => {
  $widthClass.set('wide')
  $hiddenTreePanes.set(new Set())
})

// Wherever a layout puts the terminal, a phone draws it above or below the chat, never in a row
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
])('never draws a terminal in %s beside the chat on a phone', (_name, layout) => {
  const view = phoneTerminalView(layout, NONE)

  expect(besideChat(view)).toBe(false)
  expect(allPaneIds(view).sort()).toEqual(allPaneIds(layout).sort())
  // The terminal's zone is the saved one, so its zone actions land on the saved tree.
  expect(findGroupOfPane(view, 'terminal')?.id).toBe(findGroupOfPane(layout, 'terminal')?.id)
})

// A terminal the user has not got on screen is left alone: behind another tab of its zone,
// minimized, hidden, or already clear of the chat.
it.each([
  [
    'behind another tab',
    split('row', [group(['workspace'], { id: 'main' }), group([OVERVIEW_PANE_ID, 'terminal'], { id: 'tools' })]),
    NONE
  ],
  [
    'minimized',
    split('row', [group(['workspace'], { id: 'main' }), { ...group(['terminal'], { id: 'tools' }), minimized: true }]),
    NONE
  ],
  ['hidden', SIDE_COLUMN, new Set(['terminal'])],
  [
    'in its own band',
    split('column', [group(['workspace'], { id: 'main' }), group(['terminal'], { id: 'deck' })]),
    NONE
  ]
] as const)('draws a terminal that is %s as saved', (_name, layout, hidden) => {
  expect(phoneTerminalView(layout, hidden)).toBe(layout)
})

// The phone view is drawn, never saved: opening, closing and widening through the real store keep
// the saved tree, the preset and the pins the user's, and a wider window draws the saved layout.
it('keeps the saved layout through opening, closing and widening on a phone', () => {
  applyTree(SIDE_COLUMN, 'default')
  $hiddenTreePanes.set(new Set(['terminal']))
  $widthClass.set('compact')

  // Open it, close it (Greptile's case: closing commits a tree, which must be the saved layout's),
  // open it again.
  restoreTreePane('terminal')
  expect(besideChat($workspaceLayoutView.get())).toBe(false)
  setPaneCollapsed('terminal', true)
  setPaneCollapsed('terminal', false)
  expect(besideChat($workspaceLayoutView.get())).toBe(false)

  expect(besideChat($layoutTree.get())).toBe(true)
  expect(savedTrees().length).toBeGreaterThan(0)
  expect(savedTrees().every(besideChat)).toBe(true)
  expect($activePresetId.get()).toBe('default')
  expect($userPlacedPanes.get().has('terminal')).toBe(false)

  $widthClass.set('medium')

  expect($workspaceLayoutView.get()).toBe($layoutTree.get())
  expect(besideChat($workspaceLayoutView.get())).toBe(true)
})
