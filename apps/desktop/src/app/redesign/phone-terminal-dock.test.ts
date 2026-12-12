// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from 'vitest'

import {
  allPaneIds,
  findGroupOfPane,
  group,
  isLayoutNode,
  type LayoutNode,
  split
} from '@/components/pane-shell/tree/model'
import {
  $activePresetId,
  $hiddenTreePanes,
  $layoutTree,
  $userPlacedPanes,
  applyTree,
  restoreTreePane,
  setPaneCollapsed,
  setTreeSplitWeights
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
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
  registerRedesignPanes()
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

/** The redesign's own pane contributions (app/contrib/controller.tsx), on a narrow window. */
function registerRedesignPanes() {
  const panes = [
    ['workspace', { placement: 'main', uncloseable: true }],
    [OVERVIEW_PANE_ID, { placement: 'right', collapsible: true }],
    ['terminal', { placement: 'right' }]
  ] as const

  for (const [id, data] of panes) {
    onTestFinished(registry.register({ area: 'panes', data: { ...data }, id, render: () => null, title: id }))
  }

  vi.stubGlobal(
    'matchMedia',
    vi.fn().mockReturnValue({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() })
  )
  onTestFinished(() => {
    vi.unstubAllGlobals()
  })
}

// Greptile: a narrow window drops a collapsible tab (Overview) from its zone, and the terminal
// behind it is what the zone paints, so it must move under the chat too.
it('draws a terminal under the chat when a narrow window drops the Overview tab it sat behind', () => {
  registerRedesignPanes()
  applyTree(
    split('row', [
      group(['workspace'], { id: 'main' }),
      group([OVERVIEW_PANE_ID, 'terminal'], { active: OVERVIEW_PANE_ID, id: 'tools' })
    ]),
    'default'
  )
  $widthClass.set('compact')

  expect(besideChat($workspaceLayoutView.get())).toBe(false)
  expect(findGroupOfPane($layoutTree.get()!, 'terminal')?.active).toBe(OVERVIEW_PANE_ID)
})

// Greptile: the phone stack's divider resizes the view, not the saved arrangement.
it("keeps a drag of the phone stack's divider without writing the saved tree", () => {
  registerRedesignPanes()
  applyTree(SIDE_COLUMN, 'default')
  $widthClass.set('compact')

  const saved = $layoutTree.get()
  const stack = joining($workspaceLayoutView.get()!)

  expect(stack?.type === 'split' && stack.orientation).toBe('column')
  setTreeSplitWeights(stack!.id, [2, 1])

  const resized = joining($workspaceLayoutView.get()!)

  expect(resized?.id).toBe(stack!.id)
  expect(resized?.type === 'split' && resized.weights).toEqual([2, 1])
  expect($layoutTree.get()).toBe(saved)
})

// Review: lifting the terminal out of a row that keeps a tile leaves that row a column short. A drag
// of its divider on the phone must not write the view's two weights into the saved three-column row,
// or the loader rejects the saved tree on reload and the whole layout falls back to default.
it('keeps a saved three-column row loadable after a phone drag of its divider', () => {
  registerRedesignPanes()
  const columns = [
    group(['workspace'], { id: 'main' }),
    group(['preview-tile:1'], { id: 'tile' }),
    group(['terminal'], { id: 'tools' })
  ]
  applyTree({ ...split('row', columns), id: 'row', weights: [2, 1, 1] }, 'default')
  const before = $layoutTree.get()!
  $widthClass.set('compact')

  const view = $workspaceLayoutView.get()!

  expect(view.type === 'split' && view.children.length).toBe(2)
  setTreeSplitWeights(view.id, [3, 1])

  const saved = $layoutTree.get()!

  expect(saved.type === 'split' && saved.weights).toEqual(before.type === 'split' && before.weights)
  expect(saved.type === 'split' && saved.children.length).toBe(3)
  expect(isLayoutNode(saved)).toBe(true)
  expect(savedTrees().every(isLayoutNode)).toBe(true)
  // The drag still holds on the phone.
  const resized = $workspaceLayoutView.get()!

  expect(resized.type === 'split' && resized.weights).toEqual([3, 1])
})
