import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { $paneStates } from '@/store/panes'

import { group, type LayoutNode, split, type SplitNode } from '../model'
import { $hiddenTreePanes, $layoutTree, markCollapsePane, setTreeGroupMinimized } from '../store'

import { PANE_RESIZE_STEP_PX, resizeTreePane } from './split-resize'
import { TreeSplit } from './tree-split'

class TestResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

const disposers: (() => void)[] = []

beforeAll(() => {
  vi.stubGlobal('ResizeObserver', TestResizeObserver)
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
  vi.stubGlobal('requestAnimationFrame', () => 1)
  vi.stubGlobal('cancelAnimationFrame', () => undefined)
})

beforeEach(() => {
  window.localStorage.clear()
  $hiddenTreePanes.set(new Set())
  $paneStates.set({})
  markCollapsePane('terminal')
  markCollapsePane('logs')

  disposers.push(
    registry.register({ area: 'panes', data: { placement: 'main' }, id: 'chat', render: () => null, title: 'Chat' }),
    // The real terminal declares a height and a height cap, and no width
    // (app/contrib/controller.tsx: 20vh / 80vh; px here, which jsdom resolves).
    registry.register({
      area: 'panes',
      data: { height: '200px', maxHeight: '760px', placement: 'bottom' },
      id: 'terminal',
      render: () => null,
      title: 'Terminal'
    }),
    registry.register({
      area: 'panes',
      data: { height: '200px', placement: 'bottom' },
      id: 'logs',
      render: () => null,
      title: 'Logs'
    }),
    registry.register({
      area: 'panes',
      data: { maxWidth: '480px', placement: 'right', width: '300px' },
      id: 'files',
      render: () => null,
      title: 'Files'
    })
  )
})

afterEach(() => {
  cleanup()
  $layoutTree.set(null)
  $paneStates.set({})
  disposers.splice(0).forEach(dispose => dispose())
})

function setSize(selector: string, width: number, height: number) {
  const element = window.document.querySelector<HTMLElement>(selector)

  if (!element) {
    throw new Error(`missing ${selector}`)
  }

  Object.defineProperty(element, 'getBoundingClientRect', {
    configurable: true,
    value: () => ({ bottom: height, height, left: 0, right: width, toJSON: () => ({}), top: 0, width, x: 0, y: 0 })
  })
}

/** The split's child wrapper at `index` (the element its sash sizes). */
const child = (splitId: string, index: number) => `[data-tree-split="${splitId}"] > :nth-child(${index + 1})`
const zone = (groupId: string) => `[data-tree-group="${groupId}"]`

function mount(tree: SplitNode) {
  $layoutTree.set(tree)
  render(<TreeSplit node={tree} root />)
}

function root(): SplitNode {
  const tree = $layoutTree.get()

  if (!tree || tree.type !== 'split') {
    throw new Error('expected a root split')
  }

  return tree
}

function findZone(id: string, node: LayoutNode = root()): LayoutNode | undefined {
  if (node.id === id) {
    return node
  }

  return node.type === 'split' ? node.children.map(c => findZone(id, c)).find(Boolean) : undefined
}

const terminalZone = () => findZone('terminal-zone')

function resize(delta: number): boolean {
  let changed = false

  act(() => {
    changed = resizeTreePane('terminal', delta)
  })

  return changed
}

/** Chat over a bottom terminal: 800px column, chat 600px, terminal 200px. */
function mountBottomTerminal(terminalPx = 200) {
  mount(
    split(
      'column',
      [group(['chat'], { id: 'chat-zone' }), group(['terminal'], { id: 'terminal-zone' })],
      [1, 1],
      'root-column'
    )
  )
  setSize('[data-tree-split="root-column"]', 1000, 800)
  setSize(child('root-column', 0), 1000, 800 - terminalPx)
  setSize(child('root-column', 1), 1000, terminalPx)
  setSize(zone('terminal-zone'), 1000, terminalPx)
}

describe('resizeTreePane (keyboard grow / shrink terminal)', () => {
  it('grows and shrinks a bottom terminal by one step, writing what a sash drag writes', () => {
    mountBottomTerminal()

    expect(resize(PANE_RESIZE_STEP_PX)).toBe(true)
    // The terminal is a fixed track: its height override moves; chat's weight
    // is re-derived from its new px (540 / (800px / 2 weights)).
    expect($paneStates.get().terminal?.heightOverride).toBe(260)
    expect(root().weights).toEqual([1.35, 1])

    cleanup()
    $paneStates.set({})
    mountBottomTerminal()

    expect(resize(-PANE_RESIZE_STEP_PX)).toBe(true)
    expect($paneStates.get().terminal?.heightOverride).toBe(140)
  })

  it('folds the terminal to its rail when a shrink reaches its header, then unfolds it on grow', () => {
    mountBottomTerminal(80)

    expect(resize(-PANE_RESIZE_STEP_PX)).toBe(true)
    // 80 → 20px is below the 28px header: fold, and keep the old size.
    expect(terminalZone()).toMatchObject({ minimized: true })
    expect($paneStates.get().terminal?.heightOverride).toBeUndefined()

    expect(resize(PANE_RESIZE_STEP_PX)).toBe(true)
    expect(terminalZone()).toMatchObject({ minimized: false })
  })

  it('does not shrink a folded terminal any further', () => {
    mountBottomTerminal()
    act(() => setTreeGroupMinimized('terminal-zone', true))

    expect(resize(-PANE_RESIZE_STEP_PX)).toBe(false)
    expect(terminalZone()).toMatchObject({ minimized: true })
  })

  it('does nothing while the terminal is hidden', () => {
    mountBottomTerminal()
    act(() => $hiddenTreePanes.set(new Set(['terminal'])))

    expect(resize(PANE_RESIZE_STEP_PX)).toBe(false)
    expect($paneStates.get().terminal?.heightOverride).toBeUndefined()
    expect(root().weights).toEqual([1, 1])
  })

  it('does nothing while another tab fronts the terminal zone', () => {
    mount(
      split(
        'column',
        [group(['chat'], { id: 'chat-zone' }), group(['logs', 'terminal'], { active: 'logs', id: 'terminal-zone' })],
        [1, 1],
        'root-column'
      )
    )

    expect(resize(PANE_RESIZE_STEP_PX)).toBe(false)
    expect($paneStates.get().terminal?.heightOverride).toBeUndefined()
  })

  it('resizes a terminal docked in a side column along the row', () => {
    // No declared width: the side zone is part of the row's flex run, so the
    // step moves weights. With no previous neighbour it takes its trailing seam.
    mount(
      split(
        'row',
        [group(['terminal'], { id: 'terminal-zone' }), group(['chat'], { id: 'chat-zone' })],
        [3, 7],
        'root-row'
      )
    )
    setSize('[data-tree-split="root-row"]', 1000, 800)
    setSize(child('root-row', 0), 300, 800)
    setSize(child('root-row', 1), 700, 800)

    expect(resize(PANE_RESIZE_STEP_PX)).toBe(true)
    expect(root().weights.map(w => Number(w.toFixed(2)))).toEqual([3.6, 6.4])
  })

  it('walks up to the nearest split where the terminal has a visible neighbour', () => {
    // The terminal shares a row with hidden logs, so the row has no seam to
    // move. The step lands on the column's seam with chat, as a drag would.
    mount(
      split(
        'column',
        [
          group(['chat'], { id: 'chat-zone' }),
          split(
            'row',
            [group(['terminal'], { id: 'terminal-zone' }), group(['logs'], { id: 'logs-zone' })],
            [1, 1],
            'tool-row'
          )
        ],
        [1, 1],
        'root-column'
      )
    )
    act(() => $hiddenTreePanes.set(new Set(['logs'])))
    setSize('[data-tree-split="root-column"]', 1000, 800)
    setSize(child('root-column', 0), 1000, 600)
    setSize(child('root-column', 1), 1000, 200)
    setSize(zone('terminal-zone'), 1000, 200)

    expect(resize(PANE_RESIZE_STEP_PX)).toBe(true)
    expect($paneStates.get().terminal?.heightOverride).toBe(260)
  })

  it('spends the step without changes when the neighbour is at its floor', () => {
    mountBottomTerminal(720)

    // Chat is down to the 80px floor, so there is nothing left to take.
    expect(resize(PANE_RESIZE_STEP_PX)).toBe(true)
    expect($paneStates.get().terminal?.heightOverride).toBeUndefined()
    expect(root().weights).toEqual([1, 1])
  })

  describe('a terminal alone in its column (the default layout)', () => {
    /** Chat beside a right column whose files pane is hidden: the terminal is
     *  the column's only visible zone, bottom-anchored with free space above
     *  it and no sash on its top edge. */
    function mountDefaultLayout(terminalPx = 200) {
      mount(
        split(
          'row',
          [
            group(['chat'], { id: 'chat-zone' }),
            split(
              'column',
              [group(['files'], { id: 'files-zone' }), group(['terminal'], { id: 'terminal-zone' })],
              [1, 1],
              'right-column'
            )
          ],
          [3, 1],
          'root-row'
        )
      )
      act(() => $hiddenTreePanes.set(new Set(['files'])))
      setSize('[data-tree-split="root-row"]', 1200, 800)
      setSize(child('root-row', 0), 900, 800)
      setSize(child('root-row', 1), 300, 800)
      setSize('[data-tree-split="right-column"]', 300, 800)
      setSize(child('right-column', 1), 300, terminalPx)
      setSize(zone('terminal-zone'), 300, terminalPx)
    }

    it('grows and shrinks its height, not the column width', () => {
      mountDefaultLayout()

      expect(resize(PANE_RESIZE_STEP_PX)).toBe(true)
      expect($paneStates.get().terminal?.heightOverride).toBe(260)
      expect($paneStates.get().terminal?.widthOverride).toBeUndefined()
      expect(root().weights).toEqual([3, 1])

      cleanup()
      $paneStates.set({})
      mountDefaultLayout()

      expect(resize(-PANE_RESIZE_STEP_PX)).toBe(true)
      expect($paneStates.get().terminal?.heightOverride).toBe(140)
    })

    it('stops growing at its height cap', () => {
      mountDefaultLayout(740)

      expect(resize(PANE_RESIZE_STEP_PX)).toBe(true)
      expect($paneStates.get().terminal?.heightOverride).toBe(760)
    })

    it('folds to its rail when a shrink reaches its header', () => {
      mountDefaultLayout(80)

      expect(resize(-PANE_RESIZE_STEP_PX)).toBe(true)
      expect(findZone('terminal-zone')).toMatchObject({ minimized: true })
      expect($paneStates.get().terminal?.heightOverride).toBeUndefined()
    })

    it('moves the seam instead once a pane above it is visible', () => {
      mountDefaultLayout()
      act(() => $hiddenTreePanes.set(new Set()))
      setSize(child('right-column', 0), 300, 600)
      setSize(zone('files-zone'), 300, 600)

      expect(resize(PANE_RESIZE_STEP_PX)).toBe(true)
      // Files declares no height, so it gives up the 60px as flex weight.
      expect($paneStates.get().terminal?.heightOverride).toBe(260)
      expect(findZone('right-column')).toMatchObject({ weights: [1.35, 1] })
    })
  })
})
