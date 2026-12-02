import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'

import { group, type GroupNode, split, type SplitNode } from '../model'
import { $dismissedPanes, $hiddenTreePanes, $layoutTree } from '../store'

import { TreeGroup } from './tree-group'
import { TreeSplit } from './tree-split'

/**
 * The chat zone (the uncloseable `placement: 'main'` workspace) may fold to its
 * restore rail while another zone is on screen — "give the page the whole
 * window, park the chat in a rail" — and must never fold when it is alone
 * (that strands the app behind a strip). Two halves of one rule:
 *   1. chevron present + folds when a sibling is showing;
 *   2. no chevron, no fold, when the workspace is the only zone.
 */

class TestResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

beforeAll(() => {
  vi.stubGlobal('ResizeObserver', TestResizeObserver)
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.setPointerCapture ??= () => undefined
  Element.prototype.releasePointerCapture ??= () => undefined
  HTMLElement.prototype.scrollIntoView ??= () => undefined
})

const disposers: (() => void)[] = []

beforeEach(() => {
  window.localStorage.clear()
  $dismissedPanes.set(new Set())
  $hiddenTreePanes.set(new Set())
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
})

function registerPane(id: string, data: Record<string, unknown>, title = id) {
  disposers.push(registry.register({ area: 'panes', data, id, render: () => null, title }))
}

function LiveTree() {
  useStore($layoutTree)

  const node = $layoutTree.get()!

  // The REAL split renderer, so the sibling flag under test is the one the app
  // computes — not one the harness hands over.
  return node.type === 'split' ? <TreeSplit node={node as SplitNode} root /> : null
}

const zoneAt = (index: number) => {
  const node = $layoutTree.get()!

  return (node.type === 'split' ? node.children[index] : node) as GroupNode
}

const collapseButton = (groupId: string) =>
  globalThis.document.querySelector(`[data-zone-collapse="${groupId}"]`) as HTMLElement | null

const railRestore = () => globalThis.document.querySelector('[data-rail-restore]') as HTMLElement | null
const iconOf = (el: Element | null) => el?.querySelector('i')?.className ?? ''

describe('the chat zone collapses beside another zone', () => {
  beforeEach(() => {
    registerPane('workspace', { placement: 'main', uncloseable: true }, 'Chat')
    registerPane('hermes-bots:routines', { placement: 'main', width: '250px' }, 'Cronjobs')
    $layoutTree.set(
      split('row', [
        group(['workspace'], { active: 'workspace', id: 'g-main' }),
        group(['hermes-bots:routines'], { active: 'hermes-bots:routines', id: 'g-routines' })
      ])
    )
  })

  it('gives the left-half chat a chevron pointing left, where it will go', () => {
    render(<LiveTree />)

    expect(collapseButton('g-main')).toBeTruthy()
    expect(iconOf(collapseButton('g-main'))).toContain('codicon-chevron-left')
  })

  it('folds the chat to its rail when the chevron is clicked', () => {
    render(<LiveTree />)

    fireEvent.click(collapseButton('g-main')!)

    expect(zoneAt(0).minimized).toBe(true)
  })

  it('a folded chat leaves a rail whose chevron points the way out', () => {
    $layoutTree.set(
      split('row', [
        group(['workspace'], { active: 'workspace', id: 'g-main', minimized: true }),
        group(['hermes-bots:routines'], { active: 'hermes-bots:routines', id: 'g-routines' })
      ])
    )
    render(<LiveTree />)

    expect(iconOf(railRestore())).toContain('codicon-chevron-right')

    fireEvent.click(railRestore()!)

    expect(zoneAt(0).minimized).toBe(false)
  })

  it('mirrors the arrows when the chat sits in the right half', () => {
    $layoutTree.set(
      split('row', [
        group(['hermes-bots:routines'], { active: 'hermes-bots:routines', id: 'g-routines' }),
        group(['workspace'], { active: 'workspace', id: 'g-main' })
      ])
    )
    render(<LiveTree />)

    expect(iconOf(collapseButton('g-main'))).toContain('codicon-chevron-right')
  })
})

describe('a lone chat zone never folds', () => {
  beforeEach(() => {
    registerPane('workspace', { placement: 'main', uncloseable: true }, 'Chat')
    $layoutTree.set(group(['workspace'], { active: 'workspace', id: 'g-main' }))
  })

  it('offers no chevron, so the app cannot be stranded behind a strip', () => {
    const node = $layoutTree.get() as GroupNode

    render(<TreeGroup node={node} parentAxis="row" />)

    expect(zoneAt(0).minimized).toBeFalsy()
    expect(collapseButton('g-main')).toBeNull()
  })
})

describe('a chat stacked with a tool pane keeps the old handoff', () => {
  beforeEach(() => {
    registerPane('workspace', { placement: 'main', uncloseable: true }, 'Chat')
    registerPane('hermes-bots:routines', { placement: 'main', width: '250px' }, 'Cronjobs')
    registerPane('hermes-bots:logs', { placement: 'main', width: '250px' }, 'Logs')
    $layoutTree.set(
      split('row', [
        group(['workspace', 'hermes-bots:routines'], { active: 'hermes-bots:routines', id: 'g-main' }),
        group(['hermes-bots:logs'], { active: 'hermes-bots:logs', id: 'g-side' })
      ])
    )
  })

  it('still lets the shared zone fold as a unit', () => {
    render(<LiveTree />)

    act(() => {
      fireEvent.click(collapseButton('g-main')!)
    })

    expect(zoneAt(0).minimized).toBe(true)
  })
})
