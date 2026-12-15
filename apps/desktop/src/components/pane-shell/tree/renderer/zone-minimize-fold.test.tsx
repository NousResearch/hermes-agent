import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { group, type GroupNode, split } from '../model'
import { $hiddenTreePanes, $layoutTree } from '../store'

import { TreeGroup } from './tree-group'

/**
 * The zone menu's Minimize and a full divider drag end in ONE state. A zone that folds on a deep
 * drag (the redesign's chat sidebar) is hidden whole by both, through the sidebar's own toggle;
 * Minimize used to leave a 28px rail there instead. Zones the drag cannot fold keep their rail.
 */

const disposers: (() => void)[] = []
const fold = vi.fn()

beforeEach(() => {
  window.localStorage.clear()
  $hiddenTreePanes.set(new Set())
  fold.mockClear()
  stubResizeObserver()
  stubMenuDomApis()
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
  // jsdom has no layout: an authored length measures as its own px value (resolveCssPx's probe).
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    const width = Number.parseFloat(this.style.width) || 0

    return { bottom: 0, height: 0, left: 0, right: width, top: 0, width, x: 0, y: 0, toJSON: () => ({}) }
  })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  $layoutTree.set(null)
  disposers.splice(0).forEach(dispose => dispose())
})

function registerPane(id: string, data: Record<string, unknown>) {
  disposers.push(registry.register({ area: 'panes', data, id, render: () => <div>{id} body</div>, title: id }))
}

function LiveSideZone() {
  useStore($layoutTree)
  const root = $layoutTree.get()!
  const zone = (root.type === 'split' ? root.children[0] : root) as GroupNode

  return <TreeGroup node={zone} parentAxis="row" />
}

function minimizeFromZoneMenu(zoneId: string) {
  render(
    <MemoryRouter>
      <LiveSideZone />
    </MemoryRouter>
  )
  fireEvent.contextMenu(globalThis.document.querySelector(`[data-zone-body="${zoneId}"] .relative.min-h-0`)!, {
    button: 2
  })
  act(() => {
    fireEvent.click(screen.getByRole('menuitem', { name: 'Minimize' }))
  })
}

const sideZone = () => ($layoutTree.get() as ReturnType<typeof split>).children[0] as GroupNode

describe('zone menu Minimize', () => {
  it('folds a zone the divider drag folds, through its own toggle, leaving no rail', () => {
    registerPane('sessions', { dragCollapseBelow: '190px', onDragCollapse: fold, placement: 'left', width: '300px' })
    registerPane('workspace', { placement: 'main', uncloseable: true })
    $layoutTree.set(split('row', [group(['sessions'], { id: 'side' }), group(['workspace'], { id: 'main' })]))

    minimizeFromZoneMenu('side')

    expect(fold).toHaveBeenCalledTimes(1)
    expect(sideZone().minimized).toBeFalsy()
  })

  it('keeps the restore rail for a zone the divider drag cannot fold', () => {
    // Same pane, no fold length (the classic shell): the drag stops at the minimum, so Minimize
    // has no fold to match and collapses to the rail as before.
    registerPane('sessions', { dragCollapseBelow: '0px', onDragCollapse: fold, placement: 'left', width: '300px' })
    registerPane('workspace', { placement: 'main', uncloseable: true })
    $layoutTree.set(split('row', [group(['sessions'], { id: 'side' }), group(['workspace'], { id: 'main' })]))

    minimizeFromZoneMenu('side')

    expect(fold).not.toHaveBeenCalled()
    expect(sideZone().minimized).toBe(true)
  })
})
