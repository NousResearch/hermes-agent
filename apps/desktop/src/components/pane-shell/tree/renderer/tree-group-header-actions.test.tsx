// The zone header's secondary affordances: double-click on the header's EMPTY
// area collapses the zone (where that is safe — native drag regions never
// deliver the double-click, so window maximize/drag is untouched), interactive
// children are skipped, and a page-header zone serves the same right-click
// zone menu the strip and the body already do — at the cursor.
import { fireEvent, screen } from '@testing-library/react'
import { act, type ReactNode } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import type { GroupNode } from '../model'
import { $layoutTree } from '../store'

import { TreeGroup } from './tree-group'

let root: null | Root = null
let container: HTMLDivElement | null = null
let disposePane: (() => void) | null = null

function render(ui: ReactNode) {
  if (!container) {
    container = globalThis.document.createElement('div')
    globalThis.document.body.append(container)
    root = createRoot(container)
  }

  act(() => {
    root!.render(<MemoryRouter>{ui}</MemoryRouter>)
  })
}

function toolGroup(): GroupNode {
  return {
    active: 'files',
    id: 'grp-files',
    minimized: false,
    panes: ['files'],
    tabStrip: 'always',
    type: 'group'
  }
}

afterEach(() => {
  if (root) {
    act(() => {
      root!.unmount()
    })
  }

  container?.remove()
  disposePane?.()
  root = null
  container = null
  disposePane = null
  $layoutTree.set(null)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('TreeGroup header affordances', () => {
  it('collapses the zone on a double-click of the header\u2019s empty area', () => {
    disposePane = registry.register({
      area: 'panes',
      data: { placement: 'right' },
      id: 'files',
      render: () => <div>Files</div>,
      title: 'Files'
    })
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    stubResizeObserver()

    const node = toolGroup()
    $layoutTree.set(node)
    render(<TreeGroup node={node} parentAxis="row" />)

    const header = globalThis.document.querySelector<HTMLElement>('[data-tree-group="grp-files"] [data-panel-header]')!
    expect(header).not.toBeNull()

    // The empty strip chrome (not a tab, not a button).
    const strip = header.querySelector('[data-zone-tabstrip="grp-files"]')!
    fireEvent.doubleClick(strip)

    expect($layoutTree.get()?.type === 'group' && ($layoutTree.get() as GroupNode).minimized).toBe(true)
  })

  it('leaves a double-click on a tab or button to the child, and never collapses an unminimizable zone', () => {
    disposePane = registry.registerMany([
      { area: 'panes', data: { placement: 'right' }, id: 'files', render: () => <div>Files</div>, title: 'Files' },
      {
        area: 'panes',
        data: { placement: 'main', uncloseable: true },
        id: 'workspace',
        render: () => <div>Chat</div>,
        title: 'Chat'
      }
    ])
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    stubResizeObserver()

    const files = toolGroup()
    $layoutTree.set(files)
    render(<TreeGroup node={files} parentAxis="row" />)

    const tab = globalThis.document.querySelector<HTMLElement>('[data-tree-group="grp-files"] [data-tree-tab="files"]')!
    fireEvent.doubleClick(tab)
    expect(($layoutTree.get() as GroupNode).minimized).toBeFalsy()

    // The zone hosting the uncloseable workspace never minimizes.
    const main: GroupNode = {
      active: 'workspace',
      id: 'grp-main',
      minimized: false,
      panes: ['workspace'],
      tabStrip: 'always',
      type: 'group'
    }
    $layoutTree.set(main)
    render(<TreeGroup node={main} parentAxis="row" />)

    const header = globalThis.document.querySelector<HTMLElement>('[data-tree-group="grp-main"] [data-panel-header]')!
    fireEvent.doubleClick(header)
    expect(($layoutTree.get() as GroupNode).minimized).toBeFalsy()
  })

  it('serves the same zone menu from a page header\u2019s right-click', () => {
    disposePane = registry.register({
      area: 'panes',
      data: { headerContent: () => <span>Project header</span>, placement: 'right' },
      id: 'files',
      render: () => <div>Files</div>,
      title: 'Files'
    })
    vi.stubGlobal('CSS', { escape: (value: string) => value })
    stubResizeObserver()
    stubMenuDomApis()

    const node = toolGroup()
    render(<TreeGroup node={node} parentAxis="row" />)

    const pageHeader = globalThis.document.querySelector<HTMLElement>(
      '[data-tree-group="grp-files"] [data-panel-page-header]'
    )!
    expect(pageHeader).not.toBeNull()

    fireEvent.contextMenu(pageHeader, { button: 2 })

    // The zone menu's own verbs (reload/minimize), same as the strip's right-click.
    expect(screen.getAllByRole('menuitem').length).toBeGreaterThan(0)
  })
})
