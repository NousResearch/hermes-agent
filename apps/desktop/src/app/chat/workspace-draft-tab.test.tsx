// @vitest-environment jsdom
// The real tab strip (PaneTab + TreeGroup), not just the closer registration:
// the MAIN tab is the one pane that cannot leave the tree. Its ✕ (and the
// middle-click / ⌘-click gesture) must exist ONLY while a real chat occupies
// main — a blank draft's "Untitled chat" tab has nothing to close, so a ✕
// there only re-clears the same draft and the tab never leaves: a dead control.
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { TreeGroup } from '@/components/pane-shell/tree/renderer/tree-group'
import { $dismissedPanes, $hiddenTreePanes, $layoutTree } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { bindWorkspaceCloser } from './close-tab'

let root: Root | null = null
let container: HTMLDivElement | null = null
let disposePane: (() => void) | null = null
let unbind: () => void = () => {}

function renderMainStrip() {
  const node = $layoutTree.get()!
  const zone = (node.type === 'split' ? node.children[0] : node) as never

  container = globalThis.document.createElement('div')
  globalThis.document.body.append(container)
  root = createRoot(container)
  act(() => {
    root!.render(
      <MemoryRouter>
        <TreeGroup node={zone} />
      </MemoryRouter>
    )
  })
}

const mainTab = () => globalThis.document.querySelector<HTMLElement>('[data-tree-tab="workspace"]')

/** Does the MAIN tab advertise a close button? */
const hasCloseButton = () => Boolean(mainTab()?.querySelector('[data-slot="pane-tab-close"]'))

beforeEach(() => {
  vi.stubGlobal('CSS', { escape: (value: string) => value })
  stubResizeObserver()
  stubMenuDomApis()
  window.localStorage.clear()

  $dismissedPanes.set(new Set())
  $hiddenTreePanes.set(new Set())
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)

  disposePane = registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'Untitled chat'
  })

  $layoutTree.set(
    split('row', [
      group(['workspace'], { active: 'workspace', id: 'grp-main', tabStrip: 'always' }),
      group(['spacer'], { id: 'grp-spacer' })
    ])
  )

  unbind = bindWorkspaceCloser()
})

afterEach(() => {
  unbind()
  unbind = () => {}

  if (root) {
    act(() => root!.unmount())
  }

  container?.remove()
  disposePane?.()
  root = null
  container = null
  disposePane = null

  $layoutTree.set(null)
  window.localStorage.clear()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('the MAIN tab ✕', () => {
  it('is absent while main is a blank draft', () => {
    renderMainStrip()

    expect(mainTab()).toBeTruthy()
    expect(hasCloseButton()).toBe(false)
  })

  it('appears once a stored session is selected and disappears when main empties', () => {
    renderMainStrip()
    expect(hasCloseButton()).toBe(false)

    act(() => $selectedStoredSessionId.set('stored-a'))
    expect(hasCloseButton()).toBe(true)

    act(() => $selectedStoredSessionId.set(null))
    expect(hasCloseButton()).toBe(false)
  })

  it('appears for a runtime-only active session', () => {
    renderMainStrip()
    expect(hasCloseButton()).toBe(false)

    act(() => $activeSessionId.set('runtime-a'))
    expect(hasCloseButton()).toBe(true)
  })
})
