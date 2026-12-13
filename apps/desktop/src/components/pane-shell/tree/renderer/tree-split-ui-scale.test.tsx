import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $developerToolPanelWidth,
  developerToolSizing,
  installDeveloperToolPanelWidth
} from '@/app/redesign/developer-tool-panel'
import { registry } from '@/contrib/registry'
import { $paneStates } from '@/store/panes'
import { $shellChoice } from '@/store/shell-variant'

import { group, split, type SplitNode } from '../model'
import { $hiddenTreePanes, $layoutTree } from '../store'

import { resolveCssPx } from './track-model'
import { TreeSplit } from './tree-split'

class TestResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

const disposers: (() => void)[] = []
const fold = vi.fn()

beforeAll(() => {
  vi.stubGlobal('ResizeObserver', TestResizeObserver)
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
  vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
    cb(0)

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => undefined)
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.setPointerCapture ??= () => undefined
  Element.prototype.releasePointerCapture ??= () => undefined
})

function setZoom(scale: number) {
  window.document.documentElement.style.setProperty('--browser-ui-scale', String(scale))
}

function clearZoom() {
  window.document.documentElement.style.removeProperty('--browser-ui-scale')
}

function rect(width: number, height = 600): DOMRect {
  return {
    bottom: height,
    height,
    left: 0,
    right: width,
    toJSON: () => ({}),
    top: 0,
    width,
    x: 0,
    y: 0
  } as DOMRect
}

function setBox(element: HTMLElement, width: number, height = 600, zoom?: number) {
  Object.defineProperty(element, 'getBoundingClientRect', { configurable: true, value: () => rect(width, height) })

  if (zoom !== undefined) {
    Object.defineProperty(element, 'currentCSSZoom', { configurable: true, value: zoom })
  }
}

beforeEach(() => {
  window.localStorage.clear()
  $hiddenTreePanes.set(new Set())
  $paneStates.set({})
  $shellChoice.set(true)
  $developerToolPanelWidth.set(null)
  fold.mockClear()
  clearZoom()
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  clearZoom()
  $layoutTree.set(null)
  $paneStates.set({})
  $shellChoice.set(null)
  $developerToolPanelWidth.set(null)
  disposers.splice(0).forEach(dispose => dispose())
})

function registerPortalRowPanes() {
  disposers.push(
    registry.register({
      area: 'panes',
      data: { placement: 'main', minWidth: '200px' },
      id: 'workspace',
      render: () => null,
      title: 'Chat'
    }),
    registry.register({
      area: 'panes',
      data: {
        placement: 'right',
        ...developerToolSizing('280px')
      },
      id: 'portal-overview',
      render: () => null,
      title: 'Overview'
    }),
    registry.register({
      area: 'panes',
      data: {
        dragCollapseBelow: '190px',
        maxWidth: '360px',
        minWidth: '260px',
        onDragCollapse: fold,
        placement: 'left',
        width: '300px'
      },
      id: 'sessions',
      render: () => null,
      title: 'Sessions'
    })
  )
}

function mountChatAndOverview(scale: number) {
  setZoom(scale)
  const tree = split(
    'row',
    [group(['workspace'], { id: 'grp-main' }), group(['portal-overview'], { id: 'grp-overview' })],
    [3, 1],
    'spl-root'
  )

  $layoutTree.set(tree)

  const { container: host } = render(
    <MemoryRouter>
      <TreeSplit node={tree} root rootRow />
    </MemoryRouter>
  )

  const container = host.querySelector<HTMLElement>('[data-tree-split="spl-root"]')!
  const [workspace, overview] = [...container.children] as HTMLElement[]
  const overviewGroup = host.querySelector<HTMLElement>('[data-tree-group="grp-overview"]')!

  // Layout widths: container = 1000px, workspace = 620px, overview = 380px.
  setBox(container, 1000 * scale, 600 * scale, scale)
  setBox(workspace, 620 * scale, 600 * scale, scale)
  setBox(overview, 380 * scale, 600 * scale, scale)
  setBox(overviewGroup, 380 * scale, 600 * scale, scale)

  return { container, overview, sash: overview.querySelector('[role="separator"]')!, workspace }
}

describe('TreeSplit under Webapp CSS zoom (UI scale != 100%)', () => {
  it('converts resolveCssPx probe measurements from screen px to layout CSS px', () => {
    setZoom(1.25)
    const container = window.document.createElement('div')
    window.document.body.appendChild(container)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const cssWidth = Number.parseFloat(this.style.width) || 0

      return rect(cssWidth * 1.25)
    })

    try {
      expect(resolveCssPx(container, '208px', true)).toBe(208)
    } finally {
      container.remove()
    }
  })

  it('tracks pointer drags in layout CSS px at 125% zoom without double-scaling on preview or release', () => {
    registerPortalRowPanes()
    const { overview, sash, workspace } = mountChatAndOverview(1.25)

    // Drag left by -100 screen px = -80 CSS px -> overview grows from 380 to 460, workspace shrinks to 540.
    fireEvent.pointerDown(sash, { button: 0, clientX: 775, pointerId: 1, pointerType: 'mouse' })
    fireEvent.pointerMove(window, { clientX: 675, pointerId: 1, pointerType: 'mouse' })

    expect(overview.style.flexBasis).toBe('460px')
    expect(workspace.style.flex).toBe('0 1 540px')

    fireEvent.pointerUp(window, { clientX: 675, pointerId: 1, pointerType: 'mouse' })

    expect($paneStates.get()['portal-overview']?.widthOverride).toBe(460)
  })

  it('shrinks cleanly in the dragged direction at 125% zoom instead of snapping wider', () => {
    registerPortalRowPanes()
    const { overview, sash, workspace } = mountChatAndOverview(1.25)

    // Drag right by +50 screen px = +40 CSS px -> overview shrinks from 380 to 340, workspace grows to 660.
    fireEvent.pointerDown(sash, { button: 0, clientX: 775, pointerId: 1, pointerType: 'mouse' })
    fireEvent.pointerMove(window, { clientX: 825, pointerId: 1, pointerType: 'mouse' })

    expect(overview.style.flexBasis).toBe('340px')
    expect(workspace.style.flex).toBe('0 1 660px')

    fireEvent.pointerUp(window, { clientX: 825, pointerId: 1, pointerType: 'mouse' })

    expect($paneStates.get()['portal-overview']?.widthOverride).toBe(340)
  })

  it('keeps total row width aligned at 80% zoom without opening a dead gap during drag', () => {
    registerPortalRowPanes()
    const { overview, sash, workspace } = mountChatAndOverview(0.8)

    // Drag left by -80 screen px = -100 CSS px -> overview 480, workspace 520 (sum = 1000 layout px).
    fireEvent.pointerDown(sash, { button: 0, clientX: 496, pointerId: 1, pointerType: 'mouse' })
    fireEvent.pointerMove(window, { clientX: 416, pointerId: 1, pointerType: 'mouse' })

    expect(overview.style.flexBasis).toBe('480px')
    expect(workspace.style.flex).toBe('0 1 520px')

    fireEvent.pointerUp(window, { clientX: 416, pointerId: 1, pointerType: 'mouse' })

    expect($paneStates.get()['portal-overview']?.widthOverride).toBe(480)
  })

  it('steps keyboard splitter resize in layout CSS px at 125% zoom', () => {
    registerPortalRowPanes()
    const { sash } = mountChatAndOverview(1.25)

    fireEvent.keyDown(sash, { key: 'ArrowRight' })

    // Shrinking a 380px right panel by one 16px step lands on 364px, not 459px.
    expect($paneStates.get()['portal-overview']?.widthOverride).toBe(364)
  })

  it('scales vertical column sash drags by UI zoom', () => {
    setZoom(1.25)
    disposers.push(
      registry.register({
        area: 'panes',
        data: { placement: 'main' },
        id: 'workspace',
        render: () => null,
        title: 'Chat'
      }),
      registry.register({
        area: 'panes',
        data: { height: '200px', minHeight: '100px', placement: 'bottom' },
        id: 'terminal',
        render: () => null,
        title: 'Terminal'
      })
    )

    const tree = split(
      'column',
      [group(['workspace'], { id: 'grp-main' }), group(['terminal'], { id: 'grp-term' })],
      [3, 1],
      'spl-col'
    )

    $layoutTree.set(tree)

    const { container: host } = render(
      <MemoryRouter>
        <TreeSplit node={tree} root />
      </MemoryRouter>
    )

    const container = host.querySelector<HTMLElement>('[data-tree-split="spl-col"]')!
    const [workspace, terminal] = [...container.children] as HTMLElement[]
    const termGroup = host.querySelector<HTMLElement>('[data-tree-group="grp-term"]')!

    // Layout heights: container = 800px, workspace = 600px, terminal = 200px.
    setBox(container, 1000 * 1.25, 800 * 1.25, 1.25)
    setBox(workspace, 1000 * 1.25, 600 * 1.25, 1.25)
    setBox(terminal, 1000 * 1.25, 200 * 1.25, 1.25)
    setBox(termGroup, 1000 * 1.25, 200 * 1.25, 1.25)

    const sash = terminal.querySelector('[role="separator"]')!
    // Drag up by -50 screen px = -40 CSS px -> terminal grows from 200 to 240.
    fireEvent.pointerDown(sash, { button: 0, clientY: 750, pointerId: 1, pointerType: 'mouse' })
    fireEvent.pointerMove(window, { clientY: 700, pointerId: 1, pointerType: 'mouse' })

    expect(terminal.style.flexBasis).toBe('240px')
    expect(workspace.style.flex).toBe('0 1 560px')

    fireEvent.pointerUp(window, { clientY: 700, pointerId: 1, pointerType: 'mouse' })

    expect($paneStates.get().terminal?.heightOverride).toBe(240)
  })

  it('folds the chat sidebar at its layout CSS fold threshold and fills the full layout width at 125% zoom', () => {
    registerPortalRowPanes()
    setZoom(1.25)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const cssWidth = Number.parseFloat(this.style.width) || 0

      return rect(cssWidth * 1.25)
    })

    const tree = split(
      'row',
      [group(['sessions'], { id: 'grp-sessions' }), group(['workspace'], { id: 'grp-main' })],
      [1, 3],
      'spl-root'
    )

    $layoutTree.set(tree)

    const { container: host } = render(
      <MemoryRouter>
        <TreeSplit node={tree} root rootRow />
      </MemoryRouter>
    )

    const container = host.querySelector<HTMLElement>('[data-tree-split="spl-root"]')!
    const [sidebar, workspace] = [...container.children] as HTMLElement[]
    const sessionsGroup = host.querySelector<HTMLElement>('[data-tree-group="grp-sessions"]')!

    setBox(container, 1000 * 1.25, 600 * 1.25, 1.25)
    setBox(sidebar, 300 * 1.25, 600 * 1.25, 1.25)
    setBox(workspace, 700 * 1.25, 600 * 1.25, 1.25)
    setBox(sessionsGroup, 300 * 1.25, 600 * 1.25, 1.25)

    const sash = workspace.querySelector('[role="separator"]')!

    // Drag left by -145 screen px = -116 CSS px -> 300 - 116 = 184px (< 190px fold threshold).
    fireEvent.pointerDown(sash, { button: 0, clientX: 375, pointerId: 1, pointerType: 'mouse' })
    fireEvent.pointerMove(window, { clientX: 230, pointerId: 1, pointerType: 'mouse' })

    expect(sidebar.style.flexBasis).toBe('0px')
    expect(workspace.style.flex).toBe('0 1 1000px')

    fireEvent.pointerUp(window, { clientX: 230, pointerId: 1, pointerType: 'mouse' })
    expect(fold).toHaveBeenCalledOnce()
  })

  it('resets the shared Portal tool-panel width on sash double-click', () => {
    registerPortalRowPanes()
    const root = window.document.createElement('div')
    const stop = installDeveloperToolPanelWidth(root)

    try {
      const { sash } = mountChatAndOverview(1.25)

      fireEvent.pointerDown(sash, { button: 0, clientX: 775, pointerId: 1, pointerType: 'mouse' })
      fireEvent.pointerMove(window, { clientX: 675, pointerId: 1, pointerType: 'mouse' })
      fireEvent.pointerUp(window, { clientX: 675, pointerId: 1, pointerType: 'mouse' })

      expect($developerToolPanelWidth.get()).toBe(460)
      expect(root.style.getPropertyValue('--developer-tool-panel-width')).toBe('460px')

      act(() => {
        fireEvent.doubleClick(sash)
      })

      expect($developerToolPanelWidth.get()).toBeNull()
      expect(root.style.getPropertyValue('--developer-tool-panel-width')).toBe('')
    } finally {
      stop()
    }
  })

  it('computes mixed flex-zone reset weights in layout CSS px at 125% zoom', () => {
    setZoom(1.25)
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const cssWidth = Number.parseFloat(this.style.width) || 0

      return rect(cssWidth * 1.25)
    })
    disposers.push(
      registry.register({
        area: 'panes',
        data: { placement: 'main' },
        id: 'workspace',
        render: () => null,
        title: 'Chat'
      }),
      registry.register({
        area: 'panes',
        data: { placement: 'left', width: '250px' },
        id: 'files',
        render: () => null,
        title: 'Files'
      }),
      registry.register({ area: 'panes', data: { placement: 'main' }, id: 'notes', render: () => null, title: 'Notes' })
    )

    // Mixed flex group (main + width-declaring sidebar) beside a flex workspace.
    const tree = split(
      'row',
      [group(['notes', 'files'], { id: 'grp-mixed' }), group(['workspace'], { id: 'grp-main' })],
      [1, 1],
      'spl-mixed'
    )

    $layoutTree.set(tree)

    const { container: host } = render(
      <MemoryRouter>
        <TreeSplit node={tree} root rootRow />
      </MemoryRouter>
    )

    const container = host.querySelector<HTMLElement>('[data-tree-split="spl-mixed"]')!
    const [, workspace] = [...container.children] as HTMLElement[]
    setBox(container, 1000 * 1.25, 600 * 1.25, 1.25)

    const sash = workspace.querySelector('[role="separator"]')!
    fireEvent.doubleClick(sash)

    const next = $layoutTree.get() as SplitNode
    // 250px out of 1000px total => ratio 250 / 750 = 1/3 against weight 1.
    expect(next.weights[0] / (next.weights[0] + next.weights[1])).toBeCloseTo(0.25, 4)
  })
})
