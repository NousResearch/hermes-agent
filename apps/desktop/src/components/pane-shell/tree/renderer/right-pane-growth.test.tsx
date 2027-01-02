import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DEFAULT_TREE } from '@/app/contrib/layout-presets'
import { $layoutEditMode } from '@/components/pane-shell/edit-mode'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { $expandWindowForRightSidebar, setExpandWindowForRightSidebar } from '@/store/expand-window-for-right-sidebar'
import { setInterfaceMode } from '@/store/interface-mode'
import { $paneStates, setPaneWidthOverride } from '@/store/panes'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { group, type LayoutNode, split } from '../model'
import {
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  activateTreePane,
  setTreeGroupMinimized,
  setTreePaneHidden,
  setTreeSideCollapsed
} from '../store'

import { LayoutTreeRoot } from '.'

const setRightPaneWidth = vi.fn<(width: null | number) => Promise<boolean>>().mockResolvedValue(true)
let disposers: (() => void)[] = []

const defaultExpansion = $expandWindowForRightSidebar.get()
const requested = () => setRightPaneWidth.mock.lastCall?.[0]

function pane(id: string, data: Record<string, unknown>) {
  disposers.push(registry.register({ area: 'panes', data, id, render: () => <p>{id}</p>, title: id }))
}

const ROW = split(
  'row',
  [
    group(['sessions'], { id: 'left' }),
    group(['workspace'], { id: 'main' }),
    group(['files', 'review'], { id: 'right' })
  ],
  [1, 3, 1],
  'root'
)

async function change(apply: () => void) {
  await act(async () => apply())
}

async function mount(tree: LayoutNode = ROW) {
  $layoutTree.set(tree)
  await act(async () => {
    render(
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <LayoutTreeRoot />
        </I18nProvider>
      </MemoryRouter>
    )
  })
}

function measureAtCommittedFlexBasis(this: HTMLElement) {
  const width = Number.parseFloat(this.style.flexBasis) || 0

  return { bottom: 600, height: 600, left: 0, right: width, toJSON: () => ({}), top: 0, width, x: 0, y: 0 }
}

function resizeTo(width: number) {
  vi.stubGlobal('innerWidth', width)
  window.dispatchEvent(new Event('resize'))
}

beforeEach(() => {
  vi.stubGlobal('innerWidth', 1300)
  stubResizeObserver()
  stubMenuDomApis()
  window.localStorage.clear()
  setRightPaneWidth.mockClear()
  setExpandWindowForRightSidebar(true)
  vi.stubGlobal('hermesDesktop', { windowControls: { custom: true, setRightPaneWidth } })
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(measureAtCommittedFlexBasis)

  setInterfaceMode('advanced')
  $paneStates.set({})
  $dismissedPanes.set(new Set())
  $collapsedTreeSides.set(new Set())
  $hiddenTreePanes.set(new Set(['files', 'review']))
  $narrowViewport.set(false)
  disposers = []
  pane('sessions', { collapsible: true, placement: 'left', width: '300px' })
  pane('workspace', { placement: 'main', uncloseable: true })
  pane('files', { collapsible: true, placement: 'right', width: '380px' })
  pane('review', { collapsible: true, placement: 'right', width: '380px' })
})

afterEach(async () => {
  cleanup()
  await Promise.resolve()
  disposers.forEach(dispose => dispose())
  $layoutEditMode.set(false)
  setExpandWindowForRightSidebar(defaultExpansion)
  $layoutTree.set(null)
  $hiddenTreePanes.set(new Set())
  $collapsedTreeSides.set(new Set())
  $paneStates.set({})
  $narrowViewport.set(false)
  $shellChoice.set(null)
  delete window.document.documentElement.dataset.hermesDesktopHost
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe.each([
  ['Portal', true],
  ['classic', false]
])('right pane window growth in %s', (_name, portal) => {
  beforeEach(() => $shellChoice.set(portal))

  it('uses the existing window by default without marking, reserving or resizing', async () => {
    expect(defaultExpansion).toBe(false)
    setExpandWindowForRightSidebar(defaultExpansion)
    await mount()
    await change(() => setTreePaneHidden('files', false))
    const layout = window.document.querySelector<HTMLElement>('[data-slot="layout-tree"]')!
    expect(layout.querySelector('[data-window-right-pane]')).toBeNull()
    expect(layout.style.marginRight).toBe('')
    await change(() => setTreePaneHidden('files', true))
    await change(cleanup)
    expect(setRightPaneWidth).not.toHaveBeenCalled()
  })

  it('applies the preference to an open pane and gives back its width even during layout editing', async () => {
    setExpandWindowForRightSidebar(false)
    $hiddenTreePanes.set(new Set())
    await mount()
    expect(setRightPaneWidth).not.toHaveBeenCalled()
    await change(() => setExpandWindowForRightSidebar(true))
    expect(requested()).toBe(380)
    const layout = window.document.querySelector<HTMLElement>('[data-slot="layout-tree"]')!
    expect(layout.style.marginRight).not.toBe('')
    await change(() => $layoutEditMode.set(true))
    await change(() => setExpandWindowForRightSidebar(false))
    expect(requested()).toBe(0)
    expect(layout.style.marginRight).toBe('')
    expect(layout.querySelector('[data-window-right-pane]')).toBeNull()
    await change(() => $layoutEditMode.set(false))
    await change(() => setTreeSideCollapsed('right', true))
    await change(() => setTreeSideCollapsed('right', false))
    expect(setRightPaneWidth.mock.calls).toEqual([[380], [0]])
    await change(() => setExpandWindowForRightSidebar(true))
    expect(requested()).toBe(380)
  })

  it('follows the preference in another window without echoing removals or stale events', async () => {
    const key = 'hermes.desktop.expandWindowForRightSidebar.v1'
    const signal = (newValue: null | string) => window.dispatchEvent(new StorageEvent('storage', { key, newValue }))
    $hiddenTreePanes.set(new Set())
    await mount()
    expect(requested()).toBe(380)
    window.localStorage.setItem(key, 'false')
    await change(() => {
      signal('false')
    })
    expect(requested()).toBe(0)
    window.localStorage.setItem(key, 'true')
    await change(() => {
      signal('false')
    })
    expect(requested()).toBe(380)
    window.localStorage.removeItem(key)
    await change(() => {
      signal(null)
    })
    expect(requested()).toBe(0)
    expect(window.localStorage.getItem(key)).toBeNull()
  })

  it('asks for the pane width on open and gives it back on close, every time', async () => {
    await mount()

    for (let round = 0; round < 3; round += 1) {
      await change(() => setTreePaneHidden('files', false))
      expect(requested()).toBe(380)
      await change(() => setTreePaneHidden('files', true))
      expect(requested()).toBe(0)
    }
  })

  it('reserves space until the native resize on both open and close', async () => {
    await mount()
    const layout = window.document.querySelector<HTMLElement>('[data-slot="layout-tree"]')!

    await change(() => setTreePaneHidden('files', false))
    expect(layout.style.marginRight).toBe('calc(100vw - 1680px)')
    resizeTo(1680)
    expect(layout.style.marginRight).toBe('')
    await change(() => setTreePaneHidden('files', true))
    expect(layout.style.marginRight).toBe('calc(100vw - 1300px)')
    resizeTo(1300)
    expect(layout.style.marginRight).toBe('')
  })

  it('retains fractional CSS widths at non-default zoom', async () => {
    vi.stubGlobal('visualViewport', { width: 1300.25 })
    await mount()
    await change(() => setTreePaneHidden('files', false))
    const layout = window.document.querySelector<HTMLElement>('[data-slot="layout-tree"]')!
    expect(layout.style.marginRight).toBe('calc(100vw - 1680.25px)')
  })

  it('clears the reservation if the window manager coalesces the resizes', async () => {
    await mount()
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    try {
      await change(() => setTreePaneHidden('files', false))
      const layout = window.document.querySelector<HTMLElement>('[data-slot="layout-tree"]')!
      expect(layout.style.marginRight).not.toBe('')
      await change(() => {
        vi.advanceTimersByTime(500)
      })
      expect(layout.style.marginRight).toBe('')
    } finally {
      vi.useRealTimers()
    }
  })

  it('falls back to normal layout when the host cannot grow', async () => {
    await mount()
    setRightPaneWidth.mockResolvedValueOnce(false)
    await change(() => setTreePaneHidden('files', false))
    const layout = window.document.querySelector<HTMLElement>('[data-slot="layout-tree"]')!
    expect(layout.style.marginRight).toBe('')
  })

  it('clears temporary spacing if the bridge rejects, including on teardown', async () => {
    await mount()
    const layout = window.document.querySelector<HTMLElement>('[data-slot="layout-tree"]')!
    setRightPaneWidth.mockRejectedValueOnce(new Error('Host closing'))
    await change(() => setTreePaneHidden('files', false))
    expect(layout.style.marginRight).toBe('')
    await change(() => setTreePaneHidden('files', true))
    expect(layout.style.marginRight).not.toBe('')
    await change(cleanup)
    expect(layout.style.marginRight).toBe('')
  })

  it('keeps the chat at its original width when a close overtakes the opening resize', async () => {
    await mount()
    const layout = window.document.querySelector<HTMLElement>('[data-slot="layout-tree"]')!
    await change(() => setTreePaneHidden('files', false))
    await change(() => setTreePaneHidden('files', true))
    resizeTo(1680)
    expect(layout.style.marginRight).toBe('calc(100vw - 1300px)')
    resizeTo(1300)
    expect(layout.style.marginRight).toBe('')
  })

  it('does not let a late reply clear spacing from a newer toggle', async () => {
    await mount()
    const layout = window.document.querySelector<HTMLElement>('[data-slot="layout-tree"]')!
    const pending = Promise.withResolvers<boolean>()
    setRightPaneWidth.mockReturnValueOnce(pending.promise)
    await change(() => setTreePaneHidden('files', false))
    await change(() => setTreePaneHidden('files', true))
    await change(() => pending.resolve(false))
    expect(layout.style.marginRight).toBe('calc(100vw - 1300px)')
    resizeTo(1300)
    expect(layout.style.marginRight).toBe('')
  })

  it('follows the side toggle, which folds the column without hiding a pane', async () => {
    $hiddenTreePanes.set(new Set())
    await mount()
    expect(requested()).toBe(380)

    await change(() => setTreeSideCollapsed('right', true))
    expect(requested()).toBe(0)
    await change(() => setTreeSideCollapsed('right', false))
    expect(requested()).toBe(380)
  })

  it('stays put when tabs switch or another tab joins the open pane', async () => {
    await mount()
    await change(() => setTreePaneHidden('files', false))
    setRightPaneWidth.mockClear()

    await change(() => setTreePaneHidden('review', false))
    await change(() => activateTreePane('right', 'review'))
    await change(() => activateTreePane('right', 'files'))
    expect(setRightPaneWidth).not.toHaveBeenCalled()
  })

  it('does not follow a committed sash resize, and reopens at the width the user left', async () => {
    await mount()
    await change(() => setTreePaneHidden('files', false))
    setRightPaneWidth.mockClear()

    await change(() => setPaneWidthOverride('files', 500))
    await change(() => $layoutEditMode.set(true))
    await change(() => $layoutEditMode.set(false))
    expect(setRightPaneWidth).not.toHaveBeenCalled()

    await change(() => setTreePaneHidden('files', true))
    expect(requested()).toBe(0)
    await change(() => setTreePaneHidden('files', false))
    expect(requested()).toBe(500)
  })

  it('ignores the pointer frames of a sash drag', async () => {
    await mount()
    await change(() => setTreePaneHidden('files', false))
    setRightPaneWidth.mockClear()

    const track = window.document.querySelector('[data-tree-group="right"]')!.parentElement!
    const sash = track.querySelector('[role="separator"]')!
    fireEvent.pointerDown(sash, { button: 0, clientX: 900, pointerId: 1 })
    fireEvent.pointerMove(window, { clientX: 850, pointerId: 1 })
    fireEvent.pointerMove(window, { clientX: 800, pointerId: 1 })
    await change(() => undefined)
    expect(setRightPaneWidth).not.toHaveBeenCalled()
    fireEvent.pointerUp(window, { clientX: 900, pointerId: 1 })
  })

  it('gives the width back when the pane folds to its strip', async () => {
    await mount()
    await change(() => setTreePaneHidden('files', false))
    await change(() => setTreeGroupMinimized('right', true))
    expect(requested()).toBeLessThan(30)
    await change(() => setTreeGroupMinimized('right', false))
    expect(requested()).toBe(380)
  })

  it('leaves the window alone for the left sidebar', async () => {
    await mount()
    setRightPaneWidth.mockClear()
    await change(() => setTreeSideCollapsed('left', true))
    await change(() => setTreeSideCollapsed('left', false))
    expect(setRightPaneWidth).not.toHaveBeenCalled()
  })

  it('leaves the window alone when the chat list is flipped to the right', async () => {
    await mount(split('row', [group(['workspace'], { id: 'main' }), group(['sessions'], { id: 'left' })]))
    expect(requested() ?? 0).toBe(0)
  })

  it('leaves the window alone for split chats, a tiled Browser and a bottom panel', async () => {
    pane('session-tile:b', { placement: 'main' })
    pane('preview-tile:b', { placement: 'main', width: '380px' })
    pane('terminal', { height: '200px', placement: 'bottom' })
    $hiddenTreePanes.set(new Set(['session-tile:b', 'preview-tile:b', 'terminal']))
    await mount(
      split('column', [
        split('row', [group(['workspace']), group(['session-tile:b']), group(['preview-tile:b'])]),
        group(['terminal'])
      ])
    )

    await change(() => $hiddenTreePanes.set(new Set()))
    expect(requested() ?? 0).toBe(0)
  })

  it('holds still while the layout is being edited, then settles on what remains', async () => {
    await mount()
    setRightPaneWidth.mockClear()
    await change(() => $layoutEditMode.set(true))
    await change(() => setTreePaneHidden('files', false))
    expect(setRightPaneWidth).not.toHaveBeenCalled()
    await change(() => $layoutEditMode.set(false))
    expect(requested()).toBe(380)
  })

  it('releases the window when the user resizes it across the narrow breakpoint, either way', async () => {
    await mount()
    await change(() => setTreePaneHidden('files', false))

    await change(() => $narrowViewport.set(true))
    expect(setRightPaneWidth.mock.calls.slice(-1)).toEqual([[null]])
    setRightPaneWidth.mockClear()

    await change(() => $narrowViewport.set(false))
    expect(setRightPaneWidth).not.toHaveBeenCalled()

    await change(() => setTreePaneHidden('files', true))
    await change(() => setTreePaneHidden('files', false))
    expect(requested()).toBe(380)
  })

  it('opens a narrow overlay without growing', async () => {
    $narrowViewport.set(true)
    await mount()
    await change(() => setTreePaneHidden('files', false))
    expect(requested() ?? 0).toBe(0)
  })
})

it('ignores a sash resize in the default nested right column until the next open', async () => {
  $shellChoice.set(false)
  await mount(DEFAULT_TREE)
  await change(() => setTreePaneHidden('files', false))
  expect(requested()).toBe(380)
  setRightPaneWidth.mockClear()
  await change(() => setPaneWidthOverride('files', 500))
  expect(setRightPaneWidth).not.toHaveBeenCalled()
  await change(() => setTreePaneHidden('files', true))
  expect(requested()).toBe(0)
  await change(() => setTreePaneHidden('files', false))
  expect(requested()).toBe(500)
})

it('reconciles an overlay dismissed while the window was snapped narrow', async () => {
  await mount()
  await change(() => setTreePaneHidden('files', false))
  await change(() => $narrowViewport.set(true))
  await change(() => setTreePaneHidden('files', true))
  setRightPaneWidth.mockClear()
  await change(() => $narrowViewport.set(false))
  expect(requested()).toBe(0)
})

it('only borrows the next column’s width after a sash drag', async () => {
  await mount(split('row', [group(['workspace']), group(['review']), group(['files'])]))
  await change(() => setTreePaneHidden('files', false))
  expect(requested()).toBe(380)
  await change(() => setPaneWidthOverride('files', 500))
  await change(() => setTreePaneHidden('review', false))
  expect(requested()).toBe(760)
  await change(() => setTreePaneHidden('review', true))
  expect(requested()).toBe(380)
  await change(() => setTreePaneHidden('files', true))
  expect(requested()).toBe(0)
})

it('does not apply a sash drag when a sibling in the default section opens', async () => {
  $shellChoice.set(false)
  pane('terminal', { height: '200px', placement: 'bottom' })
  $hiddenTreePanes.set(new Set(['files', 'review', 'terminal']))
  await mount(DEFAULT_TREE)
  await change(() => setTreePaneHidden('files', false))
  expect(requested()).toBe(380)
  await change(() => setPaneWidthOverride('files', 500))
  await change(() => setTreePaneHidden('terminal', false))
  expect(requested()).toBe(380)
  await change(() => setTreePaneHidden('review', false))
  expect(requested()).toBe(760)
  await change(() => setTreePaneHidden('files', true))
  expect(requested()).toBe(380)
  await change(() => setTreePaneHidden('review', true))
  expect(requested()).toBe(0)
})

it('adds a second right column to the first, and each gives back its own width', async () => {
  $shellChoice.set(false)
  await mount(
    split('row', [group(['workspace']), split('column', [split('row', [group(['review']), group(['files'])])])])
  )

  await change(() => setTreePaneHidden('files', false))
  expect(requested()).toBe(380)
  await change(() => setTreePaneHidden('review', false))
  expect(requested()).toBe(760)
  await change(() => setTreePaneHidden('files', true))
  expect(requested()).toBe(380)
  await change(() => setTreePaneHidden('review', true))
  expect(requested()).toBe(0)
})

it('never asks a browser-hosted Desktop to resize', async () => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  await mount()
  await change(() => setTreePaneHidden('files', false))
  expect(setRightPaneWidth).not.toHaveBeenCalled()
})
