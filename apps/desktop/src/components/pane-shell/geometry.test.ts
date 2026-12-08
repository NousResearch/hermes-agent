// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { beginSashDrag, endSashDrag, isSashDragging, onSashDragSettled, publishWorkspaceGeometry } from './geometry'

class TestResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', TestResizeObserver)
  window.document.documentElement.style.removeProperty('--browser-ui-scale')
  window.document.documentElement.style.removeProperty('--workspace-left')
  window.document.documentElement.style.removeProperty('--workspace-right')
})

afterEach(() => {
  window.document.body.innerHTML = ''
  window.document.documentElement.style.removeProperty('--browser-ui-scale')
  window.document.documentElement.style.removeProperty('--workspace-left')
  window.document.documentElement.style.removeProperty('--workspace-right')
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('publishWorkspaceGeometry under Webapp CSS zoom', () => {
  it.each([
    { innerWidth: 1250, left: 350, right: 875, scale: 1.25, expectedLeft: '280px', expectedRight: '300px' },
    { innerWidth: 1000, left: 224, right: 696, scale: 0.8, expectedLeft: '280px', expectedRight: '380px' }
  ])(
    'publishes --workspace-left/right in layout CSS px at scale $scale',
    ({ expectedLeft, expectedRight, innerWidth, left, right, scale }) => {
      window.document.documentElement.style.setProperty('--browser-ui-scale', String(scale))
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: innerWidth })

      const workspace = window.document.createElement('div')
      workspace.setAttribute('data-session-anchor', 'workspace')
      Object.defineProperty(workspace, 'currentCSSZoom', { configurable: true, value: scale })
      workspace.getBoundingClientRect = () =>
        ({
          bottom: 600,
          height: 600,
          left,
          right,
          toJSON: () => ({}),
          top: 0,
          width: right - left,
          x: left,
          y: 0
        }) as DOMRect
      window.document.body.appendChild(workspace)

      const stop = publishWorkspaceGeometry()

      try {
        expect(window.document.documentElement.style.getPropertyValue('--workspace-left')).toBe(expectedLeft)
        expect(window.document.documentElement.style.getPropertyValue('--workspace-right')).toBe(expectedRight)
      } finally {
        stop()
      }
    }
  )
})

describe('sash drag lifecycle', () => {
  afterEach(() => {
    while (isSashDragging()) {
      endSashDrag()
    }
  })

  it('reports a nested gesture as dragging and settles listeners once at the outermost end', () => {
    const settled = vi.fn()
    const stop = onSashDragSettled(settled)

    beginSashDrag()
    beginSashDrag()
    expect(isSashDragging()).toBe(true)
    endSashDrag()
    expect(settled).not.toHaveBeenCalled()
    endSashDrag()
    expect(settled).toHaveBeenCalledTimes(1)
    expect(isSashDragging()).toBe(false)

    stop()
    beginSashDrag()
    endSashDrag()
    expect(settled).toHaveBeenCalledTimes(1)
  })
})
