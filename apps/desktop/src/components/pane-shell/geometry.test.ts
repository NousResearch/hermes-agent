// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { publishWorkspaceGeometry } from './geometry'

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

  it('publishes per-group artwork origins for sidebar-scoped Window Glass split panes and clears them on dispose', () => {
    window.document.documentElement.setAttribute('data-hermes-glass', '')
    window.document.documentElement.setAttribute('data-hermes-glass-scope', 'sidebar')
    const workspace = window.document.createElement('div')
    workspace.setAttribute('data-session-anchor', 'workspace')
    workspace.getBoundingClientRect = () =>
      ({
        bottom: 900,
        height: 890,
        left: 541,
        right: 1434,
        toJSON: () => ({}),
        top: 7,
        width: 893,
        x: 541,
        y: 7
      }) as DOMRect
    const makeGroup = (left: number, top: number) => {
      const g = window.document.createElement('div')
      g.setAttribute('data-tree-group', '')
      g.getBoundingClientRect = () =>
        ({
          bottom: top + 400,
          height: 400,
          left,
          right: left + 400,
          toJSON: () => ({}),
          top,
          width: 400,
          x: left,
          y: top
        }) as DOMRect
      window.document.body.appendChild(g)
      return g
    }
    const leftPane = makeGroup(541, 7)
    const rightPane = makeGroup(950, 7)
    const lowerPane = makeGroup(541, 460)
    window.document.body.appendChild(workspace)

    const stop = publishWorkspaceGeometry()
    try {
      expect(leftPane.style.getPropertyValue('--artwork-origin-x')).toBe('541px')
      expect(leftPane.style.getPropertyValue('--artwork-origin-y')).toBe('7px')
      expect(rightPane.style.getPropertyValue('--artwork-origin-x')).toBe('950px')
      expect(rightPane.style.getPropertyValue('--artwork-origin-y')).toBe('7px')
      expect(lowerPane.style.getPropertyValue('--artwork-origin-x')).toBe('541px')
      expect(lowerPane.style.getPropertyValue('--artwork-origin-y')).toBe('460px')
    } finally {
      stop()
      window.document.documentElement.removeAttribute('data-hermes-glass')
      window.document.documentElement.removeAttribute('data-hermes-glass-scope')
    }
    expect(rightPane.style.getPropertyValue('--artwork-origin-x')).toBe('')
    expect(lowerPane.style.getPropertyValue('--artwork-origin-y')).toBe('')
  })
})
