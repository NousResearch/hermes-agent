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
  window.document.getElementById('hermes-desktop-custom-css')?.remove()
  window.document.documentElement.removeAttribute('data-hermes-theme')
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

  it('skips :root --workspace-left/right writes when CSS anchor positioning is supported', () => {
    vi.stubGlobal('CSS', {
      supports: (prop: string, val: string) =>
        (prop === 'right' && val.includes('anchor(')) || (prop === 'width' && val.includes('anchor-size('))
    })

    const workspace = window.document.createElement('div')
    workspace.setAttribute('data-session-anchor', 'workspace')
    workspace.getBoundingClientRect = () =>
      ({
        bottom: 600,
        height: 600,
        left: 260,
        right: 1100,
        toJSON: () => ({}),
        top: 0,
        width: 840,
        x: 260,
        y: 0
      }) as DOMRect
    window.document.body.appendChild(workspace)

    const stop = publishWorkspaceGeometry()

    try {
      expect(window.document.documentElement.style.getPropertyValue('--workspace-left')).toBe('')
      expect(window.document.documentElement.style.getPropertyValue('--workspace-right')).toBe('')
    } finally {
      stop()
    }
  })

  it.each([
    { innerWidth: 1250, left: 350, right: 875, scale: 1.25, expectedLeft: '280px', expectedRight: '300px' },
    { innerWidth: 1000, left: 224, right: 696, scale: 0.8, expectedLeft: '280px', expectedRight: '380px' }
  ])(
    'publishes --workspace-left/right when anchor-supported and a custom skin reads them at scale $scale',
    ({ expectedLeft, expectedRight, innerWidth, left, right, scale }) => {
      vi.stubGlobal('CSS', {
        supports: (prop: string, val: string) =>
          (prop === 'right' && val.includes('anchor(')) || (prop === 'width' && val.includes('anchor-size('))
      })
      const style = window.document.createElement('style')
      style.id = 'hermes-desktop-custom-css'
      style.textContent = ':root { --author-edge: var(--workspace-left); }'
      window.document.head.appendChild(style)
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

  it('toggles --workspace-left/right on skin changes in both directions when anchor-supported', async () => {
    vi.stubGlobal('CSS', {
      supports: (prop: string, val: string) =>
        (prop === 'right' && val.includes('anchor(')) || (prop === 'width' && val.includes('anchor-size('))
    })
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1200 })

    const workspace = window.document.createElement('div')
    workspace.setAttribute('data-session-anchor', 'workspace')
    workspace.getBoundingClientRect = () =>
      ({
        bottom: 600,
        height: 600,
        left: 280,
        right: 900,
        toJSON: () => ({}),
        top: 0,
        width: 620,
        x: 280,
        y: 0
      }) as DOMRect
    window.document.body.appendChild(workspace)

    const root = window.document.documentElement
    const stop = publishWorkspaceGeometry()

    try {
      // Stock skin: fast path skips writes.
      expect(root.style.getPropertyValue('--workspace-left')).toBe('')
      expect(root.style.getPropertyValue('--workspace-right')).toBe('')

      // Switch to a custom skin reading --workspace-right.
      const style = window.document.createElement('style')
      style.id = 'hermes-desktop-custom-css'
      style.textContent = '.banner { right: var(--workspace-right); }'
      window.document.head.appendChild(style)
      root.setAttribute('data-hermes-theme', 'custom-edges')
      await Promise.resolve()

      expect(root.style.getPropertyValue('--workspace-left')).toBe('280px')
      expect(root.style.getPropertyValue('--workspace-right')).toBe('300px')

      // Switch to a custom skin that does not reference workspace edges (same tag updated in place).
      style.textContent = ':root { --dt-accent: red; }'
      root.setAttribute('data-hermes-theme', 'custom-plain')
      await Promise.resolve()

      expect(root.style.getPropertyValue('--workspace-left')).toBe('')
      expect(root.style.getPropertyValue('--workspace-right')).toBe('')

      // Switch back to reading --workspace-left, then back to stock (tag removed).
      style.textContent = '.banner { left: var(--workspace-left); }'
      root.setAttribute('data-hermes-theme', 'custom-edges-2')
      await Promise.resolve()

      expect(root.style.getPropertyValue('--workspace-left')).toBe('280px')
      expect(root.style.getPropertyValue('--workspace-right')).toBe('300px')

      style.remove()
      root.setAttribute('data-hermes-theme', 'portal')
      await Promise.resolve()

      expect(root.style.getPropertyValue('--workspace-left')).toBe('')
      expect(root.style.getPropertyValue('--workspace-right')).toBe('')
    } finally {
      stop()
    }
  })
})
