import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import ChartRenderer from './chart-embed'

// Own file: the resize hook shares one module-level observer, built from
// whichever ResizeObserver exists on first use.
class ReportingResizeObserver {
  constructor(private readonly callback: ResizeObserverCallback) {}

  disconnect() {}

  observe(target: Element) {
    this.callback([{ contentRect: { width: 320 }, target } as unknown as ResizeObserverEntry], this as never)
  }

  unobserve() {}
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('draws at the measured column width, so axis text keeps its real size in a narrow column', () => {
  vi.stubGlobal('ResizeObserver', ReportingResizeObserver)

  render(<ChartRenderer code={'{"type":"bar","x":["a","b"],"series":[{"values":[1,2]}]}'} />)

  const chart = screen.getByRole('img')

  expect(chart.getAttribute('viewBox')).toBe('0 0 320 240')
  expect(chart.getAttribute('width')).toBe('320')
})
