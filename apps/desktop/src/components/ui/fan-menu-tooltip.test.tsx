import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { FanMenu } from './fan-menu'

vi.mock('./tooltip', () => ({
  Tip: ({ children, side }: { children: ReactNode; side: string }) => (
    <span data-testid="tip" data-tip-side={side}>
      {children}
    </span>
  )
}))

afterEach(cleanup)

describe('FanMenu hub tooltip', () => {
  it.each([
    ['vertical', 'left'],
    ['horizontal', 'top'],
    ['arc', 'bottom']
  ] as const)('keeps the %s hub tooltip outside its open fan', (direction, side) => {
    render(
      <FanMenu
        direction={direction}
        hub={{ id: 'hub', icon: 'H', label: 'Hub', onSelect: vi.fn() }}
        items={[{ id: 'option', icon: 'O', label: 'Option', onSelect: vi.fn() }]}
        label="Fan"
      />
    )

    const hub = screen.getByRole('button', { name: 'Hub' })

    expect(hub.closest('[data-tip-side]')?.getAttribute('data-tip-side')).toBe('top')
    fireEvent.pointerEnter(hub)
    expect(hub.closest('[data-tip-side]')?.getAttribute('data-tip-side')).toBe(side)
  })

  it('keeps an explicit side override when the fan opens', () => {
    render(
      <FanMenu
        direction="arc"
        hub={{ id: 'hub', icon: 'H', label: 'Hub', onSelect: vi.fn() }}
        items={[]}
        label="Fan"
        tipAnchor="right"
      />
    )

    const hub = screen.getByRole('button', { name: 'Hub' })

    fireEvent.pointerEnter(hub)
    expect(hub.closest('[data-tip-side]')?.getAttribute('data-tip-side')).toBe('right')
  })

  it('converts hub geometry from zoomed screen pixels to layout CSS pixels under Webapp UI scale', () => {
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')

    try {
      render(
        <FanMenu
          direction="vertical"
          gap={4}
          hub={{ id: 'hub', icon: 'H', label: 'Hub', onSelect: vi.fn() }}
          items={[{ id: 'option', icon: 'O', label: 'Option', onSelect: vi.fn() }]}
          label="Fan"
        />
      )

      const anchor = window.document.querySelector('[data-slot="fan-menu-anchor"]') as HTMLElement
      Object.defineProperty(anchor, 'currentCSSZoom', { configurable: true, value: 1.25 })
      vi.spyOn(anchor, 'getBoundingClientRect').mockReturnValue(new DOMRect(1000, 700, 40, 40))

      fireEvent.pointerEnter(anchor)

      const cluster = window.document.querySelector('[data-slot="fan-menu"]') as HTMLElement
      expect(cluster.style.left).toBe('800px')
      expect(cluster.style.top).toBe('560px')
      expect(cluster.style.width).toBe('32px')
      expect(cluster.style.height).toBe('32px')

      const disc = screen.getByRole('button', { name: 'Option' })
      // Layout hub width 32 + 4px gap = 36px step (not zoomed 40 + 4 = 44px).
      expect(disc.style.translate).toBe('0.00px -36.00px')
    } finally {
      window.document.documentElement.style.removeProperty('--browser-ui-scale')
    }
  })
})
