import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { OverlayView } from './overlay-view'

afterEach(cleanup)

function renderOverlay() {
  return render(
    <OverlayView edgeBadge={<span>Search</span>} onClose={vi.fn()}>
      <div>content</div>
    </OverlayView>
  )
}

describe('OverlayView responsive frame', () => {
  // Narrow screens drop the horizontal inset so Settings/Cron/Command Center
  // span the full width; the vertical inset stays, so the card keeps its
  // original top/bottom clearance.
  it('is full-width at the narrow overlay breakpoint and inset on every side above it', () => {
    const { container } = renderOverlay()
    const surface = container.querySelector('[data-overlay-surface]') as HTMLElement

    expect(surface.className).toContain('px-0')
    expect(surface.className).toContain('py-[calc(var(--titlebar-height)+0.625rem)]')
    expect(surface.className).toContain('min-[47.5rem]:p-[calc(var(--titlebar-height)+0.875rem)]')
    expect(surface.className).not.toContain('sm:p-')
  })

  it('squares the card corners at the narrow breakpoint and keeps its border', () => {
    const { container } = renderOverlay()
    const card = container.querySelector('[data-glass-raised]') as HTMLElement

    expect(card.className).toContain('rounded-none')
    expect(card.className).toContain('min-[47.5rem]:rounded-xl')
    expect(card.className).not.toContain('border-0')
  })

  // The vertical inset is back, so the badge has room above the card top and
  // must not be hidden.
  it('keeps the edge badge visible at the narrow breakpoint', () => {
    const { getByText } = renderOverlay()
    const badge = getByText('Search')

    expect(badge.parentElement?.className).not.toContain('max-[47.5rem]:hidden')
  })
})
