import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ToolRunTrail } from './run-trail'

describe('ToolRunTrail', () => {
  it('renders a 2-row faded trail with offset 0 for 2 live steps', () => {
    const { container } = render(
      <ToolRunTrail active>
        <div data-tool-row="" key="a">
          Slack · Sent message
        </div>
        <div data-tool-row="" key="b">
          GitHub · Listing pull requests
        </div>
      </ToolRunTrail>
    )

    const trail = container.querySelector('[data-tool-trail]')
    const reel = container.querySelector<HTMLElement>('.tool-trail__reel')
    const items = [...container.querySelectorAll('.tool-trail__row')]

    expect(trail).not.toBeNull()
    expect(trail?.hasAttribute('data-tool-trail-faded')).toBe(true)
    expect(reel?.style.getPropertyValue('--tool-trail-offset')).toBe('0')
    expect(items).toHaveLength(2)
    expect(items.every(item => !item.hasAttribute('aria-hidden'))).toBe(true)
  })

  it('slides older rows out of the 2-row window and marks them inert', () => {
    const { container } = render(
      <ToolRunTrail active>
        <div data-tool-row="" key="1">
          Step 1
        </div>
        <div data-tool-row="" key="2">
          Step 2
        </div>
        <div data-tool-row="" key="3">
          Step 3
        </div>
        <div data-tool-row="" key="4">
          Step 4
        </div>
        <div data-tool-row="" key="5">
          Step 5
        </div>
      </ToolRunTrail>
    )

    const reel = container.querySelector<HTMLElement>('.tool-trail__reel')
    const items = [...container.querySelectorAll('.tool-trail__row')]

    expect(reel?.style.getPropertyValue('--tool-trail-offset')).toBe('3')
    expect(items.slice(0, 3).every(item => item.getAttribute('aria-hidden') === 'true')).toBe(true)
    expect(items.slice(3).every(item => !item.hasAttribute('aria-hidden'))).toBe(true)
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(5)
  })

  it('releases clipping and renders a plain step list when inactive or single-row', () => {
    const { container, rerender } = render(
      <ToolRunTrail active={false}>
        <div data-tool-row="" key="a">
          Step 1
        </div>
        <div data-tool-row="" key="b">
          Step 2
        </div>
      </ToolRunTrail>
    )

    expect(container.querySelector('[data-tool-trail]')).toBeNull()
    expect(container.querySelector('[data-tool-steps]')).not.toBeNull()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(2)

    rerender(
      <ToolRunTrail active>
        <div data-tool-row="" key="a">
          Step 1
        </div>
      </ToolRunTrail>
    )

    expect(container.querySelector('[data-tool-trail]')).toBeNull()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(1)
  })

  it('marks instant motion when reduced motion or paused animations are active', () => {
    const { container } = render(
      <ToolRunTrail active instant>
        <div data-tool-row="" key="a">
          Step 1
        </div>
        <div data-tool-row="" key="b">
          Step 2
        </div>
      </ToolRunTrail>
    )

    expect(container.querySelector('[data-tool-trail]')?.hasAttribute('data-tool-trail-instant')).toBe(true)
  })
})
