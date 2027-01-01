import { fireEvent, render } from '@testing-library/react'
import { useEffect } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { ToolRunTrail, trailScrollDurationMs } from './run-trail'

describe('trailScrollDurationMs', () => {
  it('follows the 7-step acceleration curve from tool-call-motion.md', () => {
    expect(trailScrollDurationMs(1)).toBe(0)
    expect(trailScrollDurationMs(2)).toBe(650)
    expect(trailScrollDurationMs(3)).toBe(650)
    expect(trailScrollDurationMs(4)).toBe(595)
    expect(trailScrollDurationMs(5)).toBe(530)
    expect(trailScrollDurationMs(6)).toBe(450)
    expect(trailScrollDurationMs(7)).toBe(370)
    expect(trailScrollDurationMs(10)).toBe(370)
  })
})

describe('ToolRunTrail', () => {
  it('centers the active row with stationary counter, chevron, and prev/center depth attributes', () => {
    const onToggleExpand = vi.fn()
    const { container } = render(
      <ToolRunTrail active onToggleExpand={onToggleExpand}>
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
    const counter = container.querySelector('[data-tool-trail-counter]')
    const toggle = container.querySelector<HTMLButtonElement>('[data-tool-trail-toggle]')

    expect(trail).not.toBeNull()
    expect(trail?.hasAttribute('data-tool-trail-faded')).toBe(true)
    expect(reel?.style.getPropertyValue('--tool-trail-offset')).toBe('1')
    expect(reel?.style.getPropertyValue('--tool-trail-duration')).toBe('650ms')
    expect(items.map(item => item.getAttribute('data-tool-trail-pos'))).toEqual(['prev', 'center'])
    expect(items[0].getAttribute('aria-hidden')).toBe('true')
    expect(items[1].hasAttribute('aria-hidden')).toBe(false)
    expect(counter?.textContent).toBe('2')
    expect(toggle?.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(toggle!)
    expect(onToggleExpand).toHaveBeenCalledTimes(1)
  })

  it('accelerates scroll duration and marks older rows offscreen as steps arrive', () => {
    const { container } = render(
      <ToolRunTrail active>
        {Array.from({ length: 7 }, (_, i) => (
          <div data-tool-row="" key={`step-${i + 1}`}>
            Step {i + 1}
          </div>
        ))}
      </ToolRunTrail>
    )

    const reel = container.querySelector<HTMLElement>('.tool-trail__reel')
    const items = [...container.querySelectorAll('.tool-trail__row')]

    expect(reel?.style.getPropertyValue('--tool-trail-offset')).toBe('6')
    expect(reel?.style.getPropertyValue('--tool-trail-duration')).toBe('370ms')
    expect(items.map(item => item.getAttribute('data-tool-trail-pos'))).toEqual([
      'offscreen',
      'offscreen',
      'offscreen',
      'offscreen',
      'offscreen',
      'prev',
      'center'
    ])
    expect(items.slice(0, 6).every(item => item.getAttribute('aria-hidden') === 'true')).toBe(true)
    expect(items[6].hasAttribute('aria-hidden')).toBe(false)
    expect(container.querySelector('[data-tool-trail-counter]')?.textContent).toBe('7')
  })

  it('preserves child identity and keyboard focus when activating, deactivating, or growing', () => {
    let mounts = 0

    function FocusableRow({ label }: { label: string }) {
      useEffect(() => {
        mounts += 1
      }, [])

      return (
        <button data-tool-row="" type="button">
          {label}
        </button>
      )
    }

    const { container, rerender } = render(
      <ToolRunTrail active>
        <FocusableRow key="first" label="Step 1" />
      </ToolRunTrail>
    )

    const firstButton = container.querySelector<HTMLButtonElement>('button')!

    firstButton.focus()
    expect(firstButton.ownerDocument.activeElement).toBe(firstButton)
    expect(mounts).toBe(1)

    // Second call arrives while row 1 has focus -> reel stays disengaged so row 1
    // is never made inert and focus is preserved without remounting!
    rerender(
      <ToolRunTrail active>
        <FocusableRow key="first" label="Step 1" />
        <FocusableRow key="second" label="Step 2" />
      </ToolRunTrail>
    )

    expect(container.querySelector('[data-tool-trail]')).toBeNull()
    expect(mounts).toBe(2)
    expect(firstButton.ownerDocument.activeElement).toBe(firstButton)

    // Blur row -> reel engages without remounting
    fireEvent.blur(firstButton)
    expect(container.querySelector('[data-tool-trail]')).not.toBeNull()
    expect(mounts).toBe(2)

    // Third call arrives -> newly appended center row gets one-shot entering mark
    rerender(
      <ToolRunTrail active>
        <FocusableRow key="first" label="Step 1" />
        <FocusableRow key="second" label="Step 2" />
        <FocusableRow key="third" label="Step 3" />
      </ToolRunTrail>
    )

    const items = [...container.querySelectorAll('.tool-trail__row')]

    expect(items[2].hasAttribute('data-tool-trail-entering')).toBe(true)
    expect(items[1].hasAttribute('data-tool-trail-entering')).toBe(false)

    // Re-rendering the same active row (e.g., when its tool result arrives mid-slide)
    // keeps data-tool-trail-entering so the entrance animation does not snap early.
    rerender(
      <ToolRunTrail active>
        <FocusableRow key="first" label="Step 1" />
        <FocusableRow key="second" label="Step 2" />
        <FocusableRow key="third" label="Step 3 done" />
      </ToolRunTrail>
    )

    expect(container.querySelectorAll('.tool-trail__row')[2].hasAttribute('data-tool-trail-entering')).toBe(true)
  })

  it('keeps the reel still between pointer down and click, then preserves focus on the clicked row across new calls and close toggles', () => {
    const onRowClick = vi.fn()
    const { container, rerender } = render(
      <ToolRunTrail active>
        <div data-tool-row="" key="a">
          <button type="button">Step 1</button>
        </div>
        <div data-tool-row="" key="b">
          <button onClick={onRowClick} type="button">
            Step 2
          </button>
          <span>Plain row text</span>
        </div>
      </ToolRunTrail>
    )

    const activeButton = container.querySelectorAll<HTMLButtonElement>('button')[1]

    fireEvent.pointerDown(activeButton)
    activeButton.focus()
    // Reel must stay engaged between pointerdown and click so the button does not jump out from under the pointer
    expect(container.querySelector('[data-tool-trail]')).not.toBeNull()

    fireEvent.click(activeButton)
    expect(onRowClick).toHaveBeenCalledTimes(1)
    // After click completes with focus still on the button, reel disengages so subsequent calls never make it inert
    expect(container.querySelector('[data-tool-trail]')).toBeNull()

    rerender(
      <ToolRunTrail active>
        <div data-tool-row="" key="a">
          <button type="button">Step 1</button>
        </div>
        <div data-tool-row="" key="b">
          <button onClick={onRowClick} type="button">
            Step 2
          </button>
          <span>Plain row text</span>
        </div>
        <div data-tool-row="" key="c">
          <button type="button">Step 3</button>
        </div>
      </ToolRunTrail>
    )

    expect(container.querySelector('[data-tool-trail]')).toBeNull()
    expect(activeButton.ownerDocument.activeElement).toBe(activeButton)

    // Blur re-engages the reel
    fireEvent.blur(activeButton)
    activeButton.blur()
    expect(container.querySelector('[data-tool-trail]')).not.toBeNull()

    // Clicking plain non-focusable text does not stick rowFocused on
    const plainText = container.querySelector('span')!

    fireEvent.pointerDown(plainText)
    fireEvent.click(plainText)
    expect(container.querySelector('[data-tool-trail]')).not.toBeNull()
  })

  it('keeps the disclosure button mounted with updated aria-expanded across expand/collapse toggles', () => {
    const onToggleExpand = vi.fn()
    const { container, rerender } = render(
      <ToolRunTrail active expanded={false} onToggleExpand={onToggleExpand}>
        <div data-tool-row="" key="a">
          Step 1
        </div>
        <div data-tool-row="" key="b">
          Step 2
        </div>
      </ToolRunTrail>
    )

    const toggle = container.querySelector<HTMLButtonElement>('[data-tool-trail-toggle]')!

    toggle.focus()
    expect(toggle.getAttribute('aria-expanded')).toBe('false')

    rerender(
      <ToolRunTrail active expanded onToggleExpand={onToggleExpand}>
        <div data-tool-row="" key="a">
          Step 1
        </div>
        <div data-tool-row="" key="b">
          Step 2
        </div>
      </ToolRunTrail>
    )

    const sameToggle = container.querySelector<HTMLButtonElement>('[data-tool-trail-toggle]')!

    expect(sameToggle).toBe(toggle)
    expect(sameToggle.getAttribute('aria-expanded')).toBe('true')
    expect(sameToggle.ownerDocument.activeElement).toBe(sameToggle)
    expect(container.querySelector('[data-tool-trail]')).toBeNull()
  })

  it('excludes silent calls from visible slots, counter, and offset without leaving blank rows', () => {
    const { container } = render(
      <ToolRunTrail active silentFlags={[false, true, false, true]}>
        <div data-tool-row="" key="1">
          Visible 1
        </div>
        <div key="silent-1" />
        <div data-tool-row="" key="2">
          Visible 2
        </div>
        <div key="silent-2" />
      </ToolRunTrail>
    )

    const reel = container.querySelector<HTMLElement>('.tool-trail__reel')
    const visibleWrappers = [...container.querySelectorAll('.tool-trail__row')]
    const silentWrappers = [...container.querySelectorAll('.contents')]

    expect(reel?.style.getPropertyValue('--tool-trail-offset')).toBe('1')
    expect(visibleWrappers).toHaveLength(2)
    expect(silentWrappers).toHaveLength(2)
    expect(container.querySelector('[data-tool-trail-counter]')?.textContent).toBe('2')
  })

  it('releases clipping when inactive or single-row, and keeps plain direct-child grid for summarized records', () => {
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

    rerender(
      <ToolRunTrail active summarized>
        <div data-tool-row="" key="a">
          Step 1
        </div>
        <div data-tool-row="" key="b">
          Step 2
        </div>
      </ToolRunTrail>
    )

    const steps = container.querySelector('[data-tool-steps]')

    expect(container.querySelector('[data-tool-trail]')).toBeNull()
    expect(steps?.firstElementChild?.hasAttribute('data-tool-row')).toBe(true)
  })

  it('marks instant motion and sets 0ms duration when reduced motion or paused animations are active', () => {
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
    expect(
      container.querySelector<HTMLElement>('.tool-trail__reel')?.style.getPropertyValue('--tool-trail-duration')
    ).toBe('0ms')
  })
})
