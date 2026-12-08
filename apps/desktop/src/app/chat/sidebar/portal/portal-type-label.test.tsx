import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { clearTypeTransitions, PortalTypeLabel, type TypeLabelSegment } from './portal-type-label'

let clock = 0

const WORKING: TypeLabelSegment[] = [{ text: 'Working', tone: 'brand' }]
const DONE: TypeLabelSegment[] = [{ text: '2m', tone: 'muted' }]

const label = (segments: readonly TypeLabelSegment[]) => <PortalTypeLabel segments={segments} slotKey="row:type-d" />

const offsetOf = (container: HTMLElement) =>
  container.querySelector<HTMLElement>('.portal-type-slot.is-transitioning')?.style.getPropertyValue('--d')

beforeEach(() => {
  clock = 1_000
  vi.spyOn(performance, 'now').mockImplementation(() => clock)
  clearTypeTransitions()
})

afterEach(() => {
  cleanup()
  clearTypeTransitions()
  vi.restoreAllMocks()
})

describe('the Type transition offset', () => {
  it('stays put when the row re-renders mid-transition', () => {
    const { container, rerender } = render(label(WORKING))

    rerender(label(DONE))
    expect(offsetOf(container)).toBe('-0ms')

    // Another chat's change re-renders the list 200ms in: the running animation has already
    // advanced by itself, so its offset must not move with it.
    clock += 200
    rerender(label(DONE))
    expect(offsetOf(container)).toBe('-0ms')
  })

  it('plays a change that lands mid-transition on fresh letters', () => {
    const NEEDS: TypeLabelSegment[] = [{ text: 'Needs you', tone: 'attention' }]
    const { container, rerender } = render(label(WORKING))
    const layers = () => [...container.querySelectorAll('.portal-type-old, .portal-type-new')]

    rerender(label(DONE))
    const first = layers()

    // An ordinary re-render keeps the running letters (and so their animations)...
    clock += 100
    rerender(label(DONE))
    expect(layers()).toEqual(first)

    // ...but a second change starts a new transition: reused nodes would keep the first one's
    // animation start times, so the new letters would open part-way through.
    rerender(label(NEEDS))
    const second = layers()

    expect(second).toHaveLength(2)
    second.forEach(layer => expect(first).not.toContain(layer))
    expect(offsetOf(container)).toBe('-0ms')
  })

  it('resumes from the elapsed time when the label remounts mid-transition', () => {
    const first = render(label(WORKING))
    first.rerender(label(DONE))
    first.unmount()

    clock += 300
    const { container } = render(label(DONE))

    expect(offsetOf(container)).toBe('-300ms')
  })
})

describe('the transition record', () => {
  const flushUnmounts = () => act(async () => {})

  it('forgets a slot once no label shows it', async () => {
    const first = render(label(WORKING))
    first.unmount()
    await flushUnmounts()

    // The chat comes back with other words: nothing on screen changed, so nothing plays.
    const { container } = render(label(DONE))

    expect(container.querySelector('.portal-type-slot.is-transitioning')).toBeNull()
  })

  it('keeps it while a live row swaps the wrapper around its label in one commit', async () => {
    const { container, rerender } = render(<span>{label(WORKING)}</span>)

    rerender(<time>{label(DONE)}</time>)
    await flushUnmounts()
    clock += 100
    rerender(<time>{label(DONE)}</time>)

    expect(offsetOf(container)).toBe('-0ms')
  })

  it('keeps it while another label still shows the slot', async () => {
    const other = render(label(WORKING))
    const { container, rerender } = render(label(WORKING))

    other.unmount()
    await flushUnmounts()
    rerender(label(DONE))

    expect(offsetOf(container)).toBe('-0ms')
  })
})
