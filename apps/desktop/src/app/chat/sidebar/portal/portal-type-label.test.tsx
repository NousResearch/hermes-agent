import { cleanup, render } from '@testing-library/react'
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

  it('resumes from the elapsed time when the label remounts mid-transition', () => {
    const first = render(label(WORKING))
    first.rerender(label(DONE))
    first.unmount()

    clock += 300
    const { container } = render(label(DONE))

    expect(offsetOf(container)).toBe('-300ms')
  })
})
