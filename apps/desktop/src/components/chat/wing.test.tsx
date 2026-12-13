import { cleanup, render } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { Wing as InstallerWing } from '../../../../bootstrap-installer/src/components/wing'

import { Wing } from './wing'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

// The installer's wing is a port of the desktop's and has no test runner of its own.
it.each([
  ['desktop', Wing],
  ['installer', InstallerWing]
])('the %s wing follows the motion preference and releases its pointer work', (_app, Component) => {
  const media = Object.assign(new EventTarget(), { matches: false })
  const frames = new Map<number, FrameRequestCallback>()
  let id = 0

  vi.stubGlobal('matchMedia', () => media)
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frames.set(++id, callback)

    return id
  })
  vi.stubGlobal('cancelAnimationFrame', (frame: number) => frames.delete(frame))

  const move = () => window.dispatchEvent(new MouseEvent('pointermove', { clientX: 800 }))
  const { getByRole, unmount } = render(createElement(Component))
  const wing = getByRole('img', { name: 'Hermes Agent' })

  // Two moves before a frame coalesce into one.
  move()
  move()
  expect(frames.size).toBe(1)
  frames.get(id)!(0)
  frames.clear()
  expect(wing.hasAttribute('data-pulled')).toBe(true)

  wing.ownerDocument.documentElement.dispatchEvent(new Event('pointerleave'))
  expect(wing.hasAttribute('data-pulled')).toBe(false)

  // Reduce Motion switched on while the wing is up: the pending frame is dropped and no new one starts.
  move()
  media.matches = true
  media.dispatchEvent(new Event('change'))
  move()
  expect(frames.size).toBe(0)

  media.matches = false
  media.dispatchEvent(new Event('change'))
  move()
  expect(frames.size).toBe(1)

  unmount()
  move()
  expect(frames.size).toBe(0)
})
