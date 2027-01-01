import { cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { ScrollGate } from './scroll-gate'

afterEach(cleanup)

it.each(['Meta', 'Control'])('keeps scroll blocked until %s itself is held', key => {
  const { container } = render(<ScrollGate />)
  const blocked = () => container.firstElementChild?.classList.contains('pointer-events-auto')
  const flags = { metaKey: key === 'Meta', ctrlKey: key === 'Control' }

  fireEvent.keyDown(window, { key: 'v', ...flags })
  expect(blocked()).toBe(true)
  fireEvent.keyUp(window, { key: 'v', ...flags })
  expect(blocked()).toBe(true)

  fireEvent.keyDown(window, { key, ...flags })
  expect(blocked()).toBe(false)

  // Opening the palette mounts a new preview and sends Home to select its first row.
  const second = render(<ScrollGate />)
  fireEvent.keyDown(window, { key: 'Home' })
  expect(second.container.firstElementChild?.classList.contains('pointer-events-none')).toBe(true)

  fireEvent.blur(window)
  fireEvent.keyUp(window, { key: 'v', ...flags })
  expect(blocked()).toBe(true)
})
