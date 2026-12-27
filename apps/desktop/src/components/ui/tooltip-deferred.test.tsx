import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { createRef } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { stubResizeObserver } from '@/test/jsdom'

import { Tip } from './tooltip'

beforeEach(() => {
  vi.useFakeTimers()
  stubResizeObserver()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

const wait = (ms: number) =>
  act(() => {
    vi.advanceTimersByTime(ms)
  })

it('opens on the first hover without replacing the control or losing its focus and ref', () => {
  const ref = createRef<HTMLButtonElement>()
  const onClick = vi.fn()

  render(
    <Tip delayDuration={50} label="Copy the reply">
      <button onClick={onClick} ref={ref}>
        Copy
      </button>
    </Tip>
  )

  const button = screen.getByRole('button')
  button.focus()
  expect(screen.queryByRole('tooltip')).toBeNull()

  fireEvent.pointerMove(button, { pointerType: 'mouse' })
  wait(200)

  const tip = screen.getByRole('tooltip')
  expect(tip.textContent).toContain('Copy the reply')
  expect(button.getAttribute('aria-describedby')).toBe(tip.id)
  expect(screen.getByRole('button')).toBe(button)
  expect(globalThis.document.activeElement).toBe(button)
  expect(ref.current).toBe(button)

  fireEvent.click(button)
  wait(50)
  expect(onClick).toHaveBeenCalledOnce()
  expect(screen.queryByRole('tooltip')).toBeNull()
  expect(button.hasAttribute('aria-describedby')).toBe(false)
})

it.each([
  ['leaving', (button: HTMLElement) => fireEvent.pointerLeave(button)],
  ['pressing', (button: HTMLElement) => fireEvent.pointerDown(button)]
])('does not open when %s before the delay ends', (_how, act_) => {
  render(
    <Tip delayDuration={400} label="Copy the reply">
      <button>Copy</button>
    </Tip>
  )

  const button = screen.getByRole('button')
  fireEvent.pointerMove(button, { pointerType: 'mouse' })
  wait(100)
  act_(button)
  fireEvent.click(button)
  wait(1000)

  expect(screen.queryByRole('tooltip')).toBeNull()
})
