// @vitest-environment jsdom
import { cleanup, fireEvent, render } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { useRoomEscapeStop } from './room-escape-stop'

const onStop = vi.fn()
const takeBackSend = vi.fn(() => true)

function Room({ canStop }: { canStop: boolean }) {
  const surface = useRef<HTMLDivElement>(null)
  const composer = useRef<HTMLTextAreaElement>(null)
  useRoomEscapeStop(surface, composer, { canStop, dictating: false, needsYou: false, onStop, takeBackSend })

  return (
    <>
      <div ref={surface}>
        <textarea data-testid="room" ref={composer} />
      </div>
      <textarea data-testid="chat" />
    </>
  )
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

it.each([
  { canStop: false, from: 'room', stops: 0, takes: 1 },
  { canStop: true, from: 'room', stops: 1, takes: 1 },
  { canStop: false, from: 'chat', stops: 0, takes: 0 }
])('Escape in the $from takes back a sent-off dictation only for the room (working: $canStop)', row => {
  const view = render(<Room canStop={row.canStop} />)
  fireEvent.keyDown(view.getByTestId(row.from), { key: 'Escape' })

  expect(takeBackSend).toHaveBeenCalledTimes(row.takes)
  expect(onStop).toHaveBeenCalledTimes(row.stops)
})
