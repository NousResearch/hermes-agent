import { render } from '@testing-library/react'
import { expect, it } from 'vitest'

import { rehydrateLiveSessionStatuses } from '@/app/contrib/hooks/use-background-sync'
import { clearAllSessionStates, recordSessionEventScope } from '@/store/session-states'

import { SessionStatusDot, SessionStatusDotView } from './session-status-dot'

// A session id can be any string, including a name every plain object already answers to. First in the
// file: its first case reads the map as the app starts with it, before any session has a status.
it.each(['constructor', 'toString', '__proto__'])('paints the session whose id is %s like any other', id => {
  const ownerMarker = { connectionId: 'local', profile: 'default', id }

  const isRunning = (marker?: typeof ownerMarker) => {
    const view = render(<SessionStatusDot ownerMarker={marker} storedSessionId={id} />)
    const running = view.queryByRole('status') !== null
    view.unmount()

    return running
  }

  expect(isRunning()).toBe(false)

  rehydrateLiveSessionStatuses({ sessions: [{ id: 'runtime-1', session_key: id, status: 'working' }] })
  expect(isRunning()).toBe(true)
  expect(isRunning(ownerMarker)).toBe(true)

  // Another session's status rebuilds the map without this id in it.
  clearAllSessionStates()
  rehydrateLiveSessionStatuses({ sessions: [{ id: 'runtime-2', session_key: 'other', status: 'working' }] })
  expect(isRunning()).toBe(false)

  clearAllSessionStates()
  expect(isRunning()).toBe(false)
})

it('paints an owned session whose gateway lists it under one unusual id for chat and runtime', () => {
  const id = '__proto__'
  const ownerMarker = { connectionId: 'local', profile: 'default', id }
  recordSessionEventScope({ ...ownerMarker, session_id: id })

  for (const status of ['idle', 'working'] as const) {
    rehydrateLiveSessionStatuses({ sessions: [{ id, session_key: id, status }] })
    const view = render(<SessionStatusDot ownerMarker={ownerMarker} storedSessionId={id} />)
    expect(view.queryByRole('status') !== null, status).toBe(status === 'working')
    view.unmount()
  }

  clearAllSessionStates()
})

it('reads an active Bot Chat by logical owner with a segment fallback across resets', () => {
  const ownerMarker = { connectionId: 'local', profile: 'default', id: 'root' }
  for (const tip of ['root', 'reset', 'compressed']) {
    for (const id of new Set([tip, ownerMarker.id])) {
      for (const status of ['working', 'waiting', 'idle'] as const) {
        rehydrateLiveSessionStatuses({ sessions: [{ id, session_key: id, status }] })
        const props = tip === 'compressed' ? { logicalSessionId: ownerMarker.id } : { ownerMarker }
        const view = render(<SessionStatusDot {...props} storedSessionId={tip} />)
        const dot = view.queryByRole('status')
        view.unmount()
        clearAllSessionStates()
        expect.soft(Boolean(dot), `${tip}/${id}/${status}`).toBe(status !== 'idle')
        if (status === 'waiting') {
          expect.soft(dot?.className).toContain('bg-ds-warning')
        }
      }
    }
  }
})

// #171058: a chat's own color was the same dot its unread state draws.
it('draws the color as a bar beside the state, never as a dot', () => {
  const marks = (state: 'idle' | 'unread', color?: string) => {
    const { container, unmount } = render(<SessionStatusDotView color={color} state={state} />)
    const bar = container.querySelector<HTMLElement>('[data-slot="session-color"]')
    const dots = [...container.querySelectorAll<HTMLElement>('[class*="size-1"]')]
    const seen = {
      bar: Boolean(bar),
      dots: dots.map(dot => dot.className),
      inked: dots.some(dot => dot.style.backgroundColor)
    }
    unmount()

    return seen
  }

  const unread = marks('unread')
  expect(unread.dots).toHaveLength(1)
  expect(marks('idle', '#ff0000')).toEqual({ bar: true, dots: [], inked: false })
  expect(marks('unread', '#ff0000')).toEqual({ ...unread, bar: true })
})

it('gives the color bar and the dot one slot that is the same in every state', () => {
  const slot = (state: 'idle' | 'needs-input' | 'unread') => {
    const { container, unmount } = render(<SessionStatusDotView branchStem="└─ " color="#ff0000" state={state} />)
    const mark = container.querySelector<HTMLElement>('[data-slot="session-color"]')!
    const seen = [mark.className, mark.parentElement?.childElementCount]
    unmount()

    return seen
  }

  expect(slot('unread')).toEqual(slot('idle'))
  expect(slot('needs-input')).toEqual(slot('idle'))
})
