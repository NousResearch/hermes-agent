import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { clearNotifications, notify } from '@/store/notifications'
import { stubResizeObserver } from '@/test/jsdom'

import { NotificationStack } from './notifications'

beforeAll(stubResizeObserver)

describe('toast titles', () => {
  beforeEach(() => {
    clearNotifications()
  })

  afterEach(() => {
    cleanup()
    clearNotifications()
  })

  it.each(['default', 'bottom-right'] as const)(
    'caps the %s toast stack at one back edge and keeps older notifications reachable',
    async placement => {
      for (let index = 0; index < 7; index++) {
        notify({ id: `notice-${index}`, message: `Notice ${index}`, placement, durationMs: 0 })
      }

      render(<NotificationStack />)
      expect(screen.getAllByRole('status')).toHaveLength(1)
      expect(document.querySelectorAll('[data-slot="card-stack-edge"]')).toHaveLength(1)
      fireEvent.click(screen.getByRole('button', { name: /Show.*6/ }))
      expect(screen.getByText('Notice 0')).toBeTruthy()
      expect(screen.getAllByRole('status')).toHaveLength(7)
      fireEvent.click(screen.getAllByRole('button', { name: /Dismiss/ })[0])
      await waitFor(() => expect(screen.queryByText('Notice 6')).toBeNull())
    }
  )

  it('keeps Details collapsed and an action click dismissing its own toast by default', async () => {
    const onClick = vi.fn()
    notify({ action: { label: 'Retry', onClick }, detail: 'stack trace', kind: 'error', message: 'It failed' })
    render(<NotificationStack />)

    expect(screen.getByText('Details').closest('details')?.open).toBe(false)
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(screen.queryByText('It failed')).toBeNull())
    expect(onClick).toHaveBeenCalledOnce()
  })

  it.each([
    ['Dismiss notification', 'user'],
    ['Go', 'action'],
    ['Later', 'action']
  ])('tells the toast’s owner how it left: %s is %s', async (button, reason) => {
    const onDismiss = vi.fn()
    notify({
      action: { label: 'Go', onClick: () => {} },
      durationMs: 0,
      message: 'Reminder',
      onDismiss,
      secondaryAction: { label: 'Later', onClick: () => {} }
    })
    render(<NotificationStack />)
    fireEvent.click(screen.getByRole('button', { name: button }))
    await waitFor(() => expect(onDismiss.mock.calls).toEqual([[reason]]))
  })

  it('tells an expiry and a clear by the app apart from a person closing it', () => {
    vi.useFakeTimers()

    try {
      const [expired, cleared] = [vi.fn(), vi.fn()]
      notify({ durationMs: 10, message: 'a', onDismiss: expired })
      notify({ durationMs: 0, message: 'b', onDismiss: cleared })
      vi.advanceTimersByTime(10)
      clearNotifications()
      expect([expired.mock.calls, cleared.mock.calls]).toEqual([[['timeout']], [['programmatic']]])
    } finally {
      vi.useRealTimers()
    }
  })
})
