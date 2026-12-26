import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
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

  it.each(['action', 'secondaryAction'] as const)(
    'lets users retry when a toast returns before its %s finishes dismissing it',
    async slot => {
      const retry = vi.fn()
      const notice = { id: 'provider-auth', message: 'Sign in again', durationMs: 0 }
      notify({ ...notice, [slot]: { label: 'Refresh', onClick: vi.fn() } })
      render(<NotificationStack />)
      fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))

      // A provider can report the same failure again before the departing card unmounts.
      act(() => {
        notify({ ...notice, [slot]: { label: 'Retry', onClick: retry } })
      })
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

      expect(retry).toHaveBeenCalledOnce()
      await waitFor(() => expect(screen.queryByText(notice.message)).toBeNull())
    }
  )

  it('lets users close a toast that returns while Refresh is dismissing it', async () => {
    const onDismiss = vi.fn()
    const notice = { id: 'provider-auth', message: 'Sign in again', durationMs: 0 }
    notify({ ...notice, secondaryAction: { label: 'Refresh', onClick: vi.fn() } })
    render(<NotificationStack />)
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))

    act(() => {
      notify({ ...notice, onDismiss })
    })
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss notification' }))

    expect(onDismiss).toHaveBeenCalledOnce()
    await waitFor(() => expect(screen.queryByText(notice.message)).toBeNull())
  })

  it('preserves focus when a visible toast is updated in place', () => {
    const notice = { id: 'provider-auth', action: { label: 'Sign in', onClick: vi.fn() }, durationMs: 0 }
    notify({ ...notice, message: 'Checking sign-in' })
    render(<NotificationStack />)
    const button = screen.getByRole('button', { name: 'Sign in' })
    button.focus()

    act(() => {
      notify({ ...notice, message: 'Sign in again' })
    })

    expect(screen.getByText('Sign in again')).toBeTruthy()
    expect(button.ownerDocument.activeElement).toBe(screen.getByRole('button', { name: 'Sign in' }))
  })
})
