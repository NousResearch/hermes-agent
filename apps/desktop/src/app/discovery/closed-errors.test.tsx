import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { NotificationStack } from '@/components/notifications'
import { TooltipProvider } from '@/components/ui/tooltip'
import { $notifications, clearNotifications, notify } from '@/store/notifications'
import { setPortalPreferred } from '@/store/shell-variant'

import { NotificationBell } from './notification-tray'

let focused = true

beforeEach(() => {
  setPortalPreferred(true)
  vi.useFakeTimers()
  vi.spyOn(window.document, 'hasFocus').mockImplementation(() => focused)
  clearNotifications()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
  setPortalPreferred(false)
})

const pass = (ms: number) => void act(() => vi.advanceTimersByTime(ms))
const shown = () => $notifications.get().map(item => item.message)

const setFocused = (next: boolean) =>
  act(() => {
    focused = next
    window.dispatchEvent(new Event(next ? 'focus' : 'blur'))
  })

test('an error that needs nothing closes once it was on view, and is then unread in Notifications', () => {
  render(
    <MemoryRouter>
      <TooltipProvider>
        <NotificationStack />
        <NotificationBell />
      </TooltipProvider>
    </MemoryRouter>
  )
  void act(() => void notify({ detail: 'the whole reason', kind: 'error', message: 'Could not load the list' }))

  // Away from the window, then with the keyboard on it: its time does not run.
  setFocused(false)
  pass(60_000)
  setFocused(true)
  void act(() => screen.getByRole('button', { name: 'Dismiss notification' }).focus())
  pass(60_000)
  expect(shown()).toEqual(['Could not load the list'])

  void act(() => (window.document.activeElement as HTMLElement).blur())
  pass(11_000)
  expect(shown()).toEqual([])

  // Lost work and a button wait for the person.
  void act(() => void notify({ durationMs: 0, kind: 'warning', message: 'Your edit was not saved' }))
  pass(60_000)
  expect(shown()).toEqual(['Your edit was not saved'])

  fireEvent.click(screen.getByRole('button', { name: 'Notifications' }))
  const card = window.document.querySelector('[data-slot="notification-tray"] [data-category="error"]')
  expect(card?.textContent).toContain('Could not load the list')
  expect(card?.hasAttribute('data-unread')).toBe(true)
  expect(card?.textContent).toContain('the whole reason')
})
