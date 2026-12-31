import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { NotificationStack } from '@/components/notifications'
import { TooltipProvider } from '@/components/ui/tooltip'
import { $closedErrors } from '@/store/closed-errors'
import { wipeSessionListsForGatewaySwitch } from '@/store/gateway-switch'
import { $notifications, clearNotifications, notify } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { setPortalPreferred } from '@/store/shell-variant'

import { NotificationBell } from './notification-tray'

let focused = true
let focusRing = true

beforeEach(() => {
  setPortalPreferred(true)
  vi.useFakeTimers()
  vi.spyOn(window.document, 'hasFocus').mockImplementation(() => focused)
  clearNotifications()

  // jsdom guesses :focus-visible from the events it happened to see; the rig scenario has the real one.
  const querySelector = Element.prototype.querySelector
  vi.spyOn(Element.prototype, 'querySelector').mockImplementation(function (this: Element, selector: string) {
    return querySelector.call(this, selector !== ':focus-visible' ? selector : focusRing ? ':focus' : ':not(*)')
  })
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

  // A mouse click leaves focus on the button it pressed; that is nobody waiting there.
  focusRing = false
  expect(window.document.activeElement?.getAttribute('aria-label')).toBe('Dismiss notification')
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

test('errors of one gateway do not reach the next; another agent on the same gateway keeps them', () => {
  void act(() => void notify({ kind: 'error', message: 'closed' }))
  void act(() => clearNotifications())
  void act(() => $activeGatewayProfile.set('other'))
  expect($closedErrors.get().map(error => error.notification.message)).toContain('closed')

  void act(() => void notify({ kind: 'error', message: 'still open' }))
  void act(() => wipeSessionListsForGatewaySwitch())
  void act(() => $activeGatewayProfile.set('default'))
  expect($closedErrors.get()).toEqual([])
})
