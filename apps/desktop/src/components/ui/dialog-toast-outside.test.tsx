import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { flushSync } from 'react-dom'
import { afterEach, expect, it, vi } from 'vitest'

import { NotificationStack } from '@/components/notifications'
import { clearNotifications, notify } from '@/store/notifications'

import { Dialog, DialogContent, DialogTitle } from './dialog'

afterEach(() => {
  cleanup()
  clearNotifications()
  document.body.innerHTML = ''
})

it('stays open when the press lands on a toast above it', async () => {
  const toast = document.body.appendChild(document.createElement('div'))
  toast.setAttribute('data-toast-region', '')
  const onOpenChange = vi.fn()

  render(
    <Dialog onOpenChange={onOpenChange} open>
      <DialogContent>
        <DialogTitle>Connection</DialogTitle>
      </DialogContent>
    </Dialog>
  )

  // Radix registers its outside-press listener on a zero timeout.
  await new Promise(resolve => setTimeout(resolve, 10))
  fireEvent.pointerDown(toast, { button: 0 })
  fireEvent.pointerUp(toast, { button: 0 })
  fireEvent.click(toast)
  await new Promise(resolve => setTimeout(resolve, 10))

  expect(screen.getByText('Connection')).toBeTruthy()
  expect(onOpenChange).not.toHaveBeenCalledWith(false)
})

it.each(['default', 'bottom-right'] as const)(
  'stays open when "Clear all" on the %s stack unmounts before the press is handled',
  async placement => {
    notify({ durationMs: 0, id: 'first', message: 'First', placement })
    notify({ durationMs: 0, id: 'second', message: 'Second', placement })
    const onOpenChange = vi.fn()

    render(
      <>
        <NotificationStack />
        <Dialog onOpenChange={onOpenChange} open>
          <DialogContent>
            <DialogTitle>Connection</DialogTitle>
          </DialogContent>
        </Dialog>
      </>
    )

    await new Promise(resolve => setTimeout(resolve, 10))
    const clearAll = screen.getByText('Clear all')
    let unmountedMidClick = false

    // A real click commits React's update before the event reaches `document`, where Radix listens.
    document.documentElement.addEventListener(
      'click',
      () => {
        flushSync(() => {})
        unmountedMidClick = !clearAll.isConnected
      },
      { once: true }
    )
    fireEvent.pointerDown(clearAll, { button: 0 })
    fireEvent.pointerUp(clearAll, { button: 0 })
    fireEvent.click(clearAll)
    await new Promise(resolve => setTimeout(resolve, 10))

    expect(unmountedMidClick).toBe(true)
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
  }
)
