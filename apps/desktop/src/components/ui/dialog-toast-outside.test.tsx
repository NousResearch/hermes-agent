import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { flushSync } from 'react-dom'
import { afterEach, expect, it, vi } from 'vitest'

import { NotificationStack } from '@/components/notifications'
import { $notifications, type AppNotification, clearNotifications, notify } from '@/store/notifications'
import { $shellChoice } from '@/store/shell-variant'

import { Dialog, DialogContent, DialogTitle } from './dialog'
import { Sheet, SheetContent, SheetTitle } from './sheet'

// The classic shell has two toast stacks. The redesign, the default, draws every toast in one.
const STACKS: [name: string, redesign: boolean, placement: AppNotification['placement']][] = [
  ['classic top-center', false, 'default'],
  ['classic bottom-right', false, 'bottom-right'],
  ['redesign', true, 'default']
]

// Radix registers its outside-press listener on a zero timeout.
const settle = () => new Promise(resolve => setTimeout(resolve, 10))

async function renderUnderToasts(modal: ReactNode) {
  render(
    <>
      <NotificationStack />
      {modal}
    </>
  )
  await settle()
}

async function press(target: HTMLElement) {
  fireEvent.pointerDown(target, { button: 0 })
  fireEvent.pointerUp(target, { button: 0 })
  fireEvent.click(target)
  await settle()
}

afterEach(() => {
  cleanup()
  clearNotifications()
  $shellChoice.set(null)
  window.document.body.innerHTML = ''
})

it('stays open when the press lands on a toast above it', async () => {
  const toast = window.document.body.appendChild(window.document.createElement('div'))
  toast.setAttribute('data-toast-region', '')
  const onOpenChange = vi.fn()

  render(
    <Dialog onOpenChange={onOpenChange} open>
      <DialogContent>
        <DialogTitle>Connection</DialogTitle>
      </DialogContent>
    </Dialog>
  )

  await settle()
  await press(toast)

  expect(screen.getByText('Connection')).toBeTruthy()
  expect(onOpenChange).not.toHaveBeenCalledWith(false)
})

it('stays open when the press lands beside a toast’s button, and closes on the button', async () => {
  const onClick = vi.fn()
  notify({ action: { label: 'Open logs', onClick }, durationMs: 0, id: 'only', message: 'Connector failed' })
  const onOpenChange = vi.fn()

  await renderUnderToasts(
    <Dialog onOpenChange={onOpenChange} open>
      <DialogContent>
        <DialogTitle>Connection</DialogTitle>
      </DialogContent>
    </Dialog>
  )

  const button = screen.getByText('Open logs')
  await press(button.parentElement!)
  expect(onOpenChange).not.toHaveBeenCalledWith(false)
  await press(button)
  expect(onOpenChange).toHaveBeenCalledWith(false)
})

it.each(STACKS)('keeps a sheet open when a toast is closed on the %s stack', async (_name, redesign, placement) => {
  $shellChoice.set(redesign)
  notify({ durationMs: 0, id: 'only', message: 'Connector failed', placement })
  const onOpenChange = vi.fn()

  await renderUnderToasts(
    <Sheet onOpenChange={onOpenChange} open>
      <SheetContent aria-describedby={undefined}>
        <SheetTitle>Connection</SheetTitle>
      </SheetContent>
    </Sheet>
  )
  await press(screen.getByLabelText('Dismiss notification'))

  expect($notifications.get()).toHaveLength(0)
  expect(onOpenChange).not.toHaveBeenCalledWith(false)
})

it.each(STACKS)(
  'stays open when "Clear all" on the %s stack unmounts before the press is handled',
  async (_name, redesign, placement) => {
    $shellChoice.set(redesign)
    notify({ durationMs: 0, id: 'first', message: 'First', placement })
    notify({ durationMs: 0, id: 'second', message: 'Second', placement })
    const onOpenChange = vi.fn()

    await renderUnderToasts(
      <Dialog onOpenChange={onOpenChange} open>
        <DialogContent>
          <DialogTitle>Connection</DialogTitle>
        </DialogContent>
      </Dialog>
    )

    const clearAll = screen.getByText('Clear all')
    let unmountedMidClick = false

    // A real click commits React's update before the event reaches `document`, where Radix listens.
    window.document.documentElement.addEventListener(
      'click',
      () => {
        flushSync(() => {})
        unmountedMidClick = !clearAll.isConnected
      },
      { once: true }
    )
    await press(clearAll)

    expect(unmountedMidClick).toBe(true)
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
  }
)
