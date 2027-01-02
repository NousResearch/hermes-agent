import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { type AppNotification, clearNotifications, notify } from '@/store/notifications'
import { stubResizeObserver } from '@/test/jsdom'

import { NotificationStack } from './notifications'
import { Dialog, DialogContent, DialogTitle } from './ui/dialog'
import { Popover, PopoverContent, PopoverTrigger } from './ui/popover'
import { Sheet, SheetContent, SheetTitle } from './ui/sheet'

beforeAll(stubResizeObserver)
beforeEach(clearNotifications)
afterEach(() => {
  cleanup()
  clearNotifications()
})

const flushTimers = () => new Promise(resolve => setTimeout(resolve, 10))

const SURFACES = {
  dialog: (onOpenChange: (open: boolean) => void) => (
    <Dialog onOpenChange={onOpenChange} open>
      <DialogContent>
        <DialogTitle>Panel</DialogTitle>
      </DialogContent>
    </Dialog>
  ),
  popover: (onOpenChange: (open: boolean) => void) => (
    <Popover onOpenChange={onOpenChange} open>
      <PopoverTrigger>Open</PopoverTrigger>
      <PopoverContent>Panel</PopoverContent>
    </Popover>
  ),
  sheet: (onOpenChange: (open: boolean) => void) => (
    <Sheet onOpenChange={onOpenChange} open>
      <SheetContent>
        <SheetTitle>Panel</SheetTitle>
      </SheetContent>
    </Sheet>
  )
}

function press(target: Element) {
  fireEvent.pointerDown(target, { button: 0 })
  fireEvent.pointerUp(target, { button: 0 })
  fireEvent.click(target, { button: 0 })
}

async function openUnderError(surface: keyof typeof SURFACES, action?: AppNotification['action']) {
  const onOpenChange = vi.fn()
  notify({ action, durationMs: 0, kind: 'error', message: 'It failed' })
  render(
    <>
      {SURFACES[surface](onOpenChange)}
      <NotificationStack />
    </>
  )
  // Radix arms its outside-press listener in a timer.
  await flushTimers()

  return onOpenChange
}

it.each(['dialog', 'popover', 'sheet'] as const)(
  'a press on an error toast, or its close button, leaves the %s under it open',
  async surface => {
    const onOpenChange = await openUnderError(surface)

    press(screen.getByText('It failed'))
    press(screen.getByLabelText('Dismiss notification'))
    await waitFor(() => expect(screen.queryByText('It failed')).toBeNull())
    await flushTimers()
    expect(onOpenChange).not.toHaveBeenCalled()

    press(window.document.body)
    await flushTimers()
    expect(onOpenChange).toHaveBeenCalledWith(false)
  }
)

it.each(['dialog', 'sheet'] as const)('Escape closes the %s and leaves the error toast', async surface => {
  const onOpenChange = await openUnderError(surface)

  fireEvent.keyDown(window.document.body, { key: 'Escape' })
  expect(onOpenChange).toHaveBeenCalledExactlyOnceWith(false)
  await flushTimers()
  expect(screen.getByText('It failed')).toBeTruthy()
})

it('the toast’s own action still closes the dialog, which could cover where it leads', async () => {
  const onClick = vi.fn()
  const onOpenChange = await openUnderError('dialog', { label: 'Open it', onClick })

  press(screen.getByText('Open it'))
  await waitFor(() => expect(onClick).toHaveBeenCalledOnce())
  await flushTimers()
  expect(onOpenChange).toHaveBeenCalledWith(false)
})
