import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { Dialog, DialogContent, DialogTitle } from './dialog'

afterEach(() => {
  cleanup()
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
