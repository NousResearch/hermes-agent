import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog'
import { Sheet, SheetContent, SheetTitle } from '@/components/ui/sheet'
import { TOAST_FLOOR_HEIGHT } from '@/lib/toast-floor'
import { clearNotifications, notify } from '@/store/notifications'
import { stubResizeObserver } from '@/test/jsdom'

import { InlineNotice, NotificationStack } from './notifications'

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
})

describe('notices while a sheet or dialog is open', () => {
  const onOpenChange = vi.fn()
  // Radix starts listening for outside presses, and answers them, a task later.
  const settle = () => act(() => new Promise(resolve => setTimeout(resolve, 10)))

  function press(target: HTMLElement) {
    fireEvent.pointerDown(target, { button: 0 })
    fireEvent.pointerUp(target, { button: 0 })
    fireEvent.click(target, { button: 0 })
  }

  function Page({ dialog = false, sheet = false }: { dialog?: boolean; sheet?: boolean }) {
    return (
      <>
        <NotificationStack />
        <Sheet onOpenChange={onOpenChange} open={sheet}>
          <SheetContent aria-describedby={undefined}>
            <SheetTitle>Agent</SheetTitle>
            <div data-sheet-footer="">
              <button type="button">Add agent</button>
            </div>
          </SheetContent>
        </Sheet>
        <Dialog onOpenChange={onOpenChange} open={dialog}>
          <DialogContent aria-describedby={undefined}>
            <DialogTitle>Name</DialogTitle>
          </DialogContent>
        </Dialog>
      </>
    )
  }

  beforeEach(() => {
    onOpenChange.mockClear()
    notify({ id: 'removed', kind: 'warning', message: 'Agent removed' })
  })

  afterEach(() => {
    vi.restoreAllMocks()
    cleanup()
    clearNotifications()
  })

  it.each(['sheet', 'dialog'] as const)('dismisses a notice without closing the open %s', async kind => {
    const { baseElement } = render(<Page {...{ [kind]: true }} />)
    await settle()
    press(screen.getByRole('button', { name: 'Dismiss notification' }))
    await waitFor(() => expect(screen.queryByText('Agent removed')).toBeNull())
    await settle()
    expect(onOpenChange).not.toHaveBeenCalled()

    press(baseElement.querySelector<HTMLElement>(`[data-slot="${kind}-overlay"]`)!)
    await settle()
    expect(onOpenChange).toHaveBeenCalledWith(false)
  })

  it("rests notices on an open sheet's footer, also with a dialog over it, and lets go after", async () => {
    vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockReturnValue(72)
    const { baseElement, rerender } = render(<Page />)
    const root = baseElement.ownerDocument.documentElement
    const floor = () => root.style.getPropertyValue(TOAST_FLOOR_HEIGHT)
    const stackHeight = () => root.style.getPropertyValue('--notice-stack-height')
    expect(floor()).toBe('')
    expect(stackHeight()).toBe('72px')

    for (const dialog of [false, true]) {
      rerender(<Page dialog={dialog} sheet />)
      await waitFor(() => expect(floor()).toBe('72px'))
      expect(root.hasAttribute('data-sheet-open')).toBe(true)
    }

    rerender(<Page />)
    await waitFor(() => expect(floor()).toBe(''))
    expect(root.hasAttribute('data-sheet-open')).toBe(false)

    act(clearNotifications)
    await waitFor(() => expect(stackHeight()).toBe(''))
    expect(root.hasAttribute('data-notice-stack')).toBe(false)
  })
})

// The shell sets user-select: none on <body>; only [data-selectable-text] opts back in (styles.css).
describe('error text people copy into a bug report', () => {
  afterEach(() => {
    cleanup()
    clearNotifications()
  })

  it('keeps a toast title, message and inline notice selectable, but not their buttons', () => {
    notify({
      durationMs: 0,
      id: 'err',
      kind: 'error',
      message: 'ECONNREFUSED 127.0.0.1:9119',
      title: 'Gateway unreachable'
    })
    render(
      <>
        <NotificationStack />
        <InlineNotice kind="error" title="Save failed">
          disk full
        </InlineNotice>
      </>
    )

    for (const text of ['Gateway unreachable', 'ECONNREFUSED 127.0.0.1:9119', 'Save failed', 'disk full']) {
      expect(screen.getByText(text).closest('[data-selectable-text="true"]'), text).not.toBeNull()
    }

    expect(screen.getByRole('button', { name: /Dismiss/ }).closest('[data-selectable-text="true"]')).toBeNull()
  })
})
