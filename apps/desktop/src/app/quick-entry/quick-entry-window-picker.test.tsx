// @vitest-environment jsdom
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'

import { QuickEntryWindowPicker } from './quick-entry-window-picker'

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      settings: {
        quickEntry: {
          windowCaptureFailed: 'Capture failed',
          windowExpired: 'List expired',
          windowPermission: 'Permission needed',
          windowX11FrameUnavailable: 'Cannot verify X11 frames'
        }
      }
    }
  })
}))

it('explains why a non-reparenting X11 session offers no capture', async () => {
  const host = window.document.createElement('div')
  const root = createRoot(host)
  const listWindows = async () => ({ ok: false, reason: 'x11-frame-unavailable' })
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('hermesDesktop', { quickEntry: { listWindows } })
  try {
    await act(async () => root.render(<QuickEntryWindowPicker onCancel={vi.fn()} onPicked={vi.fn()} />))
    expect(host.querySelector('[role="alert"]')?.textContent).toBe('Cannot verify X11 frames')
  } finally {
    await act(async () => root.unmount())
    vi.unstubAllGlobals()
  }
})

it.each([
  ['unavailable', 'Capture failed'],
  ['screen-permission', 'Permission needed'],
  ['expired', 'List expired'],
  ['rejected', 'Capture failed']
])('replaces spent choices once after %s and waits for a new selection', async (reason, notice) => {
  const host = window.document.createElement('div')
  const root = createRoot(host)
  const picked = vi.fn()
  const fresh = { id: 'new', label: 'Notes' }
  const retry = Promise.withResolvers<unknown>()
  const listWindows = vi
    .fn()
    .mockResolvedValueOnce({
      ok: true,
      windows: [
        { id: 'first', label: 'Calendar' },
        { id: 'spent', label: 'Notes' }
      ]
    })
    .mockReturnValueOnce(retry.promise)
  const captureWindow = vi
    .fn()
    .mockImplementationOnce(async () => {
      if (reason === 'rejected') {
        throw new Error('IPC rejected')
      }

      return { ok: false, reason }
    })
    .mockResolvedValueOnce({ ok: true, attachmentId: 'image', label: fresh.label, preview: 'preview' })

  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('hermesDesktop', { quickEntry: { captureWindow, listWindows } })
  try {
    await act(async () => root.render(<QuickEntryWindowPicker onCancel={vi.fn()} onPicked={picked} />))
    await act(async () => host.querySelector('button')!.click())
    expect(host.querySelector('button')).toBeNull()
    await act(async () => retry.resolve({ ok: true, windows: [fresh] }))
    expect(host.querySelector('[role="alert"]')?.textContent).toBe(notice)
    expect(captureWindow).toHaveBeenCalledTimes(1)
    expect(picked).not.toHaveBeenCalled()
    await act(async () => host.querySelector('button')!.click())
    expect(captureWindow.mock.calls).toEqual([['first'], ['new']])
    expect(picked).toHaveBeenCalledWith({ id: 'image', label: 'Notes', preview: 'preview' })
    expect(listWindows).toHaveBeenCalledTimes(2)
  } finally {
    await act(async () => root.unmount())
    vi.unstubAllGlobals()
  }
})

it('refreshes stale choices and releases a late capture after Escape without attaching it', async () => {
  const { document } = window
  const host = document.createElement('div')
  document.body.append(host)
  const root = createRoot(host)
  const close = () => root.render(null)
  const picked = vi.fn()
  const releaseWindow = vi.fn()
  const listWindows = vi.fn(async () => ({ ok: true, windows: [{ id: '1', label: 'Invoice' }] }))
  let finish!: (value: unknown) => void
  const captureWindow = vi
    .fn()
    .mockResolvedValueOnce({ ok: false, reason: 'expired' })
    .mockImplementationOnce(
      () =>
        new Promise(resolve => {
          finish = resolve
        })
    )

  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('hermesDesktop', { quickEntry: { captureWindow, listWindows, releaseWindow } })
  try {
    await act(async () => root.render(<QuickEntryWindowPicker onCancel={close} onPicked={picked} />))
    await act(async () => {
      host
        .querySelector('input')!
        .dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Enter', isComposing: true, keyCode: 229 }))
    })
    expect.soft(captureWindow).not.toHaveBeenCalled()
    await act(async () => host.querySelector('button')!.click())
    expect.soft(listWindows).toHaveBeenCalledTimes(2)
    await act(async () => host.querySelector('button')!.click())
    await act(async () => {
      host.querySelector('button')!.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Escape' }))
    })
    await act(async () => finish({ ok: true, attachmentId: 'late' }))
    expect(picked).not.toHaveBeenCalled()
    expect(releaseWindow).toHaveBeenCalledWith('late')
  } finally {
    await act(async () => root.unmount())
    host.remove()
    vi.unstubAllGlobals()
  }
})
