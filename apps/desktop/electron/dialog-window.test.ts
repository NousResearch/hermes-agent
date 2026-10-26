import { describe, expect, it, vi } from 'vitest'

import {
  resolveDialogParentWindow,
  showOpenDialogForWindow,
  showSaveDialogForWindow,
  windowFromIpcEvent
} from './dialog-window'

describe('dialog-window helpers', () => {
  it('prefers a live invoking window over the fallback main window', () => {
    const caller = { id: 2, isDestroyed: () => false }
    const primary = { id: 1, isDestroyed: () => false }

    expect(resolveDialogParentWindow(caller, primary)).toBe(caller)
  })

  it('falls back to mainWindow when the invoking window is destroyed or missing', () => {
    const destroyed = { id: 2, isDestroyed: () => true }
    const primary = { id: 1, isDestroyed: () => false }

    expect(resolveDialogParentWindow(destroyed, primary)).toBe(primary)
    expect(resolveDialogParentWindow(null, primary)).toBe(primary)
    expect(resolveDialogParentWindow(destroyed, { id: 3, isDestroyed: () => true })).toBeNull()
  })

  it('routes open and save dialogs with parent window when available and without when none is live', async () => {
    const caller = { id: 2, isDestroyed: () => false }
    const primary = { id: 1, isDestroyed: () => false }
    const showOpenDialog = vi.fn(async () => ({ canceled: true, filePaths: [] }))
    const showSaveDialog = vi.fn(async () => ({ canceled: true }))

    await showOpenDialogForWindow({ showOpenDialog } as any, { title: 'Open' }, caller, primary)
    expect(showOpenDialog).toHaveBeenCalledWith(caller, { title: 'Open' })

    await showSaveDialogForWindow({ showSaveDialog } as any, { title: 'Save' }, null, primary)
    expect(showSaveDialog).toHaveBeenCalledWith(primary, { title: 'Save' })

    await showSaveDialogForWindow({ showSaveDialog } as any, { title: 'Detached' }, null, null)
    expect(showSaveDialog).toHaveBeenLastCalledWith({ title: 'Detached' })
  })

  it('resolves the sender window from an IPC event', () => {
    const sender = { id: 99 }
    const win = { id: 7 }
    const fromWebContents = vi.fn(() => win)

    expect(windowFromIpcEvent({ sender }, fromWebContents)).toBe(win)
    expect(fromWebContents).toHaveBeenCalledWith(sender)
    expect(windowFromIpcEvent({}, fromWebContents)).toBeNull()
  })
})
