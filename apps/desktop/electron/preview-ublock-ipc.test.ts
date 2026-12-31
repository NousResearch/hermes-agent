import { describe, expect, it, vi } from 'vitest'

import {
  type PreviewUblockBrowserWindow,
  registerPreviewUblockIpc
} from './preview-ublock-ipc'
import type { PreviewUblockRuntime } from './preview-ublock-runtime'

type IpcHandler = Parameters<Parameters<typeof registerPreviewUblockIpc>[0]['ipcMain']['handle']>[1]

function runtime(): PreviewUblockRuntime {
  return {
    dispose: vi.fn().mockResolvedValue(undefined),
    getBlockedRequestCount: vi.fn().mockReturnValue(0),
    getRequestBlockerBlockedRequestCount: vi.fn().mockReturnValue(0),
    getState: vi.fn().mockReturnValue({}),
    initialize: vi.fn().mockResolvedValue({}),
    loadRules: vi.fn().mockReturnValue(true),
    openPopup: vi.fn().mockResolvedValue(undefined),
    recordBlockedRequest: vi.fn(),
    registerGuest: vi.fn().mockReturnValue(true),
    setEnabled: vi.fn().mockResolvedValue({}),
    unregisterGuest: vi.fn()
  }
}

describe('preview uBlock IPC', () => {
  it('coerces the enable flag and opens the popup on the calling window', async () => {
    const handlers = new Map<string, IpcHandler>()
    const runtimeValue = runtime()
    const parent = {} as PreviewUblockBrowserWindow
    registerPreviewUblockIpc({
      browserWindowFromWebContents: () => parent,
      getRuntime: () => runtimeValue,
      ipcMain: { handle: (channel, handler) => handlers.set(channel, handler) }
    })

    const event = { sender: { id: 7 } }
    await handlers.get('hermes:preview-ublock:set-enabled')!(event, 'yes')
    await expect(handlers.get('hermes:preview-ublock:open-popup')!(event)).resolves.toEqual({ ok: true })

    expect(runtimeValue.setEnabled).toHaveBeenCalledWith(false)
    expect(runtimeValue.openPopup).toHaveBeenCalledWith(parent)
  })
})
