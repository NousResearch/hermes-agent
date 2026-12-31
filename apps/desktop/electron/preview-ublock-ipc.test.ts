import type { Session } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import {
  type PreviewUblockBrowserWindow,
  registerPreviewUblockIpc
} from './preview-ublock-ipc'
import type { PreviewUblockRuntime } from './preview-ublock-runtime'

type IpcHandler = Parameters<Parameters<typeof registerPreviewUblockIpc>[0]['ipcMain']['handle']>[1]

function runtime(): PreviewUblockRuntime {
  return {
    attachSession: vi.fn(),
    dispose: vi.fn().mockResolvedValue(undefined),
    getBlockedRequestCount: vi.fn().mockReturnValue(0),
    getRequestBlockerBlockedRequestCount: vi.fn().mockReturnValue(0),
    getState: vi.fn().mockReturnValue({}),
    initialize: vi.fn().mockResolvedValue({}),
    loadRules: vi.fn().mockReturnValue(true),
    openPopup: vi.fn().mockResolvedValue(undefined),
    readRulesets: vi.fn().mockResolvedValue(undefined),
    refreshRulesets: vi.fn().mockResolvedValue(undefined),
    recordBlockedRequest: vi.fn(),
    registerGuest: vi.fn().mockReturnValue(true),
    setEnabled: vi.fn().mockResolvedValue({}),
    unregisterGuest: vi.fn()
  }
}

describe('preview uBlock IPC', () => {
  it('coerces the enable flag and opens the popup in the calling tab session', async () => {
    const handlers = new Map<string, IpcHandler>()
    const runtimeValue = runtime()
    const parent = {} as PreviewUblockBrowserWindow
    const owner = { id: 7 }
    const session = {} as Session
    registerPreviewUblockIpc({
      browserWindowFromWebContents: () => parent,
      getRuntime: () => runtimeValue,
      ipcMain: { handle: (channel, handler) => handlers.set(channel, handler) },
      webContentsFromId: id =>
        id === 12 ? { getType: () => 'webview', hostWebContents: owner, isDestroyed: () => false, session } : null
    })

    const event = { sender: owner }
    const open = handlers.get('hermes:preview-ublock:open-popup')!
    await handlers.get('hermes:preview-ublock:set-enabled')!(event, 'yes')
    await expect(open(event, 12)).resolves.toEqual({ ok: true })
    await expect(open({ sender: { id: 8 } }, 12)).rejects.toThrow('could not be opened')

    expect(runtimeValue.setEnabled).toHaveBeenCalledWith(false)
    expect(runtimeValue.openPopup).toHaveBeenCalledExactlyOnceWith(parent, session)
  })
})
