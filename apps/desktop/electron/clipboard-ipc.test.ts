import { describe, expect, it, vi } from 'vitest'

import { CONCEALED_PASTEBOARD_TYPE, registerClipboardTextIpc } from './clipboard-ipc'

function register(platform: NodeJS.Platform, has: (format: string) => Promise<boolean>) {
  const handlers = new Map<string, (...args: unknown[]) => unknown>()
  const ipcMain = { handle: (channel: string, fn: (...args: unknown[]) => unknown) => void handlers.set(channel, fn) }
  const clipboard = { has: vi.fn(has), readText: vi.fn(async () => ''), writeText: vi.fn(async () => undefined) }

  registerClipboardTextIpc(ipcMain as never, clipboard as never, platform)

  return { clipboard, isDictation: () => handlers.get('hermes:clipboardIsDictation')!() as Promise<boolean> }
}

describe('hermes:clipboardIsDictation', () => {
  it('reports the macOS concealed-paste marker', async () => {
    const { clipboard, isDictation } = register('darwin', async format => format === CONCEALED_PASTEBOARD_TYPE)

    await expect(isDictation()).resolves.toBe(true)
    expect(clipboard.has).toHaveBeenCalledWith(CONCEALED_PASTEBOARD_TYPE)
  })

  it('is false off macOS and when the clipboard probe fails', async () => {
    await expect(register('linux', async () => true).isDictation()).resolves.toBe(false)
    await expect(register('darwin', async () => Promise.reject(new Error('x'))).isDictation()).resolves.toBe(false)
  })
})
