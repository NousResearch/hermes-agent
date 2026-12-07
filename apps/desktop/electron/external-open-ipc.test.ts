import { expect, it, vi } from 'vitest'

import { registerExternalOpenIpc } from './external-open-ipc'

const { handle, fromWebContents } = vi.hoisted(() => ({
  handle: vi.fn(),
  fromWebContents: vi.fn()
}))

vi.mock('electron', () => ({
  BrowserWindow: { fromWebContents },
  ipcMain: { handle }
}))

it('only opens Obsidian from the native Desktop main frame', async () => {
  const openExternal = vi.fn(async () => {})
  registerExternalOpenIpc({
    isWsl: false,
    spawn: vi.fn(),
    openExternal,
    openFile: vi.fn(),
    openLocalPath: vi.fn(),
    notifyFailure: vi.fn(),
    log: vi.fn()
  })

  const callback = (channel: string) => {
    const entry = handle.mock.calls.find(([name]) => name === channel)

    if (!entry) {
      throw new Error(`Missing IPC handler: ${channel}`)
    }

    return entry[1]
  }
  const uri = 'obsidian://open?vault=Example%20Vault&file=Projects%2FRelease%20Notes.md'
  const mainFrame = {}
  const sender = { mainFrame }
  const noteHandler = callback('hermes:openObsidianNote')
  const previewHandler = callback('hermes:openPreviewInBrowser')

  fromWebContents.mockReturnValue(null)
  await noteHandler({ sender, senderFrame: mainFrame }, uri)
  fromWebContents.mockReturnValue({})
  await noteHandler({ sender, senderFrame: {} }, uri)
  await expect(previewHandler({ sender, senderFrame: mainFrame }, uri)).rejects.toThrow('Invalid preview URL')
  expect(openExternal).not.toHaveBeenCalled()

  await noteHandler({ sender, senderFrame: mainFrame }, uri)
  expect(openExternal).toHaveBeenCalledExactlyOnceWith(uri)
})
