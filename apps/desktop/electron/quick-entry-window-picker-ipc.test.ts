import { EventEmitter } from 'node:events'

import type { BrowserWindow, DisplayMediaRequestHandlerHandlerRequest, Session, Streams } from 'electron'
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { installQuickEntryWindowPicker } from './quick-entry-window-picker-ipc'

const { getSources, handle, createView, enumerate } = vi.hoisted(() => ({
  getSources: vi.fn(),
  handle: vi.fn(),
  createView: vi.fn(),
  enumerate: vi.fn()
}))

vi.mock('electron', () => ({
  desktopCapturer: { getSources },
  ipcMain: { handle },
  nativeImage: { createFromBuffer: () => ({ resize: () => ({ toDataURL: () => 'preview' }) }) },
  WebContentsView: class {
    webContents = createView()
  }
}))
vi.mock('./window-below', () => ({ enumerateWindowsFrontToBack: enumerate }))

describe('Quick Entry selected window on Windows', () => {
  const platform = Object.getOwnPropertyDescriptor(process, 'platform')!
  const log = vi.fn<(line: string) => void>()

  // Electron is mocked, so every CI lane can check the Windows capture path.
  beforeAll(() => Object.defineProperty(process, 'platform', { ...platform, value: 'win32' }))
  afterAll(() => Object.defineProperty(process, 'platform', platform))

  const selected = { id: 'window:42:0' }
  const frame = {
    mainFrame: {},
    session: { setDisplayMediaRequestHandler: vi.fn<Session['setDisplayMediaRequestHandler']>() },
    loadURL: vi.fn(),
    executeJavaScript: vi.fn(),
    isDestroyed: () => false,
    close: vi.fn()
  }

  beforeEach(() => {
    vi.clearAllMocks()
    enumerate.mockResolvedValue([
      { app: 'Test', title: 'One', id: 42, pid: process.pid + 1, bounds: { width: 800, height: 600 } }
    ])
    getSources.mockResolvedValue([{ id: 'screen:42:0' }, { id: 'window:420:0' }, selected])
    createView.mockReturnValue(frame)
  })

  async function setup() {
    const sender = Object.assign(new EventEmitter(), { id: 7, mainFrame: {} })
    const win = Object.assign(new EventEmitter(), { webContents: sender })
    const picker = installQuickEntryWindowPicker(() => true, vi.fn(), log)
    picker.bind(win as unknown as BrowserWindow)
    const invoke = (name: string, value?: string) =>
      handle.mock.calls.findLast(([key]) => key === 'hermes:quick-entry:' + name)![1](
        { sender, senderFrame: sender.mainFrame },
        value
      )
    const { windows } = await invoke('windows')

    return { capture: () => invoke('capture-window', windows[0].id), hide: () => win.emit('hide') }
  }

  it('requests no thumbnails and grants only the selected window once to the isolated frame', async () => {
    const { capture, hide } = await setup()
    frame.executeJavaScript.mockImplementationOnce(async () => {
      const grant = frame.session.setDisplayMediaRequestHandler.mock.calls[0][0]!
      const reply = vi.fn<(streams: Streams | null) => void>()
      const request = {
        frame: frame.mainFrame,
        userGesture: true,
        videoRequested: true,
        audioRequested: false
      } as DisplayMediaRequestHandlerHandlerRequest

      grant({ ...request, frame: null }, reply)
      grant({ ...request, audioRequested: true }, reply)
      grant({ ...request, userGesture: false }, reply)
      grant(request, reply)
      grant(request, reply)
      expect(reply.mock.calls).toEqual([[null], [null], [null], [{ video: selected }], [null]])

      return new Uint8Array([137, 80, 78, 71])
    })

    const result = await capture()
    expect(getSources).toHaveBeenCalledExactlyOnceWith({
      types: ['window'],
      thumbnailSize: { width: 0, height: 0 },
      fetchWindowIcons: false
    })
    expect(result).toMatchObject({ ok: true, preview: 'preview' })
    expect(frame.close).toHaveBeenCalledOnce()
    expect(frame.session.setDisplayMediaRequestHandler).toHaveBeenLastCalledWith(null)
    expect(await capture()).toEqual({ ok: false, reason: 'expired' })
    hide()
  })

  it('opens no stream for a missing window and cancels a stalled frame when Quick Entry hides', async () => {
    const first = await setup()
    getSources.mockResolvedValueOnce([{ id: 'screen:42:0' }, { id: 'window:420:0' }])
    expect(await first.capture()).toEqual({ ok: false, reason: 'unavailable' })
    expect(createView).not.toHaveBeenCalled()
    expect(log).toHaveBeenCalledExactlyOnceWith(
      '[quick-entry] window not attached: the system does not offer this window for capture'
    )
    log.mockClear()

    const { capture, hide } = await setup()
    frame.executeJavaScript.mockImplementationOnce(() => {
      hide()

      return new Promise(() => {})
    })
    expect(await capture()).toEqual({ ok: false, reason: 'expired' })
    expect(frame.close).toHaveBeenCalledOnce()
    expect(frame.session.setDisplayMediaRequestHandler).toHaveBeenLastCalledWith(null)
    // Dismissing Quick Entry is not a failed pick.
    expect(log).not.toHaveBeenCalled()
  })

  it('logs what changed about a refused window without its title', async () => {
    const { capture, hide } = await setup()
    enumerate.mockResolvedValue([
      { app: 'Test', title: 'Private Journal', id: 42, pid: process.pid + 1, bounds: { width: 800, height: 600 } }
    ])
    expect(await capture()).toEqual({ ok: false, reason: 'unavailable' })
    expect(log.mock.calls).toEqual([['[quick-entry] window not attached: window changed after it was listed: title']])
    hide()
  })
})
