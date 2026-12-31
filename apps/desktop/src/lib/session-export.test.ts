// @vitest-environment jsdom

import { beforeEach, describe, expect, it, vi } from 'vitest'

import { exportSession } from './session-export'

const mocks = vi.hoisted(() => ({
  downloadBlob: vi.fn<(blob: Blob, filename: string) => void>(),
  getAllSessionMessages: vi.fn(),
  notify: vi.fn(),
  notifyError: vi.fn()
}))

vi.mock('@/hermes', () => ({ getAllSessionMessages: mocks.getAllSessionMessages }))
vi.mock('@/i18n', () => ({ translateNow: (key: string) => key }))
vi.mock('@/lib/download', () => ({ downloadBlob: mocks.downloadBlob }))
vi.mock('@/store/notifications', () => ({ notify: mocks.notify, notifyError: mocks.notifyError }))

interface SaveRequest {
  content: string
  defaultPath: string
  filters?: unknown
}

interface SaveResult {
  canceled?: boolean
  path?: string
  saved: boolean
}

const setDesktopBridge = (bridge: unknown) => {
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = bridge
}

const exportedToast = { kind: 'success', message: 'desktop.sessionExported', durationMs: 2_000 }

beforeEach(() => {
  vi.clearAllMocks()
  mocks.getAllSessionMessages.mockResolvedValue({ messages: [{ content: 'hi', role: 'user' }] })
  setDesktopBridge(undefined)
})

describe('exportSession', () => {
  it('HADESK-1305: announces the export only once the desktop save dialog reports a written file', async () => {
    const { promise: dialogAnswer, resolve: answerDialog } = Promise.withResolvers<SaveResult>()
    const saveTextFileAs = vi.fn((_request: SaveRequest) => dialogAnswer)

    setDesktopBridge({ saveTextFileAs })

    const exportDone = exportSession('s1', { title: 'My Chat' })

    await vi.waitFor(() => expect(saveTextFileAs).toHaveBeenCalledTimes(1))

    expect(mocks.notify).not.toHaveBeenCalled()

    const request = saveTextFileAs.mock.calls[0][0]

    expect(request.defaultPath).toBe('my-chat-s1.json')
    expect(JSON.parse(request.content)).toMatchObject({ message_count: 1, session_id: 's1', title: 'My Chat' })

    answerDialog({ path: '/tmp/my-chat-s1.json', saved: true })
    await exportDone

    expect(mocks.notify).toHaveBeenCalledWith(exportedToast)
    expect(mocks.downloadBlob).not.toHaveBeenCalled()
  })

  it('HADESK-1305: stays silent when the save dialog is cancelled', async () => {
    const saveTextFileAs = vi.fn(async (_request: SaveRequest): Promise<SaveResult> => ({
      canceled: true,
      saved: false
    }))

    setDesktopBridge({ saveTextFileAs })

    await exportSession('s1')

    expect(saveTextFileAs).toHaveBeenCalledTimes(1)
    expect(mocks.notify).not.toHaveBeenCalled()
    expect(mocks.notifyError).not.toHaveBeenCalled()
    expect(mocks.downloadBlob).not.toHaveBeenCalled()
  })

  it('falls back to a browser download where no save bridge exists', async () => {
    await exportSession('s1')

    expect(mocks.downloadBlob).toHaveBeenCalledWith(expect.any(Blob), 'session-s1.json')
    expect(mocks.notify).toHaveBeenCalledWith(exportedToast)
  })

  it('HADESK-1305: downloads a multibyte transcript the desktop writer would refuse as too large', async () => {
    const saveTextFileAs = vi.fn(async (_request: SaveRequest): Promise<SaveResult> => ({
      path: '/tmp/chat.json',
      saved: true
    }))

    mocks.getAllSessionMessages.mockResolvedValue({
      messages: Array.from({ length: 2400 }, () => ({ content: '文'.repeat(10_000), role: 'tool' }))
    })
    setDesktopBridge({ saveTextFileAs })

    await exportSession('s1')

    expect(saveTextFileAs).not.toHaveBeenCalled()
    expect(mocks.notify).not.toHaveBeenCalled()

    const [blob, downloadedFilename] = mocks.downloadBlob.mock.calls[0]

    expect(downloadedFilename).toBe('session-s1.json')
    expect(blob.size).toBeGreaterThan(64 * 1024 * 1024)
  })
})
