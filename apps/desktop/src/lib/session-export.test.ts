// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getAllSessionMessages } from '@/hermes'
import { translateNow } from '@/i18n'
import { $notifications, clearNotifications } from '@/store/notifications'

import { exportSession } from './session-export'

vi.mock('@/hermes', () => ({
  getAllSessionMessages: vi.fn()
}))

const MESSAGES = [{ role: 'user', content: 'hello' }]

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })

  return { promise, resolve, reject }
}

beforeEach(() => {
  clearNotifications()
  vi.mocked(getAllSessionMessages).mockResolvedValue({
    session_id: 'sess-12345678',
    messages: MESSAGES as never
  })
})

afterEach(() => {
  clearNotifications()
  vi.unstubAllGlobals()
  vi.mocked(getAllSessionMessages).mockReset()
})

describe('exportSession', () => {
  it('waits for saveTextFileAs and notifies success only after the file is saved', async () => {
    const save = deferred<{ canceled?: boolean; path?: string; saved: boolean }>()
    const saveTextFileAs = vi.fn<NonNullable<Window['hermesDesktop']['saveTextFileAs']>>(() => save.promise)
    vi.stubGlobal('hermesDesktop', { saveTextFileAs })

    const pending = exportSession('sess-12345678', { profile: 'work', title: 'My Chat' })

    await vi.waitFor(() => expect(saveTextFileAs).toHaveBeenCalledTimes(1))
    expect(getAllSessionMessages).toHaveBeenCalledWith('sess-12345678', 'work')
    expect($notifications.get()).toEqual([])

    const [request] = saveTextFileAs.mock.calls[0]

    expect(request.defaultPath).toBe('my-chat-sess-123.json')
    expect(request.filters).toEqual([{ name: 'JSON', extensions: ['json'] }])
    expect(request.title).toBe(translateNow('commandCenter.exportSession'))
    expect(JSON.parse(request.content)).toMatchObject({
      session_id: 'sess-12345678',
      title: 'My Chat',
      message_count: 1,
      messages: MESSAGES
    })

    save.resolve({ saved: true, path: '/home/u/Documents/my-chat-sess-123.json' })
    await pending

    expect($notifications.get()).toHaveLength(1)
    expect($notifications.get()[0]).toMatchObject({
      kind: 'success',
      message: translateNow('desktop.sessionExported')
    })
  })

  it('shows a neutral cancelled notice instead of success when the save dialog is cancelled', async () => {
    const saveTextFileAs = vi.fn(async () => ({ saved: false, canceled: true }))
    vi.stubGlobal('hermesDesktop', { saveTextFileAs })

    await exportSession('sess-12345678', { title: 'My Chat' })

    expect(saveTextFileAs).toHaveBeenCalledTimes(1)
    expect($notifications.get()).toHaveLength(1)
    expect($notifications.get()[0]).toMatchObject({
      kind: 'info',
      message: translateNow('promptNotices.desktopCommands.saveCancelled')
    })
  })

  it('shows an error notice instead of success when saving fails', async () => {
    const saveTextFileAs = vi.fn(async () => {
      throw new Error('EACCES: permission denied')
    })
    vi.stubGlobal('hermesDesktop', { saveTextFileAs })

    await exportSession('sess-12345678', { title: 'My Chat' })

    expect($notifications.get()).toHaveLength(1)
    expect($notifications.get()[0]).toMatchObject({
      kind: 'error',
      title: translateNow('desktop.sessionExportFailed'),
      message: 'EACCES: permission denied'
    })
  })

  it('falls back to a browser blob download when saveTextFileAs is unavailable', async () => {
    vi.stubGlobal('hermesDesktop', {})
    const createObjectURL = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:test-export')
    const revokeObjectURL = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => undefined)
    const clicks: string[] = []
    const origCreate = document.createElement.bind(document)
    const createElement = vi.spyOn(document, 'createElement').mockImplementation(((tag: string) => {
      const el = origCreate(tag)

      if (tag === 'a') {
        el.click = () => clicks.push((el as HTMLAnchorElement).download)
      }

      return el
    }) as typeof document.createElement)

    try {
      await exportSession('sess-12345678', { title: 'My Chat' })

      expect(createObjectURL).toHaveBeenCalledTimes(1)
      expect(clicks).toEqual(['my-chat-sess-123.json'])
      expect(revokeObjectURL).toHaveBeenCalledWith('blob:test-export')
      expect($notifications.get()).toHaveLength(1)
      expect($notifications.get()[0]).toMatchObject({
        kind: 'success',
        message: translateNow('desktop.sessionExported')
      })
    } finally {
      createObjectURL.mockRestore()
      revokeObjectURL.mockRestore()
      createElement.mockRestore()
    }
  })
})
