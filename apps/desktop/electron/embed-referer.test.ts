import { describe, expect, it, vi } from 'vitest'

type RequestHandler = (
  webContents: unknown,
  permission: string,
  callback: (granted: boolean) => void,
  details: unknown
) => void
type CheckHandler = (webContents: unknown, permission: string, origin: string, details: unknown) => boolean

const h = vi.hoisted(() => ({
  check: null as CheckHandler | null,
  partitions: [] as string[],
  request: null as RequestHandler | null
}))

vi.mock('electron', () => ({
  session: {
    fromPartition: (partition: string) => {
      h.partitions.push(partition)

      return {
        setPermissionCheckHandler: (handler: CheckHandler) => (h.check = handler),
        setPermissionRequestHandler: (handler: RequestHandler) => (h.request = handler),
        webRequest: { onBeforeSendHeaders: () => undefined }
      }
    }
  }
}))

const { installEmbedReferer } = await import('./embed-referer')

describe('installEmbedReferer', () => {
  it('gives the embed partition fullscreen and no other permission', () => {
    installEmbedReferer()

    expect(h.partitions).toEqual(['persist:hermes-embed'])

    for (const permission of ['notifications', 'clipboard-read', 'media', 'geolocation', 'openExternal']) {
      const callback = vi.fn()
      h.request!({}, permission, callback, {})
      expect(callback).toHaveBeenCalledWith(false)
      expect(h.check!({}, permission, 'https://www.youtube.com', {})).toBe(false)
    }

    const fullscreen = vi.fn()
    h.request!({}, 'fullscreen', fullscreen, {})
    expect(fullscreen).toHaveBeenCalledWith(true)
    expect(h.check!({}, 'automatic-fullscreen', 'https://www.youtube.com', {})).toBe(true)
  })
})
