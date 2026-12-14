import type { Session } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import { installPreviewGuestPermissionPolicy, isPreviewGuestPermissionAllowed } from './preview-guest-permissions'

type RequestHandler = (
  webContents: unknown,
  permission: string,
  callback: (granted: boolean) => void,
  details: unknown
) => void
type CheckHandler = (webContents: unknown, permission: string, origin: string, details: unknown) => boolean

function fakeSession() {
  let requestHandler: RequestHandler | undefined
  let checkHandler: CheckHandler | undefined

  const session = {
    setPermissionRequestHandler: vi.fn((handler: RequestHandler) => {
      requestHandler = handler
    }),
    setPermissionCheckHandler: vi.fn((handler: CheckHandler) => {
      checkHandler = handler
    })
  } as unknown as Session

  return { session, request: () => requestHandler!, check: () => checkHandler! }
}

describe('isPreviewGuestPermissionAllowed', () => {
  it('allows fullscreen and clipboard writes so media and Copy buttons keep working', () => {
    expect(isPreviewGuestPermissionAllowed('fullscreen')).toBe(true)
    expect(isPreviewGuestPermissionAllowed('automatic-fullscreen')).toBe(true)
    expect(isPreviewGuestPermissionAllowed('clipboard-sanitized-write')).toBe(true)
  })

  it('denies capture, location, notifications and clipboard reads', () => {
    for (const permission of [
      'media',
      'audioCapture',
      'videoCapture',
      'geolocation',
      'notifications',
      'clipboard-read',
      'openExternal'
    ]) {
      expect(isPreviewGuestPermissionAllowed(permission)).toBe(false)
    }
  })
})

describe('installPreviewGuestPermissionPolicy', () => {
  it('registers both session hooks', () => {
    const { session } = fakeSession()

    installPreviewGuestPermissionPolicy(session)

    expect(session.setPermissionRequestHandler).toHaveBeenCalledTimes(1)
    expect(session.setPermissionCheckHandler).toHaveBeenCalledTimes(1)
  })

  it('grants fullscreen and refuses capture through the request handler', () => {
    const { session, request } = fakeSession()
    installPreviewGuestPermissionPolicy(session)

    const capture = vi.fn()
    request()({}, 'media', capture, {})
    expect(capture).toHaveBeenLastCalledWith(false)

    const fullscreen = vi.fn()
    request()({}, 'fullscreen', fullscreen, {})
    expect(fullscreen).toHaveBeenLastCalledWith(true)
  })

  it('answers the check handler with the same policy', () => {
    const { session, check } = fakeSession()
    installPreviewGuestPermissionPolicy(session)

    expect(check()({}, 'geolocation', 'https://preview.test', {})).toBe(false)
    expect(check()({}, 'automatic-fullscreen', 'https://preview.test', {})).toBe(true)
  })
})
