import type { Session } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import { isMediaCapturePermission } from './media-capture-permission'
import { isPreviewGuestPermissionAllowed } from './preview-guest-permissions'
import {
  allowOnlyPermissions,
  denyAllPermissions,
  installSessionPermissionPolicy,
  type SessionPermissionPredicate
} from './session-permission-policy'

type RequestHandler = (
  webContents: unknown,
  permission: string,
  callback: (granted: boolean) => void,
  details: unknown
) => void
type CheckHandler = (webContents: unknown, permission: string, origin: string, details: unknown) => boolean

function installed(predicate: SessionPermissionPredicate) {
  let request: RequestHandler | undefined
  let check: CheckHandler | undefined

  const session = {
    setPermissionRequestHandler: vi.fn((handler: RequestHandler) => (request = handler)),
    setPermissionCheckHandler: vi.fn((handler: CheckHandler) => (check = handler))
  } as unknown as Session

  expect(installSessionPermissionPolicy(session, predicate)).toBe(session)

  return {
    requested: (permission: string, details: unknown = {}) => {
      const callback = vi.fn()
      request!({}, permission, callback, details)

      return callback.mock.calls[0]?.[0] as boolean
    },
    checked: (permission: string) => check!({}, permission, 'https://page.test', {})
  }
}

// Permissions a remote page can ask a session for; none of them is granted unless a policy allows it.
const PAGE_PERMISSIONS = [
  'media',
  'audioCapture',
  'videoCapture',
  'geolocation',
  'notifications',
  'clipboard-read',
  'clipboard-sanitized-write',
  'openExternal',
  'midiSysex',
  'pointerLock',
  'fullscreen',
  'automatic-fullscreen'
]

describe('session permission policy', () => {
  it('a deny-all session refuses every permission on both hooks', () => {
    const policy = installed(denyAllPermissions)

    for (const permission of PAGE_PERMISSIONS) {
      expect(policy.requested(permission)).toBe(false)
      expect(policy.checked(permission)).toBe(false)
    }
  })

  it('an allow-only session grants exactly its list on both hooks', () => {
    const policy = installed(allowOnlyPermissions(['fullscreen', 'automatic-fullscreen']))

    for (const permission of PAGE_PERMISSIONS) {
      const expected = permission === 'fullscreen' || permission === 'automatic-fullscreen'
      expect(policy.requested(permission)).toBe(expected)
      expect(policy.checked(permission)).toBe(expected)
    }
  })

  it('the preview policy keeps fullscreen and page Copy buttons and refuses the rest', () => {
    const policy = installed(isPreviewGuestPermissionAllowed)
    const allowed = new Set(['fullscreen', 'automatic-fullscreen', 'clipboard-sanitized-write'])

    for (const permission of PAGE_PERMISSIONS) {
      expect(policy.requested(permission)).toBe(allowed.has(permission))
      expect(policy.checked(permission)).toBe(allowed.has(permission))
    }
  })

  it('the app window policy still grants capture and fullscreen and reads request details', () => {
    const policy = installed(isMediaCapturePermission)

    expect(policy.requested('media', { mediaTypes: ['audio'] })).toBe(true)
    expect(policy.requested('media', { mediaTypes: [] })).toBe(true)
    expect(policy.requested('media', { mediaTypes: ['display'] })).toBe(false)
    expect(policy.checked('media')).toBe(true)
    expect(policy.checked('audioCapture')).toBe(true)
    expect(policy.checked('automatic-fullscreen')).toBe(true)
    expect(policy.requested('notifications')).toBe(false)
    expect(policy.checked('clipboard-read')).toBe(false)
  })
})
