import type { WebContents } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import { applyPreviewGuestAttachPrefs } from './preview-guest-throttle'
import { parsePreviewGuestViewport, setPreviewGuestViewport } from './preview-guest-viewport'

function guestOf(owner: WebContents) {
  const session = {} as never
  // Admit the jar the way the attach gate does for a real preview webview.
  applyPreviewGuestAttachPrefs({}, 'persist:hermes-preview', '/preload.js', () => {
    return Object.assign(session, { setPermissionCheckHandler() {}, setPermissionRequestHandler() {} })
  })

  return {
    disableDeviceEmulation: vi.fn(),
    enableDeviceEmulation: vi.fn(),
    getType: () => 'webview',
    hostWebContents: owner,
    isDestroyed: () => false,
    session
  } as unknown as WebContents & {
    disableDeviceEmulation: ReturnType<typeof vi.fn>
    enableDeviceEmulation: ReturnType<typeof vi.fn>
  }
}

describe('preview guest viewport', () => {
  it('lays the guest out at the asked CSS size and pixel ratio, then gives it back', () => {
    const owner = {} as WebContents
    const guest = guestOf(owner)

    setPreviewGuestViewport(owner, guest, parsePreviewGuestViewport({ height: 844, scale: 3, width: 390 }))
    expect(guest.enableDeviceEmulation).toHaveBeenCalledWith(
      expect.objectContaining({
        deviceScaleFactor: 3,
        screenPosition: 'mobile',
        viewSize: { height: 844, width: 390 }
      })
    )

    setPreviewGuestViewport(owner, guest, parsePreviewGuestViewport({ height: 900, width: 1440 }))
    expect(guest.enableDeviceEmulation).toHaveBeenLastCalledWith(
      expect.objectContaining({ deviceScaleFactor: 0, screenPosition: 'desktop' })
    )

    setPreviewGuestViewport(owner, guest, parsePreviewGuestViewport(null))
    expect(guest.disableDeviceEmulation).toHaveBeenCalledTimes(1)
  })

  it("refuses another window's guest and sizes no screen has", () => {
    const guest = guestOf({} as WebContents)

    expect(() => setPreviewGuestViewport({} as WebContents, guest, null)).toThrow(/does not belong/)
    expect(guest.disableDeviceEmulation).not.toHaveBeenCalled()
    expect(() => parsePreviewGuestViewport({ height: 844, width: 10 })).toThrow()
    expect(() => parsePreviewGuestViewport({ height: 844, scale: 9, width: 390 })).toThrow()
  })
})
