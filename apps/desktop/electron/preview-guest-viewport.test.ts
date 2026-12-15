import type { WebContents } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import { applyPreviewGuestAttachPrefs } from './preview-guest-throttle'
import { parsePreviewGuestViewport, setPreviewGuestViewport } from './preview-guest-viewport'

function guestOf(owner: WebContents, attachedElsewhere = false) {
  const session = {} as never
  // Admit the jar the way the attach gate does for a real preview webview.
  applyPreviewGuestAttachPrefs({}, 'persist:hermes-preview', '/preload.js', () =>
    Object.assign(session, { setPermissionCheckHandler() {}, setPermissionRequestHandler() {} })
  )

  let attached = attachedElsewhere

  const cdp = {
    attach: vi.fn(() => {
      attached = true
    }),
    detach: vi.fn(() => {
      attached = false
    }),
    isAttached: () => attached,
    sendCommand: vi.fn(async () => ({}))
  }

  const guest = {
    debugger: cdp,
    getType: () => 'webview',
    hostWebContents: owner,
    isDestroyed: () => false,
    session
  } as unknown as WebContents

  return { cdp, guest }
}

describe('preview guest viewport', () => {
  it('lays the guest out at the asked CSS size and pixel ratio, then gives it back', async () => {
    const owner = {} as WebContents
    const { cdp, guest } = guestOf(owner)

    await setPreviewGuestViewport(owner, guest, parsePreviewGuestViewport({ height: 844, scale: 3, width: 390 }))
    expect(cdp.sendCommand).toHaveBeenLastCalledWith(
      'Emulation.setDeviceMetricsOverride',
      expect.objectContaining({ deviceScaleFactor: 3, height: 844, mobile: true, width: 390 })
    )

    await setPreviewGuestViewport(owner, guest, parsePreviewGuestViewport({ height: 900, width: 1440 }))
    expect(cdp.sendCommand).toHaveBeenLastCalledWith(
      'Emulation.setDeviceMetricsOverride',
      expect.objectContaining({ deviceScaleFactor: 0, mobile: false, width: 1440 })
    )
    expect(cdp.attach).toHaveBeenCalledTimes(1)

    await setPreviewGuestViewport(owner, guest, parsePreviewGuestViewport(null))
    expect(cdp.sendCommand).toHaveBeenLastCalledWith('Emulation.clearDeviceMetricsOverride')
    expect(cdp.detach).toHaveBeenCalledTimes(1)
  })

  it("refuses another window's guest, a guest debugged elsewhere, and sizes no screen has", async () => {
    const { cdp, guest } = guestOf({} as WebContents)

    await expect(setPreviewGuestViewport({} as WebContents, guest, null)).rejects.toThrow(/does not belong/)

    const owner = {} as WebContents
    const busy = guestOf(owner, true)
    await expect(setPreviewGuestViewport(owner, busy.guest, { height: 844, width: 390 })).rejects.toThrow(/debugged/)
    await setPreviewGuestViewport(owner, busy.guest, null)
    expect(busy.cdp.detach).not.toHaveBeenCalled()

    expect(cdp.sendCommand).not.toHaveBeenCalled()
    expect(() => parsePreviewGuestViewport({ height: 844, width: 10 })).toThrow()
    expect(() => parsePreviewGuestViewport({ height: 844, scale: 9, width: 390 })).toThrow()
  })
})
