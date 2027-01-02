import { describe, expect, it, vi } from 'vitest'

import { askSystemForCapture, isMediaCapturePermission } from './media-capture-permission'

describe('isMediaCapturePermission', () => {
  it('allows the fullscreen permissions both handlers can receive', () => {
    // The request handler sees 'fullscreen'; the check handler sees
    // 'automatic-fullscreen'. Both must be allowed or the native fullscreen
    // button on <video controls> does nothing.
    expect(isMediaCapturePermission('fullscreen', undefined)).toBe(true)
    expect(isMediaCapturePermission('automatic-fullscreen', undefined)).toBe(true)
  })

  it('allows the capture permissions without metadata (check-handler shape)', () => {
    // The sync check handler carries no mediaTypes metadata and Chromium sends
    // the capture permission strings directly.
    expect(isMediaCapturePermission('audioCapture', undefined)).toBe(true)
    expect(isMediaCapturePermission('videoCapture', undefined)).toBe(true)
  })

  it('allows a media request with audio or video mediaTypes', () => {
    expect(isMediaCapturePermission('media', { mediaTypes: ['audio'] })).toBe(true)
    expect(isMediaCapturePermission('media', { mediaTypes: ['video'] })).toBe(true)
    expect(isMediaCapturePermission('media', { mediaTypes: ['audio', 'video'] })).toBe(true)
  })

  it('allows a media request with absent or empty metadata (Windows shape)', () => {
    // Chromium on Windows frequently fires the request with an empty or
    // undefined mediaTypes; a strict check denies it and getUserMedia throws
    // NotAllowedError.
    expect(isMediaCapturePermission('media', undefined)).toBe(true)
    expect(isMediaCapturePermission('media', { mediaTypes: [] })).toBe(true)
  })

  it('denies unrelated permissions and media requests for other types', () => {
    expect(isMediaCapturePermission('geolocation', undefined)).toBe(false)
    expect(isMediaCapturePermission('notifications', undefined)).toBe(false)
    expect(isMediaCapturePermission('media', { mediaTypes: ['unknown'] })).toBe(false)
  })
})

describe('askSystemForCapture', () => {
  it('passes on what macOS answers for that device, and asks nobody elsewhere', async () => {
    const askForMediaAccess = vi.fn(async () => false)

    expect(await askSystemForCapture('camera', { askForMediaAccess }, 'darwin')).toBe(false)
    expect(askForMediaAccess).toHaveBeenCalledExactlyOnceWith('camera')
    expect(await askSystemForCapture('microphone', { askForMediaAccess }, 'linux')).toBe(true)
    expect(askForMediaAccess).toHaveBeenCalledOnce()
  })
})
