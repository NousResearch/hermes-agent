import { describe, expect, it } from 'vitest'

import { extensionForMimeType, isPreviewableImageMime, mimeTypeForPath } from './media-mime'

describe('media-mime', () => {
  it('maps image extensions including .tif and .tiff to image MIME types', () => {
    expect(mimeTypeForPath('/tmp/clip.tiff')).toBe('image/tiff')
    expect(mimeTypeForPath('/tmp/SCAN.TIF')).toBe('image/tiff')
    expect(mimeTypeForPath('/tmp/shot.png')).toBe('image/png')
    expect(mimeTypeForPath('/tmp/unknown.bin')).toBe('application/octet-stream')
  })

  it('excludes image/tiff from browser-previewable image MIME types', () => {
    expect(isPreviewableImageMime('image/tiff')).toBe(false)
    expect(isPreviewableImageMime('image/tiff; charset=binary')).toBe(false)
    expect(isPreviewableImageMime('image/png')).toBe(true)
    expect(isPreviewableImageMime('application/octet-stream')).toBe(false)
  })

  it('maps image MIME types including image/tiff to extensions', () => {
    expect(extensionForMimeType('image/tiff')).toBe('.tiff')
    expect(extensionForMimeType('image/tiff; charset=binary')).toBe('.tiff')
    expect(extensionForMimeType('image/png')).toBe('.png')
    expect(extensionForMimeType('application/octet-stream')).toBe('')
  })
})
