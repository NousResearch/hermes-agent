import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useMediaImage } from './use-media-image'

describe('inline image preview frame', () => {
  beforeEach(() => {
    vi.stubGlobal('window', { hermesDesktop: {} })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('keeps the natural-size cap so a small image is never upscaled', () => {
    const { result } = renderHook(() => useMediaImage('/home/user/out/shot.png', 16 / 9, { width: 640, height: 360 }))

    expect(String(result.current.frameStyle?.width)).toContain('640px')
  })
})
