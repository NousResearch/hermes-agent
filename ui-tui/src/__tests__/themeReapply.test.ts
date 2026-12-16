/**
 * A launch that has not received a skin yet must not repaint the default
 * palette. The OSC-11 background answer arrives before the gateway's skin
 * payload, and re-deriving the skinless default there flips the UI to the
 * default colours for the first frames (observed: loads with the default
 * scheme, then becomes the skin).
 */

import { describe, expect, it, vi } from 'vitest'

import { reapplyTheme } from '../app/createGatewayEventHandler.js'
import { getUiState, patchUiState } from '../app/uiStore.js'

describe('reapplyTheme before the first skin', () => {
  it('keeps the palette already on screen instead of the skinless default', () => {
    const write = vi.spyOn(process.stdout, 'write').mockImplementation(() => true)
    const current = getUiState().theme
    const sentinel = { ...current, color: { ...current.color, primary: '#123456' } }

    patchUiState({ theme: sentinel })

    try {
      reapplyTheme()

      expect(getUiState().theme).toBe(sentinel)
    } finally {
      write.mockRestore()
    }
  })
})
