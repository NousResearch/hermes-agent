// @vitest-environment jsdom
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $terminalFontFamily, setTerminalFontFamilyFromConfig } from './terminal-font'
import { useTerminalFontController } from './use-terminal-font'

describe('useTerminalFontController', () => {
  afterEach(() => {
    setTerminalFontFamilyFromConfig('')
    window.document.documentElement.style.removeProperty('--browser-ui-scale')
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    vi.restoreAllMocks()
  })

  it('repaints an already-mounted xterm when the profile font changes', async () => {
    const term = {
      options: { fontFamily: 'fallback' },
      refresh: vi.fn(),
      rows: 18
    }

    const fit = vi.fn()

    const clearTextureAtlas = vi.fn()

    const refs = {
      fitRef: { current: fit },
      termRef: { current: term },
      webglRef: { current: { clearTextureAtlas } }
    }

    const { result } = renderHook(() =>
      useTerminalFontController(refs as unknown as Parameters<typeof useTerminalFontController>[0])
    )

    result.current.mountedRef.current = true
    act(() => $terminalFontFamily.set('MesloLGS NF'))

    await waitFor(() => expect(term.options.fontFamily).toContain('MesloLGS NF'))
    expect(fit).toHaveBeenCalledOnce()
    expect(clearTextureAtlas).toHaveBeenCalledOnce()
    expect(term.refresh).toHaveBeenCalledWith(0, 17)
  })

  it('scales fontSize and refits when Webapp UI scale changes, while staying a no-op when scale is 1', async () => {
    let onZoomChanged: (() => void) | null = null
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
      zoom: {
        onChanged: vi.fn((callback: () => void) => {
          onZoomChanged = callback

          return () => {
            onZoomChanged = null
          }
        })
      }
    }

    const term = {
      options: { fontFamily: 'monospace', fontSize: 11 },
      refresh: vi.fn(),
      rows: 18
    }

    const fit = vi.fn()

    const refs = {
      fitRef: { current: fit },
      termRef: { current: term },
      webglRef: { current: { clearTextureAtlas: vi.fn() } }
    }

    const { result } = renderHook(() =>
      useTerminalFontController(refs as unknown as Parameters<typeof useTerminalFontController>[0])
    )

    result.current.mountedRef.current = true

    // Native Desktop fires zoom.onChanged without setting --browser-ui-scale;
    // fontSize must remain 11 and avoid redundant refits.
    act(() => onZoomChanged?.())
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
    expect(term.options.fontSize).toBe(11)
    expect(fit).not.toHaveBeenCalled()

    // Webapp updates --browser-ui-scale to 1.25: fontSize scales to 13.75 and refits.
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')
    act(() => onZoomChanged?.())

    await waitFor(() => expect(term.options.fontSize).toBe(13.75))
    await waitFor(() => expect(fit).toHaveBeenCalledTimes(2))
  })
})
