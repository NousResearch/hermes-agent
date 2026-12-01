import { useStore } from '@nanostores/react'
import type { WebglAddon } from '@xterm/addon-webgl'
import type { Terminal } from '@xterm/xterm'
import { useEffect, useRef } from 'react'
import type { RefObject } from 'react'

import {
  $terminalFontFamily,
  $terminalFontSize,
  applyTerminalFontFamily,
  applyTerminalFontSize,
  resolveTerminalFontFamily
} from './terminal-font'
import { redrawAllTerminals } from './terminals'

interface TerminalFontControllerOptions {
  fitRef: RefObject<(() => void) | null>
  termRef: RefObject<Terminal | null>
  webglRef: RefObject<WebglAddon | null>
}

/**
 * Share profile-backed font state across user and agent terminals. The owner
 * flips mountedRef only after term.open(); before then, its mount path reads
 * latestFontFamilyRef and warms the newest value itself.
 */
export function useTerminalFontController({ fitRef, termRef, webglRef }: TerminalFontControllerOptions) {
  const configured = useStore($terminalFontFamily)
  const configuredSize = useStore($terminalFontSize)
  const fontFamily = resolveTerminalFontFamily(configured)
  const latestFontFamilyRef = useRef(fontFamily)
  const latestFontSizeRef = useRef(configuredSize)
  const mountedRef = useRef(false)
  const generationRef = useRef(0)

  latestFontFamilyRef.current = fontFamily
  latestFontSizeRef.current = configuredSize

  useEffect(() => {
    const term = termRef.current

    if (!mountedRef.current || !term || term.options.fontFamily === fontFamily) {
      return
    }

    const generation = ++generationRef.current
    let cancelled = false

    void applyTerminalFontFamily({
      clearTextureAtlas: () => webglRef.current?.clearTextureAtlas(),
      fit: () => fitRef.current?.(),
      fontFamily,
      isCurrent: () => !cancelled && generationRef.current === generation,
      term
    })
    // Font is an atlas-share key: changing one terminal's font rebuilds the
    // shared glyph set, so siblings sharing the atlas must rebuild their
    // models too (see redrawAllTerminals). The caller clears itself inline
    // (applyTerminalFontFamily), so skip it in the fan-out.
    redrawAllTerminals(term)

    return () => {
      cancelled = true
    }
  }, [fitRef, fontFamily, termRef, webglRef])

  useEffect(() => {
    const term = termRef.current

    if (!mountedRef.current || !term || term.options.fontSize === configuredSize) {
      return
    }

    // Synchronous: an option write + shared-atlas rebuild. No PTY churn, and no
    // stale-write guard is needed because nothing awaits inside.
    applyTerminalFontSize({
      clearTextureAtlas: () => webglRef.current?.clearTextureAtlas(),
      fit: () => fitRef.current?.(),
      isCurrent: () => true,
      size: configuredSize,
      term
    })
    redrawAllTerminals(term)
  }, [configuredSize, fitRef, termRef, webglRef])

  return { latestFontFamilyRef, latestFontSizeRef, mountedRef }
}
