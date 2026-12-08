import { useStore } from '@nanostores/react'
import type { WebglAddon } from '@xterm/addon-webgl'
import type { Terminal } from '@xterm/xterm'
import { useEffect, useRef } from 'react'
import type { RefObject } from 'react'

import {
  $terminalFontFamily,
  applyTerminalFontFamily,
  resolveTerminalFontFamily,
  scaledTerminalFontSize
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
  const fontFamily = resolveTerminalFontFamily(configured)
  const latestFontFamilyRef = useRef(fontFamily)
  const mountedRef = useRef(false)
  const generationRef = useRef(0)

  latestFontFamilyRef.current = fontFamily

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
    let frame = 0
    let settleFrame = 0

    const cancelFrames = () => {
      if (frame) {
        cancelAnimationFrame(frame)
        frame = 0
      }

      if (settleFrame) {
        cancelAnimationFrame(settleFrame)
        settleFrame = 0
      }
    }

    const syncFontSize = () => {
      frame = 0
      const term = termRef.current

      if (!mountedRef.current || !term) {
        return
      }

      const nextSize = scaledTerminalFontSize()

      if (term.options.fontSize === nextSize) {
        return
      }

      term.options.fontSize = nextSize

      fitRef.current?.()
      // Font size is part of the shared WebGL glyph atlas key; rebuild every
      // live terminal so none draw from invalidated pages (see redrawAllTerminals).
      redrawAllTerminals()

      // Refit once more on the following frame after Blink settles the
      // counter-zoomed host and PersistentTerminal's updated overlay bounds.
      settleFrame = requestAnimationFrame(() => {
        settleFrame = 0

        if (!mountedRef.current || !termRef.current) {
          return
        }

        fitRef.current?.()
        redrawAllTerminals()
      })
    }

    const unsubscribe = window.hermesDesktop?.zoom?.onChanged?.(() => {
      cancelFrames()
      frame = requestAnimationFrame(syncFontSize)
    })

    return () => {
      unsubscribe?.()
      cancelFrames()
    }
  }, [fitRef, termRef])

  return { latestFontFamilyRef, mountedRef }
}
