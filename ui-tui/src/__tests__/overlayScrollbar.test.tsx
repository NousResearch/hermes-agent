import { PassThrough } from 'node:stream'

import { renderSync, type ScrollBoxHandle } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { describe, expect, it, vi } from 'vitest'

import { OverlayScrollbar } from '../components/overlayScrollbar.js'
import { DEFAULT_THEME } from '../theme.js'

function makeScrollRef(viewportHeight: number, scrollHeight: number, scrollTop = 0) {
  const scrollTo = vi.fn()

  const ref = {
    current: {
      getPendingDelta: () => 0,
      getScrollHeight: () => scrollHeight,
      getScrollTop: () => scrollTop,
      getViewportHeight: () => viewportHeight,
      scrollTo
    } as unknown as ScrollBoxHandle
  }

  return { ref, scrollTo }
}

describe('OverlayScrollbar', () => {
  it('draws no track cells when the pane is not scrollable (transparent-terminal fix)', () => {
    const { ref } = makeScrollRef(10, 10)
    const stdout = Object.assign(new PassThrough(), { columns: 20, isTTY: false, rows: 12 })
    const frames: string[] = []
    stdout.on('data', chunk => frames.push(chunk.toString()))

    const instance = renderSync(<OverlayScrollbar scrollRef={ref} t={DEFAULT_THEME} tick={0} />, {
      patchConsole: false,
      stdout: stdout as unknown as NodeJS.WriteStream
    })

    try {
      expect(stripAnsi(frames.join(''))).not.toContain('│')
      expect(stripAnsi(frames.join(''))).not.toContain('┃')
    } finally {
      instance.unmount()
      instance.cleanup()
    }
  })

  it('draws track and thumb when the pane overflows its viewport', () => {
    const { ref } = makeScrollRef(6, 24, 0)
    const stdout = Object.assign(new PassThrough(), { columns: 20, isTTY: false, rows: 10 })
    const frames: string[] = []
    stdout.on('data', chunk => frames.push(chunk.toString()))

    const instance = renderSync(<OverlayScrollbar scrollRef={ref} t={DEFAULT_THEME} tick={0} />, {
      patchConsole: false,
      stdout: stdout as unknown as NodeJS.WriteStream
    })

    try {
      const rendered = stripAnsi(frames.join(''))
      expect(rendered).toContain('┃')
      expect(rendered).toContain('│')
    } finally {
      instance.unmount()
      instance.cleanup()
    }
  })
})
