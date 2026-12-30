// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useComposerEditorFlush } from './use-composer-editor-flush'

describe('useComposerEditorFlush', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('calls refreshTrigger synchronously inside the rAF flush for typing', () => {
    let rafCb: FrameRequestCallback | undefined

    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      rafCb = cb

      return 1
    })
    vi.stubGlobal('cancelAnimationFrame', vi.fn())

    const sync = vi.fn(() => '/')
    const refresh = vi.fn()
    const rev = { current: 0 }
    const editor = globalThis.document.createElement('div')
    const { result } = renderHook(() => useComposerEditorFlush(sync, refresh, rev))

    act(() => {
      result.current.scheduleFlushEditorToDraft(editor)
    })
    expect(refresh).not.toHaveBeenCalled()

    act(() => {
      rafCb?.(16)
    })
    expect(sync).toHaveBeenCalledWith(true, editor)
    // Runs inside the rAF without requiring an extra setTimeout(0) turn.
    expect(refresh).toHaveBeenCalledTimes(1)
  })

  it('keeps setTimeout(0) for direct non-typing flushes', () => {
    const sync = vi.fn(() => '')
    const refresh = vi.fn()
    const rev = { current: 0 }
    const editor = globalThis.document.createElement('div')
    const { result } = renderHook(() => useComposerEditorFlush(sync, refresh, rev))

    act(() => {
      result.current.flushEditorToDraft(editor)
    })
    expect(refresh).not.toHaveBeenCalled()

    act(() => {
      vi.advanceTimersByTime(0)
    })
    expect(refresh).toHaveBeenCalledTimes(1)
  })
})
