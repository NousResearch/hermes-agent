// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { triggerHaptic } from '@/lib/haptics'

import { markActiveComposer, onComposerInsertRequest, requestComposerAttachPastedText } from '../focus'
import { LARGE_PASTE_ATTACHMENT_THRESHOLD } from '../large-paste'
import { routeClipboardToComposer } from '../paste-to-focus'

import { useComposerPastedTextRequests } from './use-composer-pasted-text-requests'

vi.mock('@/lib/haptics', () => ({
  triggerHaptic: vi.fn()
}))

afterEach(() => {
  cleanup()
  markActiveComposer('main')
  vi.clearAllMocks()
})

const HUGE = 'x'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD + 1)

function textClipboard(text: string): DataTransfer {
  return {
    files: { item: () => null, length: 0 },
    getData: (type: string) => (type === 'text' || type === 'text/plain' ? text : ''),
    items: []
  } as unknown as DataTransfer
}

async function flushBus() {
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 0))
  })
}

describe('useComposerPastedTextRequests', () => {
  it('attaches a pasted-text request aimed at this composer and triggers selection haptic', async () => {
    const attach = vi.fn(async () => true)

    renderHook(() => useComposerPastedTextRequests('main', attach, 'session-a'))

    let settled: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        settled = ok
      })
    })
    await flushBus()

    expect(attach).toHaveBeenCalledTimes(1)
    expect(attach).toHaveBeenCalledWith(HUGE, expect.any(Function))
    expect(settled).toBe(true)
    expect(triggerHaptic).toHaveBeenCalledWith('selection')
  })

  it('isolates multiple mounted composers so non-target panes never trigger double-paste inline fallback', async () => {
    const mainAttach = vi.fn(async () => true)
    let resolveTile!: (value: boolean) => void
    const tileAttach = vi.fn(
      () =>
        new Promise<boolean>(resolve => {
          resolveTile = resolve
        })
    )
    const inserts: string[] = []
    const offInsert = onComposerInsertRequest(({ text }) => inserts.push(text))

    // Mount 'main' BEFORE 'tile:sess-b': if 'main' acked `false` for non-matching
    // targets, `routeClipboardToComposer` would settle `false` before 'tile:sess-b'
    // finished and insert inline on top of attaching.
    renderHook(() => useComposerPastedTextRequests('main', mainAttach, 'session-a'))
    renderHook(() => useComposerPastedTextRequests('tile:sess-b', tileAttach, 'session-b'))
    markActiveComposer('tile:sess-b')

    let routed = false
    act(() => {
      routed = routeClipboardToComposer(textClipboard(HUGE))
    })
    await flushBus()

    expect(routed).toBe(true)
    expect(mainAttach).not.toHaveBeenCalled()
    expect(tileAttach).toHaveBeenCalledTimes(1)
    expect(tileAttach).toHaveBeenCalledWith(HUGE, expect.any(Function))
    expect(inserts).toEqual([])

    await act(async () => {
      resolveTile(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })
    await flushBus()
    offInsert()

    expect(inserts).toEqual([])
  })

  it('prevents duplicate surfaces sharing the same target from attaching twice', async () => {
    const first = vi.fn(async () => true)
    const second = vi.fn(async () => true)

    renderHook(() => useComposerPastedTextRequests('main', first, 'session-a'))
    renderHook(() => useComposerPastedTextRequests('main', second, 'session-a'))

    let settled: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        settled = ok
      })
    })
    await flushBus()

    expect(first).toHaveBeenCalledTimes(1)
    expect(second).not.toHaveBeenCalled()
    expect(settled).toBe(true)
  })

  it('cancels an in-flight paste without inline fallback when the composer unmounts', async () => {
    let release!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined

    const attach = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        release = resolve
      })
    })

    const { unmount } = renderHook(() => useComposerPastedTextRequests('main', attach, 'session-a'))

    let settled: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        settled = ok
      })
    })
    await flushBus()

    expect(attach).toHaveBeenCalledTimes(1)
    expect(capturedIsCurrent?.()).toBe(true)
    expect(settled).toBeUndefined()

    unmount()
    await flushBus()

    expect(settled).toBe(true)
    expect(capturedIsCurrent?.()).toBe(false)

    await act(async () => {
      release(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(triggerHaptic).not.toHaveBeenCalled()
  })

  it('cancels an in-flight paste without inline fallback on a mid-flight session switch', async () => {
    let release!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined

    const attach = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        release = resolve
      })
    })

    const { rerender } = renderHook(
      ({ sessionKey }: { sessionKey: string }) => useComposerPastedTextRequests('main', attach, sessionKey),
      { initialProps: { sessionKey: 'session-a' } }
    )

    let settled: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        settled = ok
      })
    })
    await flushBus()

    expect(capturedIsCurrent?.()).toBe(true)

    rerender({ sessionKey: 'session-b' })
    await flushBus()

    expect(settled).toBe(true)
    expect(capturedIsCurrent?.()).toBe(false)

    await act(async () => {
      release(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(triggerHaptic).not.toHaveBeenCalled()
  })

  it('settles false immediately when the composer is disabled or lacks onAttachPastedText', async () => {
    const attach = vi.fn(async () => true)

    renderHook(() => useComposerPastedTextRequests('main', attach, 'session-a', true))
    renderHook(() => useComposerPastedTextRequests('tile:readonly', undefined, 'session-b'))

    let disabledResult: boolean | undefined
    let undefinedResult: boolean | undefined

    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        disabledResult = ok
      })
      void requestComposerAttachPastedText(HUGE, { target: 'tile:readonly' }).then(ok => {
        undefinedResult = ok
      })
    })
    await flushBus()

    expect(attach).not.toHaveBeenCalled()
    expect(disabledResult).toBe(false)
    expect(undefinedResult).toBe(false)
  })

  it('settles false without haptic when attach returns false or rejects', async () => {
    const failing = vi.fn(async () => false)
    const { rerender } = renderHook(
      ({ fn }: { fn: (text: string) => Promise<boolean> }) => useComposerPastedTextRequests('main', fn, 'session-a'),
      { initialProps: { fn: failing } }
    )

    let firstResult: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        firstResult = ok
      })
    })
    await flushBus()

    expect(firstResult).toBe(false)
    expect(triggerHaptic).not.toHaveBeenCalled()

    const rejecting = vi.fn(async () => {
      throw new Error('disk full')
    })
    rerender({ fn: rejecting })

    let secondResult: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        secondResult = ok
      })
    })
    await flushBus()

    expect(secondResult).toBe(false)
    expect(triggerHaptic).not.toHaveBeenCalled()
  })
})
