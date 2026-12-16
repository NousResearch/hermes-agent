// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import type { PropsWithChildren } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { triggerHaptic } from '@/lib/haptics'

import { markActiveComposer, onComposerInsertRequest, requestComposerAttachPastedText } from '../focus'
import { LARGE_PASTE_ATTACHMENT_THRESHOLD } from '../large-paste'
import { routeClipboardToComposer } from '../paste-to-focus'
import { ComposerSurfaceProvider } from '../scope'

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

  it('keeps an in-flight paste alive when onAttachPastedText identity changes or disabled flips', async () => {
    let resolveFirst!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined

    const attach1 = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveFirst = resolve
      })
    })
    const attach2 = vi.fn(async () => true)

    const { rerender } = renderHook(
      ({ disabled, fn }: { disabled: boolean; fn: (text: string, isCurrent?: () => boolean) => Promise<boolean> }) =>
        useComposerPastedTextRequests('main', fn, 'session-a', disabled),
      { initialProps: { disabled: false, fn: attach1 } }
    )

    let settled: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        settled = ok
      })
    })
    await flushBus()

    expect(attach1).toHaveBeenCalledTimes(1)
    expect(capturedIsCurrent?.()).toBe(true)
    expect(settled).toBeUndefined()

    rerender({ disabled: true, fn: attach2 })
    await flushBus()

    expect(settled).toBeUndefined()
    expect(capturedIsCurrent?.()).toBe(true)

    await act(async () => {
      resolveFirst(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(settled).toBe(true)
    expect(attach2).not.toHaveBeenCalled()
    expect(triggerHaptic).toHaveBeenCalledWith('selection')
  })

  it('keeps an in-flight paste alive across an announced fresh-to-stored handoff and cancels on a real generation bump', async () => {
    const draftGenerationRef = { current: 0 }
    let resolveAttach!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined

    const attach = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveAttach = resolve
      })
    })

    const { rerender } = renderHook(
      ({ sessionKey }: { sessionKey: string }) =>
        useComposerPastedTextRequests('main', attach, sessionKey, false, draftGenerationRef),
      { initialProps: { sessionKey: '__new__:1' } }
    )

    let settled: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        settled = ok
      })
    })
    await flushBus()

    expect(capturedIsCurrent?.()).toBe(true)
    expect(settled).toBeUndefined()

    // Announced fresh-to-stored handoff changes sessionKey without bumping draftGenerationRef.
    rerender({ sessionKey: 'stored-1' })
    await flushBus()

    expect(settled).toBeUndefined()
    expect(capturedIsCurrent?.()).toBe(true)

    // Real chat switch bumps draftGenerationRef and cancels immediately.
    draftGenerationRef.current = 1
    rerender({ sessionKey: 'stored-2' })
    await flushBus()

    expect(settled).toBe(true)
    expect(capturedIsCurrent?.()).toBe(false)

    await act(async () => {
      resolveAttach(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(triggerHaptic).not.toHaveBeenCalled()
  })

  it('waits for a slow claimed save past 5s without timing out into an inline double-paste', async () => {
    vi.useFakeTimers()
    const inserts: string[] = []
    const offInsert = onComposerInsertRequest(({ text }) => inserts.push(text))
    let resolveAttach!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined

    const attach = vi.fn((_text: string, isCurrent?: () => boolean) => {
      capturedIsCurrent = isCurrent

      return new Promise<boolean>(resolve => {
        resolveAttach = resolve
      })
    })

    renderHook(() => useComposerPastedTextRequests('main', attach, 'session-a'))

    try {
      let routed = false
      act(() => {
        routed = routeClipboardToComposer(textClipboard(HUGE))
      })

      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000)
      })

      expect(routed).toBe(true)
      expect(attach).toHaveBeenCalledTimes(1)
      expect(capturedIsCurrent?.()).toBe(true)
      expect(inserts).toEqual([])

      await act(async () => {
        resolveAttach(true)
        await vi.advanceTimersByTimeAsync(10)
      })

      expect(inserts).toEqual([])
      expect(triggerHaptic).toHaveBeenCalledWith('selection')
    } finally {
      offInsert()
      vi.useRealTimers()
    }
  })

  it('ignores hidden or non-matching-surface same-target composers mounted first', async () => {
    const hiddenAttach = vi.fn(async () => true)
    const visibleAttach = vi.fn(async () => true)
    const inserts: string[] = []
    const offInsert = onComposerInsertRequest(({ text }) => inserts.push(text))

    renderHook(() => useComposerPastedTextRequests('main', hiddenAttach, 'session-hidden'), {
      wrapper: ({ children }: PropsWithChildren) => (
        <PaneVisibleContext value={false}>
          <ComposerSurfaceProvider value="surf-hidden">
            <div data-pane-hidden="">
              <div data-composer-surface-id="surf-hidden" data-composer-target="main">
                {children}
              </div>
            </div>
          </ComposerSurfaceProvider>
        </PaneVisibleContext>
      )
    })

    renderHook(() => useComposerPastedTextRequests('main', visibleAttach, 'session-visible'), {
      wrapper: ({ children }: PropsWithChildren) => (
        <ComposerSurfaceProvider value="surf-visible">
          <div data-composer-surface-id="surf-visible" data-composer-target="main">
            {children}
          </div>
        </ComposerSurfaceProvider>
      )
    })

    let routed = false
    act(() => {
      routed = routeClipboardToComposer(textClipboard(HUGE))
    })
    await flushBus()
    offInsert()

    expect(routed).toBe(true)
    expect(hiddenAttach).not.toHaveBeenCalled()
    expect(visibleAttach).toHaveBeenCalledTimes(1)
    expect(visibleAttach).toHaveBeenCalledWith(HUGE, expect.any(Function))
    expect(inserts).toEqual([])
  })

  it('prevents an immediate session switch after paste from leaking to the next session', async () => {
    let resolveAttach!: (value: boolean) => void
    const attach = vi.fn(
      () =>
        new Promise<boolean>(resolve => {
          resolveAttach = resolve
        })
    )
    const fallback = vi.fn()
    const busInserts: string[] = []
    const offInsert = onComposerInsertRequest(({ text }) => busInserts.push(text))

    const { rerender } = renderHook(
      ({ sessionKey }: { sessionKey: string }) =>
        useComposerPastedTextRequests('main', attach, sessionKey, false, undefined, fallback),
      { initialProps: { sessionKey: 'session-a' } }
    )

    let routed = false
    act(() => {
      routed = routeClipboardToComposer(textClipboard(HUGE))
    })

    // Switch sessions synchronously in the same tick (before microtasks/macrotasks run).
    rerender({ sessionKey: 'session-b' })
    await flushBus()

    expect(routed).toBe(true)
    expect(attach).not.toHaveBeenCalled()
    expect(fallback).not.toHaveBeenCalled()
    expect(busInserts).toEqual([])
    expect(resolveAttach).toBeUndefined()

    offInsert()
  })

  it('uses synchronous onInlineFallback on failure/rejection and drops disabled ChatBar pastes cleanly', async () => {
    const busInserts: string[] = []
    const offInsert = onComposerInsertRequest(({ text }) => busInserts.push(text))
    const fallback = vi.fn()
    const failing = vi.fn(async () => false)

    const { rerender } = renderHook(
      ({ disabled, fn }: { disabled: boolean; fn: (text: string) => Promise<boolean> }) =>
        useComposerPastedTextRequests('main', fn, 'session-a', disabled, undefined, fallback),
      { initialProps: { disabled: false, fn: failing } }
    )

    let firstSettled: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        firstSettled = ok
      })
    })
    await flushBus()

    expect(firstSettled).toBe(true)
    expect(fallback).toHaveBeenCalledTimes(1)
    expect(fallback).toHaveBeenCalledWith(HUGE)
    expect(busInserts).toEqual([])

    const rejecting = vi.fn(async () => {
      throw new Error('disk full')
    })
    rerender({ disabled: false, fn: rejecting })

    let secondSettled: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        secondSettled = ok
      })
    })
    await flushBus()

    expect(secondSettled).toBe(true)
    expect(fallback).toHaveBeenCalledTimes(2)
    expect(busInserts).toEqual([])

    const freshAttach = vi.fn(async () => true)
    rerender({ disabled: true, fn: freshAttach })

    let disabledSettled: boolean | undefined
    act(() => {
      void requestComposerAttachPastedText(HUGE, { target: 'main' }).then(ok => {
        disabledSettled = ok
      })
    })
    await flushBus()
    offInsert()

    expect(disabledSettled).toBe(true)
    expect(freshAttach).not.toHaveBeenCalled()
    expect(fallback).toHaveBeenCalledTimes(2)
    expect(busInserts).toEqual([])
  })
})
