// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { requestComposerAttachImages } from '../focus'

import { useComposerImageRequests } from './use-composer-image-requests'

afterEach(cleanup)

const image = (name: string) => new File([new Uint8Array([1, 2, 3])], name, { type: 'image/png' })

async function flushBus() {
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 0))
  })
}

describe('useComposerImageRequests (HADESK-593)', () => {
  it('attaches every image from one clipboard paste, sequentially, in clipboard order', async () => {
    const first = image('first.png')
    const second = image('second.png')
    const calls: Blob[] = []
    let releaseFirst!: (value: boolean) => void

    const attach = vi.fn((blob: Blob) => {
      calls.push(blob)

      return blob === first
        ? new Promise<boolean | void>(resolve => {
            releaseFirst = resolve
          })
        : Promise.resolve(true)
    })

    renderHook(() => useComposerImageRequests('main', attach, 'session-a'))

    act(() => {
      requestComposerAttachImages([first, second], { target: 'main' })
    })
    await flushBus()

    expect(attach).toHaveBeenCalledTimes(1)
    expect(calls[0]).toBe(first)

    await act(async () => {
      releaseFirst(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(attach).toHaveBeenCalledTimes(2)
    expect(calls).toEqual([first, second])
  })

  it('stops the paste when the composer unmounts mid-attach', async () => {
    const first = image('first.png')
    const second = image('second.png')
    const calls: Blob[] = []
    let releaseFirst!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined

    const attach = vi.fn((blob: Blob, isCurrent?: () => boolean) => {
      calls.push(blob)
      capturedIsCurrent = isCurrent

      return blob === first
        ? new Promise<boolean | void>(resolve => {
            releaseFirst = resolve
          })
        : Promise.resolve(true)
    })

    const { unmount } = renderHook(() => useComposerImageRequests('main', attach, 'session-a'))

    act(() => {
      requestComposerAttachImages([first, second], { target: 'main' })
    })
    await flushBus()
    expect(attach).toHaveBeenCalledTimes(1)
    expect(capturedIsCurrent?.()).toBe(true)

    unmount()

    await act(async () => {
      releaseFirst(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(attach).toHaveBeenCalledTimes(1)
    expect(calls).toEqual([first])
    expect(capturedIsCurrent?.()).toBe(false)
  })

  it('stops remaining blobs when the composer switches to another session mid-paste', async () => {
    const first = image('first.png')
    const second = image('second.png')
    const calls: Blob[] = []
    let releaseFirst!: (value: boolean) => void
    let capturedIsCurrent: (() => boolean) | undefined

    const attach = vi.fn((blob: Blob, isCurrent?: () => boolean) => {
      calls.push(blob)
      capturedIsCurrent = isCurrent

      return blob === first
        ? new Promise<boolean | void>(resolve => {
            releaseFirst = resolve
          })
        : Promise.resolve(true)
    })

    const { rerender } = renderHook(
      ({ sessionKey }: { sessionKey: string }) => useComposerImageRequests('main', attach, sessionKey),
      { initialProps: { sessionKey: 'session-a' } }
    )

    act(() => {
      requestComposerAttachImages([first, second], { target: 'main' })
    })
    await flushBus()
    expect(attach).toHaveBeenCalledTimes(1)

    rerender({ sessionKey: 'session-b' })

    await act(async () => {
      releaseFirst(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(attach).toHaveBeenCalledTimes(1)
    expect(calls).toEqual([first])
    expect(capturedIsCurrent?.()).toBe(false)
  })
})
