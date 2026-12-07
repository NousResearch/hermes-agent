// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { requestComposerAttachImages } from '../focus'

import { useComposerImageRequests } from './use-composer-image-requests'

afterEach(cleanup)

const image = (name: string) => new File([new Uint8Array([1, 2, 3])], name, { type: 'image/png' })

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

    renderHook(() => useComposerImageRequests('main', attach))

    act(() => {
      requestComposerAttachImages([first, second], { target: 'main' })
    })

    // The bus defers dispatch to the next macrotask.
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(attach).toHaveBeenCalledTimes(1)
    expect(calls[0]).toBe(first)

    await act(async () => {
      releaseFirst(true)
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(attach).toHaveBeenCalledTimes(2)
    expect(calls).toEqual([first, second])
  })
})
