import { afterEach, describe, expect, it, vi } from 'vitest'

import { $sessionStates } from '@/store/session-states'

import { requestPopoutPreviewAct } from './preview-popout-bridge'
import { forgetPopoutViewport, notePopoutViewport, popoutTurnMark } from './preview-viewport-popout'

vi.mock('./preview-popout-bridge', () => ({ requestPopoutPreviewAct: vi.fn(async () => ({ success: true })) }))

const owner = { profile: 'default', runtimeId: 'rt-1', sessionId: 's-1' }

afterEach(() => {
  $sessionStates.set({})
  vi.mocked(requestPopoutPreviewAct).mockClear()
})

describe('a popped-out Browser sized by a turn', () => {
  it('is reset once that turn settles (finished or stopped), and only once', () => {
    $sessionStates.set({ 'rt-1': { busy: true } } as never)
    notePopoutViewport(owner)
    $sessionStates.set({ 'rt-1': { busy: true }, 'rt-2': { busy: false } } as never)
    expect(requestPopoutPreviewAct).not.toHaveBeenCalled()

    $sessionStates.set({ 'rt-1': { busy: false } } as never)
    $sessionStates.set({ 'rt-1': { busy: false }, 'rt-2': { busy: false } } as never)
    expect(requestPopoutPreviewAct).toHaveBeenCalledTimes(1)
    expect(requestPopoutPreviewAct).toHaveBeenCalledWith({ kind: 'viewport', reset: true }, owner)
  })

  it('is reset at once when Stop landed before the pop-out answered', () => {
    $sessionStates.set({ 'rt-1': { busy: false } } as never)
    notePopoutViewport(owner)
    expect(requestPopoutPreviewAct).toHaveBeenCalledTimes(1)
    expect(requestPopoutPreviewAct).toHaveBeenCalledWith({ kind: 'viewport', reset: true }, owner)
  })

  it('is reset at once when its turn was stopped and the same chat already started the next one', () => {
    $sessionStates.set({ 'rt-1': { busy: true } } as never)
    const mark = popoutTurnMark(owner)
    $sessionStates.set({ 'rt-1': { busy: false } } as never)
    $sessionStates.set({ 'rt-1': { busy: true } } as never)

    notePopoutViewport(owner, mark)
    expect(requestPopoutPreviewAct).toHaveBeenCalledTimes(1)
    expect(requestPopoutPreviewAct).toHaveBeenCalledWith({ kind: 'viewport', reset: true }, owner)

    $sessionStates.set({ 'rt-1': { busy: false } } as never)
    expect(requestPopoutPreviewAct).toHaveBeenCalledTimes(1)
  })

  it('is left alone after the agent reset it itself', () => {
    notePopoutViewport(owner)
    forgetPopoutViewport(owner)
    $sessionStates.set({ 'rt-1': { busy: false } } as never)
    expect(requestPopoutPreviewAct).not.toHaveBeenCalled()
  })
})
