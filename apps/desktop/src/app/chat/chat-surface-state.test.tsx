import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { WEBAPP_LAUNCH_REQUIRED } from '@/lib/browser-launch-session'
import { $desktopBoot } from '@/store/boot'

import { useShowChatBar } from './chat-surface-state'

const initialBoot = $desktopBoot.get()

afterEach(() => {
  cleanup()
  $desktopBoot.set(initialBoot)
})

describe('useShowChatBar', () => {
  it('keeps the composer for a live chat', () => {
    expect(renderHook(() => useShowChatBar({ resumeExhausted: false })).result.current).toBe(true)
  })

  it('hides the composer once the Webapp tab is signed out', () => {
    const { result } = renderHook(() => useShowChatBar({ resumeExhausted: false }))
    expect(result.current).toBe(true)

    act(() => $desktopBoot.set({ ...initialBoot, error: WEBAPP_LAUNCH_REQUIRED }))

    expect(result.current).toBe(false)
  })

  it('hides the composer when the resume is exhausted', () => {
    expect(renderHook(() => useShowChatBar({ resumeExhausted: true })).result.current).toBe(false)
  })
})
