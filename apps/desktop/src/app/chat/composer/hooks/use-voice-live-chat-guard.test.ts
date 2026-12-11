// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'

import { useVoiceLiveChatGuard } from './use-voice-live-chat-guard'

const VOICE = { surface: 'voice-live' as const, voiceContext: '' }

function mount(
  initial: null | string,
  onSubmit: (value: string, options?: SubmitTextOptions) => Promise<boolean> = async () => true
) {
  const sessionIdRef = { current: initial as null | string | undefined }
  const haltRun = vi.fn(() => 'halted')
  const { result } = renderHook(() => useVoiceLiveChatGuard({ haltRun, onSubmit, sessionIdRef }))

  return { haltRun, result, sessionIdRef }
}

describe('useVoiceLiveChatGuard', () => {
  it('stops the running turn of the same chat, even before any voice turn was submitted', () => {
    const { haltRun, result } = mount('chat-a')

    expect(result.current.interruptFromVoice()).toBe('halted')
    expect(haltRun).toHaveBeenCalledTimes(1)
  })

  it('owns a brand-new chat by the identity the gateway admitted the turn into', async () => {
    const harness: { sessionIdRef?: { current: null | string | undefined } } = {}

    const onSubmit = vi.fn(async (_value: string, options?: SubmitTextOptions) => {
      options?.onAccepted?.({ runtimeSessionId: 'chat-new', storedSessionId: null })

      if (harness.sessionIdRef) {
        harness.sessionIdRef.current = 'chat-new'
      }

      return true
    })

    const { haltRun, result, sessionIdRef } = mount(null, onSubmit)
    harness.sessionIdRef = sessionIdRef

    await expect(result.current.submitFromVoice('hi', VOICE)).resolves.toBe(true)
    expect(result.current.interruptFromVoice()).toBe('halted')
    expect(haltRun).toHaveBeenCalledTimes(1)
  })

  it('never adopts an existing chat the composer switched to while a fresh chat was being submitted', async () => {
    const harness: { sessionIdRef?: { current: null | string | undefined } } = {}

    const onSubmit = vi.fn(async (_value: string, options?: SubmitTextOptions) => {
      options?.onAccepted?.({ runtimeSessionId: 'chat-new', storedSessionId: null })

      if (harness.sessionIdRef) {
        harness.sessionIdRef.current = 'chat-b'
      }

      return true
    })

    const { haltRun, result, sessionIdRef } = mount(null, onSubmit)
    harness.sessionIdRef = sessionIdRef

    await expect(result.current.submitFromVoice('hi', VOICE)).resolves.toBe(false)
    expect(result.current.interruptFromVoice()).toBeUndefined()
    expect(haltRun).not.toHaveBeenCalled()
  })

  it('reports a turn accepted after the user left its chat as not accepted, and never stops the other chat', async () => {
    const harness: { sessionIdRef?: { current: null | string | undefined } } = {}

    const onSubmit = vi.fn(async () => {
      if (harness.sessionIdRef) {
        harness.sessionIdRef.current = 'chat-b'
      }

      return true
    })

    const { haltRun, result, sessionIdRef } = mount('chat-a', onSubmit)
    harness.sessionIdRef = sessionIdRef

    await expect(result.current.submitFromVoice('hi', VOICE)).resolves.toBe(false)
    expect(sessionIdRef.current).toBe('chat-b')
    expect(result.current.interruptFromVoice()).toBeUndefined()
    expect(haltRun).not.toHaveBeenCalled()
  })

  it('lets a plain submit through and clears the voice record', async () => {
    const { haltRun, result, sessionIdRef } = mount('chat-a')

    await result.current.submitFromVoice('hi', VOICE)
    sessionIdRef.current = 'chat-b'
    await result.current.submitFromVoice('typed')

    expect(result.current.interruptFromVoice()).toBe('halted')
    expect(haltRun).toHaveBeenCalledTimes(1)
  })
})
