import { act, cleanup, renderHook } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { chatMessageText } from '@/lib/chat-messages'
import { $messages, setMessages } from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'
import type { SessionMessagesResponse } from '@/types/hermes'

import { graftTranscriptPage } from './use-session-actions/resume-barrier-reread'
import { useSessionStateCache } from './use-session-state-cache'

const runtime = 'report-refresh-runtime'
const stored = 'report-refresh-stored'
const text = '**Identical content**'
const noop = () => {}

function response(isReport: boolean): SessionMessagesResponse {
  return {
    session_id: stored,
    messages: [{
      role: 'user',
      content: text,
      id: 17,
      timestamp: 1_780_000_000,
      ...(isReport ? {
        display_kind: 'internal_notification',
        display_metadata: { cron_report: 'a'.repeat(32), completion_admission: 'b'.repeat(32) }
      } : {})
    }]
  }
}

async function mountAndHydrate() {
  const publish = vi.fn(setMessages)
  const { result } = renderHook(() => useSessionStateCache({
    activeSessionId: runtime,
    busyRef: useRef(false),
    selectedStoredSessionId: stored,
    setAwaitingResponse: noop,
    setBusy: noop,
    setMessages: publish
  }))

  async function hydrate(isReport: boolean) {
    const { snapshot } = await graftTranscriptPage(response(isReport), $messages.get(), stored, undefined)
    act(() => {
      result.current.updateSessionState(runtime, state => ({ ...state, messages: snapshot }), stored)
    })
    return snapshot
  }

  return { hydrate, publish }
}

afterEach(() => {
  cleanup()
  setMessages([])
  clearAllSessionStates()
})

it.each([false, true])('republishes the same durable row when its initial cron flag is %s and flips', async before => {
  const { hydrate, publish } = await mountAndHydrate()
  await hydrate(before)
  const previous = $messages.get()
  expect(previous[0]?.cronReport).toBe(before ? true : undefined)
  publish.mockClear()

  const fresh = await hydrate(!before)
  expect(fresh[0]).not.toBe(previous[0])
  expect(fresh[0].id).toBe(previous[0].id)
  expect(fresh[0].rowId).toBe(previous[0].rowId)
  expect(fresh[0].timestamp).toBe(previous[0].timestamp)
  expect(chatMessageText(fresh[0])).toBe(chatMessageText(previous[0]))
  expect(fresh[0].cronReport).toBe(before ? undefined : true)
  expect(publish).toHaveBeenCalledOnce()
  const visible = $messages.get()
  expect(visible).not.toBe(previous)
  expect(visible).toEqual(fresh)
  expect(visible[0]).toBe(fresh[0])
})

it.each([false, true])('preserves view array and row identity when a fresh row keeps its cron flag %s', async isReport => {
  const { hydrate, publish } = await mountAndHydrate()
  await hydrate(isReport)
  const previous = $messages.get()
  expect(previous[0]?.cronReport).toBe(isReport ? true : undefined)
  publish.mockClear()

  const fresh = await hydrate(isReport)
  expect(fresh).not.toBe(previous)
  expect(fresh[0]).not.toBe(previous[0])
  expect(fresh[0]).toEqual(previous[0])
  expect(publish).not.toHaveBeenCalled()
  expect($messages.get()).toBe(previous)
  expect($messages.get()[0]).toBe(previous[0])
})
