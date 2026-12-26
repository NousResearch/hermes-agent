import { webcrypto } from 'node:crypto'

import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'

import type { GatewayRequest } from './utils'

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  retainGatewayForSessionTurn: vi.fn(async () => () => undefined)
}))

// Web Locks as WebKit arbitrates them: names over 1024 UTF-16 code units are refused (#151619).
function webkitLocks(refuse?: DOMException) {
  const held = new Set<string>()

  return {
    request: async (name: string, ...rest: unknown[]) => {
      if (refuse) {
        throw refuse
      }

      if (name.length > 1024) {
        throw new DOMException('Lock name cannot be longer than 1024 characters', 'NotSupportedError')
      }
      const callback = rest.at(-1) as (lock: { name: string } | null) => Promise<unknown>
      const options = (rest.length > 1 ? rest[0] : {}) as { ifAvailable?: boolean }

      if (held.has(name) && options.ifAvailable) {
        return callback(null)
      }
      held.add(name)

      try {
        return await callback({ name })
      } finally {
        held.delete(name)
      }
    }
  }
}

const originalLocks = Object.getOwnPropertyDescriptor(navigator, 'locks')

async function composer() {
  vi.resetModules()
  vi.stubGlobal('crypto', webcrypto)
  const { useSubmitPrompt } = await import('./submit')
  const submitted: Record<string, unknown>[] = []
  let state: ClientSessionState = createClientSessionState()

  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'prompt.submit') {
      submitted.push(params!)

      return { admission_id: params!.submission_id, status: 'started' } as never
    }

    return {} as never
  })

  const hook = renderHook(() =>
    useSubmitPrompt({
      activeSessionIdRef: { current: 'runtime-a' as string | null },
      selectedStoredSessionIdRef: { current: 'stored-a' as string | null },
      busyRef: { current: false },
      copy: en.desktop,
      createBackendSessionForSend: vi.fn(async () => null),
      getRoutedStoredSessionId: () => null,
      getRuntimeIdForStoredSession: () => 'runtime-a',
      getRouteToken: () => 'same-route',
      requestGateway: requestGateway as GatewayRequest,
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-a', 'runtime-a']]) },
      resumeStoredSession: vi.fn(),
      syncAttachmentsForSubmit: vi.fn(async (sessionId: string) => ({ sessionId, attachments: [] })),
      updateSessionState: vi.fn((_sid: string, updater: (current: ClientSessionState) => ClientSessionState) => {
        state = updater(state)

        return state
      })
    })
  )

  return {
    send: (text: string, options?: { composerScope: string; submission_id: string }) =>
      act(async () => hook.result.current(text, options)),
    submitted,
    state: () => state
  }
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  if (originalLocks) {
    Object.defineProperty(navigator, 'locks', originalLocks)
  } else {
    Reflect.deleteProperty(navigator, 'locks')
  }
  window.localStorage.clear()
})

it('a long prompt under WebKit lock-name limits reaches prompt.submit with its full text', async () => {
  Object.defineProperty(navigator, 'locks', { configurable: true, value: webkitLocks() })
  const text = 'a long pasted paragraph '.repeat(400).trim()
  const ui = await composer()

  const sent = await ui.send(text)

  expect(sent).toBe(true)
  expect(ui.submitted.map(params => params.text)).toEqual([text])
})

it('a typed composer send stays accepted when its background lock is refused', async () => {
  const locks = webkitLocks(new DOMException('Lock access refused', 'SecurityError'))
  const request = vi.spyOn(locks, 'request')
  Object.defineProperty(navigator, 'locks', { configurable: true, value: locks })
  const ui = await composer()
  const text = 'a long pasted paragraph '.repeat(400).trim()
  expect(await ui.send(text, { composerScope: 'stored-a', submission_id: 'typed' })).toBe(true)
  expect(request).toHaveBeenCalled()
  expect(ui.submitted.map(params => params.text)).toEqual([text])
  expect(ui.state().messages.some(message => message.error)).toBe(false)
})

it('a refused Web Lock ends a journal-required send with a visible error instead of a pending composer', async () => {
  Object.defineProperty(navigator, 'locks', {
    configurable: true,
    value: webkitLocks(new DOMException('Lock access refused', 'SecurityError'))
  })
  const ui = await composer()

  const sent = await ui.send('hello')

  expect(sent).toBe(false)
  expect(ui.submitted).toEqual([])
  expect(ui.state().busy).toBe(false)
  expect(ui.state().messages.some(message => message.role === 'assistant' && message.error)).toBe(true)
})
