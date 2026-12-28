import { JsonRpcGatewayError } from '@hermes/shared'
import { cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { COMPOSER_AREAS, type ComposerMiddleware } from '@/app/chat/composer/contrib'
import { useMiddlewareSubmit } from '@/app/chat/composer/hooks/use-middleware-submit'
import { registry } from '@/contrib/registry'
import { chatMessageText } from '@/lib/chat-messages'
import { clearNotifications } from '@/store/notifications'
import { setMessages } from '@/store/session'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'
import { runRewindSubmit } from './rewind'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'

vi.mock('@/hermes', () => ({
  attachRequestTimeoutMs: (chars: number) => Math.min(300_000, Math.max(30_000, Math.ceil(chars / 30_000) * 1_000 + 15_000)),
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

const NOTE =
  '\n\n[@mentions resolved from the Bot Mode roster — the user is referring to: @research = agent profile "research".]'
let dispose: () => void = () => {}

beforeEach(() => {
  clearSingleFlightSessionResumeState()
  // The shape Bot Mode's @-mention middleware returns: the agent's text carries the roster note.
  dispose = registry.register({
    id: 'agent-only-note',
    area: COMPOSER_AREAS.middleware,
    data: {
      handler: draft => ({ ...draft, text: draft.text + NOTE, userText: draft.text })
    } satisfies ComposerMiddleware
  })
})

afterEach(() => {
  dispose()
  cleanup()
  clearNotifications()
  setMessages([])
  vi.restoreAllMocks()
})

describe('agent-only context from a composer middleware', () => {
  it('reaches the agent as api_text while the bubble and the stored text keep what was typed', async () => {
    const requestGateway = vi.fn(async () => ({}) as never)

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    const { result } = renderHook(() => useMiddlewareSubmit(handle!.submitText))
    await result.current.onSubmit('@research check the sources')

    expect(requestGateway).toHaveBeenCalledWith(
      'prompt.submit',
      {
        session_id: RUNTIME_SESSION_ID,
        submission_id: expect.any(String),
        text: '@research check the sources',
        api_text: '@research check the sources' + NOTE
      },
      1_800_000
    )
    const userTexts = handle!
      .state()
      .messages.filter(message => message.role === 'user')
      .map(chatMessageText)

    expect(userTexts).toEqual(['@research check the sources'])
  })

  it('rides on the expanded skill body of a /skill send', async () => {
    const skillBody = 'Load the work skill, then: ask @research to check the sources'

    const requestGateway = vi.fn(
      async (method: string, _params?: Record<string, unknown>) =>
        (method === 'slash.exec' ? { type: 'skill', name: 'work', message: skillBody, display: '/work' } : {}) as never
    )

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    const { result } = renderHook(() => useMiddlewareSubmit(handle!.submitText))
    await result.current.onSubmit('/work ask @research to check the sources')

    const submit = requestGateway.mock.calls.find(([method]) => method === 'prompt.submit')

    expect(submit?.[1]).toMatchObject({ text: skillBody, api_text: skillBody + NOTE })
  })

  it('is resolved again when a sent message is resent (regenerate, restore, edit)', async () => {
    const requestGateway = vi.fn(async () => ({}) as never)

    await runRewindSubmit(
      requestGateway,
      RUNTIME_SESSION_ID,
      '@research check the sources',
      undefined,
      undefined,
      false
    )

    expect(requestGateway).toHaveBeenCalledWith(
      'prompt.submit',
      expect.objectContaining({ text: '@research check the sources', api_text: '@research check the sources' + NOTE }),
      1_800_000
    )
  })

  it('is inlined into the text once when a backend predates api_text', async () => {
    const submits: Record<string, unknown>[] = []

    // A pre-v0.23 contract refuses the unknown key before any handler runs (4000, extra="forbid").
    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'prompt.submit' && params) {
        submits.push(params)

        if ('api_text' in params) {
          throw new JsonRpcGatewayError(
            'invalid params for prompt.submit: api_text: Extra inputs are not permitted — the client and the Hermes backend are out of sync (different versions); run `hermes update` and restart both',
            { code: 4000 }
          )
        }
      }

      return {} as never
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    const { result } = renderHook(() => useMiddlewareSubmit(handle!.submitText))
    await result.current.onSubmit('@research check the sources')

    expect(submits.map(({ text, api_text }) => ({ text, api_text }))).toEqual([
      { text: '@research check the sources', api_text: '@research check the sources' + NOTE },
      { text: '@research check the sources' + NOTE, api_text: undefined }
    ])

    submits.length = 0
    await runRewindSubmit(
      requestGateway,
      RUNTIME_SESSION_ID,
      '@research check the sources',
      undefined,
      undefined,
      false
    )

    expect(submits.at(-1)).toMatchObject({ text: '@research check the sources' + NOTE })
    expect(submits.at(-1)).not.toHaveProperty('api_text')
  })
})
