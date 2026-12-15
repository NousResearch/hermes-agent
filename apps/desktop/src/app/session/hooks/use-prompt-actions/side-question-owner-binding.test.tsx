import { act, cleanup, renderHook } from '@testing-library/react'
import type { PropsWithChildren } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { COMPOSER_AREAS, type ComposerMiddleware } from '@/app/chat/composer/contrib'
import { requestComposerSubmit } from '@/app/chat/composer/focus'
import { useComposerSubmit } from '@/app/chat/composer/hooks/use-composer-submit'
import { useMiddlewareSubmit } from '@/app/chat/composer/hooks/use-middleware-submit'
import { ComposerScopeProvider, ComposerSurfaceProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { registry } from '@/contrib/registry'
import { clearQueuedPrompts, getQueuedPrompts } from '@/store/composer-queue'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

const STORED_A = 'stored-a'
const QUESTION = '/btw why?\n\nAbout this excerpt:\n> The moon pulls the sea.'

// The shape of Bot Mode's @-mention middleware: it awaits before the send continues. The gate holds
// it there so the test can switch the primary chat (or move the chat's owner) mid-await.
let gate = Promise.withResolvers<void>()
let disposeMiddleware: () => void = () => {}

beforeEach(() => {
  gate = Promise.withResolvers<void>()
  disposeMiddleware = registry.register({
    id: 'slow-mention-middleware',
    area: COMPOSER_AREAS.middleware,
    data: {
      handler: async draft => {
        await gate.promise

        return draft
      }
    } satisfies ComposerMiddleware
  })
})

afterEach(() => {
  disposeMiddleware()
  cleanup()
  clearQueuedPrompts(STORED_A)
  _resetSessionOwnerHintsForTests({ storage: true })
  vi.restoreAllMocks()
})

async function mountChatA() {
  const requestGateway = vi.fn(async (method: string) =>
    (method === 'prompt.btw' ? { task_id: 'btw_1' } : {}) as never
  )

  const activeSessionIdRef = { current: RUNTIME_SESSION_ID as null | string }
  const selectedStoredSessionIdRef = { current: STORED_A as null | string }
  let handle: HarnessHandle | null = null

  await actRender(
    <Harness
      activeSessionIdRef={activeSessionIdRef}
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway}
      selectedStoredSessionIdRef={selectedStoredSessionIdRef}
      storedSessionId={STORED_A}
    />
  )

  const onSteer = vi.fn(async () => true)

  const Wrapper = ({ children }: PropsWithChildren) => (
    <ComposerScopeProvider value={MAIN_COMPOSER_SCOPE}>
      <ComposerSurfaceProvider value="surface-a">
        <PaneVisibleContext.Provider value>
          <div data-composer-surface-id="surface-a" data-composer-target="main">
            {children}
          </div>
        </PaneVisibleContext.Provider>
      </ComposerSurfaceProvider>
    </ComposerScopeProvider>
  )

  const editor = window.document.createElement('div')

  // The composer of chat A, mid-reply (busy), with the real middleware wrapper in front of the
  // real prompt actions: the path an Ask on a staged side question takes.
  renderHook(
    () => {
      const { onSubmit } = useMiddlewareSubmit(handle!.submitTextRaw)

      return useComposerSubmit({
        activeQueueSessionKey: STORED_A,
        activeQueueSessionKeyRef: { current: STORED_A },
        attachments: [],
        busy: true,
        clearDraft: vi.fn(),
        disabled: false,
        draftRef: { current: 'unsent draft' },
        draftScopeRef: { current: STORED_A },
        drainNextQueued: vi.fn(async () => false),
        editorRef: { current: editor },
        exitQueuedEdit: vi.fn(() => false),
        focusInput: vi.fn(),
        inputDisabled: false,
        loadIntoComposer: vi.fn(),
        onCancel: vi.fn(),
        onSteer,
        onSteerHidden: vi.fn(async () => true),
        onSubmit,
        queueCurrentDraft: vi.fn(() => true),
        queueEdit: null,
        queuedPrompts: [],
        sessionId: RUNTIME_SESSION_ID,
        setComposerText: vi.fn(),
        stashAt: vi.fn()
      })
    },
    { wrapper: Wrapper }
  )

  return { activeSessionIdRef, onSteer, requestGateway, selectedStoredSessionIdRef }
}

const btwCalls = (requestGateway: ReturnType<typeof vi.fn>) =>
  requestGateway.mock.calls.filter(([method]) => method === 'prompt.btw')

it('asks the side question on the chat it was staged in when the primary chat switches mid-middleware', async () => {
  const chat = await mountChatA()

  expect(requestComposerSubmit(QUESTION, { surfaceId: 'surface-a', target: 'main' })).toBe(true)

  // The user opens chat B while the middleware is still awaiting.
  chat.activeSessionIdRef.current = 'rt-chat-b'
  chat.selectedStoredSessionIdRef.current = 'stored-b'

  await act(async () => {
    gate.resolve()
  })
  await vi.waitFor(() => expect(btwCalls(chat.requestGateway)).toHaveLength(1))

  expect(btwCalls(chat.requestGateway)[0][1]).toEqual({
    session_id: RUNTIME_SESSION_ID,
    text: 'why?\n\nAbout this excerpt:\n> The moon pulls the sea.'
  })
  // Beside the live reply: never steered into it, never interrupting or re-submitting it.
  expect(chat.onSteer).not.toHaveBeenCalled()
  expect(chat.requestGateway).not.toHaveBeenCalledWith('session.interrupt', expect.anything())
  expect(chat.requestGateway).not.toHaveBeenCalledWith('prompt.submit', expect.anything(), expect.anything())
})

it('refuses the side question and keeps it when the chat moved to another owner mid-middleware', async () => {
  setSessionOwnerHint(STORED_A, { connectionId: 'machine-1', profile: 'alpha' })
  const chat = await mountChatA()

  expect(requestComposerSubmit(QUESTION, { surfaceId: 'surface-a', target: 'main' })).toBe(true)

  _resetSessionOwnerHintsForTests({ storage: true })
  setSessionOwnerHint(STORED_A, { connectionId: 'machine-2', profile: 'beta' })

  await act(async () => {
    gate.resolve()
  })
  await vi.waitFor(() => expect(getQueuedPrompts(STORED_A).map(({ text }) => text)).toEqual([QUESTION]))

  expect(btwCalls(chat.requestGateway)).toEqual([])
  expect(chat.requestGateway).not.toHaveBeenCalledWith('slash.exec', expect.anything())
})
