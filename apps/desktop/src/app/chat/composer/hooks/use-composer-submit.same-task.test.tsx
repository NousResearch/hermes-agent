import { act, cleanup, renderHook } from '@testing-library/react'
import type { PropsWithChildren } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { useSubmitPrompt } from '@/app/session/hooks/use-prompt-actions/submit'
import type { GatewayRequest } from '@/app/session/hooks/use-prompt-actions/utils'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { ComposerScopeProvider, ComposerSurfaceProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { useComposerSubmit } from './use-composer-submit'

vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  retainGatewayForSessionTurn: vi.fn(async () => () => undefined)
}))

type ClientSessionState = ReturnType<typeof createClientSessionState>

const bridge = window as unknown as { hermesDesktop?: unknown }

beforeEach(() => {
  window.localStorage.clear()
  $sessions.set([])
  $sessionStates.set({})
  $connection.set(null)
  $activeGatewayProfile.set('default')
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  delete bridge.hermesDesktop
})

// The real send path: the composer mints the send's identity and hands it to the submit hook. The
// prepared-submission journal's native read (Electron IPC) never answers here, so any await on it
// before the send shows up as a prompt.submit that has not gone out.
function composerOverRealSubmit(text: string) {
  let state: ClientSessionState = createClientSessionState()
  const read = vi.fn(() => new Promise<string>(() => undefined))

  bridge.hermesDesktop = { preparedSubmissions: { read, update: vi.fn(() => new Promise<void>(() => undefined)) } }

  const requestGateway = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
    session_id: 'runtime-a',
    status: 'started',
    submission_id: params?.submission_id
  })) as unknown as GatewayRequest & ReturnType<typeof vi.fn>

  const submitDeps = {
    activeSessionIdRef: { current: 'runtime-a' as string | null },
    selectedStoredSessionIdRef: { current: 'stored-a' as string | null },
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async () => null),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: () => 'runtime-a',
    getRouteToken: () => 'same-route',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map([['stored-a', 'runtime-a']]) },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn((sessionId: string) => ({ sessionId, attachments: [] })),
    updateSessionState: vi.fn((_sid: string, updater: (s: ClientSessionState) => ClientSessionState) => {
      state = updater(state)

      return state
    })
  }

  const submit = renderHook(() => useSubmitPrompt(submitDeps as never))
  const editor = window.document.createElement('div')
  editor.dataset.slot = 'composer-rich-input'
  editor.textContent = text
  const draftRef = { current: text }

  const Wrapper = ({ children }: PropsWithChildren) => (
    <ComposerScopeProvider value={MAIN_COMPOSER_SCOPE}>
      <ComposerSurfaceProvider value="same-task-surface">
        <PaneVisibleContext.Provider value>
          <div data-composer-surface-id="same-task-surface" data-composer-target="main">
            {children}
          </div>
        </PaneVisibleContext.Provider>
      </ComposerSurfaceProvider>
    </ComposerScopeProvider>
  )

  const composer = renderHook(
    () =>
      useComposerSubmit({
        activeQueueSessionKey: 'stored-a',
        activeQueueSessionKeyRef: { current: 'stored-a' },
        attachments: [],
        busy: false,
        busyInputMode: 'interrupt',
        clearDraft: vi.fn(() => {
          draftRef.current = ''
          editor.textContent = ''
        }),
        disabled: false,
        draftScopeRef: { current: 'stored-a' },
        draftRef,
        drainNextQueued: vi.fn(async () => false),
        editorRef: { current: editor },
        exitQueuedEdit: vi.fn(() => false),
        focusInput: vi.fn(),
        inputDisabled: false,
        loadIntoComposer: vi.fn(),
        onCancel: vi.fn(),
        onSteer: vi.fn(async () => true),
        onSteerHidden: vi.fn(async () => true),
        onSubmit: (sent, options) => submit.result.current(sent, options),
        queueCurrentDraft: vi.fn(() => true),
        queueEdit: null,
        queuedPrompts: [],
        sessionId: 'runtime-a',
        setComposerText: vi.fn(),
        stashAt: vi.fn()
      }),
    { wrapper: Wrapper }
  )

  return {
    composer,
    read,
    submitPrompt: submit.result.current,
    submits: () => requestGateway.mock.calls.filter(([method]) => method === 'prompt.submit')
  }
}

// Enter in an existing chat through the composer: the id the composer just minted has nothing
// journaled under it, so the send must not wait on the journal read to look for one. It goes on
// the wire in the Enter task, ahead of the render the optimistic writes queued.
it('puts a fresh composer send on the wire in the Enter task with the journal read blocked', () => {
  const { composer, read, submits } = composerOverRealSubmit('hello there')

  act(() => {
    composer.result.current.submitDraft()
  })

  expect(submits()).toHaveLength(1)
  expect(read).not.toHaveBeenCalled()
  expect(submits()[0][1]).toEqual(expect.objectContaining({ submission_id: expect.any(String) }))
})

// An id the caller brings back (the restored draft's explicit retry, a queue re-admission) may
// have a retained entry: that send still reads the journal and adopts it before sending.
it('still looks up the retained entry for a retried submission id', async () => {
  const { read, submitPrompt, submits } = composerOverRealSubmit('')

  await act(async () => {
    void submitPrompt('hello again', { submission_id: 'uncertain-send', composerScope: 'stored-a' })

    for (let i = 0; i < 20; i += 1) {
      await Promise.resolve()
    }
  })

  expect(read).toHaveBeenCalled()
  expect(submits()).toHaveLength(0)
})
