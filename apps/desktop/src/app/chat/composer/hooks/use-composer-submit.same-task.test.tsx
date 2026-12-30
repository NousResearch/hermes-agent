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

vi.mock('@/store/composer-outbox-landed', () => ({ sendLanded: vi.fn(async () => false) }))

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
function composerOverRealSubmit(text: string, { gatewayAnswers = true, chat = 'a' } = {}) {
  const stored = `stored-${chat}`
  const runtime = `runtime-${chat}`
  let state: ClientSessionState = createClientSessionState()
  const read = vi.fn(() => new Promise<string>(() => undefined))

  bridge.hermesDesktop = { preparedSubmissions: { read, update: vi.fn(() => new Promise<void>(() => undefined)) } }

  const requestGateway = vi.fn((_method: string, params?: Record<string, unknown>) =>
    gatewayAnswers
      ? Promise.resolve({ session_id: runtime, status: 'started', submission_id: params?.submission_id })
      : new Promise(() => undefined)
  ) as unknown as GatewayRequest & ReturnType<typeof vi.fn>

  const submitDeps = {
    activeSessionIdRef: { current: runtime as string | null },
    selectedStoredSessionIdRef: { current: stored as string | null },
    busyRef: { current: false },
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async () => null),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: () => runtime,
    getRouteToken: () => 'same-route',
    requestGateway,
    runtimeIdByStoredSessionIdRef: { current: new Map([[stored, runtime]]) },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sessionId: string) => ({ sessionId, attachments: [] })),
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
        activeQueueSessionKey: stored,
        activeQueueSessionKeyRef: { current: stored },
        attachments: [],
        busy: false,
        busyInputMode: 'interrupt',
        clearDraft: vi.fn(() => {
          draftRef.current = ''
          editor.textContent = ''
        }),
        disabled: false,
        draftScopeRef: { current: stored },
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
        sessionId: runtime,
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

// The plain send leaves before its prepared-journal entry lands. A crash in that window (the frame
// is out, the journal write and the reply are not) must lose nothing and duplicate nothing: the
// composer's outbox, written synchronously at Enter, holds the exact words and identity the frame
// carried, and the next page load offers them again under that id only when the owner never
// admitted it. The server dedupes a re-send under the same id either way.
it('a plain send cut off before its journal write lands comes back after a restart, once', async () => {
  const { composer, submits } = composerOverRealSubmit('survive the crash', { gatewayAnswers: false, chat: 'crash' })

  act(() => {
    composer.result.current.submitDraft()
  })

  const [, frame] = submits()[0] as [string, Record<string, unknown>]

  expect(Object.keys(frame).sort()).toEqual(['session_id', 'submission_id', 'text'])

  // The page dies here: a fresh module graph is the next load, localStorage is what survived.
  vi.resetModules()
  const outbox = await import('@/store/composer-outbox')
  const offered: Array<{ id: string; text: string }> = []
  const handlers = {
    landed: vi.fn(),
    offer: (retry: { id: string; text: string }) => offered.push(retry) > 0,
    withdraw: vi.fn()
  }

  await outbox.restoreInterruptedSend('stored-crash', handlers)

  expect(offered).toEqual([expect.objectContaining({ id: frame.submission_id, text: frame.text })])

  // Had the owner admitted it before the crash, the same entry is dropped, never offered.
  const second = composerOverRealSubmit('admitted before the crash', { gatewayAnswers: false, chat: 'admitted' })

  act(() => {
    second.composer.result.current.submitDraft()
  })

  vi.resetModules()
  const reloaded = await import('@/store/composer-outbox')
  const landed = vi.mocked((await import('@/store/composer-outbox-landed')).sendLanded).mockResolvedValue(true)
  offered.length = 0

  await reloaded.restoreInterruptedSend('stored-admitted', handlers)

  expect(offered).toEqual([])
  expect(landed).toHaveBeenCalledWith('stored-admitted', expect.any(String), expect.any(Number))
})
