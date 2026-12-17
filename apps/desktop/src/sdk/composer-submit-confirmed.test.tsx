import { act, cleanup, render, waitFor } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { QueueEditState } from '@/app/chat/composer/composer-utils'
import { useComposerSubmit } from '@/app/chat/composer/hooks/use-composer-submit'
import { ComposerScopeProvider, ComposerSurfaceProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import type { ChatBarProps } from '@/app/chat/composer/types'
import type * as SessionCreateRequest from '@/app/session/hooks/use-session-actions/session-create-request'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { I18nProvider } from '@/i18n'
import { $queuedPromptsBySession } from '@/store/composer-queue'
import type * as FocusedAgent from '@/store/focused-agent'
import { $activeSessionId, $selectedStoredSessionId, setSessionsLoading } from '@/store/session'

import { composerHost } from './composer'

// host.composer.submitConfirmed('new', …) through the composer's real submit engine: only the
// send's own admission callback is `accepted`; a wrong agent or model sends nothing; a busy chat
// is refused rather than steered or queued.

const route = vi.hoisted(() => ({ connectionId: 'local', model: 'model-a', profile: 'alice' }))

vi.mock('@/store/focused-agent', async importOriginal => ({
  ...(await importOriginal<typeof FocusedAgent>()),
  newChatDraftOwner: () => ({ connectionId: route.connectionId, profile: route.profile })
}))

vi.mock('@/app/session/hooks/use-session-actions/session-create-request', async importOriginal => ({
  ...(await importOriginal<typeof SessionCreateRequest>()),
  composerPickForCreate: () => ({ model: route.model, provider: '', source: 'manual' })
}))

const SURFACE = 'surface-confirmed'
const expectRoute = { connectionId: 'local', model: 'model-a', profile: 'alice' }

type OnSubmit = ChatBarProps['onSubmit']

function Composer({ busy, onSubmit, onSteer }: { busy: boolean; onSteer: ChatBarProps['onSteer']; onSubmit: OnSubmit }) {
  const draftRef = useRef('')
  const draftScopeRef = useRef<string | null>(null)
  const editorRef = useRef<HTMLDivElement | null>(null)
  const activeQueueSessionKeyRef = useRef<string | null>(null)
  const noop = useRef({ fn: vi.fn() }).current.fn

  useComposerSubmit({
    activeQueueSessionKey: null,
    activeQueueSessionKeyRef,
    attachments: [],
    busy,
    clearDraft: noop,
    disabled: false,
    draftRef,
    draftScopeRef,
    drainNextQueued: async () => false,
    editorRef,
    exitQueuedEdit: () => false,
    focusInput: noop,
    inputDisabled: false,
    loadIntoComposer: noop,
    onCancel: noop,
    onSteer,
    onSteerHidden: undefined,
    onSubmit,
    queueCurrentDraft: () => false,
    queueEdit: null as QueueEditState | null,
    queuedPrompts: [],
    sessionId: null,
    setComposerText: noop,
    stashAt: noop
  })

  return null
}

function renderComposer(busy: boolean, onSubmit: OnSubmit) {
  const onSteer = vi.fn(async () => true)

  render(
    <I18nProvider configClient={null} initialLocale="en">
      <ComposerScopeProvider value={MAIN_COMPOSER_SCOPE}>
        <ComposerSurfaceProvider value={SURFACE}>
          <PaneVisibleContext.Provider value>
            <div data-composer-surface-id={SURFACE} data-composer-target="main">
              <Composer busy={busy} onSteer={onSteer} onSubmit={onSubmit} />
            </div>
          </PaneVisibleContext.Provider>
        </ComposerSurfaceProvider>
      </ComposerScopeProvider>
    </I18nProvider>
  )

  return { onSteer }
}

const submitConfirmed = (expectation = expectRoute, timeoutMs = 200) =>
  act(() => composerHost.submitConfirmed('new', '/learn the recorded flow', expectation, { timeoutMs }))

describe('host.composer.submitConfirmed', () => {
  beforeEach(() => {
    Object.assign(route, expectRoute)
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $queuedPromptsBySession.set({})
    setSessionsLoading(false)
  })

  afterEach(() => {
    cleanup()
    setSessionsLoading(true)
    vi.restoreAllMocks()
  })

  it('is accepted only by the send’s own admission callback, with the session it landed in', async () => {
    const onSubmit = vi.fn<OnSubmit>(async (_text, options) => {
      options?.onAccepted?.({ runtimeSessionId: 'rt-1', storedSessionId: 'st-1' })

      return true
    })

    renderComposer(false, onSubmit)

    await expect(submitConfirmed()).resolves.toEqual({
      runtimeSessionId: 'rt-1',
      status: 'accepted',
      storedSessionId: 'st-1'
    })
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit.mock.calls[0]![0]).toBe('/learn the recorded flow')
  })

  it('expires the claimed guard while a slow create is still in progress', async () => {
    let finish!: () => void
    const pending = new Promise<void>(resolve => { finish = resolve })
    const onSubmit = vi.fn<OnSubmit>(async () => {
      await pending
      return false
    })
    renderComposer(false, onSubmit)
    try {
      await expect(submitConfirmed(expectRoute, 10)).resolves.toEqual({ reason: 'timeout', status: 'unconfirmed' })
      expect(onSubmit.mock.calls[0]![1]?.confirmed?.isSettled?.()).toBe(true)
    } finally {
      finish()
    }
  })

  it('pins the consented destination independently of later caller and draft mutations', async () => {
    const expected = { ...expectRoute }
    const onSubmit = vi.fn<OnSubmit>(async (_text, options) => {
      await Promise.resolve()
      route.model = expected.model = 'model-b'
      const refusal = options?.confirmed?.verify()

      if (refusal) {
        options?.confirmed?.settle(refusal)
      }

      return false
    })

    renderComposer(false, onSubmit)
    await expect(submitConfirmed(expected)).resolves.toMatchObject({ reason: 'model', status: 'mismatch' })
    const guard = onSubmit.mock.calls[0]![1]?.confirmed
    expect(guard?.expect).toEqual(expectRoute)
    expect(Object.isFrozen(guard?.expect)).toBe(true)
  })

  it('reports a send that returned true without an admission as unconfirmed, and never resends', async () => {
    const onSubmit = vi.fn<OnSubmit>(async () => true)

    renderComposer(false, onSubmit)

    await expect(submitConfirmed()).resolves.toEqual({ reason: 'not-admitted', status: 'unconfirmed' })
    expect(onSubmit).toHaveBeenCalledTimes(1)
  })

  it('sends nothing to another agent or on another model', async () => {
    const onSubmit = vi.fn<OnSubmit>(async () => true)

    renderComposer(false, onSubmit)

    route.profile = 'bob'
    await expect(submitConfirmed()).resolves.toMatchObject({ reason: 'route', status: 'mismatch' })

    route.profile = 'alice'
    route.connectionId = 'remote-1'
    await expect(submitConfirmed()).resolves.toMatchObject({ reason: 'route', status: 'mismatch' })

    route.connectionId = 'local'
    route.model = 'model-b'
    await expect(submitConfirmed()).resolves.toMatchObject({
      actual: { model: 'model-b' },
      reason: 'model',
      status: 'mismatch'
    })

    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('refuses a busy chat instead of steering or queueing, while the plain submit still steers', async () => {
    const onSubmit = vi.fn<OnSubmit>(async () => true)
    const { onSteer } = renderComposer(true, onSubmit)

    await expect(submitConfirmed()).resolves.toEqual({ reason: 'busy', status: 'unavailable' })
    expect(onSubmit).not.toHaveBeenCalled()
    expect(onSteer).not.toHaveBeenCalled()
    expect($queuedPromptsBySession.get()).toEqual({})

    // The old API is unchanged: claimed → true, and a busy chat steers it.
    let plain = false
    await act(async () => {
      plain = composerHost.submit('new', 'plain request')
    })
    expect(plain).toBe(true)
    await waitFor(() => expect(onSteer).toHaveBeenCalledTimes(1))
  })

  it('is unavailable with no visible fresh-draft composer, and for any address but new', async () => {
    await expect(submitConfirmed()).resolves.toEqual({ reason: 'no-composer', status: 'unavailable' })
    await expect(
      act(() => composerHost.submitConfirmed('stored-1', 'x', expectRoute))
    ).resolves.toEqual({ reason: 'unsupported-address', status: 'unavailable' })
  })
})
