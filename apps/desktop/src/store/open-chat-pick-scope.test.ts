// @vitest-environment jsdom
import { QueryClient } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const getGlobalModelOptions = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getGlobalModelInfo: vi.fn(async () => ({ model: 'configured', provider: 'kept' })),
  getGlobalModelOptions
}))
vi.mock('@/store/notifications', () => ({ dismissNotification: vi.fn(), notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  // The dial is out of scope here.
  ensureGatewayAgent: vi.fn(async () => undefined)
}))

import { useModelControls } from '@/app/session/hooks/use-model-controls'
import { desktopSessionCreateParams } from '@/app/session/hooks/use-session-actions/session-create-request'
import { queryClient } from '@/lib/query-client'
import type { SessionInfo } from '@/types/hermes'

import { setPrimaryGatewayConnection } from './gateway'
import { followNewMainModel } from './model-assignment'
import { applyModelPreset } from './model-presets'
import { $activeGatewayProfile } from './profile'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  composerScopeForOwner,
  getComposerModelSelection,
  saveComposerSelection,
  setConnection,
  setSessions
} from './session'

const WORK = composerScopeForOwner('local', 'work')
const pick = (model: string, provider = 'kept') => ({ model, provider, source: 'manual' as const })
const newChat = (profile: string) => desktopSessionCreateParams('', { connectionId: 'local', profile })

/** The window is on `default`; a chat of `work` is open in it, as with all agents listed. */
function openWorkChat() {
  setSessions([{ connection_id: 'local', id: 'work-chat', profile: 'work' } as unknown as SessionInfo])
  $selectedStoredSessionId.set('work-chat')
  $activeSessionId.set('rt-work')
}

const controls = (request: (method: string) => Promise<unknown>) =>
  renderHook(() => useModelControls({ queryClient: new QueryClient(), requestGateway: request as never })).result.current

beforeEach(() => {
  window.localStorage.clear()
  queryClient.clear()
  getGlobalModelOptions.mockReset().mockResolvedValue({ providers: [{ models: [], name: 'Kept', slug: 'kept' }] })

  const descriptor = { baseUrl: '', connectionId: 'local', mode: 'local', profile: 'default' } as never
  setPrimaryGatewayConnection(descriptor, 'default')
  $activeGatewayProfile.set('default')
  setConnection(descriptor)
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  setSessions([])
  saveComposerSelection({ model: 'configured', provider: 'kept', source: 'default' }, null)
})

describe('a pick made in an open chat belongs to that chat’s agent (#174779)', () => {
  it('is what the agent’s next chat runs, and never reaches the agent the window is on', async () => {
    saveComposerSelection(pick('old'), WORK)
    openWorkChat()

    const { selectModel } = controls(async () => ({ value: 'new' }))
    await act(() => selectModel({ model: 'new', provider: 'kept' }))

    expect(await newChat('work')).toMatchObject({ model: 'new', provider: 'kept' })
    expect(await newChat('default')).not.toHaveProperty('model')
  })

  it('goes back to the agent’s last pick when the switch is refused', async () => {
    saveComposerSelection(pick('old'), WORK)
    openWorkChat()

    const { selectModel } = controls(async () => Promise.reject(new Error('refused')))
    await act(() => selectModel({ model: 'new', provider: 'kept' }))

    expect(getComposerModelSelection(WORK)).toEqual(pick('old'))
    expect(await newChat('default')).not.toHaveProperty('model')
  })

  it('carries the effort the same way', async () => {
    openWorkChat()

    await applyModelPreset(
      { effort: 'high' },
      { reasoning: true, request: async () => ({ value: 'high' }) as never, sessionId: 'rt-work' } as never
    )

    expect(await newChat('work')).toMatchObject({ reasoning_effort: 'high' })
    expect(await newChat('default')).not.toHaveProperty('reasoning_effort')
  })
})

describe('a saved pick that can no longer run is let go (#171299)', () => {
  it('starts the chat on the agent’s configured model once the provider was removed, for good', async () => {
    saveComposerSelection(pick('dead', 'removed'), WORK)

    expect(await newChat('work')).not.toHaveProperty('model')
    expect(getComposerModelSelection(WORK).source).toBe('default')
  })

  it.each([
    ['the provider is only signed out', { providers: [{ authenticated: false, models: [], name: 'R', slug: 'removed' }] }],
    ['the list came back empty', { providers: [] }],
    ['the machine did not answer', new Error('offline')]
  ])('keeps the pick when %s', async (_case, answer) => {
    saveComposerSelection(pick('mine', 'removed'), WORK)
    getGlobalModelOptions.mockImplementation(async () => {
      if (answer instanceof Error) {
        throw answer
      }

      return answer
    })

    expect(await newChat('work')).toMatchObject({ model: 'mine', provider: 'removed' })
  })

  it('stops showing it on the button too', async () => {
    saveComposerSelection(pick('dead', 'removed'), null)

    const { refreshCurrentModel } = controls(vi.fn())
    await act(() => refreshCurrentModel())

    expect(getComposerModelSelection()).toEqual({ model: 'configured', provider: 'kept', source: 'default' })
  })

  it('follows a main model applied in Settings for an agent the window is not on', async () => {
    saveComposerSelection(pick('old'), WORK)
    followNewMainModel({ connectionId: 'local', profile: 'work' }, 'kept', 'applied')

    expect(await newChat('work')).not.toHaveProperty('model')
  })
})
