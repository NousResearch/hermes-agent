// @vitest-environment jsdom
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'

const getEnvVars = vi.fn(async (..._args: unknown[]) => ({}))
const setEnvVar = vi.fn(async (..._args: unknown[]) => ({ ok: true }))
const deleteEnvVar = vi.fn(async (..._args: unknown[]) => ({ ok: true }))
const noteVoiceLiveKeyWritten = vi.fn(async (..._args: unknown[]) => null)

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  deleteEnvVar: (...args: unknown[]) => deleteEnvVar(...args),
  getEnvVars: (...args: unknown[]) => getEnvVars(...args),
  setEnvVar: (...args: unknown[]) => setEnvVar(...args)
}))

vi.mock('@/store/confirm', () => ({ confirm: async () => true }))

const route = { connectionId: 'conn-active', profile: 'active' }

vi.mock('@/store/voice-live', () => ({
  noteVoiceLiveKeyWritten: (...args: unknown[]) => noteVoiceLiveKeyWritten(...args),
  // The real resolver fills missing halves from the active route at call time.
  resolveVoiceLiveOwner: (scope?: { connectionId?: string; profile?: string } | string) =>
    typeof scope === 'object' ? scope : { connectionId: route.connectionId, profile: scope ?? route.profile }
}))

import { useEnvCredentials } from './env-credentials'
import { SettingsOwnerContext } from './profile-scope'

afterEach(() => {
  route.connectionId = 'conn-active'
  route.profile = 'active'
  cleanup()
  vi.clearAllMocks()
})

async function renderLoaded() {
  const view = renderHook(() => useEnvCredentials())

  await waitFor(() => expect(view.result.current.vars).not.toBeNull())

  return view
}

describe('useEnvCredentials live-voice credential refresh', () => {
  it('refreshes the voice status once when a Gemini Live key is saved', async () => {
    const { result } = await renderLoaded()

    await act(async () => {
      await result.current.saveValue('GEMINI_LIVE_API_KEY', ' live-secret ')
    })

    expect(setEnvVar).toHaveBeenCalledOnce()
    expect(noteVoiceLiveKeyWritten).toHaveBeenCalledOnce()
    expect(noteVoiceLiveKeyWritten).toHaveBeenCalledWith('GEMINI_LIVE_API_KEY', { connectionId: 'conn-active', profile: 'active' })
  })

  it('carries the exact written owner when editing another agent', async () => {
    const owner = { connectionId: 'conn-b', profile: 'research' }
    const view = renderHook(() => useEnvCredentials(), {
      wrapper: ({ children }) => <SettingsOwnerContext value={owner}>{children}</SettingsOwnerContext>
    })

    await waitFor(() => expect(view.result.current.vars).not.toBeNull())
    await act(async () => {
      await view.result.current.saveValue('GEMINI_API_KEY', 'key')
    })

    expect(setEnvVar).toHaveBeenCalledWith('GEMINI_API_KEY', 'key', owner)
    expect(noteVoiceLiveKeyWritten).toHaveBeenCalledWith('GEMINI_API_KEY', owner)
  })

  it('refreshes the owner the write was issued for, not the route it ends on', async () => {
    let release: () => void = () => {}

    setEnvVar.mockImplementationOnce(() => new Promise(resolve => (release = () => resolve({ ok: true }))))
    const { result } = await renderLoaded()
    let saved: Promise<unknown> = Promise.resolve()

    act(() => {
      saved = result.current.saveValue('GEMINI_LIVE_API_KEY', 'live-secret')
    })

    route.profile = 'switched'
    await act(async () => {
      release()
      await saved
    })

    expect(noteVoiceLiveKeyWritten).toHaveBeenCalledWith('GEMINI_LIVE_API_KEY', {
      connectionId: 'conn-active',
      profile: 'active'
    })
  })

  it('refreshes the voice status when a Gemini key is cleared', async () => {
    const { result } = await renderLoaded()

    // Braces matter: an act callback that returns the handler's promise makes act async, and an
    // un-awaited async act wedges React's act queue so every later render in the file never commits.
    act(() => {
      result.current.rowProps.onClear('GEMINI_API_KEY')
    })

    await waitFor(() => expect(noteVoiceLiveKeyWritten).toHaveBeenCalledOnce())
    expect(deleteEnvVar).toHaveBeenCalledOnce()
  })

  it('refreshes the voice status when a staged edit of an OpenAI key is saved', async () => {
    const { result } = await renderLoaded()

    act(() => {
      result.current.rowProps.setEdits({ OPENAI_API_KEY: 'sk-new' })
    })

    act(() => {
      result.current.rowProps.onSave('OPENAI_API_KEY')
    })

    await waitFor(() => expect(noteVoiceLiveKeyWritten).toHaveBeenCalledOnce())
    expect(setEnvVar).toHaveBeenCalledOnce()
  })

  it('does not refresh the voice status when the write fails', async () => {
    setEnvVar.mockRejectedValueOnce(new Error('disk full'))
    const { result } = await renderLoaded()

    await act(async () => {
      await result.current.saveValue('GEMINI_LIVE_API_KEY', 'live-secret')
    })

    expect(noteVoiceLiveKeyWritten).not.toHaveBeenCalled()
  })

  it('does not refresh the voice status for a blank value that never reaches the backend', async () => {
    const { result } = await renderLoaded()

    await act(async () => {
      await result.current.saveValue('GEMINI_LIVE_API_KEY', '   ')
    })

    expect(setEnvVar).not.toHaveBeenCalled()
    expect(noteVoiceLiveKeyWritten).not.toHaveBeenCalled()
  })
})
