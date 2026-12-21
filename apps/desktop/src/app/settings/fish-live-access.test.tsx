// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'
import { liveCredentialsChanged } from '@/store/voice-live'

import { LiveVoiceAccess } from './live-voice-access'
import { SettingsOwnerContext } from './profile-scope'

vi.mock('@/store/voice-live', () => ({ liveCredentialsChanged: vi.fn(), signInForLiveEngine: vi.fn() }))
const gatewayRequest = vi.hoisted(() => vi.fn())
vi.mock('@/store/gateway', async original => ({
  ...(await original<object>()),
  requestGatewayForAgent: gatewayRequest
}))

const owner = { connectionId: 'remote', profile: 'studio' }
const secret = 'synthetic-fish-test'
const checkPath = '/api/audio/voice-live/fish/check'
const ready = { ok: true, status: 'ready', missing: [] }
const copy = en.composer

function panel(profile = owner) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      <SettingsOwnerContext.Provider value={profile}>
        <LiveVoiceAccess authFor={() => undefined} onAuthChange={vi.fn()} />
      </SettingsOwnerContext.Provider>
    </I18nProvider>
  )
}

interface Request {
  body?: { key?: string; value?: string }
  method?: string
  path: string
}

function setup(hasKey = false) {
  const check = vi.fn(async (_request: Request): Promise<unknown> => ready)
  const write = vi.fn(async (_request: Request) => ({ ok: true }))
  const credentials = { api_key: hasKey, subscription: false }
  const api = vi.fn(async (request: Request) => {
    if (request.path === checkPath) {
      return check(request)
    }
    if (request.path === '/api/env') {
      const saved = await write(request)
      if (saved.ok && request.body?.key === 'FISH_REALTIME_API_KEY') {
        credentials.api_key = true
      }
      return saved
    }
    if (request.path !== '/api/audio/voice-live/status') {
      throw new Error('Unexpected endpoint')
    }

    return {
      ok: true,
      mode: 'fish-live',
      available: credentials.api_key,
      engines: { 'fish-live': { available: credentials.api_key, credentials } }
    }
  })
  vi.stubGlobal('hermesDesktop', { api })
  const view = render(panel())

  return { api, check, credentials, view, write }
}

const click = async (name: string) => fireEvent.click(await screen.findByRole('button', { name }))

async function pasteKey(action = copy.voiceEngineFishLiveNeedsKey) {
  await click(action)
  const input = screen.getByLabelText(copy.voiceAccessFishKey)
  fireEvent.change(input, { target: { value: '  ' + secret + '  ' } })
  return input
}

afterEach(() => {
  cleanup()
  queryClient.clear()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

describe('Fish Audio Realtime setup', () => {
  it('shows the missing setup and next call status until a key is saved', async () => {
    const { check } = setup()
    expect(await screen.findByText('Not set up')).toBeTruthy()
    expect(screen.getByText('Next call: not available yet.')).toBeTruthy()
    expect(screen.getByText(/\$1\.20\/hr.*30 minutes.*\$0\.60/)).toBeTruthy()
    check.mockResolvedValueOnce({ ok: true, status: 'invalid' })
    await pasteKey()
    await click(copy.voiceFishCheckSave)
    await screen.findByRole('alert')
    expect(screen.getByText('Not set up')).toBeTruthy()
    expect(screen.getByText(copy.voiceAccessNextNone)).toBeTruthy()

    await click(copy.voiceFishCheckSave)
    await screen.findByText(copy.voiceFishReady)
    expect(screen.queryByText('Not set up')).toBeNull()
    expect(screen.queryByText(copy.voiceAccessNextNone)).toBeNull()
  })

  it('checks one masked key and saves only the agent’s Realtime key without inspecting plugins or calling', async () => {
    const { api, check, write } = setup()
    const input = await pasteKey()
    expect(input.getAttribute('type')).toBe('password')
    expect(screen.getByRole('link', { name: 'Get a key' }).getAttribute('href')).toBe(
      'https://fish.audio/app/api-keys/'
    )
    expect(screen.getByText(copy.voiceFishHelp)).toBeTruthy()
    expect(check).not.toHaveBeenCalled()
    expect(write).not.toHaveBeenCalled()
    await click(copy.voiceFishCheckSave)
    await screen.findByText(copy.voiceFishReady)
    await screen.findByRole('button', { name: copy.voiceFishChange })
    expect(gatewayRequest).not.toHaveBeenCalled()
    expect(check).toHaveBeenCalledWith(expect.objectContaining({ ...owner, body: { key: secret }, method: 'POST' }))
    expect(write).toHaveBeenCalledOnce()
    expect(write).toHaveBeenCalledWith(
      expect.objectContaining({ ...owner, body: { key: 'FISH_REALTIME_API_KEY', value: secret }, method: 'PUT' })
    )
    expect(check).toHaveBeenCalledBefore(write)
    expect(liveCredentialsChanged).toHaveBeenCalledOnce()
    expect(screen.queryByDisplayValue(secret)).toBeNull()
    expect(api.mock.calls.some(([request]) => request.path.endsWith('/session'))).toBe(false)
  })

  it('checks a saved key only on request and never fetches its value', async () => {
    const { api, check, write } = setup(true)
    await screen.findByText(copy.voiceAccessFishSaved)
    expect(screen.queryByText(copy.voiceFishReady)).toBeNull()
    expect(check).not.toHaveBeenCalled()
    await click(copy.voiceFishCheck)
    await screen.findByText(copy.voiceFishReady)
    expect(check).toHaveBeenCalledWith(expect.objectContaining({ ...owner, body: {} }))
    expect(write).not.toHaveBeenCalled()
    expect(gatewayRequest).not.toHaveBeenCalled()
    expect(api.mock.calls.some(([request]) => request.path.startsWith('/api/env'))).toBe(false)
  })

  it('keeps the saved key after a rejected replacement and allows a corrected one', async () => {
    const { check, write } = setup(true)
    check.mockResolvedValueOnce({ ok: true, status: 'classic' })
    const input = await pasteKey(copy.voiceFishChange)
    await click(copy.voiceFishCheckSave)
    expect((await screen.findByRole('alert')).textContent).toContain(copy.voiceFishClassic)
    expect(write).not.toHaveBeenCalled()
    fireEvent.change(input, { target: { value: 'corrected' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    await screen.findByText(copy.voiceFishReady)
    expect(write).toHaveBeenCalledOnce()
    expect(write).toHaveBeenCalledWith(
      expect.objectContaining({ ...owner, body: { key: 'FISH_REALTIME_API_KEY', value: 'corrected' }, method: 'PUT' })
    )
  })

  it.each([
    [{ status: 'permissions', missing: ['tokens:mint', secret] }, copy.voiceFishMissing('tokens')],
    [{ status: 'permissions', missing: ['realtime:write'] }, copy.voiceFishMissing('calls')],
    [{ status: 'permissions', missing: ['realtime:write', 'tokens:mint'] }, copy.voiceFishMissing('both')],
    [{ status: 'invalid' }, copy.voiceFishInvalid],
    [{ ok: false, status: 'ready' }, copy.voiceFishUnavailable],
    [{ status: 'unavailable', detail: secret }, copy.voiceFishUnavailable]
  ] as const)('does not save or echo an unusable result %j', async (reply, message) => {
    const { check, write } = setup()
    check.mockResolvedValueOnce({ ...ready, ...reply })
    await pasteKey()
    await click(copy.voiceFishCheckSave)
    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toContain(message)
    expect(alert.textContent).not.toContain(secret)
    expect(write).not.toHaveBeenCalled()
    expect(screen.queryByText(copy.voiceFishReady)).toBeNull()
  })

  it('never saves or echoes a key when the access endpoint is unavailable', async () => {
    const { check, write } = setup()
    check.mockRejectedValueOnce(new Error(secret))
    await pasteKey()
    await click(copy.voiceFishCheckSave)
    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toContain(copy.voiceFishUnavailable)
    expect(alert.textContent).not.toContain(secret)
    expect(write).not.toHaveBeenCalled()
  })

  it.each([{ ...owner, connectionId: 'local' }, { ...owner, profile: 'other' }])(
    'drops the draft and pending save when the owner changes to %j',
    async next => {
      const { check, view, write } = setup()
      const pending = Promise.withResolvers<typeof ready>()
      check.mockReturnValueOnce(pending.promise)
      await pasteKey()
      await click(copy.voiceFishCheckSave)
      await screen.findByText(copy.voiceFishChecking)
      view.rerender(panel(next))
      await screen.findByRole('button', { name: copy.voiceEngineFishLiveNeedsKey })
      await act(async () => pending.resolve(ready))
      expect(screen.queryByLabelText(copy.voiceAccessFishKey)).toBeNull()
      expect(write).not.toHaveBeenCalled()
    }
  )

  it('rechecks for a key added in another window before saving the first one', async () => {
    const { credentials, write } = setup()
    await pasteKey()
    credentials.api_key = true
    await click(copy.voiceFishCheckSave)
    await screen.findByRole('alert')
    expect(write).not.toHaveBeenCalled()
  })

  it('does not claim readiness when the gateway refuses the save', async () => {
    const { write } = setup()
    write.mockResolvedValueOnce({ ok: false }).mockRejectedValueOnce(new Error(secret))
    await pasteKey()
    for (let i = 0; i < 2; i++) {
      await click(copy.voiceFishCheckSave)
      const alert = await screen.findByRole('alert')
      expect(alert.textContent).toContain(copy.voiceFishWriteFailed)
      expect(alert.textContent).not.toContain(secret)
      expect(screen.queryByText(copy.voiceFishReady)).toBeNull()
    }
  })
})
