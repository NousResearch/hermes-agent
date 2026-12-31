import { beforeEach, describe, expect, it, vi } from 'vitest'

import { requestProviderImport } from './provider-import-action'

const state = vi.hoisted(() => ({
  save: vi.fn(),
  ask: vi.fn(),
  notify: vi.fn(),
  profile: 'work',
  kind: 'local'
}))
vi.mock('@/api/config', () => ({ importCustomEndpoints: state.save }))
vi.mock('@/i18n', () => ({ translateNow: (s: string) => s }))
vi.mock('./confirm', () => ({ confirm: state.ask }))
vi.mock('./connection-registry-state', () => ({
  registryConnectionKind: () => state.kind
}))
vi.mock('./gateway', () => ({ activeGatewayConnectionId: () => 'target' }))
vi.mock('./profile', () => ({
  $activeGatewayProfile: { get: () => state.profile }
}))
vi.mock('./notifications', () => ({ notify: state.notify }))

const draft = {
  baseUrl: 'https://example.org',
  apiKey: 'sk-demo-123',
  protocols: ['openai-chat']
}
const data = btoa(JSON.stringify(draft)).replace(/=+$/, '')

describe('provider import confirmation', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    state.profile = 'work'
    state.kind = 'local'
  })
  it('sends nothing if cancelled and never previews the key', async () => {
    state.ask.mockResolvedValue(false)
    await requestProviderImport(data)
    expect(state.ask).toHaveBeenCalledOnce()
    expect(JSON.stringify(state.ask.mock.calls)).not.toContain(draft.apiKey)
    expect(state.save).not.toHaveBeenCalled()
  })
  it('pins the confirmed local profile', async () => {
    state.ask.mockResolvedValue(true)
    state.save.mockResolvedValue({ names: ['Chat'] })
    await requestProviderImport(data)
    expect(state.save).toHaveBeenCalledWith(draft, {
      connectionId: 'target',
      profile: 'work'
    })
  })
  it('rejects remote owners and profile switches during confirmation', async () => {
    state.kind = 'ssh'
    await requestProviderImport(data)
    expect(state.ask).not.toHaveBeenCalled()
    state.kind = 'local'
    state.ask.mockImplementation(() => {
      state.profile = 'other'
      return true
    })
    await requestProviderImport(data)
    expect(state.save).not.toHaveBeenCalled()
  })
  it('keeps credentials out of error notifications', async () => {
    state.ask.mockResolvedValue(true)
    state.save.mockRejectedValue(new Error(draft.apiKey))
    await requestProviderImport(data)
    expect(state.notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'error' }))
    expect(JSON.stringify(state.notify.mock.calls)).not.toContain(draft.apiKey)
  })
})
