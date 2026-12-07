// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'
import { $desktopOnboarding, type OnboardingContext, startManualBedrock } from '@/store/onboarding'

import { BedrockForm } from './bedrock-form'

const STATUS = { method: null, profile: '', profiles: [] as string[], region: 'eu-west-1' }
const CONNECTED = { message: '', model: 'eu.anthropic.claude-sonnet-4-6', ok: true, warning: '' }

let connectReply = CONNECTED
let status: typeof STATUS | (Omit<typeof STATUS, 'method'> & { method: 'profile' }) = STATUS
const api = vi.fn()

const ctx: OnboardingContext = {
  requestGateway: vi.fn(async () => ({}) as never),
  scope: { connectionId: null, profile: 'work' }
}

const bedrockCalls = (method: string) =>
  api.mock.calls
    .map(([request]) => request as HermesApiRequest)
    .filter(request => request.path === '/api/providers/bedrock' && (request.method ?? 'GET') === method)

beforeEach(() => {
  connectReply = CONNECTED
  status = STATUS
  api.mockReset()
  api.mockImplementation(async ({ method, path }: HermesApiRequest) => {
    if (path === '/api/providers/bedrock') {
      return method === 'POST' ? connectReply : method === 'DELETE' ? { ok: true } : status
    }

    return { ok: true, providers: [] }
  })
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
  startManualBedrock('work')
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

async function enterKeys() {
  fireEvent.change(await screen.findByLabelText('Access key ID'), { target: { value: 'AKIAEXAMPLE' } })
  fireEvent.change(screen.getByLabelText('Secret access key'), { target: { value: 'shh' } })
}

describe('BedrockForm', () => {
  it('connects with the entered keys for the target profile and moves to model confirmation', async () => {
    render(<BedrockForm canGoBack ctx={ctx} />)
    const connect = await screen.findByRole('button', { name: 'Connect' })

    expect(connect.hasAttribute('disabled')).toBe(true)
    await enterKeys()
    fireEvent.click(connect)

    await waitFor(() => expect($desktopOnboarding.get().flow.status).toBe('confirming_model'))
    expect($desktopOnboarding.get().flow).toMatchObject({
      currentModel: 'eu.anthropic.claude-sonnet-4-6',
      providerSlug: 'bedrock'
    })
    expect(bedrockCalls('POST')).toEqual([
      expect.objectContaining({
        body: {
          access_key_id: 'AKIAEXAMPLE',
          method: 'access_keys',
          region: 'eu-west-1',
          secret_access_key: 'shh',
          session_token: ''
        },
        profile: 'work'
      })
    ])
  })

  it('keeps a refused sign-in on the form with the reason', async () => {
    connectReply = { message: 'These AWS credentials have expired.', model: '', ok: false, warning: '' }
    render(<BedrockForm canGoBack ctx={ctx} />)
    await enterKeys()
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))

    expect((await screen.findByRole('alert')).textContent).toBe('These AWS credentials have expired.')
    expect($desktopOnboarding.get().flow.status).toBe('idle')
  })

  it('opens on the saved profile and can disconnect it', async () => {
    status = { method: 'profile', profile: 'sso', profiles: ['default', 'sso'], region: 'us-west-2' }
    render(<BedrockForm canGoBack ctx={ctx} />)

    expect((await screen.findByRole('combobox')).textContent).toContain('sso')
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }))

    await waitFor(() => expect(screen.queryByRole('button', { name: 'Disconnect' })).toBeNull())
    expect(bedrockCalls('DELETE')).toHaveLength(1)
  })

  it('says so when the backend has no Bedrock route', async () => {
    api.mockRejectedValue(new Error('404'))
    render(<BedrockForm canGoBack ctx={ctx} />)

    expect(await screen.findByText(/Could not load the Bedrock settings/)).toBeTruthy()
  })
})

describe('Bedrock form state', () => {
  it('survives the provider-list refresh the manual overlay runs', async () => {
    const { refreshOnboardingProviders } = await import('@/store/onboarding')

    await refreshOnboardingProviders()

    expect($desktopOnboarding.get().bedrockForm).toBe(true)
  })
})
