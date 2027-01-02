import { useStore } from '@nanostores/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import {
  $desktopOnboarding,
  type DesktopOnboardingState,
  type OnboardingContext,
  startCliSignIn,
  startManualLocalEndpoint
} from '@/store/onboarding'
import { makeOAuthProvider } from '@/test/oauth-provider'

import { FlowPanel } from './flow'

import { DesktopOnboardingOverlay } from '.'

// Only the catalog fetch is replaced; the model assignment keeps its real path
// down to window.hermesDesktop.api so the test observes the wire body.
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getGlobalModelOptions: async () => ({
    providers: [
      { free_tier: false, models: ['gpt-5.6-terra'], name: 'OpenAI OAuth (ChatGPT)', slug: 'openai' },
      { models: ['deepseek/deepseek-v4-flash-0731'], name: 'Nous Portal', slug: 'nous' }
    ]
  })
}))

// The real picker is a cmdk/Radix dialog; stand in a button that reports the
// same {provider, model} selection shape the real one emits.
vi.mock('@/components/model-picker', () => ({
  ModelPickerDialog: ({
    onSelect,
    open
  }: {
    onSelect: (selection: { model: string; provider: string }) => void
    open: boolean
  }) =>
    open ? (
      <button onClick={() => onSelect({ model: 'deepseek/deepseek-v4-flash-0731', provider: 'nous' })} type="button">
        pick-nous-model
      </button>
    ) : null
}))

const ctx: OnboardingContext = { requestGateway: async () => undefined as never }

function confirmingModelState() {
  return {
    configured: false,
    flow: {
      status: 'confirming_model',
      currentModel: 'gpt-5.6-terra',
      label: 'OpenAI OAuth (ChatGPT)',
      providerSlug: 'openai',
      saving: false
    },
    mode: 'oauth',
    providers: null,
    reason: null,
    requested: false,
    firstRunSkipped: false,
    manual: false,
    localEndpoint: false,
    freeTierReady: false
  } satisfies DesktopOnboardingState
}

function Harness({ scope }: { scope?: OnboardingContext['scope'] }) {
  const state = useStore($desktopOnboarding)
  const [client] = useState(() => new QueryClient({ defaultOptions: { queries: { retry: false } } }))

  return (
    <QueryClientProvider client={client}>
      <FlowPanel ctx={{ ...ctx, scope }} flow={state.flow} leaving={false} onBegin={() => undefined} />
    </QueryClientProvider>
  )
}

beforeEach(() => {
  $desktopOnboarding.set(confirmingModelState())
})

afterEach(() => {
  cleanup()
  $desktopOnboarding.set({ ...confirmingModelState(), configured: null, flow: { status: 'idle' } })
})

it('shows onboarding when reopened after completing it in the same window', async () => {
  vi.useFakeTimers()

  try {
    const state = confirmingModelState()
    $desktopOnboarding.set({
      ...state,
      manual: true,
      flow: { ...state.flow, status: 'confirming_model', savedModel: true }
    })
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const onCompleted = vi.fn()
    render(
      <QueryClientProvider client={client}>
        <DesktopOnboardingOverlay enabled={false} onCompleted={onCompleted} profile="default" requestGateway={ctx.requestGateway} />
      </QueryClientProvider>
    )

    const done = screen.getByRole('button', { name: 'Done' })
    fireEvent.click(done)
    await act(() => vi.advanceTimersByTimeAsync(1500))
    expect(onCompleted).toHaveBeenCalledTimes(1)
    expect(done.isConnected).toBe(false)

    act(() => startManualLocalEndpoint())
    const form = screen.getByPlaceholderText('http://127.0.0.1:8000/v1')
    expect(form.closest('.onboarding-v2')?.className).not.toMatch(/pointer-events-none|opacity-0/)
  } finally {
    vi.useRealTimers()
  }
})

describe('ConfirmingModelPanel model pick', () => {
  it('keeps the picker open after a rejected model assignment', async () => {
    const pending = Promise.withResolvers<never>()
    const api = vi.fn(() => pending.promise)
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
    render(<Harness />)

    fireEvent.click(screen.getByRole('button', { name: 'Change' }))
    fireEvent.click(await screen.findByRole('button', { name: 'pick-nous-model' }))
    await waitFor(() => expect(api).toHaveBeenCalled())
    expect((screen.getByRole('button', { name: 'Change' }) as HTMLButtonElement).disabled).toBe(true)
    pending.reject(new Error('400: unknown model'))

    await waitFor(() => expect($desktopOnboarding.get().flow).toMatchObject({ saving: false, providerSlug: 'openai' }))
    expect(screen.getByRole('button', { name: 'pick-nous-model' })).toBeTruthy()
  })

  it('persists a cross-provider pick against the picked model provider, not the sign-in provider', async () => {
    const calls: { body?: unknown; path: string }[] = []

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        api: async ({ body, path }: { body?: unknown; path: string }) => {
          calls.push({ body, path })

          if (path === '/api/model/set') {
            return { ok: true, provider: 'nous', model: 'deepseek/deepseek-v4-flash-0731' }
          }

          throw new Error(`unexpected api path: ${path}`)
        }
      }
    })

    render(<Harness />)

    // The Pro badge only renders once the catalog query has resolved — the
    // relabel below reads the picked provider's name from that catalog.
    await screen.findByText('Pro')

    // The user signed in with OpenAI OAuth; the picker offers a deepseek
    // model that only Nous Portal serves.
    fireEvent.click(screen.getByRole('button', { name: 'Change' }))
    fireEvent.click(await screen.findByRole('button', { name: 'pick-nous-model' }))

    await waitFor(() => expect(calls.some(c => c.path === '/api/model/set')).toBe(true))

    expect(calls.find(c => c.path === '/api/model/set')?.body).toMatchObject({
      scope: 'main',
      provider: 'nous',
      model: 'deepseek/deepseek-v4-flash-0731'
    })

    const flow = $desktopOnboarding.get().flow
    expect(flow.status).toBe('confirming_model')

    if (flow.status === 'confirming_model') {
      expect(flow.providerSlug).toBe('nous')
      expect(flow.label).toBe('Nous Portal')
    }
  })
})

describe('ConfirmingModelPanel sign-in result', () => {
  it('names the account and what moved before Begin', async () => {
    $desktopOnboarding.set({
      ...confirmingModelState(),
      flow: {
        currentModel: 'gpt-5.6-terra',
        label: 'OpenAI OAuth (ChatGPT)',
        providerSlug: 'openai',
        saving: false,
        signedIn: { email: 'someone@example.com', handoff: { lines: ['Your apps moved.'], state: 'claimed' } },
        status: 'confirming_model'
      }
    })

    render(<Harness />)
    expect(screen.getByText('someone@example.com')).toBeTruthy()
    expect(screen.getByText('Your apps moved.')).toBeTruthy()
  })

  it('shows Done and unchanged-default messaging when keepExistingDefault is true', () => {
    $desktopOnboarding.set({
      ...confirmingModelState(),
      configured: true,
      manual: true,
      flow: {
        currentModel: 'claude-opus-5-6',
        keepExistingDefault: true,
        label: 'ChatGPT or Codex Subscription',
        providerSlug: 'anthropic',
        saving: false,
        status: 'confirming_model'
      }
    })

    render(<Harness />)

    expect(screen.getByText('ChatGPT or Codex Subscription connected')).toBeTruthy()
    expect(screen.getByText("Your default model wasn't changed. New models are ready in the model picker.")).toBeTruthy()
    expect(screen.getByText('claude-opus-5-6')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Done' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Begin' })).toBeNull()
  })
})

describe('external CLI sign-in step', () => {
  const longCommand = '/Users/someone/.nvm/current/bin/claude auth login'

  beforeEach(() => {
    $desktopOnboarding.set({
      ...confirmingModelState(),
      flow: {
        copied: false,
        provider: {
          cli_command: longCommand,
          docs_url: '',
          flow: 'external',
          id: 'claude-subscription-directsdk-experimental',
          name: 'Claude Subscription DirectSDK (Experimental)',
          status: { logged_in: false }
        },
        status: 'external_pending'
      }
    })
  })

  it('keeps the command selectable and the Copy and continue actions rendered', () => {
    render(<Harness />)

    const command = screen.getByText(longCommand, { exact: false }).closest('code')

    const selectable = command?.querySelector('[data-selectable-text="true"]')

    // Only the command is selectable: a copied "$" prompt would not run in a shell.
    expect(selectable?.textContent).toBe(longCommand)
    expect(screen.getByRole('button', { name: 'Copy' })).toBeTruthy()
    expect(screen.getByRole('button', { name: "I've signed in" })).toBeTruthy()
  })

  it('names the machine to run it on when the agent lives elsewhere, and nothing for this computer', () => {
    const row = { authMode: 'token' as const, tokenPreview: null, tokenSet: false, url: '' }
    $connectionsRegistry.set({
      connections: [
        { ...row, id: 'local', kind: 'local', label: 'This device' },
        { ...row, id: 'studio', kind: 'ssh', label: 'Studio box' }
      ],
      primary: 'local',
      secureTokenStorage: true,
      version: 2
    })
    const view = render(<Harness scope={{ connectionId: 'studio', profile: 'default' }} />)
    expect(screen.getByText('Run it on Studio box, not on this computer.')).toBeTruthy()

    view.rerender(<Harness scope={{ connectionId: 'local', profile: 'default' }} />)
    expect(screen.queryByText(/not on this computer/)).toBeNull()
    $connectionsRegistry.set(null)
  })
})

describe('discontinued Qwen OAuth sign-in step', () => {
  it('says the login was discontinued and to pick an API-key Qwen provider, not that it signs in itself', () => {
    $desktopOnboarding.set({
      ...confirmingModelState(),
      flow: {
        copied: false,
        provider: {
          cli_command: 'hermes model',
          completion: 'saved_model',
          docs_url: '',
          flow: 'external',
          id: 'qwen-oauth',
          name: 'Qwen (legacy Qwen CLI login, discontinued)',
          status: { logged_in: false }
        },
        status: 'external_pending'
      }
    })

    render(<Harness />)

    expect(screen.getByText(/Qwen OAuth sign-in was discontinued/)).toBeTruthy()
    expect(screen.getByText(/pick an API-key Qwen provider/)).toBeTruthy()
    expect(screen.queryByText(/signs in through its own CLI/)).toBeNull()
  })
})

describe('a failed CLI account sign-in', () => {
  it('Try again signs the same account in again, never the profile\'s own login', async () => {
    const starts: unknown[] = []
    const claude = {
      ...makeOAuthProvider('claude-cli', 'Claude'),
      cli_login: { accounts: true },
      flow: 'external' as const
    }

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        api: async ({ body, path }: { body?: unknown; path: string }) => {
          if (path.endsWith('/start')) {
            starts.push(body)

            return { account: (body as { account: string }).account, expires_in: 900, flow: 'cli_login', poll_interval: 1, session_id: `s${starts.length}` }
          }

          if (path.includes('/poll/')) {
            return { error_message: 'Login failed', status: 'error' }
          }

          return { ok: true }
        }
      }
    })

    await startCliSignIn(claude, ctx, 'acc001')
    await waitFor(() => expect($desktopOnboarding.get().flow.status).toBe('error'))
    render(<Harness />)
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(starts).toEqual([{ account: 'acc001' }, { account: 'acc001' }]))
  })
})
