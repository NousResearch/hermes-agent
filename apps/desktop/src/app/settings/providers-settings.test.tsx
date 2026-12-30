import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ConfirmHost } from '@/components/confirm-host'
import { $confirmRequest } from '@/store/confirm'
import { $shellChoice } from '@/store/shell-variant'
import type { EnvVarInfo, OAuthProvider, ProfileInfo } from '@/types/hermes'

const listOAuthProviders = vi.fn()
const listCliLoginAccounts = vi.fn()
const disconnectOAuthProvider = vi.fn()
const deleteEnvVar = vi.fn()
const getEnvVars = vi.fn()
const revealEnvVar = vi.fn()
const setEnvVar = vi.fn()
const startManualProviderOAuth = vi.fn()
const startManualLocalEndpoint = vi.fn()
const onboarding = atom({ manual: false })

vi.mock(import('@/store/profile'), async importOriginal => ({
  ...(await importOriginal()),
  $activeGatewayProfile: atom('alpha'),
  $profiles: atom<ProfileInfo[]>([]),
  refreshProfiles: async () => []
}))

vi.mock(import('@/hermes'), async importOriginal => ({
  ...(await importOriginal()),
  setApiRequestProfile: vi.fn(),
  getProfiles: async () => ({ profiles: (await import('@/store/profile')).$profiles.get() }),
  deleteEnvVar: (...args: unknown[]) => deleteEnvVar(...args),
  disconnectOAuthProvider: (...args: unknown[]) => disconnectOAuthProvider(...args),
  getEnvVars: (...args: unknown[]) => getEnvVars(...args),
  listCliLoginAccounts: (...args: unknown[]) => listCliLoginAccounts(...args),
  listOAuthProviders: (...args: unknown[]) => listOAuthProviders(...args),
  revealEnvVar: (...args: unknown[]) => revealEnvVar(...args),
  setEnvVar: (...args: unknown[]) => setEnvVar(...args)
}))

vi.mock('@/store/onboarding', () => ({
  $desktopOnboarding: onboarding,
  startManualProviderOAuth: (...args: unknown[]) => startManualProviderOAuth(...args),
  startManualLocalEndpoint: (reason: null | string) => startManualLocalEndpoint(reason)
}))

// Local Models has its own pane and store coverage; here it only has to prove the tab reaches it
// instead of falling back to the API-keys view.
vi.mock('./local-models-settings', () => ({
  LocalModelsSettings: () => <div data-testid="local-models-pane" />
}))

vi.mock('./custom-endpoints-settings', () => ({
  CustomEndpointsSettings: () => <div data-testid="endpoints-pane" />
}))

// Load once at module scope so no test's 15s budget pays the heavy transform
// + import (the first-test timeout flake under CI load).
const { ProvidersSettings } = await import('./providers-settings')
const { $settingsScopeOverride } = await import('@/store/settings-scope')
const { $localModelsEnabled } = await import('@/store/local-models-flag')
const { SettingsOwnerContext } = await import('./profile-scope')
const { $activeGatewayProfile, $profiles } = await import('@/store/profile')

function provider(id: string, loggedIn: boolean, patch: Partial<OAuthProvider> = {}): OAuthProvider {
  return {
    cli_command: `hermes auth add ${id}`,
    disconnectable: true,
    docs_url: '',
    flow: 'device_code',
    id,
    name: id === 'nous' ? 'Nous Portal' : 'MiniMax',
    status: {
      logged_in: loggedIn
    },
    ...patch
  }
}

// One `/api/env` row (an EnvVarInfo) for the API-keys view. Mirrors the
// `provider()` factory above: a valid base + per-test overrides, typed against
// the real response shape so it can't drift from EnvVarInfo.
function keyVar(patch: Partial<EnvVarInfo> = {}): EnvVarInfo {
  return {
    advanced: false,
    category: 'provider',
    description: '',
    is_password: true,
    is_set: false,
    provider: '',
    provider_label: '',
    redacted_value: null,
    tools: [],
    url: '',
    ...patch
  }
}

beforeEach(() => {
  // The classic page; the redesign's key list is covered in its own test.
  $shellChoice.set(false)
  onboarding.set({ manual: false })
  getEnvVars.mockReset().mockResolvedValue({})
  deleteEnvVar.mockResolvedValue({ ok: true })
  disconnectOAuthProvider.mockResolvedValue({ ok: true, provider: 'nous' })
  revealEnvVar.mockResolvedValue({ value: 'old-secret' })
  setEnvVar.mockResolvedValue({ ok: true })
  listOAuthProviders.mockResolvedValue({
    providers: [provider('nous', true), provider('minimax-oauth', false)]
  })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $confirmRequest.set(null)
  vi.restoreAllMocks()
  vi.clearAllMocks()
})

// Removal goes through confirm() from @/store/confirm, so the host has to be
// mounted for the prompt to render — same as in the real app shell.
async function renderProvidersSettings() {
  let result: ReturnType<typeof render>
  await act(async () => {
    result = render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="accounts" />
        <ConfirmHost />
      </QueryClientProvider>
    )
  })

  return result!
}

describe('ProvidersSettings', () => {
  it.each([false, true])('recovers a failed credentials read without restarting OAuth (Portal %s)', async redesign => {
    $shellChoice.set(redesign)
    const owner = { connectionId: 'west', profile: 'first' }
    const key = keyVar({ is_set: true, provider: 'widget', provider_label: 'Widget', redacted_value: '•••' })
    getEnvVars.mockRejectedValueOnce(new Error('private-detail')).mockResolvedValueOnce({ WIDGET_API_KEY: key })
    const onViewChange = vi.fn()
    const { container } = render(
      <SettingsOwnerContext.Provider value={owner}>
        <ProvidersSettings onClose={vi.fn()} onViewChange={onViewChange} showViewSwitcher view="keys" />
      </SettingsOwnerContext.Provider>
    )

    expect((await screen.findByRole('alert')).textContent).toContain('API keys failed to load')
    expect(container.textContent).not.toContain('private-detail')
    expect(container.querySelector('input[type="password"]')).toBeNull()
    if (redesign) {
      expect(screen.getAllByRole('tab').length).toBeGreaterThan(1)
    }

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByText('Widget')).toBeTruthy()
    expect(getEnvVars.mock.calls).toEqual([[owner], [owner]])
    expect(listOAuthProviders).toHaveBeenCalledTimes(1)
    expect(setEnvVar).not.toHaveBeenCalled()
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('lets the reader leave Accounts on env failure while OAuth is pending', async () => {
    $shellChoice.set(true)
    getEnvVars.mockRejectedValueOnce(new Error('private-detail'))
    listOAuthProviders.mockImplementation(() => new Promise(() => {}))
    const props = { onClose: vi.fn(), onViewChange: vi.fn(), showViewSwitcher: true }
    const { rerender } = render(<ProvidersSettings {...props} view="accounts" />)

    expect(await screen.findByRole('alert')).toBeTruthy()
    expect(screen.getAllByRole('tab').length).toBeGreaterThan(1)
    rerender(<ProvidersSettings {...props} view="custom-endpoints" />)
    expect(screen.getByTestId('endpoints-pane')).toBeTruthy()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(getEnvVars).toHaveBeenCalledTimes(1)
  })

  it('shows a failed status check as unknown with a retry, never as signed out', async () => {
    const codex = provider('openai-codex', false, { name: 'OpenAI Codex' })
    listOAuthProviders.mockResolvedValueOnce({
      providers: [{ ...codex, status: { check_failed: true, error: 'auth.json: Permission denied', logged_in: false } }]
    })
    await renderProvidersSettings()

    expect(await screen.findByText("Couldn't check this sign-in")).toBeTruthy()
    expect(screen.getByText('auth.json: Permission denied')).toBeTruthy()

    listOAuthProviders.mockResolvedValueOnce({ providers: [{ ...codex, status: { logged_in: true } }] })
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    expect(await screen.findByText('Connected', { selector: 'span' })).toBeTruthy()
    expect(screen.queryByText("Couldn't check this sign-in")).toBeNull()
  })

  it('reads and saves API keys for the shared Settings target and reloads when it changes', async () => {
    $activeGatewayProfile.set('profile-a')
    $settingsScopeOverride.set('profile-b')
    $profiles.set(
      ['profile-a', 'profile-b'].map(name => ({
        name,
        has_env: false,
        is_default: false,
        model: null,
        path: '',
        provider: null,
        skill_count: 0
      }))
    )
    getEnvVars.mockResolvedValue({ WIDGET_API_KEY: keyVar({ provider: 'widget', provider_label: 'Widget' }) })

    try {
      const { container } = render(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />)
      await screen.findByText('Widget')
      expect(getEnvVars).toHaveBeenLastCalledWith('profile-b')
      expect(screen.getByText('Applies to')).toBeTruthy()
      const input = container.querySelector('input[type="password"]')!
      fireEvent.focus(input)
      fireEvent.change(input, { target: { value: 'fixture-key' } })
      fireEvent.click(screen.getByRole('button', { name: 'Save' }))
      await waitFor(() => expect(setEnvVar).toHaveBeenCalledWith('WIDGET_API_KEY', 'fixture-key', 'profile-b'))
      fireEvent.click(screen.getByRole('button', { name: 'profile-a' }))
      // Back onto the app's active profile: no override is stored, but the
      // request must still name it (#118432).
      await waitFor(() => expect(getEnvVars).toHaveBeenLastCalledWith('profile-a'))
    } finally {
      cleanup()
      $settingsScopeOverride.set(null)
      $activeGatewayProfile.set('default')
      $profiles.set([])
    }
  })

  it('keeps expired accounts visible with their declared plan and sign-in copy', async () => {
    listOAuthProviders.mockResolvedValue({ providers: [provider('example', false, {
      flow: 'pkce', name: 'Example plan', plan_notice: 'Plan terms apply', sign_in_label: 'Sign in with Example',
      status: { email: 'test@gmail.com', expired: true, logged_in: false }, subtitle: 'Using Example'
    }), provider('other', false)] })
    await renderProvidersSettings()
    expect(await screen.findByText('Session expired')).toBeTruthy()
    for (const text of ['test@gmail.com', 'Example plan', 'Using Example', 'Plan terms apply']) {
      expect(screen.getByText(text)).toBeTruthy()
    }
    fireEvent.click(screen.getByRole('button', { name: 'Sign in with Example' }))
    expect(startManualProviderOAuth).toHaveBeenCalledWith('example', 'default')
  })

  it("keeps a not-connected CLI provider's signed-out accounts, each with its own Sign in again", async () => {
    // Every pooled account signed out: the provider is no longer connected, yet each account still needs its repair.
    const claude = provider('claude-cli', false, { cli_login: { accounts: true }, flow: 'external', name: 'Claude' })
    listOAuthProviders.mockResolvedValue({ providers: [provider('nous', true), claude] })
    listCliLoginAccounts.mockResolvedValue({
      accounts: [{ can_sign_in: true, id: 'acc001', label: 'work@example.com', reset_at: null, state: 'signed_out' }],
      provider: 'claude-cli'
    })
    await renderProvidersSettings()
    fireEvent.click(await screen.findByRole('button', { name: /Connect another provider/ }))
    expect(await screen.findByText('work@example.com')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Sign in again' }))
    expect(startManualProviderOAuth).toHaveBeenCalledWith('claude-cli', 'default', 'acc001')
  })

  it('uses the settings target for account reads, removal and sign-in', async () => {
    $settingsScopeOverride.set('beta')

    try {
      await renderProvidersSettings()
      expect(getEnvVars).toHaveBeenCalledWith('beta')
      expect(listOAuthProviders).toHaveBeenCalledWith('beta')
      fireEvent.click(await screen.findByText('Nous Portal'))
      expect(startManualProviderOAuth).toHaveBeenCalledWith('nous', 'beta')
      fireEvent.click(await screen.findByRole('button', { name: 'Remove Nous Portal' }))
      fireEvent.click(await screen.findByRole('button', { name: 'Disconnect' }))
      await waitFor(() => expect(disconnectOAuthProvider).toHaveBeenCalledWith('nous', 'beta'))
    } finally {
      $settingsScopeOverride.set(null)
    }
  })

  it('re-reads account state after an API key save', async () => {
    // Env-backed providers report through the OAuth list: after the key write the
    // Accounts view must show the new login without remounting the page.
    getEnvVars.mockResolvedValue({
      WIDGET_API_KEY: keyVar({ provider: 'widget', provider_label: 'Widget' })
    })
    listOAuthProviders.mockResolvedValueOnce({ providers: [provider('minimax-oauth', false)] })
    listOAuthProviders.mockResolvedValueOnce({
      providers: [
        provider('minimax-oauth', false),
        provider('nous', true, { status: { email: 'nous@example.com', logged_in: true } })
      ]
    })

    const { container, rerender } = render(
      <ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />
    )

    await screen.findByText('Widget')
    const input = container.querySelector('input[type="password"]')!
    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: 'fixture-key' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(listOAuthProviders).toHaveBeenCalledTimes(2))

    rerender(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="accounts" />)
    await screen.findByText('nous@example.com')
  })

  it('keeps an older account read from restoring a credential a newer read shows gone', async () => {
    // Save → clear fires two account reads. The clear's reply can land first, and the save's
    // older reply would then put `logged_in` back on a card whose key is already removed.
    getEnvVars.mockResolvedValue({
      WIDGET_API_KEY: keyVar({ provider: 'widget', provider_label: 'Widget' })
    })
    const reads: Array<(value: { providers: OAuthProvider[] }) => void> = []

    listOAuthProviders.mockImplementation(() => {
      const { promise, resolve } = Promise.withResolvers<{ providers: OAuthProvider[] }>()

      reads.push(resolve)

      return promise
    })

    const { container, rerender } = render(
      <>
        <ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />
        <ConfirmHost />
      </>
    )

    await waitFor(() => expect(reads).toHaveLength(1))
    await act(async () => reads[0]({ providers: [provider('minimax-oauth', false)] }))
    await screen.findByText('Widget')

    const input = container.querySelector('input[type="password"]')!

    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: 'fixture-key' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(reads).toHaveLength(2))

    fireEvent.click(await screen.findByText('Widget'))
    fireEvent.click(await screen.findByRole('button', { name: 'Remove Widget' }))
    fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Confirm' }))
    await waitFor(() => expect(reads).toHaveLength(3))

    // The newer read says the account is signed out; the older, stale one arrives last.
    await act(async () => reads[2]({ providers: [provider('nous', false)] }))
    await act(async () =>
      reads[1]({ providers: [provider('nous', true, { status: { email: 'nous@example.com', logged_in: true } })] })
    )

    rerender(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="accounts" />)
    expect(await screen.findByText('Nous Portal')).toBeTruthy()
    expect(screen.queryByText('nous@example.com')).toBeNull()
  })

  it('keeps an agent-owned provider read, sign-in and removal on that agent', async () => {
    $shellChoice.set(true)
    const owner = { connectionId: 'local', profile: 'research' }

    await act(async () => {
      render(
        <SettingsOwnerContext.Provider value={owner}>
          <ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="accounts" />
          <ConfirmHost />
        </SettingsOwnerContext.Provider>
      )
    })

    expect(getEnvVars).toHaveBeenCalledWith(owner)
    expect(listOAuthProviders).toHaveBeenCalledWith(owner)

    fireEvent.click(await screen.findByText('Nous Portal'))
    expect(startManualProviderOAuth).toHaveBeenCalledWith('nous', owner)

    fireEvent.click(await screen.findByRole('button', { name: 'Remove Nous Portal' }))
    fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Disconnect' }))
    await waitFor(() => expect(disconnectOAuthProvider).toHaveBeenCalledWith('nous', owner))
  })

  it('opens a provider key card configured only on a non-default profile and removes that key there', async () => {
    $settingsScopeOverride.set('beta')
    getEnvVars.mockResolvedValue({
      WIDGET_API_KEY: keyVar({ is_set: true, provider: 'widget', provider_label: 'Widget', redacted_value: '...1234' })
    })
    listOAuthProviders.mockResolvedValue({ providers: [] })

    try {
      await act(async () => {
        render(
          <>
            <ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />
            <ConfirmHost />
          </>
        )
      })

      const label = await screen.findByText('Widget')
      const card = label.closest('[role="button"]')!
      // The row is a real configuration target even without catalog description/
      // docs metadata — the inert case on a non-default profile.
      fireEvent.click(label)
      expect(card.getAttribute('aria-expanded')).toBe('true')

      fireEvent.click(await screen.findByRole('button', { name: 'Remove Widget' }))
      fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Confirm' }))
      await waitFor(() => expect(deleteEnvVar).toHaveBeenCalledWith('WIDGET_API_KEY', 'beta'))
    } finally {
      $settingsScopeOverride.set(null)
    }
  })

  it('says an inherited login belongs to the default profile and signs in here instead of deleting it', async () => {
    $settingsScopeOverride.set('beta')
    const hint = 'Signed in through the default profile; disconnect it there.'
    listOAuthProviders.mockResolvedValue({
      providers: [
        provider('nous', true, {
          disconnect_hint: hint,
          disconnectable: false,
          status: { inherited: true, logged_in: true }
        })
      ]
    })

    try {
      await renderProvidersSettings()

      expect((await screen.findAllByText(hint)).length).toBeGreaterThan(0)
      // The default profile owns that login: no destructive action may be offered here.
      expect(screen.queryByRole('button', { name: 'Remove Nous Portal' })).toBeNull()

      fireEvent.click(screen.getByText('Nous Portal'))
      expect(startManualProviderOAuth).toHaveBeenCalledWith('nous', 'beta')
    } finally {
      $settingsScopeOverride.set(null)
    }
  })

  it('lists the accounts and offers every provider sub-view on the standalone redesign page', async () => {
    $shellChoice.set(true)
    $localModelsEnabled.set(true)
    const onViewChange = vi.fn()

    try {
      await act(async () =>
        render(<ProvidersSettings onClose={vi.fn()} onViewChange={onViewChange} showViewSwitcher view="accounts" />)
      )

      expect(await screen.findByText('Nous Portal')).toBeTruthy()

      const tabs = screen.getAllByRole('tab').map(tab => tab.textContent)
      expect(tabs).toEqual(['Accounts', 'API keys', 'Custom Endpoints', 'Local Models'])
      fireEvent.click(screen.getByRole('tab', { name: 'API keys' }))
      expect(onViewChange).toHaveBeenCalledWith('keys')
    } finally {
      $localModelsEnabled.set(false)
    }
  })

  it.each([false, true])('opens independent panes without credential reads (Portal %s)', async redesign => {
    $shellChoice.set(redesign)
    $localModelsEnabled.set(true)
    getEnvVars.mockImplementation(() => new Promise(() => {}))
    listOAuthProviders.mockImplementation(() => new Promise(() => {}))
    const props = { onClose: vi.fn(), onViewChange: vi.fn(), showViewSwitcher: true }

    try {
      const { rerender } = render(<ProvidersSettings {...props} view="local" />)

      expect(screen.getByTestId('local-models-pane')).toBeTruthy()
      rerender(<ProvidersSettings {...props} view="custom-endpoints" />)
      expect(screen.getByTestId('endpoints-pane')).toBeTruthy()
      expect(getEnvVars).not.toHaveBeenCalled()
      expect(listOAuthProviders).not.toHaveBeenCalled()

      rerender(<ProvidersSettings {...props} view="keys" />)
      expect(getEnvVars).toHaveBeenCalledTimes(1)
      expect(listOAuthProviders).toHaveBeenCalledTimes(1)
      rerender(<ProvidersSettings {...props} view="local" />)
      expect(screen.getByTestId('local-models-pane')).toBeTruthy()
    } finally {
      $localModelsEnabled.set(false)
    }
  })

  it('keeps the launch gate on an independent Local Models deep link', () => {
    $localModelsEnabled.set(false)
    render(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="local" />)
    expect(screen.queryByTestId('local-models-pane')).toBeNull()
    expect(getEnvVars).not.toHaveBeenCalled()
    expect(listOAuthProviders).not.toHaveBeenCalled()
  })

  it('preserves a draft across independent panes but never carries it to another owner', async () => {
    const key = keyVar({ provider: 'widget', provider_label: 'Widget' })
    getEnvVars.mockResolvedValue({ WIDGET_API_KEY: key })
    const a = { connectionId: 'local', profile: 'first' }
    const b = { connectionId: 'other', profile: 'first' }
    const page = (owner: typeof a, view: 'custom-endpoints' | 'keys') => (
      <SettingsOwnerContext.Provider value={owner}>
        <ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view={view} />
      </SettingsOwnerContext.Provider>
    )
    const { container, rerender } = render(page(a, 'keys'))
    const field = () => container.querySelector<HTMLInputElement>('input[type="password"]')!
    await screen.findByText('Widget')
    fireEvent.focus(field())
    fireEvent.change(field(), { target: { value: 'sample' } })
    rerender(page(a, 'custom-endpoints'))
    rerender(page(a, 'keys'))
    expect(field().value).toBe('sample')
    expect(getEnvVars).toHaveBeenCalledTimes(1)
    rerender(page(b, 'custom-endpoints'))
    expect(getEnvVars).toHaveBeenCalledTimes(1)
    rerender(page(b, 'keys'))
    await screen.findByText('Widget')
    expect(getEnvVars).toHaveBeenLastCalledWith(b)
    expect(listOAuthProviders).toHaveBeenLastCalledWith(b)
    expect(field().value).not.toBe('sample')
    expect(setEnvVar).not.toHaveBeenCalled()
  })

  it('lets the reader leave pending Accounts for an independent pane', () => {
    $shellChoice.set(true)
    $localModelsEnabled.set(true)
    getEnvVars.mockImplementation(() => new Promise(() => {}))
    listOAuthProviders.mockImplementation(() => new Promise(() => {}))
    const onViewChange = vi.fn()

    try {
      render(<ProvidersSettings onClose={vi.fn()} onViewChange={onViewChange} showViewSwitcher view="accounts" />)
      fireEvent.click(screen.getByRole('tab', { name: 'Local Models' }))
      expect(onViewChange).toHaveBeenCalledWith('local')
      expect(screen.queryByRole('button', { name: 'Save' })).toBeNull()
    } finally {
      $localModelsEnabled.set(false)
    }
  })

  it('keeps the Local Models tab out of the API-keys fallback when no OAuth providers exist', async () => {
    $shellChoice.set(true)
    $localModelsEnabled.set(true)
    listOAuthProviders.mockResolvedValue({ providers: [] })
    getEnvVars.mockResolvedValue({})

    try {
      const { container } = render(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="local" />)

      expect(await screen.findByTestId('local-models-pane')).toBeTruthy()
      expect(screen.queryByRole('button', { name: 'Add key' })).toBeNull()
      expect(container.querySelector('.provider-keys-card')).toBeNull()
    } finally {
      $localModelsEnabled.set(false)
    }
  })

  it('opens the Keys view for an API-key-configured account instead of starting sign-in', async () => {
    $settingsScopeOverride.set('beta')
    const onViewChange = vi.fn()
    listOAuthProviders.mockResolvedValue({
      providers: [
        provider('anthropic', true, {
          disconnect_hint: 'Remove the API key from Settings → Keys instead.',
          disconnectable: false,
          flow: 'external',
          name: 'Anthropic Account',
          status: { logged_in: true, source: 'env_var' }
        })
      ]
    })

    try {
      await act(async () => {
        render(<ProvidersSettings onClose={vi.fn()} onViewChange={onViewChange} view="accounts" />)
      })

      fireEvent.click(await screen.findByText('Anthropic Account'))
      expect(onViewChange).toHaveBeenCalledWith('keys')
      expect(startManualProviderOAuth).not.toHaveBeenCalled()
    } finally {
      $settingsScopeOverride.set(null)
    }
  })

  it('disconnects a connected provider account and refreshes the accounts list', async () => {
    await renderProvidersSettings()

    const remove = await screen.findByRole('button', { name: 'Remove Nous Portal' })
    await act(async () => {
      fireEvent.click(remove)
    })

    // Removal is confirmed first — nothing has been disconnected yet.
    expect(await screen.findByRole('dialog')).toBeTruthy()
    expect(disconnectOAuthProvider).not.toHaveBeenCalled()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }))
    })

    await waitFor(() => expect(disconnectOAuthProvider).toHaveBeenCalledWith('nous', 'default'))
    expect(listOAuthProviders).toHaveBeenCalledTimes(2)
  })

  it('leaves the account connected when the removal prompt is dismissed', async () => {
    await renderProvidersSettings()

    await act(async () => {
      fireEvent.click(await screen.findByRole('button', { name: 'Remove Nous Portal' }))
    })

    await act(async () => {
      fireEvent.click(await screen.findByRole('button', { name: 'Cancel' }))
    })

    expect(disconnectOAuthProvider).not.toHaveBeenCalled()
  })

  it('does not offer removal for externally managed providers', async () => {
    listOAuthProviders.mockResolvedValue({
      providers: [
        provider('qwen-oauth', true, {
          cli_command: 'hermes model',
          disconnect_hint: "Managed by that provider's CLI; remove it there.",
          disconnectable: false,
          flow: 'external',
          name: 'Qwen (via Qwen CLI)'
        })
      ]
    })

    await renderProvidersSettings()

    expect(await screen.findByText('Qwen Code')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Remove Qwen Code' })).toBeNull()
  })

  it('renders a Keys card for a backend-tagged provider with no PROVIDER_GROUPS prefix', async () => {
    // A provider the backend catalog tags (provider/provider_label) but that has
    // no desktop PROVIDER_GROUPS prefix row must still render its own card —
    // this is the GUI/CLI drift fix: membership comes from the backend, not
    // from the hand-maintained prefix list.
    getEnvVars.mockResolvedValue({
      WIDGETAI_API_KEY: keyVar({
        provider: 'widgetai',
        provider_label: 'WidgetAI',
        url: 'https://widgetai.example/keys'
      })
    })
    listOAuthProviders.mockResolvedValue({ providers: [] })

    await act(async () => {
      render(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />)
    })

    expect(await screen.findByText('WidgetAI')).toBeTruthy()
  })

  it('renders separate provider cards that share one credential env var', async () => {
    getEnvVars.mockResolvedValue({
      DASHSCOPE_API_KEY: keyVar({
        provider: 'alibaba',
        provider_label: 'Qwen Cloud',
        provider_profiles: [
          {
            description: 'International DashScope route',
            primary: true,
            provider: 'alibaba',
            provider_label: 'Qwen Cloud',
            url: 'https://modelstudio.console.alibabacloud.com/'
          },
          {
            description: 'Mainland-China DashScope route',
            primary: true,
            provider: 'alibaba-cn',
            provider_label: 'Alibaba Cloud DashScope (China)',
            url: 'https://bailian.console.aliyun.com/'
          }
        ]
      })
    })
    listOAuthProviders.mockResolvedValue({ providers: [] })

    const { ProvidersSettings } = await import('./providers-settings')
    render(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />)

    expect(await screen.findByText('Qwen Cloud')).toBeTruthy()
    expect(screen.getByText('Alibaba Cloud DashScope (China)')).toBeTruthy()
    const inputs = screen.getAllByPlaceholderText(/Paste .* key/)
    expect(inputs).toHaveLength(2)

    fireEvent.focus(inputs[0])
    fireEvent.change(inputs[0], { target: { value: 'shared-secret' } })

    expect(screen.getAllByDisplayValue('shared-secret')).toHaveLength(1)
    expect((inputs[1] as HTMLInputElement).value).toBe('')
  })

  it('keeps a card on its own key when a shared credential arrives with primary: false', async () => {
    // The CN Coding Plan card's own credential (its index-0 var) plus the
    // shared DASHSCOPE_API_KEY, which the catalog contributes as a FALLBACK
    // alias (primary: false) because it is index >= 1 for that provider. The
    // card's "Paste key" must edit the provider's own key, not the shared one.
    getEnvVars.mockResolvedValue({
      ALIBABA_CODING_PLAN_CN_API_KEY: keyVar({
        provider: 'alibaba-coding-plan-cn',
        provider_label: 'Alibaba Cloud (Coding Plan, China)',
        provider_primary: true
      }),
      ALIBABA_CODING_PLAN_API_KEY: keyVar({
        provider: 'alibaba-coding-plan-cn',
        provider_label: 'Alibaba Cloud (Coding Plan, China)',
        provider_primary: false
      }),
      DASHSCOPE_API_KEY: keyVar({
        provider: 'alibaba',
        provider_label: 'Qwen Cloud',
        provider_profiles: [
          {
            description: 'International DashScope route',
            primary: true,
            provider: 'alibaba',
            provider_label: 'Qwen Cloud',
            url: 'https://modelstudio.console.alibabacloud.com/'
          },
          {
            description: 'Coding Plan fallback alias',
            primary: false,
            provider: 'alibaba-coding-plan-cn',
            provider_label: 'Alibaba Cloud (Coding Plan, China)',
            url: 'https://help.aliyun.com/zh/model-studio/'
          }
        ]
      })
    })
    listOAuthProviders.mockResolvedValue({ providers: [] })

    const { ProvidersSettings } = await import('./providers-settings')
    render(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />)

    expect(await screen.findByText('Alibaba Cloud (Coding Plan, China)')).toBeTruthy()

    // Exactly one primary "Paste … key" input per card; the CN card's must edit
    // ALIBABA_CODING_PLAN_CN_API_KEY, never the shared DASHSCOPE_API_KEY.
    const pasteInputs = await screen.findAllByPlaceholderText(/Paste .* key/)
    expect(pasteInputs).toHaveLength(2) // Qwen Cloud card + the CN Coding Plan card

    const cnCard = screen
      .getAllByText('Alibaba Cloud (Coding Plan, China)')
      .map(el => el.closest('[role="button"]') ?? el.closest('div[class*="group/card"]'))
      .find(Boolean)!

    const cnInput = cnCard.querySelector('input[type="password"]')!

    fireEvent.focus(cnInput)
    fireEvent.change(cnInput, { target: { value: 'cn-tier-secret' } })
    fireEvent.click(within(cnCard as HTMLElement).getByRole('button', { name: 'Save' }))

    // The write names the CN-specific var — never the shared DASHSCOPE_API_KEY.
    await waitFor(() => {
      const [key, value] = setEnvVar.mock.calls.at(-1) ?? []
      expect(key).toBe('ALIBABA_CODING_PLAN_CN_API_KEY')
      expect(value).toBe('cn-tier-secret')
      expect(setEnvVar).not.toHaveBeenCalledWith('DASHSCOPE_API_KEY', expect.anything(), expect.anything())
    })
  })

  it('clears the shared reveal when a namespaced provider-card draft is saved', async () => {
    const varKey = 'DASHSCOPE_API_KEY'
    const editKey = `Qwen Cloud:${varKey}`
    getEnvVars.mockResolvedValue({
      [varKey]: keyVar({ is_set: true, redacted_value: '••••••••' })
    })

    const { useEnvCredentials } = await import('./env-credentials')
    const state = { current: null as null | ReturnType<typeof useEnvCredentials> }

    function Harness() {
      state.current = useEnvCredentials()

      return null
    }

    render(<Harness />)
    await waitFor(() => expect(state.current?.vars).not.toBeNull())

    await act(async () => {
      await Promise.resolve(state.current!.rowProps.onReveal(varKey))
    })
    expect(state.current!.rowProps.revealed[varKey]).toBe('old-secret')

    act(() => {
      state.current!.rowProps.setEdits(current => ({ ...current, [editKey]: 'new-secret' }))
    })
    await waitFor(() => expect(state.current!.rowProps.edits[editKey]).toBe('new-secret'))

    await act(async () => {
      await Promise.resolve(state.current!.rowProps.onSave(varKey, editKey))
    })

    expect(setEnvVar).toHaveBeenCalledWith(varKey, 'new-secret', undefined)
    expect(state.current!.rowProps.edits[editKey]).toBeUndefined()
    expect(state.current!.rowProps.revealed[varKey]).toBeUndefined()
  })

  it('orders API-key providers by priority then name, and filters them via search', async () => {
    // These three providers have no curated PROVIDER_GROUPS priority, so they
    // share the default priority and fall back to alphabetical among themselves
    // (Acme, Middle, Zebra) — exercising the name tiebreak of the priority sort.
    getEnvVars.mockResolvedValue({
      ZEBRA_API_KEY: keyVar({ provider: 'zebra', provider_label: 'Zebra' }),
      ACME_API_KEY: keyVar({ provider: 'acme', provider_label: 'Acme' }),
      MIDDLE_API_KEY: keyVar({ provider: 'middle', provider_label: 'Middle' })
    })
    listOAuthProviders.mockResolvedValue({ providers: [] })

    render(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />)

    // Equal priority → alphabetical tiebreak: Acme, Middle, Zebra.
    await screen.findByText('Acme')
    const labels = screen.getAllByText(/Acme|Middle|Zebra/).map(el => el.textContent)
    expect(labels).toEqual(['Acme', 'Middle', 'Zebra'])

    // Typing narrows the list to matching providers only.
    const search = screen.getByPlaceholderText('Search providers…')
    await act(async () => {
      fireEvent.change(search, { target: { value: 'mid' } })
    })

    await waitFor(() => expect(screen.queryByText('Acme')).toBeNull())
    expect(screen.getByText('Middle')).toBeTruthy()
    expect(screen.queryByText('Zebra')).toBeNull()

    // A non-matching query shows the empty-state copy.
    await act(async () => {
      fireEvent.change(search, { target: { value: 'nonesuch-xyz' } })
    })
    expect(await screen.findByText('No providers match your search.')).toBeTruthy()
  })

  it('lists only providers with a key in the redesign; Add key opens the searchable rest', async () => {
    $shellChoice.set(true)
    getEnvVars.mockResolvedValue({
      ACME_API_KEY: keyVar({ is_set: true, provider: 'acme', provider_label: 'Acme', redacted_value: '...1234' }),
      ZEBRA_API_KEY: keyVar({ provider: 'zebra', provider_label: 'Zebra' })
    })
    listOAuthProviders.mockResolvedValue({ providers: [] })

    render(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />)

    await screen.findByText('Acme')
    expect(screen.queryByText('Zebra')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Add key' }))
    expect(await screen.findByText('Zebra')).toBeTruthy()
    await act(async () => {
      fireEvent.change(screen.getByPlaceholderText('Search providers…'), { target: { value: 'nonesuch-xyz' } })
    })
    expect(await screen.findByText('No providers match your search.')).toBeTruthy()
  })

  it('expands and scrolls to the provider named by a ?key= deep link', async () => {
    Element.prototype.scrollIntoView = vi.fn()
    getEnvVars.mockResolvedValue({
      ACME_API_KEY: keyVar({ description: 'Acme blurb', provider: 'acme', provider_label: 'Acme' }),
      ZEBRA_API_KEY: keyVar({ description: 'Zebra blurb', provider: 'zebra', provider_label: 'Zebra' })
    })
    listOAuthProviders.mockResolvedValue({ providers: [] })

    render(
      <MemoryRouter initialEntries={['/settings?tab=providers&pview=keys&key=ZEBRA_API_KEY']}>
        <ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />
      </MemoryRouter>
    )

    expect(await screen.findByText('Zebra blurb')).toBeTruthy()
    expect(screen.queryByText('Acme blurb')).toBeNull()
    await waitFor(() => expect(Element.prototype.scrollIntoView).toHaveBeenCalled())
  })

  it('offers a Local / custom endpoint entry in the API-keys tab that opens the custom-endpoint flow', async () => {
    // Regression: the composer pill and the providers "have an API key"
    // affordance both dead-end on the env-var-driven key catalog, which never
    // lists a custom endpoint — so without this row there is no reachable
    // Desktop GUI path to add one. See issue #62817.
    getEnvVars.mockResolvedValue({})
    listOAuthProviders.mockResolvedValue({ providers: [] })

    render(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />)

    const row = await screen.findByText('Local / custom endpoint')

    fireEvent.click(row)

    await waitFor(() => expect(startManualLocalEndpoint).toHaveBeenCalledWith(null))
  })

  function splitAccount(patch: Partial<OAuthProvider> = {}): OAuthProvider {
    return provider('example-account', true, {
      connections_label: 'Example connected apps',
      connections_url: 'https://accounts.example/connections',
      disconnect_label: 'Disconnect Example account',
      flow: 'pkce',
      links: [
        { label: 'Example plans', url: 'https://accounts.example/plans' },
        { label: 'Learn more', url: 'https://docs.example/guide' }
      ],
      name: 'Example Account',
      sign_out_label: 'Sign out here',
      split_sign_out: true,
      status: { email: 'user@example.com', has_refresh_token: true, logged_in: true },
      subtitle: 'Using your Example plan',
      ...patch
    })
  }

  it('drives split sign-out vs disconnect controls and footer links from provider metadata', async () => {
    getEnvVars.mockResolvedValue({})
    listOAuthProviders.mockResolvedValue({ providers: [splitAccount()] })

    await renderProvidersSettings()

    expect(await screen.findByText('user@example.com')).toBeTruthy()
    expect(screen.getByText('Using your Example plan')).toBeTruthy()
    expect((screen.getByRole('link', { name: 'Example plans' }) as HTMLAnchorElement).href).toBe(
      'https://accounts.example/plans'
    )
    expect((screen.getByRole('link', { name: 'Learn more' }) as HTMLAnchorElement).href).toBe(
      'https://docs.example/guide'
    )
    // Split providers replace the single trash button with the two labelled actions.
    expect(screen.queryByRole('button', { name: 'Remove Example Account' })).toBeNull()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Sign out here' }))
    })
    await act(async () => {
      fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Sign out here' }))
    })
    await waitFor(() =>
      expect(disconnectOAuthProvider).toHaveBeenCalledWith('example-account', 'default', { mode: 'sign_out' })
    )

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Disconnect Example account' }))
    })
    await act(async () => {
      fireEvent.click(
        within(await screen.findByRole('dialog')).getByRole('button', { name: 'Disconnect Example account' })
      )
    })
    await waitFor(() =>
      expect(disconnectOAuthProvider).toHaveBeenCalledWith('example-account', 'default', { mode: 'disconnect' })
    )
  })

  it('falls back to generic localized split labels when the provider declares none', async () => {
    getEnvVars.mockResolvedValue({})
    listOAuthProviders.mockResolvedValue({
      providers: [splitAccount({ disconnect_label: undefined, links: undefined, sign_out_label: undefined })]
    })

    await renderProvidersSettings()

    expect(await screen.findByRole('button', { name: 'Sign out on this device' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Disconnect account' })).toBeTruthy()
    expect(screen.queryAllByRole('link')).toHaveLength(0)
  })

  it('uses the provider connections URL and label when remote revocation fails', async () => {
    const { $notifications } = await import('@/store/notifications')
    $notifications.set([])
    $activeGatewayProfile.set('default')
    $settingsScopeOverride.set(null)
    disconnectOAuthProvider.mockResolvedValue({
      mode: 'disconnect',
      ok: true,
      provider: 'example-account',
      revoke_error: 'temporarily unavailable',
      revoked: false
    })
    listOAuthProviders.mockResolvedValue({ providers: [splitAccount()] })

    await renderProvidersSettings()

    fireEvent.click(await screen.findByRole('button', { name: 'Disconnect Example account' }))
    fireEvent.click(
      within(await screen.findByRole('dialog')).getByRole('button', { name: 'Disconnect Example account' })
    )

    await waitFor(() => expect($notifications.get().length).toBeGreaterThan(0))
    const note = $notifications.get()[0]
    expect(note.kind).toBe('warning')
    expect(note.detail).toBe('temporarily unavailable')
    expect(note.message).toContain('https://accounts.example/connections')
    expect(note.action?.label).toBe('Example connected apps')
    expect(note.title).toBe('Local credentials removed — remote revocation failed')
  })

  async function disconnectMiniMax(result: Record<string, unknown>) {
    const { $notifications } = await import('@/store/notifications')
    $notifications.set([])
    $activeGatewayProfile.set('default')
    $settingsScopeOverride.set(null)
    disconnectOAuthProvider.mockResolvedValue({ ok: true, provider: 'minimax-oauth', ...result })
    listOAuthProviders.mockResolvedValue({ providers: [provider('minimax-oauth', true, { flow: 'pkce' })] })

    await renderProvidersSettings()
    await act(async () => {
      fireEvent.click(await screen.findByRole('button', { name: 'Remove MiniMax' }))
    })
    await act(async () => {
      fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Disconnect' }))
    })

    await waitFor(() => expect($notifications.get().length).toBeGreaterThan(0))

    return $notifications.get()[0]
  }

  it('surfaces the revocation-failure warning with a recovery link for a single-button PKCE provider', async () => {
    const open = vi.spyOn(window, 'open').mockImplementation(() => null)

    const note = await disconnectMiniMax({
      connections_url: 'https://example.com/connected-apps',
      mode: 'disconnect',
      revoke_error: 'revocation endpoint unavailable',
      revoked: false
    })

    expect(disconnectOAuthProvider).toHaveBeenCalledWith('minimax-oauth', 'default')
    expect(note.kind).toBe('warning')
    expect(note.title).toBe('Local credentials removed — remote revocation failed')
    expect(note.detail).toBe('revocation endpoint unavailable')
    expect(note.message).toContain('MiniMax')
    expect(note.message).toContain('https://example.com/connected-apps')
    expect(note.action?.label).toBe('Manage connected apps')
    note.action?.onClick()
    expect(open).toHaveBeenCalledWith('https://example.com/connected-apps', '_blank', 'noopener,noreferrer')
  })

  it('omits the recovery action for a provider that returns no connections URL', async () => {
    const note = await disconnectMiniMax({ mode: 'disconnect', revoked: false })

    expect(note.kind).toBe('warning')
    expect(note.message).toBe('Local sign-in for MiniMax was removed, but remote revocation failed.')
    expect(note.action).toBeUndefined()
  })

  it('keeps the normal success notice when a sign-out result reports revoked: false', async () => {
    const note = await disconnectMiniMax({ mode: 'sign_out', revoked: false })

    expect(note.kind).toBe('success')
    expect(note.title).toBe('Account removed')
  })
})
