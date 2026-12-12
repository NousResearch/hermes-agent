import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'
import type { EnvVarInfo, OAuthProvider } from '@/types/hermes'

// The Providers & Keys row grammar (HADESK-446). The three screenshots that opened this work all
// came from this page: a configured key expanded to a sharp-cornered box inside the rounded card,
// with two trash icons flanking the field, and a collapsed row whose key showed as ghost text with
// no field at all. `portal-design-system.test.ts` guards the CSS invariant; this file guards the
// markup that consumes it, so neither can regress alone.

const listOAuthProviders = vi.fn()
const getEnvVars = vi.fn()

vi.mock(import('@/store/profile'), async importOriginal => ({
  ...(await importOriginal()),
  $activeGatewayProfile: atom('alpha'),
  $profiles: atom([]),
  refreshProfiles: async () => []
}))

vi.mock(import('@/hermes'), async importOriginal => ({
  ...(await importOriginal()),
  deleteEnvVar: vi.fn(),
  disconnectOAuthProvider: vi.fn(),
  getEnvVars: (...args: unknown[]) => getEnvVars(...args),
  getProfiles: async () => ({ profiles: [] }),
  listOAuthProviders: (...args: unknown[]) => listOAuthProviders(...args),
  revealEnvVar: vi.fn(),
  setApiRequestProfile: vi.fn(),
  setEnvVar: vi.fn()
}))

vi.mock('@/store/onboarding', () => ({
  $desktopOnboarding: atom({ manual: false }),
  startManualLocalEndpoint: vi.fn(),
  startManualProviderOAuth: vi.fn()
}))

vi.mock('./local-models-settings', () => ({ LocalModelsSettings: () => <div /> }))

// Static import cannot work: providers-settings pulls the whole settings graph, and loading it at
// module scope (as ../providers-settings.test.tsx does) keeps the first test from paying the
// transform under CI load.
const { ProvidersSettings } = await import('./providers-settings')

const provider: OAuthProvider = {
  cli_command: 'hermes auth add nous',
  disconnectable: true,
  docs_url: '',
  flow: 'device_code',
  id: 'nous',
  name: 'Nous Portal',
  status: { logged_in: true }
}

function openRouterKey(patch: Partial<EnvVarInfo> = {}): EnvVarInfo {
  return {
    advanced: false,
    category: 'provider',
    description: 'Aggregator for hundreds of frontier models',
    is_password: true,
    is_set: true,
    provider: 'openrouter',
    provider_label: 'OpenRouter',
    redacted_value: 'sk-or-…abcd',
    tools: [],
    url: '',
    ...patch
  }
}

// A mounted render of the redesign's API-keys view with OpenRouter configured. A provider with no
// key yet lives behind the card's "+ Add key" row, so the unset case opens it.
async function renderKeys(
  patch: Partial<EnvVarInfo> = {},
  { revealUnset = false }: { revealUnset?: boolean } = {}
) {
  getEnvVars.mockResolvedValue({ OPENROUTER_API_KEY: openRouterKey(patch) })
  let result: ReturnType<typeof render>
  await act(async () => {
    result = render(<ProvidersSettings onClose={vi.fn()} onViewChange={vi.fn()} view="keys" />)
  })
  if (revealUnset) {
    fireEvent.click(await screen.findByRole('button', { name: /add key/i }))
  }
  await screen.findByText('OpenRouter')
  return result!.container
}

const row = (container: HTMLElement) => container.querySelector('.portal-credential-row') as HTMLElement
const field = (container: HTMLElement) =>
  container.querySelector('.provider-keys-card input[data-slot="input"]') as HTMLInputElement

beforeEach(() => {
  $shellChoice.set(true)
  listOAuthProviders.mockResolvedValue({ providers: [provider] })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.clearAllMocks()
})

describe('Providers & Keys row grammar', () => {
  it('offers exactly one remove control for a configured key, collapsed or expanded', async () => {
    const container = await renderKeys()

    expect(screen.getAllByRole('button', { name: /^remove\b/i })).toHaveLength(1)

    fireEvent.click(await screen.findByText('OpenRouter'))

    expect(row(container).getAttribute('data-expanded')).toBe('')
    expect(screen.getAllByRole('button', { name: /^remove\b/i })).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Remove OpenRouter' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Remove' })).toBeNull()
  })

  it('renders a real field, never ghost text, for a key that is not set', async () => {
    const container = await renderKeys({ is_set: false, redacted_value: null }, { revealUnset: true })

    const input = field(container)
    expect(input).toBeTruthy()
    expect(input.placeholder).toBe('Paste OpenRouter key')
    // The field keeps the contract's chrome: no caller strips its stroke or fill.
    expect(input.className).not.toMatch(/border-0!|bg-transparent!|shadow-none!/)
  })

  it('renders a real field for a key that is set', async () => {
    const container = await renderKeys()

    const input = field(container)
    expect(input.readOnly).toBe(true)
    expect(input.className).not.toMatch(/border-0!|bg-transparent!|shadow-none!/)
  })

  it('renders the row as a row of the card, not a second rounded box', async () => {
    const container = await renderKeys()

    const root = row(container)
    expect(root).toBeTruthy()
    expect(root.className).toContain('portal-credential-row')
    expect(root.className).not.toMatch(/rounded-\[6px\]|bg-\(--ui-bg-quaternary\)|ring-1/)
    expect(root.closest('.provider-keys-card')).toBeTruthy()
  })
})
