import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { createRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import { $shellChoice } from '@/store/shell-variant'

import type { ConfigSettings as ConfigSettingsType } from './config-settings'
import { SettingsOwnerContext } from './profile-scope'

// The agent's Memory & Context page: the context engine is a choice among what the backend discovered.

const getHermesConfigRecord = vi.fn()
const getHermesConfigSchema = vi.fn()
const saveHermesConfig = vi.fn()

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual<typeof ConfigApi>('@/api/config')),
  profileScopeKey: (scope?: unknown) => (typeof scope === 'string' && scope.trim()) || 'default',
  getHermesConfigRecord: (profile?: string) => getHermesConfigRecord(profile),
  getHermesConfigSchema: () => getHermesConfigSchema(),
  saveHermesConfig: (config: unknown, profile?: string) => saveHermesConfig(config, profile),
  getElevenLabsVoices: async () => ({ available: false }),
  getStatus: async () => ({}),
  getTerminalBackends: async () => ({}),
  // The Memory page's provider status panel; these tests never assert it, so it stays loading.
  getMemoryStatus: () => new Promise(() => {}),
  setApiRequestProfile: () => {}
}))

vi.mock('../hooks/use-on-profile-switch', () => ({ useOnProfileSwitch: () => {} }))

// The real stores pull in the gateway/profile stack; this page only reads the scope override.
vi.mock('@/store/settings-scope', () => ({
  $settingsRequestProfile: atom<string | undefined>('default'),
  $settingsScopeEditsNonDefault: atom(false),
  $settingsScopeOverride: atom<null | string>(null),
  $settingsScopeProfile: atom<string>('default')
}))

vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<object>()),
  $worktreeRefreshToken: atom(0),
  repoDiscoveryPolicyFromConfig: () => ({}),
  repoDiscoveryPolicySignature: (policy: unknown) => JSON.stringify(policy),
  scanAndRecordRepos: vi.fn().mockResolvedValue(undefined)
}))

let ConfigSettings: typeof ConfigSettingsType

beforeAll(async () => {
  ;({ ConfigSettings } = await import('./config-settings'))
}, 60_000)

beforeEach(() => {
  saveHermesConfig.mockResolvedValue({ ok: true })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.clearAllMocks()
})

async function openAgentEnginePicker(schemaOptions: string[], engine: unknown = 'compressor') {
  $shellChoice.set(true)
  getHermesConfigRecord.mockResolvedValue({ context: { engine } })
  getHermesConfigSchema.mockResolvedValue({
    fields: {
      'context.engine': { description: 'Context management engine', options: schemaOptions, type: 'select' }
    }
  })
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <SettingsOwnerContext.Provider value={{ connectionId: 'local', profile: 'research' }}>
          <ConfigSettings activeSectionId="memory" agentLayout importInputRef={createRef<HTMLInputElement>()} />
        </SettingsOwnerContext.Provider>
      </QueryClientProvider>
    </MemoryRouter>
  )

  // A primary row of the page, not folded under Advanced: the built-in engine is the default.
  const row = await screen.findByText('Context engine')
  const field = row.closest('[id="setting-field-context.engine"]') as HTMLElement
  fireEvent.click(within(field).getByRole('combobox'))

  return (await screen.findAllByRole('option')).map(option => option.textContent)
}

it('offers an agent the context engines its backend discovered, on its Memory page, and saves the pick to that agent', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })

  try {
    // The backend's schema lists the built-in compressor plus every engine plugin it found for this profile.
    expect(await openAgentEnginePicker(['compressor', 'lcm'])).toEqual(['Built-in', 'Lcm'])

    fireEvent.click(screen.getByRole('option', { name: 'Lcm' }))
    await vi.advanceTimersByTimeAsync(700)

    await vi.waitFor(() =>
      expect(saveHermesConfig).toHaveBeenCalledWith(
        { context: { engine: 'lcm' } },
        { connectionId: 'local', profile: 'research' }
      )
    )
  } finally {
    vi.useRealTimers()
  }
})

it('keeps Built-in selectable against an older backend whose engine schema only names placeholders', async () => {
  expect(await openAgentEnginePicker(['default', 'custom'])).toEqual(['Built-in'])
})

it('keeps an installed engine that happens to be named custom on a current backend', async () => {
  expect(await openAgentEnginePicker(['compressor', 'custom'])).toEqual(['Built-in', 'Custom'])
})

it.each(['default', ''])(
  "shows a saved %j engine (an older picker's placeholder, or unset) as Built-in",
  async engine => {
    expect(await openAgentEnginePicker(['compressor', 'lcm'], engine)).toEqual(['Built-in', 'Lcm'])
    expect(screen.getByRole('option', { name: 'Built-in' }).getAttribute('aria-selected')).toBe('true')
  }
)
