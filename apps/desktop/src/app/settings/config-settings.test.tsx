import { onlineManager, QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { createRef } from 'react'
import { MemoryRouter, useLocation, useSearchParams } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import { bindConfigReadOrigin } from '@/api/config'
import { queryClient } from '@/lib/query-client'
import type * as Notifications from '@/store/notifications'
import { notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { scanAndRecordRepos } from '@/store/projects'
import { $settingsRequestProfile } from '@/store/settings-scope'
import { $shellChoice } from '@/store/shell-variant'
import { $autoSpeakReplies, setAutoSpeakReplies } from '@/store/voice-prefs'

import { hermesConfigKey } from '../hooks/use-config-record'

import { type ConfigSettingsDraft, ConfigSettingsDraftContext } from './config-draft'
import type { ConfigSettings as ConfigSettingsType } from './config-settings'
import { SettingsOwnerContext } from './profile-scope'

// The vi.mock factory below replaces the computed (read-only) atom with a
// writable one; narrow the import back so tests can drive it.
const scopeProfileMock = $settingsRequestProfile as unknown as { set: (value: string) => void }

const getHermesConfigRecord = vi.fn()
const getHermesConfigSchema = vi.fn()
const saveHermesConfig = vi.fn()
const getElevenLabsVoices = vi.fn()
const getTerminalBackends = vi.fn()
const getStatus = vi.fn()

// Keep the real read-origin helpers (WeakMap peek/bind) live: the shared
// config hook reaches them through the barrel, and a bare mock would throw.
vi.mock('@/hermes', async () => ({
  ...(await vi.importActual<typeof ConfigApi>('@/api/config')),
  // use-config-record folds the scope into its cache key via the barrel; the
  // real one is a pure string fold, mirrored here for the string scopes this
  // suite passes.
  profileScopeKey: (scope?: unknown) => (typeof scope === 'string' && scope.trim()) || 'default',
  getHermesConfigRecord: (profile?: string) => getHermesConfigRecord(profile),
  getHermesConfigSchema: () => getHermesConfigSchema(),
  // Forward the options only when they carry a removal, so the plain-save assertions keep two args.
  saveHermesConfig: (config: unknown, profile?: string, options?: { unset?: unknown[] }) =>
    options?.unset?.length ? saveHermesConfig(config, profile, options) : saveHermesConfig(config, profile),
  saveHermesConfigRecord: (config: unknown, profile?: string) => saveHermesConfig(config, profile),
  getProfiles: async () => ({ profiles: [] }),
  getElevenLabsVoices: () => getElevenLabsVoices(),
  getTerminalBackends: (scope?: unknown) => getTerminalBackends(scope),
  getStatus: (scope?: unknown) => getStatus(scope),
  setApiRequestProfile: () => {}
}))

// Deleting a personality asks first; answer yes without mounting the shared dialog.
vi.mock('@/store/confirm', () => ({ confirm: vi.fn().mockResolvedValue(true) }))

vi.mock('../hooks/use-on-profile-switch', () => ({
  useOnProfileSwitch: () => {}
}))

vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<typeof Notifications>()),
  notifyError: vi.fn()
}))

// The real stores pull in the gateway/profile stack, which needs a live
// backend connection. This page only reads the "applies to" scope override
// and the repo-discovery signature, neither of which this test touches. The
// scope chip it renders also reads the selected profile and the loud-note
// selector, so those are stubbed to the single-profile default shape.
vi.mock('@/store/settings-scope', () => ({
  // The real store derives this from the displayed $settingsScopeProfile
  // (never undefined for a real profile — settings-scope.test.ts pins that);
  // here it is a plain atom so the page's threading of it can be driven.
  $settingsRequestProfile: atom<string | undefined>('default'),
  $settingsScopeEditsNonDefault: atom(false),
  $settingsScopeOverride: atom<null | string>(null),
  $settingsScopeProfile: atom<string>('default')
}))

// The discovery policy follows the checkpoints toggle here so a saved edit
// changes its signature and the page decides whether to rescan.
vi.mock('@/store/projects', () => ({
  $worktreeRefreshToken: atom(0),
  repoDiscoveryPolicyFromConfig: (config: { checkpoints?: unknown }) => ({ checkpoints: config.checkpoints }),
  repoDiscoveryPolicySignature: (policy: unknown) => JSON.stringify(policy),
  scanAndRecordRepos: vi.fn().mockResolvedValue(undefined)
}))

// The module graph behind ConfigSettings is large (1.5s cold here, >10s on a
// saturated CI runner); load it once under the hook timeout so the 15s test
// budget is spent on the autosave behaviour, not on transform + import.
let ConfigSettings: typeof ConfigSettingsType

beforeAll(async () => {
  ;({ ConfigSettings } = await import('./config-settings'))
}, 60_000)

beforeEach(() => {
  scopeProfileMock.set('default')
  getElevenLabsVoices.mockResolvedValue({ available: false })
  getHermesConfigSchema.mockResolvedValue({ fields: {} })
  saveHermesConfig.mockResolvedValue({ ok: true })
  getStatus.mockResolvedValue({ config_unset: ['personalities', 'agent.personalities'] })
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  $shellChoice.set(null)
  vi.clearAllMocks()
})

function renderConfigSettings(
  activeSectionId = 'safety',
  onConfigSaved?: () => void,
  route = '/',
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
) {
  const importInputRef = createRef<HTMLInputElement>()

  const result = render(
    <MemoryRouter initialEntries={[route]}>
      <FieldLinkProbe />
      <QueryClientProvider client={client}>
        <ConfigSettings
          activeSectionId={activeSectionId}
          importInputRef={importInputRef}
          onConfigSaved={onConfigSaved}
          subpage={activeSectionId === 'safety' ? 'checkpoints' : undefined}
        />
      </QueryClientProvider>
    </MemoryRouter>
  )

  return { ...result, client, importInputRef }
}

/** Reads the live ?field so a test can assert the deep link was consumed. */
function FieldLinkProbe() {
  const [params] = useSearchParams()

  return <output data-testid="field-link">{params.get('field') ?? ''}</output>
}

// The redesign's one Safety page also carries the usage-stats switch, so the checkpoints row is named.
const CHECKPOINTS = { name: 'File Checkpoints' }

describe('ConfigSettings server-truth refresh', () => {
  it.each(['settings', 'voice'])('refetches server truth after %s autosave', async surface => {
    let disk = { checkpoints: { enabled: false }, stt: { openai: { model: 'whisper-1' } }, model: 'initial' }
    getHermesConfigRecord.mockImplementation(async () => {
      const record = structuredClone(disk)
      bindConfigReadOrigin(record, { profile: 'default' })

      return record
    })
    saveHermesConfig.mockImplementation(async patch => {
      disk = { ...disk, ...patch }

      return { ok: true }
    })
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      let client: QueryClient

      if (surface === 'settings') {
        ;({ client } = renderConfigSettings('safety', undefined, '/', queryClient))
        await screen.findByRole('switch', CHECKPOINTS)
      } else {
        const { VoiceProviderFields } = await import('./voice-provider-fields')
        client = queryClient
        render(
          <QueryClientProvider client={client}>
            <VoiceProviderFields profile="default" providerKey="openai" section="stt" />
          </QueryClientProvider>
        )
        await screen.findByDisplayValue('whisper-1')
      }

      disk = { ...disk, model: 'external' }
      await act(async () => {
        if (surface === 'settings') {
          screen.getByRole('switch', CHECKPOINTS).click()
        } else {
          fireEvent.change(screen.getByDisplayValue('whisper-1'), { target: { value: 'gpt-4o-transcribe' } })
        }

        await vi.advanceTimersByTimeAsync(700)
      })
      await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))
      expect(saveHermesConfig).toHaveBeenCalledWith(
        surface === 'settings'
          ? { checkpoints: { enabled: true } }
          : { stt: { openai: { model: 'gpt-4o-transcribe' } } },
        { profile: 'default' }
      )
      await waitFor(() => expect(client.getQueryData(['hermes-config-record', 'default'])).toEqual(disk))
      await act(async () => void (await vi.advanceTimersByTimeAsync(6500)))
      expect(saveHermesConfig).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it.each(['settings', 'voice'])('reports a %s refresh that exhausts its retries', async surface => {
    getHermesConfigRecord.mockResolvedValueOnce({ checkpoints: { enabled: false }, stt: { openai: { model: 'whisper-1' } } })
    getHermesConfigRecord.mockRejectedValue(new Error('refresh failed'))
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      if (surface === 'settings') {
        renderConfigSettings('safety', undefined, '/', queryClient)
        await screen.findByRole('switch', CHECKPOINTS)
      } else {
        const { VoiceProviderFields } = await import('./voice-provider-fields')
        render(
          <QueryClientProvider client={queryClient}>
            <VoiceProviderFields profile="default" providerKey="openai" section="stt" />
          </QueryClientProvider>
        )
        await screen.findByDisplayValue('whisper-1')
      }

      await act(async () => {
        if (surface === 'settings') {
          screen.getByRole('switch', CHECKPOINTS).click()
        } else {
          fireEvent.change(screen.getByDisplayValue('whisper-1'), { target: { value: 'gpt-4o-transcribe' } })
        }

        await vi.advanceTimersByTimeAsync(700)
      })
      await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))
      // React Query retries a failed read three times (1s, 2s, 4s) before the refetch settles as an error.
      await act(async () => void (await vi.advanceTimersByTimeAsync(10_000)))
      await waitFor(() => expect(notifyError).toHaveBeenCalledTimes(1))
    } finally {
      vi.useRealTimers()
    }
  })

  it.each(['paused', 'failed'])('keeps writing while the config refresh is %s', async refresh => {
    let disk = { checkpoints: { enabled: false } }
    getHermesConfigRecord.mockImplementation(async () => structuredClone(disk))
    saveHermesConfig.mockImplementation(async patch => {
      disk = { ...disk, ...patch }

      return { ok: true }
    })
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      renderConfigSettings('safety', undefined, '/', queryClient)
      const toggle = await screen.findByRole('switch', CHECKPOINTS)

      if (refresh === 'paused') {
        onlineManager.setOnline(false)
      } else {
        getHermesConfigRecord.mockRejectedValueOnce(new Error('refresh failed'))
      }

      await act(async () => {
        toggle.click()
        await vi.advanceTimersByTimeAsync(700)
      })
      expect(saveHermesConfig).toHaveBeenCalledTimes(1)

      if (refresh === 'paused') {
        expect(queryClient.getQueryState(['hermes-config-record', 'default'])?.fetchStatus).toBe('paused')
        expect(getHermesConfigRecord).toHaveBeenCalledTimes(1)
      }

      await act(async () => {
        toggle.click()
        await vi.advanceTimersByTimeAsync(700)
      })
      expect(saveHermesConfig).toHaveBeenCalledTimes(2)
      expect(saveHermesConfig.mock.calls[1][0]).toEqual({ checkpoints: { enabled: false } })
      expect(disk.checkpoints.enabled).toBe(false)
      await act(async () => {
        onlineManager.setOnline(true)
        await queryClient.refetchQueries({ queryKey: ['hermes-config-record', 'default'] })
        await vi.advanceTimersByTimeAsync(2000)
      })
      expect(queryClient.getQueryData(['hermes-config-record', 'default'])).toEqual(disk)
      expect(saveHermesConfig).toHaveBeenCalledTimes(2)
    } finally {
      onlineManager.setOnline(true)
      vi.useRealTimers()
    }
  })

  it.each([
    { section: 'stt' as const, field: 'model', original: 'whisper-1', edited: 'gpt-4o-transcribe' },
    { section: 'tts' as const, field: 'voice', original: 'alloy', edited: 'nova' }
  ])('orders a pending voice $section / $field edit and revert at its read origin', async ({ section, field, original, edited }) => {
    let disk = { [section]: { openai: { [field]: original } } }
    const origin = { connectionId: 'voice-origin', profile: 'default' }
    getHermesConfigRecord.mockImplementation(async () => {
      const record = structuredClone(disk)
      bindConfigReadOrigin(record, origin)

      return record
    })
    let acknowledge!: () => void
    saveHermesConfig.mockImplementation(async patch => {
      if (saveHermesConfig.mock.calls.length === 1) {
        await new Promise<void>(resolve => {
          acknowledge = resolve
        })
      }

      disk = { ...disk, ...patch }

      return { ok: true }
    })
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      const { VoiceProviderFields } = await import('./voice-provider-fields')
      render(
        <QueryClientProvider client={queryClient}>
          <VoiceProviderFields profile="default" providerKey="openai" section={section} />
        </QueryClientProvider>
      )
      const input = await screen.findByDisplayValue(original)
      await act(async () => {
        fireEvent.change(input, { target: { value: edited } })
        await vi.advanceTimersByTimeAsync(700)
      })
      expect(saveHermesConfig).toHaveBeenCalledTimes(1)
      await act(async () => {
        fireEvent.change(input, { target: { value: original } })
        await vi.advanceTimersByTimeAsync(700)
      })
      expect(saveHermesConfig).toHaveBeenCalledTimes(1)
      await act(async () => {
        acknowledge()
      })
      await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(2))
      expect(saveHermesConfig.mock.calls).toEqual([
        [{ [section]: { openai: { [field]: edited } } }, origin],
        [{ [section]: { openai: { [field]: original } } }, origin]
      ])
      await waitFor(() => expect(queryClient.getQueryData(['hermes-config-record', 'default'])).toEqual(disk))
      expect(disk[section].openai[field]).toBe(original)
      expect((input as HTMLInputElement).value).toBe(original)
    } finally {
      vi.useRealTimers()
    }
  })
})

describe.each([false, true])('ConfigSettings autosave, simplified mode %s', simplified => {
  beforeEach(() => $shellChoice.set(simplified))

  it.each(['record', 'schema'])('recovers from a failed %s read without writing settings', async failedRead => {
    scopeProfileMock.set('research')
    getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false } })
    const failedRequest = failedRead === 'record' ? getHermesConfigRecord : getHermesConfigSchema
    failedRequest.mockRejectedValueOnce(new Error('Gateway unavailable'))

    renderConfigSettings()
    // Classic keeps main's "Refresh skills" label on this button; the redesign names the action.
    fireEvent.click(await screen.findByRole('button', { name: simplified ? 'Retry' : 'Refresh skills' }))

    expect((await screen.findByRole('switch', CHECKPOINTS)).getAttribute('aria-checked')).toBe('false')
    expect(failedRequest).toHaveBeenCalledTimes(2)
    expect(getHermesConfigRecord.mock.calls.every(([profile]) => profile === 'research')).toBe(true)
    expect(saveHermesConfig).not.toHaveBeenCalled()
  })

  it('keeps the draft after a failed save and retries the edit on its original profile', async () => {
    scopeProfileMock.set('research')
    getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false } })
    const failure = new Error('Gateway unavailable')
    saveHermesConfig.mockRejectedValueOnce(failure)
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      renderConfigSettings()
      const toggle = await screen.findByRole('switch', CHECKPOINTS)
      fireEvent.click(toggle)
      await vi.advanceTimersByTimeAsync(700)
      await vi.waitFor(() => expect(notifyError).toHaveBeenCalledWith(failure, expect.any(String)))
      expect(toggle.getAttribute('aria-checked')).toBe('true')

      fireEvent.click(toggle)
      fireEvent.click(toggle)
      await vi.advanceTimersByTimeAsync(700)
      await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(2))
      expect(saveHermesConfig.mock.calls).toEqual([
        [{ checkpoints: { enabled: true } }, 'research'],
        [{ checkpoints: { enabled: true } }, 'research']
      ])
      expect(toggle.getAttribute('aria-checked')).toBe('true')
    } finally {
      vi.useRealTimers()
    }
  })

  it('still sends a queued edit when the page closes while an earlier save is in flight', async () => {
    const pending = Promise.withResolvers<{ ok: boolean }>()
    const saved = vi.fn()
    getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false } })
    saveHermesConfig.mockReturnValueOnce(pending.promise)
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      renderConfigSettings('safety', saved)
      const toggle = await screen.findByRole('switch', CHECKPOINTS)
      fireEvent.click(toggle)
      await vi.advanceTimersByTimeAsync(700)
      expect(saveHermesConfig).toHaveBeenCalledTimes(1)

      fireEvent.click(toggle)
      await vi.advanceTimersByTimeAsync(700)
      cleanup()
      pending.resolve({ ok: true })

      await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(2))
      expect(saveHermesConfig.mock.calls[1][0]).toEqual({ checkpoints: { enabled: false } })
      // The live stores still learn the final config, as before the page closed.
      await vi.waitFor(() => expect(saved).toHaveBeenCalledTimes(1))
    } finally {
      vi.useRealTimers()
    }
  })

  it('sends a later revert instead of diffing it away against the stale page-load baseline', async () => {
    getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false }, other: 'untouched' })

    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      renderConfigSettings()

      const toggle = await screen.findByRole('switch', CHECKPOINTS)

      // Edit: flip checkpoints.enabled on, let the debounced autosave fire.
      toggle.click()
      await vi.advanceTimersByTimeAsync(700)

      await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))
      expect(saveHermesConfig.mock.calls[0][0]).toEqual({ checkpoints: { enabled: true } })

      // Revert: flip it back to its original value and let autosave fire again.
      toggle.click()
      await vi.advanceTimersByTimeAsync(700)

      await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(2))
      // Must still explicitly send the reverted value — diffing against the
      // never-advanced page-load baseline would produce an empty patch here
      // (the field is back to its original value) and leave disk stuck at
      // `enabled: true` from the first save.
      expect(saveHermesConfig.mock.calls[1][0]).toEqual({ checkpoints: { enabled: false } })
    } finally {
      vi.useRealTimers()
    }
  })

  it('threads the "Applies to" request scope into both the config read and the autosave write', async () => {
    // #118432: the request scope is the concrete profile the page displays
    // (see settings-scope.test.ts). The page must carry it into the read AND
    // the write — a read scoped to B with a write that falls back to the
    // ambient (launch) profile is exactly the silent cross-profile write.
    scopeProfileMock.set('nash')
    getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false } })

    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      renderConfigSettings()

      await vi.waitFor(() => expect(getHermesConfigRecord).toHaveBeenCalledWith('nash'))

      ;(await screen.findByRole('switch', CHECKPOINTS)).click()
      await vi.advanceTimersByTimeAsync(700)

      await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledWith({ checkpoints: { enabled: true } }, 'nash'))
    } finally {
      vi.useRealTimers()
    }
  })

  it('creates a custom personality on the "Applies to" profile and selects it', async () => {
    scopeProfileMock.set('research')
    getHermesConfigRecord.mockResolvedValue({ display: { personality: '' } })
    getHermesConfigSchema.mockResolvedValue({ fields: { 'display.personality': { type: 'string' } } })
    vi.useFakeTimers({ shouldAdvanceTime: true })

    // Radix Select scrolls the highlighted option into view; jsdom has no layout.
    Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })

    try {
      renderConfigSettings('chat')

      fireEvent.click(await screen.findByRole('combobox'))
      fireEvent.click(await screen.findByRole('option', { name: 'Custom…' }))

      const dialog = await screen.findByRole('dialog')
      fireEvent.change(within(dialog).getByLabelText('Name'), { target: { value: 'Poet' } })
      fireEvent.change(within(dialog).getByLabelText('System prompt'), { target: { value: ' Answer in rhyme. ' } })
      fireEvent.click(within(dialog).getByRole('button', { name: 'Create' }))
      await vi.advanceTimersByTimeAsync(700)

      await vi.waitFor(() =>
        expect(saveHermesConfig).toHaveBeenCalledWith(
          { display: { personality: 'poet' }, personalities: { poet: { system_prompt: 'Answer in rhyme.' } } },
          'research'
        )
      )
    } finally {
      vi.useRealTimers()
    }
  })

  it('deletes the selected custom personality from that profile, not just from the page', async () => {
    scopeProfileMock.set('research')
    getHermesConfigRecord.mockResolvedValue({
      display: { personality: 'poet' },
      personalities: { poet: { system_prompt: 'Answer in rhyme.' }, bard: 'Sing.' }
    })
    getHermesConfigSchema.mockResolvedValue({ fields: { 'display.personality': { type: 'string' } } })
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      renderConfigSettings('chat')

      const del = await screen.findByRole('button', { name: 'Delete' })
      await waitFor(() => expect(del.hasAttribute('disabled')).toBe(false))
      fireEvent.click(del)
      await vi.advanceTimersByTimeAsync(700)

      // The backend deep-merges the patch, so the removal travels as an explicit unset.
      await vi.waitFor(() =>
        expect(saveHermesConfig).toHaveBeenCalledWith({ display: { personality: '' } }, 'research', {
          unset: [['personalities', 'poet']]
        })
      )
    } finally {
      vi.useRealTimers()
    }
  })

  it('refuses Delete, with the reason, on a backend that cannot unset a config entry', async () => {
    // An older backend has no `config_unset`: its merge would keep the entry, so a Delete there
    // would clear the page and leave the personality on disk.
    getStatus.mockResolvedValue({})
    getHermesConfigRecord.mockResolvedValue({
      display: { personality: 'poet' },
      personalities: { poet: { system_prompt: 'Answer in rhyme.' } }
    })
    getHermesConfigSchema.mockResolvedValue({ fields: { 'display.personality': { type: 'string' } } })
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      renderConfigSettings('chat')

      expect(await screen.findByText(/can’t delete personalities from here/)).toBeTruthy()
      const del = screen.getByRole('button', { name: 'Delete' })
      expect(del.hasAttribute('disabled')).toBe(true)
      fireEvent.click(del)
      await vi.advanceTimersByTimeAsync(700)

      expect(saveHermesConfig).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it('leaves personalities an imported config leaves out on disk', async () => {
    // Only a Delete removes an entry: an import that has no personality block merges like
    // every other section, keeping what the file has.
    scopeProfileMock.set('research')
    getHermesConfigRecord.mockResolvedValue({
      checkpoints: { enabled: false },
      display: { personality: 'poet' },
      personalities: { poet: { system_prompt: 'A.' } },
      agent: { personalities: { bard: 'Sing.' } }
    })
    getHermesConfigSchema.mockResolvedValue({ fields: { 'display.personality': { type: 'string' } } })
    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      const { importInputRef } = renderConfigSettings('chat')
      await screen.findByRole('button', { name: 'Edit' })

      const file = new File([JSON.stringify({ checkpoints: { enabled: true } })], 'config.json', {
        type: 'application/json'
      })
      fireEvent.change(importInputRef.current!, { target: { files: [file] } })
      await vi.waitFor(() => expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull())
      await vi.advanceTimersByTimeAsync(700)

      await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))
      expect(saveHermesConfig.mock.calls[0]).toEqual([{ checkpoints: { enabled: true } }, 'research'])
    } finally {
      vi.useRealTimers()
    }
  })

  it('keeps the last delete of a delete, re-create, delete queued behind a slow save', async () => {
    // Each queued save once read one shared removal list: the first delete's save sent and cleared
    // the second's too, the re-create then restored the entry, and the last delete sent nothing.
    scopeProfileMock.set('research')
    getHermesConfigRecord.mockResolvedValue({
      display: { personality: 'poet' },
      personalities: { poet: { description: 'Verse', system_prompt: 'A.' } }
    })
    getHermesConfigSchema.mockResolvedValue({ fields: { 'display.personality': { type: 'string' } } })
    Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
    const slow = Promise.withResolvers<{ ok: boolean }>()
    saveHermesConfig.mockReturnValueOnce(slow.promise)
    vi.useFakeTimers({ shouldAdvanceTime: true })

    const remove = async () => {
      const del = await screen.findByRole('button', { name: 'Delete' })
      await waitFor(() => expect(del.hasAttribute('disabled')).toBe(false))
      fireEvent.click(del)
      await waitFor(() => expect(screen.queryByRole('button', { name: 'Delete' })).toBeNull())
      await vi.advanceTimersByTimeAsync(700)
    }

    try {
      renderConfigSettings('chat')

      // An edit (clearing the description) whose save stays in flight.
      fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
      const editDialog = await screen.findByRole('dialog')
      fireEvent.change(within(editDialog).getByLabelText(/Description/), { target: { value: '' } })
      fireEvent.click(within(editDialog).getByRole('button', { name: 'Save' }))
      await vi.advanceTimersByTimeAsync(700)
      await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))
      // A cleared description is written, not left out for the merge to keep.
      expect(saveHermesConfig.mock.calls[0][0]).toEqual({ personalities: { poet: { description: '' } } })

      await remove()
      fireEvent.click(await screen.findByRole('combobox'))
      fireEvent.click(await screen.findByRole('option', { name: 'Custom…' }))
      const createDialog = await screen.findByRole('dialog')
      fireEvent.change(within(createDialog).getByLabelText('Name'), { target: { value: 'poet' } })
      fireEvent.change(within(createDialog).getByLabelText('System prompt'), { target: { value: 'C.' } })
      fireEvent.click(within(createDialog).getByRole('button', { name: 'Create' }))
      await vi.advanceTimersByTimeAsync(700)
      await remove()

      slow.resolve({ ok: true })
      await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(4))
      expect(saveHermesConfig.mock.calls[3]).toEqual([
        { display: { personality: '' } },
        'research',
        { unset: [['personalities', 'poet']] }
      ])
    } finally {
      vi.useRealTimers()
    }
  })

  it("Settings → Voice shows and drives Desktop read-aloud, apart from the profile's voice.auto_tts", async () => {
    await setAutoSpeakReplies(true)
    getHermesConfigRecord.mockResolvedValue({ voice: { auto_tts: false } })
    getHermesConfigSchema.mockResolvedValue({ fields: { 'voice.auto_tts': { type: 'boolean' } } })

    renderConfigSettings('voice')

    const desktop = await screen.findByRole('switch', { name: 'Read replies aloud in this app' })
    // Desktop is reading aloud even though this profile's messaging setting is off: show that.
    expect(desktop.getAttribute('aria-checked')).toBe('true')

    desktop.click()
    await vi.waitFor(() => expect($autoSpeakReplies.get()).toBe(false))

    // The profile setting (possibly another profile's) never moves the Desktop switch.
    ;(await screen.findByRole('switch', { name: 'Read Responses Aloud' })).click()
    await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalled())
    expect($autoSpeakReplies.get()).toBe(false)
  })

  it.each([
    ['conversation', 'Call Voice Providers Directly', { readAloud: false, shortcut: true }],
    ['transcription', 'Speech To Text', { readAloud: false, shortcut: false }],
    ['speech', 'Read Responses Aloud', { readAloud: true, shortcut: false }]
  ] as const)(
    'Settings → Voice files the Desktop rows on their own tab, not above every tab (%s)',
    async (page, tabRow, expected) => {
      getHermesConfigRecord.mockResolvedValue({ voice: { auto_tts: false } })
      getHermesConfigSchema.mockResolvedValue({
        fields: {
          'stt.enabled': { type: 'boolean' },
          'voice.auto_tts': { type: 'boolean' },
          'voice.client_direct': { type: 'boolean' }
        }
      })

      render(
        <MemoryRouter>
          <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
            <ConfigSettings activeSectionId="voice" importInputRef={createRef<HTMLInputElement>()} subpage={page} />
          </QueryClientProvider>
        </MemoryRouter>
      )

      // Wait for the tab's own schema rows, so an absent Desktop row is absent, not still loading.
      await screen.findByRole('switch', { name: tabRow })
      expect(Boolean(screen.queryByRole('switch', { name: 'Read replies aloud in this app' }))).toBe(expected.readAloud)
      expect(Boolean(screen.queryByText('Voice recording shortcut'))).toBe(expected.shortcut)
    }
  )
})

const voiceProviderRow = () => globalThis.document.querySelector('[data-tour="field-tts.provider"]')?.textContent ?? ''

it('adopts an externally saved voice config into a clean draft', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  getHermesConfigRecord.mockResolvedValue({
    tts: { provider: 'edge', edge: { voice: 'en-US-AriaNeural' }, openai: { model: 'gpt-4o-mini-tts' } }
  })

  renderConfigSettings('voice', undefined, '/', client)
  await waitFor(() => expect(voiceProviderRow()).toContain('Edge'))
  expect(globalThis.document.getElementById('setting-field-tts.openai.model')).toBeNull()

  // Another surface (Agent Overview, Tools & Keys) saves the provider.
  getHermesConfigRecord.mockResolvedValue({
    tts: { provider: 'nous', edge: { voice: 'en-US-AriaNeural' }, openai: { model: 'gpt-4o-mini-tts' } }
  })
  await client.invalidateQueries()

  // The retained draft adopts the saved record instead of showing the old
  // provider, and the managed Nous selection exposes its OpenAI audio fields.
  await waitFor(() => expect(voiceProviderRow()).toContain('Nous'))
  expect(globalThis.document.getElementById('setting-field-tts.openai.model')).toBeTruthy()
})

it('leaves unsaved voice edits alone when an external config update lands', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const pending = Promise.withResolvers<{ ok: boolean }>()
  saveHermesConfig.mockReturnValueOnce(pending.promise)
  getHermesConfigRecord.mockResolvedValue({ tts: { provider: 'edge' }, stt: { enabled: true } })
  vi.useFakeTimers({ shouldAdvanceTime: true })

  try {
    renderConfigSettings('voice', undefined, '/', client)
    const toggle = await screen.findByRole('switch', { name: 'Speech To Text' })
    toggle.click()
    await vi.advanceTimersByTimeAsync(700)
    expect(saveHermesConfig).toHaveBeenCalledTimes(1)

    // The save is still in flight, so the local edit is not saved yet.
    getHermesConfigRecord.mockResolvedValue({ tts: { provider: 'nous' }, stt: { enabled: true } })
    await client.invalidateQueries()

    expect(voiceProviderRow()).toContain('Edge')
    expect(toggle.getAttribute('aria-checked')).toBe('false')
  } finally {
    pending.resolve({ ok: true })
    await vi.advanceTimersByTimeAsync(1)
    vi.useRealTimers()
  }
})

it('cancels an in-flight config refetch before mirroring an autosave', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const stale = Promise.withResolvers<Record<string, unknown>>()
  getHermesConfigRecord.mockResolvedValueOnce({ tts: { provider: 'edge' }, stt: { enabled: true } })
  getHermesConfigRecord.mockReturnValueOnce(stale.promise)
  // After the PUT commits, the post-save server-truth refresh reads the updated disk record.
  getHermesConfigRecord.mockResolvedValue({ tts: { provider: 'edge' }, stt: { enabled: false } })
  const cancel = vi.spyOn(client, 'cancelQueries')
  vi.useFakeTimers({ shouldAdvanceTime: true })

  try {
    renderConfigSettings('voice', undefined, '/', client)
    const toggle = await screen.findByRole('switch', { name: 'Speech To Text' })
    await vi.waitFor(() => expect(getHermesConfigRecord).toHaveBeenCalledTimes(1))

    // A background GET started before the PUT stays in flight.
    void client.invalidateQueries()
    await vi.waitFor(() => expect(getHermesConfigRecord).toHaveBeenCalledTimes(2))

    toggle.click()
    await vi.advanceTimersByTimeAsync(700)
    await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))
    await vi.waitFor(() => expect(cancel).toHaveBeenCalledWith({ queryKey: hermesConfigKey('default'), exact: true }))

    // The stale response lands after the save; it must not undo the edit.
    stale.resolve({ tts: { provider: 'edge' }, stt: { enabled: true } })
    await vi.advanceTimersByTimeAsync(10)
    expect(toggle.getAttribute('aria-checked')).toBe('false')
  } finally {
    vi.useRealTimers()
  }
})

it('lands a ?field deep link inside the folded Advanced even when the config loads late', async () => {
  $shellChoice.set(true)
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })

  const pending = Promise.withResolvers<Record<string, unknown>>()
  getHermesConfigRecord.mockReturnValue(pending.promise)

  renderConfigSettings('safety', undefined, '/?tab=safety&page=checkpoints&field=checkpoints.enabled')

  // The row cannot exist before the config record arrives; the deep link keeps
  // polling instead of being dropped by a single read on first paint.
  await new Promise(resolve => setTimeout(resolve, 120))
  pending.resolve({ checkpoints: { enabled: false } })

  await waitFor(() => expect(screen.getByTestId('field-link').textContent).toBe(''))
  await waitFor(() => {
    const target = globalThis.document.getElementById('setting-field-checkpoints.enabled')

    expect(target?.closest('details')?.open).toBe(true)
    expect(target?.classList.contains('setting-field-highlight')).toBe(true)
  })
})

it('keeps a pending agent edit pinned when the global settings scope changes', async () => {
  const owner = { connectionId: 'agent-gateway', profile: 'research' }
  getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false } })
  vi.useFakeTimers({ shouldAdvanceTime: true })

  try {
    render(
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <SettingsOwnerContext.Provider value={owner}>
            <ConfigSettings
              activeSectionId="safety"
              importInputRef={createRef<HTMLInputElement>()}
              subpage="checkpoints"
            />
          </SettingsOwnerContext.Provider>
        </QueryClientProvider>
      </MemoryRouter>
    )
    fireEvent.click(await screen.findByRole('switch'))
    scopeProfileMock.set('other-agent')
    await vi.advanceTimersByTimeAsync(700)
    await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))
    expect(getHermesConfigRecord).toHaveBeenCalledWith(owner)
    expect(saveHermesConfig).toHaveBeenCalledWith({ checkpoints: { enabled: true } }, owner)
  } finally {
    vi.useRealTimers()
  }
})

it.each([
  ['the active agent', 'default', 1],
  ['another agent', 'research', 0]
])('rescans repositories after a workspace policy save only on %s', async (_label, profile, scans) => {
  $activeGatewayProfile.set('default')
  getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false } })
  vi.useFakeTimers({ shouldAdvanceTime: true })

  try {
    render(
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <SettingsOwnerContext.Provider value={{ connectionId: 'local', profile }}>
            <ConfigSettings
              activeSectionId="safety"
              importInputRef={createRef<HTMLInputElement>()}
              subpage="checkpoints"
            />
          </SettingsOwnerContext.Provider>
        </QueryClientProvider>
      </MemoryRouter>
    )
    fireEvent.click(await screen.findByRole('switch'))
    await vi.advanceTimersByTimeAsync(700)
    await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))
    await vi.advanceTimersByTimeAsync(1)
    expect(scanAndRecordRepos).toHaveBeenCalledTimes(scans)
  } finally {
    vi.useRealTimers()
  }
})

it("asks the owning agent's gateway what the terminal.backend row can run, before a read says where its record came from", async () => {
  // An embedded agent editor pins its gateway; the host-gated row must ask that gateway, not the
  // window's, even while no record has answered to say where it came from.
  const owner = { connectionId: 'agent-gateway', profile: 'research' }
  getHermesConfigRecord.mockResolvedValue({ terminal: { backend: 'local' } })
  getHermesConfigSchema.mockResolvedValue({
    fields: { 'terminal.backend': { options: ['local', 'docker'], type: 'select' } }
  })
  getTerminalBackends.mockResolvedValue({ active: 'local', backends: [] })

  render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <SettingsOwnerContext.Provider value={owner}>
          <ConfigSettings activeSectionId="advanced" agentLayout importInputRef={createRef<HTMLInputElement>()} />
        </SettingsOwnerContext.Provider>
      </QueryClientProvider>
    </MemoryRouter>
  )

  await waitFor(() => expect(getTerminalBackends).toHaveBeenCalled())
  const scopes = getTerminalBackends.mock.calls.map(([scope]) => scope)
  expect(scopes).toEqual(scopes.map(() => owner))
})

it("shows GPT-Live's key and cost note beside an agent page's voice mode, as app Settings → Voice does", async () => {
  $shellChoice.set(true)
  getHermesConfigRecord.mockResolvedValue({ voice: { voice_chat_mode: 'chained' } })
  getHermesConfigSchema.mockResolvedValue({
    fields: { 'voice.voice_chat_mode': { options: ['chained', 'gpt-live'], type: 'select' } }
  })

  render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <ConfigSettings activeSectionId="voice" agentLayout importInputRef={createRef<HTMLInputElement>()} />
      </QueryClientProvider>
    </MemoryRouter>
  )

  const row = await waitFor(() => {
    const found = window.document.querySelector('[data-tour="field-voice.voice_chat_mode"]')
    expect(found).not.toBeNull()

    return found as HTMLElement
  })

  expect(row.textContent).toContain('OpenAI API key')
  expect(row.textContent).toContain('$0.05 per minute')
})

it("an agent page's five voice modes are a dropdown that names each engine once", async () => {
  $shellChoice.set(true)
  getHermesConfigRecord.mockResolvedValue({ voice: { voice_chat_mode: 'grok-live' } })
  getHermesConfigSchema.mockResolvedValue({
    fields: {
      'voice.voice_chat_mode': { options: ['auto', 'chained', 'gpt-live', 'grok-live', 'gemini-live'], type: 'select' }
    }
  })

  render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <ConfigSettings activeSectionId="voice" agentLayout importInputRef={createRef<HTMLInputElement>()} />
      </QueryClientProvider>
    </MemoryRouter>
  )

  const row = await waitFor(() => {
    const found = window.document.querySelector('[data-tour="field-voice.voice_chat_mode"]')
    expect(found).not.toBeNull()

    return found as HTMLElement
  })

  // Five segments overflowed the row and were drawn over the description.
  expect(row.querySelector('[data-slot="segmented-control"]')).toBeNull()
  expect(within(row).getByRole('combobox').textContent).toBe('Grok Voice')
  expect(row.textContent).not.toContain('Grok-Live')
})

it('does not publish a completed save after its owner editor unmounts', async () => {
  const owner = { connectionId: 'agent-gateway', profile: 'research' }
  const saved = vi.fn()
  const pending = Promise.withResolvers<{ ok: boolean }>()
  getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false } })
  saveHermesConfig.mockReturnValueOnce(pending.promise)
  vi.useFakeTimers({ shouldAdvanceTime: true })

  try {
    const view = render(
      <MemoryRouter>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <SettingsOwnerContext.Provider value={owner}>
            <ConfigSettings
              activeSectionId="safety"
              importInputRef={createRef<HTMLInputElement>()}
              onConfigSaved={saved}
              subpage="checkpoints"
            />
          </SettingsOwnerContext.Provider>
        </QueryClientProvider>
      </MemoryRouter>
    )

    fireEvent.click(await screen.findByRole('switch'))
    await vi.advanceTimersByTimeAsync(700)
    expect(saveHermesConfig).toHaveBeenCalledWith({ checkpoints: { enabled: true } }, owner)
    view.unmount()
    pending.resolve({ ok: true })
    await vi.advanceTimersByTimeAsync(1)
    expect(saved).not.toHaveBeenCalled()
  } finally {
    vi.useRealTimers()
  }
})

it.each([false, true])(
  'retains an agent draft and serializes saves across presentation remounts (in flight: %s)',
  async inFlight => {
    const owner = { connectionId: 'agent-gateway', profile: 'research' }
    const draft = createRef<ConfigSettingsDraft | null>()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const pending = Promise.withResolvers<{ ok: boolean }>()
    getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false }, untouched: 'server' })

    if (inFlight) {
      saveHermesConfig.mockReturnValueOnce(pending.promise)
    }

    const editor = (presentation: string) => (
      <MemoryRouter>
        <QueryClientProvider client={client}>
          <SettingsOwnerContext.Provider value={owner}>
            <ConfigSettingsDraftContext.Provider value={draft}>
              <ConfigSettings
                activeSectionId="safety"
                importInputRef={createRef<HTMLInputElement>()}
                key={presentation}
                subpage="checkpoints"
              />
            </ConfigSettingsDraftContext.Provider>
          </SettingsOwnerContext.Provider>
        </QueryClientProvider>
      </MemoryRouter>
    )

    vi.useFakeTimers({ shouldAdvanceTime: true })

    try {
      const view = render(editor('redesigned'))
      fireEvent.click(await screen.findByRole('switch'))

      if (inFlight) {
        await vi.advanceTimersByTimeAsync(700)
        expect(saveHermesConfig).toHaveBeenCalledTimes(1)
      }

      scopeProfileMock.set('other-agent')
      view.rerender(editor('classic'))
      const toggle = await screen.findByRole('switch')
      expect(toggle.getAttribute('aria-checked')).toBe('true')

      if (inFlight) {
        fireEvent.click(toggle)
        await vi.advanceTimersByTimeAsync(700)
        expect(saveHermesConfig).toHaveBeenCalledTimes(1)
        pending.resolve({ ok: true })
        await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(2))
        expect(saveHermesConfig.mock.calls[1]).toEqual([{ checkpoints: { enabled: false } }, owner])
      } else {
        await vi.advanceTimersByTimeAsync(700)
        await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))
      }

      expect(saveHermesConfig.mock.calls[0]).toEqual([{ checkpoints: { enabled: true } }, owner])
    } finally {
      vi.useRealTimers()
    }
  }
)

it('exposes all five Advanced subpages as tabs in the redesigned global page', async () => {
  $shellChoice.set(true)
  getHermesConfigRecord.mockResolvedValue({ agent: { max_turns: 42 } })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const input = createRef<HTMLInputElement>()

  function LocationProbe() {
    return <output data-testid="location">{useLocation().search}</output>
  }

  render(
    <MemoryRouter initialEntries={['/settings?tab=config:advanced']}>
      <QueryClientProvider client={client}>
        <ConfigSettings activeSectionId="advanced" importInputRef={input} />
        <LocationProbe />
      </QueryClientProvider>
    </MemoryRouter>
  )

  const tabs = await screen.findAllByRole('tab')
  expect(tabs.map(tab => tab.textContent)).toEqual([
    'Desktop & startup',
    'Agent limits',
    'Tool access',
    'Terminal backend',
    'Output limits'
  ])

  fireEvent.click(screen.getByRole('tab', { name: 'Agent limits' }))
  await waitFor(() => expect(screen.getByTestId('location').textContent).toContain('page=runtime'))
})

it('shows the whole agent Runtime & Limits page and leaves desktop and tool-key settings to their own pages', async () => {
  $shellChoice.set(true)
  getHermesConfigRecord.mockResolvedValue({
    agent: { max_turns: 42 },
    terminal: { timeout: 17 },
    tool_output: { max_bytes: 1234 },
    updates: { non_interactive_local_changes: 'stash' }
  })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const input = createRef<HTMLInputElement>()

  render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <SettingsOwnerContext.Provider value={{ connectionId: 'local', profile: 'research' }}>
          <ConfigSettings activeSectionId="advanced" agentLayout importInputRef={input} />
        </SettingsOwnerContext.Provider>
      </QueryClientProvider>
    </MemoryRouter>
  )

  // Runtime, terminal and output limits share one page (Figma 895:22651)…
  expect(await screen.findByDisplayValue('42')).toBeTruthy()
  expect(screen.getByDisplayValue('17')).toBeTruthy()
  expect(screen.getByDisplayValue('1234')).toBeTruthy()
  // …while device-level update policy stays in global Settings.
  expect(document.getElementById('setting-field-updates.non_interactive_local_changes')).toBeNull()
})

describe('Desktop & startup rows that only act in the native app', () => {
  const DEVICE_ROWS = ['Keep computer awake', 'Disable F12 DevTools', 'Always open links in external browser']
  const shownRows = () => DEVICE_ROWS.filter(title => screen.queryByText(title))

  // The Webapp's bridge has neither member; the native preload has both.
  const nativeBridge = { setDisableF12: () => undefined, setKeepAwake: () => undefined }

  afterEach(() => {
    delete document.documentElement.dataset.hermesDesktopHost
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  async function renderDesktopPage() {
    getHermesConfigRecord.mockResolvedValue({ agent: { max_turns: 42 } })
    renderConfigSettings('advanced')
    await screen.findByText('Run onboarding again')
  }

  it('leaves them out of the redesigned Webapp, where they would change nothing', async () => {
    $shellChoice.set(true)
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    Object.assign(window, { hermesDesktop: {} })
    await renderDesktopPage()

    expect(shownRows()).toEqual([])
  })

  it('offers them in the redesigned native app', async () => {
    $shellChoice.set(true)
    Object.assign(window, { hermesDesktop: nativeBridge })
    await renderDesktopPage()

    expect(shownRows()).toEqual(DEVICE_ROWS)
  })

  it('keeps every row classic has always drawn, in the Webapp too', async () => {
    $shellChoice.set(false)
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    Object.assign(window, { hermesDesktop: {} })
    await renderDesktopPage()

    expect(shownRows()).toEqual(DEVICE_ROWS)
  })
})

describe('Advanced sub-view tabs', () => {
  it('only offers the Advanced tabs on the global Advanced section', async () => {
    $shellChoice.set(true)
    getHermesConfigRecord.mockResolvedValue({})

    const advanced = renderConfigSettings('advanced')

    expect(await screen.findByRole('tablist', { name: 'Advanced' })).toBeTruthy()
    expect(
      within(advanced.container)
        .getAllByRole('tab')
        .map(tab => tab.textContent)
    ).toContain('Agent limits')
    advanced.unmount()

    getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false } })
    renderConfigSettings('safety')
    expect(await screen.findByRole('switch', CHECKPOINTS)).toBeTruthy()
    expect(screen.queryByRole('tablist')).toBeNull()
  })
})
