import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { createRef } from 'react'
import { MemoryRouter, useLocation, useSearchParams } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import { queryClient as sharedQueryClient } from '@/lib/query-client'
import { confirm } from '@/store/confirm'
import type * as Notifications from '@/store/notifications'
import { $notifications, clearNotifications, notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { scanAndRecordRepos } from '@/store/projects'
import { $settingsRequestProfile } from '@/store/settings-scope'
import { $shellChoice } from '@/store/shell-variant'
import { $autoSpeakReplies, setAutoSpeakReplies } from '@/store/voice-prefs'

import { hermesConfigKey } from '../hooks/use-config-record'

import { type ConfigSettingsDraft, ConfigSettingsDraftContext } from './config-draft'
import { ConfigField } from './config-field'
import type { ConfigSettings as ConfigSettingsType } from './config-settings'
import { SettingsOwnerContext } from './profile-scope'

// The vi.mock factory below replaces the computed (read-only) atom with a
// writable one; narrow the import back so tests can drive it.
const scopeProfileMock = $settingsRequestProfile as unknown as { set: (value: string) => void }

const getHermesConfigRecord = vi.fn()
const getHermesConfigDefaults = vi.fn()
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
  getHermesConfigDefaults: (profile?: string) => getHermesConfigDefaults(profile),
  getHermesConfigSchema: () => getHermesConfigSchema(),
  // Forward the options only when they carry a removal, so the plain-save assertions keep two args.
  saveHermesConfig: (config: unknown, profile?: string, options?: { unset?: unknown[] }) =>
    options?.unset?.length ? saveHermesConfig(config, profile, options) : saveHermesConfig(config, profile),
  getElevenLabsVoices: () => getElevenLabsVoices(),
  getTerminalBackends: (scope?: unknown) => getTerminalBackends(scope),
  getStatus: (scope?: unknown) => getStatus(scope),
  getBrowserRealProfile: () => Promise.reject(new Error('older backend')),
  saveHermesConfigRecord: (config: unknown, profile?: string) => saveHermesConfig(config, profile),
  setApiRequestProfile: () => {}
}))

// Deleting a personality and resetting the config ask first; answer yes without mounting the shared dialog.
vi.mock('@/store/confirm', () => ({
  confirm: vi.fn().mockResolvedValue(true),
  confirmInScope: vi.fn().mockResolvedValue(true)
}))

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
vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<object>()),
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
          subpage={
            activeSectionId === 'safety'
              ? (new URLSearchParams(route.split('?')[1] ?? '').get('page') ?? 'checkpoints')
              : undefined
          }
        />
      </QueryClientProvider>
    </MemoryRouter>
  )

  return { ...result, importInputRef }
}

/** Reads the live ?field so a test can assert the deep link was consumed. */
function FieldLinkProbe() {
  const [params] = useSearchParams()

  return <output data-testid="field-link">{params.get('field') ?? ''}</output>
}

// The redesign's one Safety page also carries the usage-stats switch, so the checkpoints row is named.
const CHECKPOINTS = { name: 'File Checkpoints' }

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
      await vi.waitFor(() => expect(notifyError).toHaveBeenCalledWith(failure, expect.any(String), { durationMs: 0 }))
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

  it('saves an edit made right before the page closes, and reports it when that save fails', async () => {
    getHermesConfigRecord.mockResolvedValue({ command_allowlist: ['podman *'] })
    getHermesConfigSchema.mockResolvedValue({ fields: { command_allowlist: { type: 'list' } } })
    const failure = new Error('Gateway unavailable')
    saveHermesConfig.mockRejectedValueOnce(failure)

    renderConfigSettings('safety', undefined, '/?page=approvals')
    const field = await screen.findByDisplayValue('podman *')
    // Leaving by keyboard: the field still has focus, so nothing has blurred it.
    act(() => field.focus())
    fireEvent.change(field, { target: { value: '' } })
    cleanup()

    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledWith({ command_allowlist: [] }, 'default'))
    await waitFor(() => expect(notifyError).toHaveBeenCalledWith(failure, expect.any(String), { durationMs: 0 }))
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
      await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))
      await vi.advanceTimersByTimeAsync(700)

      expect(saveHermesConfig.mock.calls).toEqual([[{ checkpoints: { enabled: true } }, 'research']])
      // …and the page keeps showing it, as it is still saved.
      expect(screen.getByRole('button', { name: 'Edit' })).toBeTruthy()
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

it('keeps a real-profile choice saved while another edit of the page is still saving', async () => {
  const slow = Promise.withResolvers<{ ok: boolean }>()
  getStatus.mockResolvedValue({ real_browser_profile: true })
  getHermesConfigRecord.mockResolvedValue({ browser: { allow_private_urls: false, use_real_profile: false } })
  getHermesConfigSchema.mockResolvedValue({
    fields: { 'browser.use_real_profile': { type: 'boolean' }, 'browser.allow_private_urls': { type: 'boolean' } }
  })
  saveHermesConfig.mockReturnValueOnce(slow.promise)
  vi.useFakeTimers({ shouldAdvanceTime: true })

  try {
    renderConfigSettings('browser', undefined, '/', sharedQueryClient) // the client cache writes go to
    const real = () => screen.getByRole('switch', { name: /real browser profile/i })
    fireEvent.click(await screen.findByRole('switch', { name: /private/i }))
    await vi.advanceTimersByTimeAsync(700)
    await vi.waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1))

    await vi.waitFor(() => expect(real()).toHaveProperty('disabled', false))
    fireEvent.click(real())
    slow.resolve({ ok: true })
    await vi.advanceTimersByTimeAsync(700)

    await vi.waitFor(() =>
      expect(saveHermesConfig).toHaveBeenCalledWith({ browser: { use_real_profile: true } }, 'default')
    )
    await vi.waitFor(() => expect(real()).toHaveProperty('disabled', false))
    expect(real().getAttribute('aria-checked')).toBe('true')
  } finally {
    vi.useRealTimers()
    sharedQueryClient.clear()
  }
})

it('lands a ?field deep link inside the folded Advanced even when the config loads late', async () => {
  $shellChoice.set(true)
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })

  const pending = Promise.withResolvers<Record<string, unknown>>()
  getHermesConfigRecord.mockReturnValue(pending.promise)

  renderConfigSettings('safety', undefined, '/?tab=safety&page=approvals&field=approvals.timeout')

  // The row cannot exist before the config record arrives; the deep link keeps
  // polling instead of being dropped by a single read on first paint.
  await new Promise(resolve => setTimeout(resolve, 120))
  pending.resolve({ approvals: { timeout: 300 } })

  await waitFor(() => expect(screen.getByTestId('field-link').textContent).toBe(''))
  await waitFor(() => {
    const target = globalThis.document.getElementById('setting-field-approvals.timeout')

    expect(target?.closest('details')?.open).toBe(true)
    expect(target?.classList.contains('setting-field-highlight')).toBe(true)
  })
})

it('lands a ?field deep link on a promoted safety field outside any fold', async () => {
  $shellChoice.set(true)
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
  getHermesConfigRecord.mockResolvedValue({ checkpoints: { enabled: false } })

  renderConfigSettings('safety', undefined, '/?tab=safety&page=checkpoints&field=checkpoints.enabled')

  await waitFor(() => expect(screen.getByTestId('field-link').textContent).toBe(''))
  const target = globalThis.document.getElementById('setting-field-checkpoints.enabled')

  expect(target).toBeTruthy()
  expect(target?.closest('details')).toBeNull()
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

it('saves an export imported again after a reset, without leaving Settings', async () => {
  $shellChoice.set(true)
  scopeProfileMock.set('research')
  const exported = { agent: { max_turns: 7 } }
  let disk = exported
  getHermesConfigRecord.mockImplementation(async () => disk)
  getHermesConfigDefaults.mockResolvedValue({ agent: { max_turns: 90 } })
  saveHermesConfig.mockImplementation(async patch => {
    disk = { agent: { ...disk.agent, ...patch.agent } }

    return { ok: true }
  })

  const resetDone = vi.fn()
  const { importInputRef } = renderConfigSettings('advanced', resetDone, '/', sharedQueryClient)
  fireEvent.click(await screen.findByRole('button', { name: 'Reset…' }))
  await waitFor(() => expect(resetDone).toHaveBeenCalledTimes(1))
  expect(disk.agent.max_turns).toBe(90)

  const file = new File([JSON.stringify(exported)], 'hermes-config.json', { type: 'application/json' })
  fireEvent.change(importInputRef.current!, { target: { files: [file] } })

  await waitFor(() => expect(disk.agent.max_turns).toBe(7), { timeout: 3_000 })
  expect(saveHermesConfig).toHaveBeenLastCalledWith(exported, 'research')
})

describe('a settings import', () => {
  const chooseFile = (input: HTMLInputElement, imported: unknown) =>
    fireEvent.change(input, {
      target: { files: [new File([JSON.stringify(imported)], 'config.json', { type: 'application/json' })] }
    })

  const successes = () => $notifications.get().filter(entry => entry.kind === 'success')

  beforeEach(() => {
    clearNotifications()
    getHermesConfigSchema.mockResolvedValue({ fields: { 'agent.max_turns': { type: 'number' } } })
  })

  it('is saved when the file changed behind the open page, and keeps what changed there', async () => {
    let disk: Record<string, Record<string, unknown>> = { agent: { max_turns: 7 }, terminal: { timeout: 17 } }
    getHermesConfigRecord.mockImplementation(async () => disk)
    saveHermesConfig.mockImplementation(async patch => {
      disk = { ...disk, agent: { ...disk.agent, ...patch.agent } }

      return { ok: true }
    })
    const { importInputRef } = renderConfigSettings('advanced')
    await screen.findByDisplayValue('7')

    // Another window resets one value and changes another; this page still shows the old ones.
    disk = { agent: { max_turns: 90 }, terminal: { timeout: 60 } }
    chooseFile(importInputRef.current!, { agent: { max_turns: 7 } })

    await waitFor(() => expect(successes()).toHaveLength(1))
    expect(disk).toEqual({ agent: { max_turns: 7 }, terminal: { timeout: 60 } })
    expect(saveHermesConfig.mock.calls[0][0]).toEqual({ agent: { max_turns: 7 } })
  })

  it('reports success only once it is saved: not when it is refused or cancelled', async () => {
    getHermesConfigRecord.mockResolvedValue({ agent: { max_turns: 7 }, toolsets: ['web'] })
    saveHermesConfig.mockRejectedValueOnce(new Error('disk full'))
    const { importInputRef } = renderConfigSettings('advanced')
    await screen.findByDisplayValue('7')

    chooseFile(importInputRef.current!, { agent: { max_turns: 9 } })
    await waitFor(() => expect(notifyError).toHaveBeenCalledTimes(1))
    expect(successes()).toEqual([])

    vi.mocked(confirm).mockResolvedValueOnce(false)
    saveHermesConfig.mockClear()
    chooseFile(importInputRef.current!, { agent: { max_turns: 11 }, toolsets: [] })
    await waitFor(() => expect(confirm).toHaveBeenCalled())
    await act(() => new Promise(resolve => setTimeout(resolve, 700)))

    expect(saveHermesConfig).not.toHaveBeenCalled()
    expect(successes()).toEqual([])
  })
})

it('opens an Advanced subpage from its tab in the redesigned global page', async () => {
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

  fireEvent.click(await screen.findByRole('tab', { name: 'Agent limits' }))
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

it('an approval granted while a list save waits is shown, so clearing the list clears it', async () => {
  const list = (...rules: string[]) => ({ approvals: { timeout: 60 }, command_allowlist: rules })
  let saved: unknown = list('ls *')
  getHermesConfigRecord.mockImplementation(async () => saved)
  getHermesConfigSchema.mockResolvedValue({
    fields: { 'approvals.timeout': { type: 'number' }, command_allowlist: { type: 'list' } }
  })
  const first = Promise.withResolvers<{ ok: boolean }>()
  saveHermesConfig.mockReturnValueOnce(first.promise)
  renderConfigSettings('safety', undefined, '/?page=approvals')

  const edit = (shown: string, value: string) => {
    const field = screen.getByDisplayValue(shown)
    act(() => field.focus())
    fireEvent.change(field, { target: { value } })
    act(() => field.blur())
  }

  await screen.findByDisplayValue('ls *')
  saved = list('ls *', 'execute_code')
  edit('ls *', 'ls *, npm run *')
  await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1), { timeout: 5000 })
  edit('60', '90')
  first.resolve({ ok: true })

  await screen.findByDisplayValue('ls *, execute_code, npm run *')
  saved = list('ls *', 'execute_code', 'npm run *')
  edit('ls *, execute_code, npm run *', '')
  await waitFor(
    () => expect(saveHermesConfig.mock.lastCall?.[0]).toEqual({ approvals: { timeout: 90 }, command_allowlist: [] }),
    { timeout: 5000 }
  )
})

it('a save queued behind a slow list save keeps the approval that one found in the file', async () => {
  const list = (...rules: string[]) => ({ approvals: { timeout: 60 }, command_allowlist: rules })
  let saved: unknown = list('ls *')
  getHermesConfigRecord.mockImplementation(async () => saved)
  getHermesConfigSchema.mockResolvedValue({
    fields: { 'approvals.timeout': { type: 'number' }, command_allowlist: { type: 'list' } }
  })
  const first = Promise.withResolvers<{ ok: boolean }>()
  saveHermesConfig.mockReturnValueOnce(first.promise)
  renderConfigSettings('safety', undefined, '/?page=approvals')

  const edit = (shown: string, value: string) => {
    const field = screen.getByDisplayValue(shown)
    act(() => field.focus())
    fireEvent.change(field, { target: { value } })
    act(() => field.blur())
  }

  await screen.findByDisplayValue('ls *')
  saved = list('ls *', 'execute_code')
  edit('ls *', 'ls *, npm run *')
  await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(1), { timeout: 5000 })
  edit('60', '90')
  // Past the autosave delay, so the second save is waiting in the queue.
  await act(() => new Promise(resolve => setTimeout(resolve, 900)))
  saved = list('ls *', 'execute_code', 'npm run *')
  first.resolve({ ok: true })

  await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledTimes(2), { timeout: 5000 })
  expect(saveHermesConfig.mock.lastCall?.[0]).toEqual({ approvals: { timeout: 90 } })
})

describe('Enabled Toolsets wipe confirmation', () => {
  const TOOLSETS = 'terminal, web'

  async function renderToolsets() {
    getHermesConfigRecord.mockResolvedValue({ toolsets: ['terminal', 'web'] })
    getHermesConfigSchema.mockResolvedValue({ fields: { toolsets: { type: 'list' } } })
    renderConfigSettings('advanced')

    const field = await screen.findByDisplayValue(TOOLSETS)

    act(() => field.focus())
    fireEvent.change(field, { target: { value: '' } })

    return field as HTMLInputElement
  }

  async function settleAutosave() {
    await act(() => new Promise(resolve => setTimeout(resolve, 700)))
  }

  it('shows the saved toolsets again, and writes nothing, after the wipe is cancelled', async () => {
    vi.mocked(confirm).mockResolvedValueOnce(false)
    const field = await renderToolsets()

    act(() => field.blur())

    await waitFor(() => expect(field.value).toBe(TOOLSETS))
    await settleAutosave()
    expect(confirm).toHaveBeenCalledTimes(1)
    expect(saveHermesConfig).not.toHaveBeenCalled()
  })

  it('shows the list as it is now when it changed while the question was open', async () => {
    let answer = (_ok: boolean) => {}
    const field = (value: string[]) => (
      <ConfigField
        onChange={() => new Promise<boolean>(resolve => (answer = resolve))}
        schema={{ type: 'list' }}
        schemaKey="toolsets"
        value={value}
      />
    )
    const { rerender } = render(field(['terminal', 'web']))
    const input = screen.getByDisplayValue(TOOLSETS) as HTMLInputElement
    fireEvent.change(input, { target: { value: '' } })
    fireEvent.blur(input)
    rerender(field(['web']))
    await act(async () => answer(false))

    expect(input.value).toBe('web')
  })

  it('does not ask again when focus comes back to the field and leaves it again', async () => {
    vi.mocked(confirm).mockResolvedValueOnce(false)
    const field = await renderToolsets()

    act(() => field.blur())
    await waitFor(() => expect(field.value).toBe(TOOLSETS))
    act(() => field.focus())
    act(() => field.blur())
    await settleAutosave()

    expect(confirm).toHaveBeenCalledTimes(1)
    expect(saveHermesConfig).not.toHaveBeenCalledWith({ toolsets: [] }, 'default')
  })

  it('still empties the toolsets when the wipe is confirmed, even with focus back on the field', async () => {
    const answer = Promise.withResolvers<boolean>()
    vi.mocked(confirm).mockReturnValueOnce(answer.promise)
    const field = await renderToolsets()

    act(() => field.blur())
    act(() => field.focus())
    answer.resolve(true)

    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledWith({ toolsets: [] }, 'default'))
    expect(field.value).toBe('')
  })

  it('saves a shortened list without asking', async () => {
    getHermesConfigRecord.mockResolvedValue({ toolsets: ['terminal', 'web'] })
    getHermesConfigSchema.mockResolvedValue({ fields: { toolsets: { type: 'list' } } })
    renderConfigSettings('advanced')

    const field = await screen.findByDisplayValue(TOOLSETS)

    act(() => field.focus())
    fireEvent.change(field, { target: { value: 'terminal' } })
    act(() => field.blur())

    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledWith({ toolsets: ['terminal'] }, 'default'))
    expect(confirm).not.toHaveBeenCalled()
  })

  it('saves a wipe confirmed after the page closed', async () => {
    const answer = Promise.withResolvers<boolean>()
    vi.mocked(confirm).mockReturnValueOnce(answer.promise)
    const field = await renderToolsets()

    // Closing the page with focus still in the field hands the edit over on unmount.
    expect(field.value).toBe('')
    cleanup()
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(1))
    answer.resolve(true)

    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalledWith({ toolsets: [] }, 'default'))
  })

  it('leaves the field with Enter without letting the keypress reach the dialog it opens', async () => {
    const field = await renderToolsets()

    // The keydown's default action is what clicks whatever the blur focused next.
    expect(fireEvent.keyDown(field, { key: 'Enter' })).toBe(false)
    await waitFor(() => expect(confirm).toHaveBeenCalledTimes(1))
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
