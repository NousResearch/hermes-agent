import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { createRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import { $shellChoice } from '@/store/shell-variant'

import type { ConfigSettings as ConfigSettingsType } from './config-settings'

// Settings > Voice provider pickers: the TTS options from the backend schema and the STT picker
// built from the backend's Speech-to-Text rows. Kept apart from the autosave suite so their provider
// mocks and Radix patches stay here.

const getHermesConfigRecord = vi.fn()
const getHermesConfigSchema = vi.fn()
const saveHermesConfig = vi.fn()
const getToolsetConfig = vi.fn()
const selectToolsetProvider = vi.fn()
const fetchVoiceLiveStatus = vi.fn()

vi.mock('@/lib/voice-live', async importOriginal => ({
  ...(await importOriginal<object>()),
  fetchVoiceLiveStatus: (scope?: unknown) => fetchVoiceLiveStatus(scope)
}))

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual<typeof ConfigApi>('@/api/config')),
  profileScopeKey: (scope?: unknown) => (typeof scope === 'string' && scope.trim()) || 'default',
  getHermesConfigRecord: (profile?: string) => getHermesConfigRecord(profile),
  getHermesConfigSchema: () => getHermesConfigSchema(),
  saveHermesConfig: (config: unknown, profile?: string) => saveHermesConfig(config, profile),
  getElevenLabsVoices: () => Promise.resolve({ available: false }),
  getTerminalBackends: () => Promise.resolve({ backends: [] }),
  getProfiles: () => Promise.resolve({ profiles: [] }),
  getStatus: () => Promise.resolve({ config_unset: [] }),
  getToolsetConfig: (name: string, scope?: unknown) => getToolsetConfig(name, scope),
  selectToolsetProvider: (name: string, provider: string, model?: string, scope?: unknown) =>
    selectToolsetProvider(name, provider, model, scope),
  setApiRequestProfile: () => {}
}))

vi.mock('../hooks/use-on-profile-switch', () => ({ useOnProfileSwitch: () => {} }))

vi.mock('@/store/settings-scope', () => ({
  $settingsRequestProfile: atom<string | undefined>('default'),
  $settingsScopeEditsNonDefault: atom(false),
  $settingsScopeOverride: atom<null | string>(null),
  $settingsScopeProfile: atom<string>('default')
}))

vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal<object>()),
  $worktreeRefreshToken: atom(0),
  repoDiscoveryPolicyFromConfig: (config: { checkpoints?: unknown }) => ({ checkpoints: config.checkpoints }),
  repoDiscoveryPolicySignature: (policy: unknown) => JSON.stringify(policy),
  scanAndRecordRepos: vi.fn().mockResolvedValue(undefined)
}))

let ConfigSettings: typeof ConfigSettingsType

beforeAll(async () => {
  ;({ ConfigSettings } = await import('./config-settings'))
}, 60_000)

beforeEach(() => {
  fetchVoiceLiveStatus.mockResolvedValue(null)
  getHermesConfigSchema.mockResolvedValue({ fields: {} })
  saveHermesConfig.mockResolvedValue({ ok: true })
  getToolsetConfig.mockRejectedValue(new Error('no toolset config'))
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.clearAllMocks()
})

function renderVoiceSettings(agentLayout = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <ConfigSettings
          activeSectionId="voice"
          agentLayout={agentLayout}
          importInputRef={createRef<HTMLInputElement>()}
        />
      </QueryClientProvider>
    </MemoryRouter>
  )
}

describe('ConfigSettings voice providers', () => {
  // Radix Select calls scrollIntoView / pointer-capture APIs jsdom lacks.
  beforeAll(() => {
    for (const [name, value] of [
      ['scrollIntoView', vi.fn()],
      ['hasPointerCapture', vi.fn(() => false)],
      ['releasePointerCapture', vi.fn()]
    ] as const) {
      Object.defineProperty(Element.prototype, name, { configurable: true, value })
    }
  })

  it('offers a plugin-registered TTS provider from the backend schema (#136485)', async () => {
    getHermesConfigRecord.mockResolvedValue({ tts: { provider: 'edge' } })
    getHermesConfigSchema.mockResolvedValue({
      fields: { 'tts.provider': { type: 'select', options: ['edge', 'openai', 'fish-audio'] } }
    })

    renderVoiceSettings()

    fireEvent.pointerDown(await fieldCombobox('tts.provider'), { button: 0, ctrlKey: false, pointerType: 'mouse' })

    expect(await screen.findByRole('option', { name: 'Fish-Audio' })).toBeTruthy()
    expect(screen.getByRole('option', { name: 'Edge' })).toBeTruthy()
  })

  it('picks speech-to-text from the backend rows with their readiness, before any provider is set', async () => {
    const row = (name: string, sttProvider: string, status: string, envVars: unknown[] = []) => ({
      name,
      stt_provider: sttProvider,
      status,
      env_vars: envVars,
      post_setup: null,
      is_active: false,
      tag: ''
    })

    getHermesConfigRecord.mockResolvedValue({ stt: { enabled: true } })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      providers: [
        row('Local transcription', 'local', 'ready'),
        row('Groq', 'groq', 'needs_keys', [{ key: 'GROQ_API_KEY', prompt: 'Groq API key', is_set: false }]),
        row('Probe ASR (plugin)', 'probe-asr', 'ready')
      ]
    })
    selectToolsetProvider.mockResolvedValue({ ok: true })

    renderVoiceSettings()

    // Unset stt.provider is Local transcription (autodetect), and the page still draws its picker.
    const picker = await fieldCombobox('stt.provider')
    await waitFor(() => expect(picker.textContent).toContain('Local transcription'))
    fireEvent.pointerDown(picker, { button: 0, ctrlKey: false, pointerType: 'mouse' })

    expect(await screen.findByRole('option', { name: 'Probe ASR (plugin)' })).toBeTruthy()
    const groq = screen.getByRole('option', { name: /Groq/ })
    expect(groq.textContent).toContain('Needs keys')

    fireEvent.click(groq)

    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledWith('stt', 'Groq', undefined, 'default'))
    // The pick still needs its key: the field to add it opens right below the picker.
    expect(await screen.findByText('GROQ_API_KEY')).toBeTruthy()
    // The backend wrote stt.provider; the page never re-saves it as a draft edit.
    expect(saveHermesConfig).not.toHaveBeenCalled()
  })
  it('keeps the schema-driven select against a backend whose rows carry no stt_provider', async () => {
    getHermesConfigRecord.mockResolvedValue({ stt: { enabled: true, provider: 'groq' } })
    getHermesConfigSchema.mockResolvedValue({
      fields: { 'stt.provider': { type: 'select', options: ['local', 'groq', 'openai'] } }
    })
    // An older backend: the managed row still carries managed_nous_feature, nothing names stt_provider.
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      providers: [
        { name: 'Nous Subscription', managed_nous_feature: 'openai_audio', env_vars: [], status: 'needs_auth' },
        { name: 'Groq', env_vars: [], status: 'ready' }
      ]
    })

    renderVoiceSettings()

    await waitFor(() => expect(getToolsetConfig).toHaveBeenCalled())
    await new Promise(resolve => setTimeout(resolve, 50))
    fireEvent.pointerDown(await fieldCombobox('stt.provider'), { button: 0, ctrlKey: false, pointerType: 'mouse' })

    expect(await screen.findByRole('option', { name: 'Local' })).toBeTruthy()
    expect(screen.getByRole('option', { name: 'Openai' })).toBeTruthy()
  })
  const sttRow = (name: string, sttProvider: string, status: string, extra: Record<string, unknown> = {}) => ({
    name,
    stt_provider: sttProvider,
    status,
    env_vars: [],
    post_setup: null,
    is_active: false,
    tag: '',
    ...extra
  })

  it('scopes Advanced to the transcription provider and keeps live settings in their own cards', async () => {
    $shellChoice.set(true)
    getHermesConfigRecord.mockResolvedValue({
      stt: {
        enabled: true,
        provider: 'xai',
        local: { model: 'base' },
        xai: { model: 'grok-voice-transcribe-2.0' },
        gemini: { mode: 'smart' },
        elevenlabs: { diarize: false }
      },
      voice: {
        voice_chat_mode: 'grok-live',
        grok_live: { model: 'grok' },
        gemini_live: { model: 'gemini' },
        elevenlabs_live: { voice: 'voice' }
      }
    })

    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      providers: [
        sttRow('xAI', 'xai', 'ready'),
        sttRow('Gemini', 'gemini', 'ready'),
        sttRow('ElevenLabs', 'elevenlabs', 'ready')
      ]
    })
    selectToolsetProvider.mockImplementation(async (_name, provider: string) => ({
      ok: true,
      written: { 'stt.provider': provider.toLowerCase() }
    }))

    renderVoiceSettings(true)
    const field = (key: string) => globalThis.document.getElementById(`setting-field-${key}`)
    await waitFor(() => expect(field('stt.xai.model')?.closest('details')).toBeTruthy())
    const advanced = field('stt.xai.model')!.closest('details')!
    expect(field('stt.local.model')).toBeNull()
    expect(field('stt.gemini.mode')).toBeNull()
    expect(field('stt.elevenlabs.diarize')).toBeNull()
    expect(advanced.querySelector('[id^="setting-field-voice."][id*="_live."]')).toBeNull()
    const grok = field('voice.grok_live.model')
    const gemini = field('voice.gemini_live.model')
    expect(grok?.closest('[data-engine="grok-live"]')).toBeTruthy()
    expect(gemini?.closest('[data-engine="gemini-live"]')).toBeTruthy()
    expect(field('voice.elevenlabs_live.voice')?.closest('[data-engine="elevenlabs-live"]')).toBeTruthy()

    const pick = async (name: string) => {
      fireEvent.pointerDown(await fieldCombobox('stt.provider'), { button: 0, ctrlKey: false, pointerType: 'mouse' })
      fireEvent.click(await screen.findByRole('option', { name }))
    }

    await pick('Gemini')
    await waitFor(() => expect(advanced.contains(field('stt.gemini.mode'))).toBe(true))
    expect(field('stt.xai.model')).toBeNull()
    expect(field('voice.grok_live.model')).toBe(grok)
    expect(field('voice.gemini_live.model')).toBe(gemini)

    await pick('ElevenLabs')
    await waitFor(() => expect(field('stt.elevenlabs.diarize')).toBeTruthy())
    expect(field('stt.gemini.mode')).toBeNull()
    await pick('xAI')
    await waitFor(() => expect(field('stt.xai.model')).toBeTruthy())
    expect(field('stt.elevenlabs.diarize')).toBeNull()
    expect(saveHermesConfig).not.toHaveBeenCalled()
  })

  it.each([true, false])('keeps automatic live mode independent of STT (Portal %s)', async portal => {
    $shellChoice.set(portal)
    getHermesConfigRecord.mockResolvedValue({
      stt: { enabled: true, provider: 'xai', xai: { model: 'grok-voice-transcribe-2.0' } },
      voice: {
        voice_chat_mode: 'auto',
        grok_live: { model: 'grok' },
        gemini_live: { model: 'gemini' },
        elevenlabs_live: { voice: 'voice' }
      }
    })
    fetchVoiceLiveStatus.mockResolvedValue({ selected: 'auto', mode: 'gemini-live', engines: {} })

    renderVoiceSettings(portal)
    const field = (key: string) => globalThis.document.getElementById(`setting-field-${key}`)
    await waitFor(() => expect(field('voice.gemini_live.model')).toBeTruthy())
    expect(field('stt.xai.model')).toBeTruthy()

    if (portal) {
      await waitFor(() => expect(field('voice.gemini_live.model')?.closest('details')?.open).toBe(true))
      expect(field('voice.grok_live.model')?.closest('[data-engine="grok-live"]')).toBeTruthy()
    } else {
      expect(field('voice.grok_live.model')).toBeNull()
      expect(field('voice.elevenlabs_live.voice')).toBeNull()
    }
  })

  it('names what autodetect runs for an unset provider and warns only when nothing can run', async () => {
    getHermesConfigRecord.mockResolvedValue({
      stt: { enabled: true, local: { model: 'base' }, groq: { model: 'whisper-large-v3' } }
    })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      stt_auto_provider: 'groq',
      providers: [
        sttRow('Local transcription', 'local', 'needs_setup', { post_setup: 'local_stt' }),
        sttRow('Groq', 'groq', 'ready')
      ]
    })

    const { unmount } = renderVoiceSettings()
    const picker = await fieldCombobox('stt.provider')
    await waitFor(() => expect(picker.textContent).toBe('Automatic: Groq'))
    expect(globalThis.document.getElementById('setting-field-stt.groq.model')).toBeTruthy()
    expect(globalThis.document.getElementById('setting-field-stt.local.model')).toBeTruthy()
    expect(screen.queryByText(/isn’t ready|can run for this agent/)).toBeNull()
    unmount()

    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      stt_auto_provider: 'none',
      providers: [sttRow('Local transcription', 'local', 'needs_setup', { post_setup: 'local_stt' })]
    })
    renderVoiceSettings()
    const none = await fieldCombobox('stt.provider')
    await waitFor(() => expect(none.textContent).toBe('Automatic: nothing ready'))
    expect(await screen.findByText(/No speech-to-text provider can run for this agent yet/)).toBeTruthy()
    // The setup note names the provider, never its internal hook key.
    expect(screen.getByText(/one-time install \(Local transcription\)/)).toBeTruthy()
  })

  it('shows Nous while the old gateway flag speaks, saves nothing for it, and lets the stored engine be picked', async () => {
    getHermesConfigRecord.mockResolvedValue({
      stt: { enabled: true, provider: 'groq', use_gateway: true },
      tts: { edge: { voice: 'en-US-AriaNeural' }, openai: { voice: 'nova' }, provider: 'edge', use_gateway: true }
    })

    renderVoiceSettings()
    const picker = await fieldCombobox('tts.provider')
    const field = (key: string) => globalThis.document.getElementById(`setting-field-${key}`)
    expect(picker.textContent).toBe('Nous')
    expect(field('tts.openai.voice')).toBeTruthy()
    // Transcription never reads the flag: its stored engine runs and is shown.
    expect((await fieldCombobox('stt.provider')).textContent).toBe('Groq')
    expect(saveHermesConfig).not.toHaveBeenCalled()

    fireEvent.pointerDown(picker, { button: 0, ctrlKey: false, pointerType: 'mouse' })
    fireEvent.click(await screen.findByRole('option', { name: 'Edge' }))
    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalled(), { timeout: 5_000 })
    expect(saveHermesConfig.mock.calls[0]![0]).toEqual({ tts: { use_gateway: false } })
    expect(picker.textContent).toBe('Edge')
    expect(field('tts.edge.voice')).toBeTruthy()
  })

  it('shows the options of the provider autodetect runs beside the local ones that decide it', async () => {
    getHermesConfigRecord.mockResolvedValue({
      stt: {
        enabled: true,
        groq: { model: 'whisper-large-v3' },
        local: { model: 'base' },
        openai: { model: 'whisper-1' }
      }
    })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      stt_auto_provider: 'nous',
      providers: [sttRow('Nous Subscription', 'openai', 'ready', { managed_nous_feature: 'stt' })]
    })

    renderVoiceSettings()
    const field = (key: string) => globalThis.document.getElementById(`setting-field-${key}`)
    await waitFor(() => expect(field('stt.openai.model')).toBeTruthy())
    expect(field('stt.local.model')).toBeTruthy()
    expect(field('stt.groq.model')).toBeNull()
    expect(saveHermesConfig).not.toHaveBeenCalled()
  })

  it('names the credential autodetect bills, an off state when STT is disabled, and an unentitled plan', async () => {
    const rows = [
      sttRow('Nous Subscription', 'openai', 'ready', { managed_nous_feature: 'stt' }),
      sttRow('OpenAI', 'openai', 'ready')
    ]

    const show = async (config: Record<string, unknown>, auto: string, providers = rows) => {
      getHermesConfigRecord.mockResolvedValue({ stt: config })
      getToolsetConfig.mockResolvedValue({ name: 'stt', has_category: true, stt_auto_provider: auto, providers })
      const view = renderVoiceSettings()
      const picker = await fieldCombobox('stt.provider')

      return { picker, view }
    }

    // The backend says which credential the unset provider resolves to; no tie-break here.
    let { picker, view } = await show({ enabled: true }, 'openai')
    await waitFor(() => expect(picker.textContent).toBe('Automatic: OpenAI'))
    view.unmount()
    ;({ picker, view } = await show({ enabled: true }, 'nous'))
    await waitFor(() => expect(picker.textContent).toBe('Automatic: Nous Subscription'))
    view.unmount()

    // Speech-to-text off: an off state, no "nothing ready" warning or setup.
    ;({ picker, view } = await show({ enabled: false }, 'disabled', [
      sttRow('Local transcription', 'local', 'needs_setup', { post_setup: 'local_stt' })
    ]))
    await waitFor(() => expect(picker.textContent).toBe('Automatic (speech-to-text is off)'))
    expect(screen.queryByText(/No speech-to-text provider can run/)).toBeNull()
    view.unmount()

    // A signed-in user whose plan lacks it: the dropdown tag says so, not "Needs sign-in".
    ;({ picker } = await show({ enabled: true, provider: 'groq' }, '', [
      sttRow('Nous Subscription', 'openai', 'needs_auth', { managed_nous_feature: 'stt', auth_detail: 'not_entitled' }),
      sttRow('Groq', 'groq', 'ready')
    ]))
    fireEvent.pointerDown(picker, { button: 0, ctrlKey: false, pointerType: 'mouse' })
    const option = await screen.findByRole('option', { name: /Nous Subscription/ })
    expect(option.textContent).toContain('Not in your plan')
    expect(option.textContent).not.toContain('sign-in')
  })

  it('offers plans, not sign-in, to a signed-in Nous user whose plan lacks it; xAI also takes a key', async () => {
    getHermesConfigRecord.mockResolvedValue({ stt: { enabled: true, provider: 'nous' } })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      stt_auto_provider: null,
      providers: [
        sttRow('Nous Subscription', 'openai', 'needs_auth', {
          managed_nous_feature: 'stt',
          auth_detail: 'not_entitled'
        })
      ]
    })

    const { unmount } = renderVoiceSettings()
    expect(await screen.findByRole('button', { name: 'View plans' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Sign in' })).toBeNull()
    unmount()

    getHermesConfigRecord.mockResolvedValue({ stt: { enabled: true, provider: 'xai' } })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      stt_auto_provider: null,
      providers: [
        sttRow('xAI', 'xai', 'needs_auth', {
          post_setup: 'xai_grok',
          alt_env_vars: [{ key: 'XAI_API_KEY', prompt: 'xAI API key', is_set: false }]
        })
      ]
    })
    renderVoiceSettings()
    expect(await screen.findByText('XAI_API_KEY')).toBeTruthy()
  })
})

async function fieldCombobox(key: string): Promise<HTMLElement> {
  return waitFor(() => {
    const box = screen.queryAllByRole('combobox').find(el => el.closest(`[id="setting-field-${key}"]`))

    if (!box) {
      throw new Error(`no ${key} picker yet`)
    }

    return box
  })
}
