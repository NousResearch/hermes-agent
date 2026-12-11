import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { createRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'

import type { ConfigSettings as ConfigSettingsType } from './config-settings'

// Settings > Voice provider pickers: the TTS options from the backend schema and the STT picker
// built from the backend's Speech-to-Text rows. Kept apart from the autosave suite so their provider
// mocks and Radix patches stay here.

const getHermesConfigRecord = vi.fn()
const getHermesConfigSchema = vi.fn()
const saveHermesConfig = vi.fn()
const getToolsetConfig = vi.fn()
const selectToolsetProvider = vi.fn()

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual<typeof ConfigApi>('@/api/config')),
  profileScopeKey: (scope?: unknown) => (typeof scope === 'string' && scope.trim()) || 'default',
  getHermesConfigRecord: (profile?: string) => getHermesConfigRecord(profile),
  getHermesConfigSchema: () => getHermesConfigSchema(),
  saveHermesConfig: (config: unknown, profile?: string) => saveHermesConfig(config, profile),
  getElevenLabsVoices: () => Promise.resolve({ available: false }),
  getTerminalBackends: () => Promise.resolve({ backends: [] }),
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

vi.mock('@/store/projects', () => ({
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
  getHermesConfigSchema.mockResolvedValue({ fields: {} })
  saveHermesConfig.mockResolvedValue({ ok: true })
  getToolsetConfig.mockRejectedValue(new Error('no toolset config'))
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

function renderVoiceSettings() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <ConfigSettings activeSectionId="voice" importInputRef={createRef<HTMLInputElement>()} />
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
        row('Local Whisper', 'local', 'ready'),
        row('Groq', 'groq', 'needs_keys', [{ key: 'GROQ_API_KEY', prompt: 'Groq API key', is_set: false }]),
        row('Probe ASR (plugin)', 'probe-asr', 'ready')
      ]
    })
    selectToolsetProvider.mockResolvedValue({ ok: true })

    renderVoiceSettings()

    // Unset stt.provider is Local Whisper (autodetect), and the page still draws its picker.
    const picker = await fieldCombobox('stt.provider')
    await waitFor(() => expect(picker.textContent).toContain('Local Whisper'))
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
  it('an edit made while the provider pick is in flight never writes the old provider back', async () => {
    const row = (name: string, sttProvider: string) => ({
      name,
      stt_provider: sttProvider,
      status: 'ready',
      env_vars: [],
      post_setup: null,
      is_active: false,
      tag: ''
    })

    getHermesConfigRecord.mockResolvedValue({ stt: { enabled: true, provider: 'local', language: '' } })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      providers: [row('Local Whisper', 'local'), row('Groq', 'groq')]
    })
    let release: (value: unknown) => void = () => {}
    selectToolsetProvider.mockImplementation(() => new Promise(resolve => (release = resolve)))

    renderVoiceSettings()
    const picker = await fieldCombobox('stt.provider')
    await waitFor(() => expect(picker.textContent).toContain('Local Whisper'))
    fireEvent.pointerDown(picker, { button: 0, ctrlKey: false, pointerType: 'mouse' })
    fireEvent.click(await screen.findByRole('option', { name: /Groq/ }))
    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalled())

    // While the backend write is in flight, edit Spoken Language and let its autosave fire.
    const language = await waitFor(() => {
      const input = screen.queryAllByRole('textbox').find(el => el.closest('[id="setting-field-stt.language"]')) as
        | HTMLInputElement
        | undefined

      if (!input) {
        throw new Error('no language field yet')
      }

      return input
    })

    fireEvent.change(language, { target: { value: 'en' } })
    await new Promise(resolve => setTimeout(resolve, 800))
    release({ ok: true })

    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalled())
    await new Promise(resolve => setTimeout(resolve, 200))
    const saved = saveHermesConfig.mock.calls.map(call => call[0] as { stt?: Record<string, unknown> })
    expect(saved.some(patch => patch.stt?.language === 'en')).toBe(true)
    expect(saved.some(patch => patch.stt && 'provider' in patch.stt)).toBe(false)
    await waitFor(() => expect(picker.textContent).toContain('Groq'))
  }, 20_000)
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

  it('names what autodetect runs for an unset provider and warns only when nothing can run', async () => {
    getHermesConfigRecord.mockResolvedValue({ stt: { enabled: true } })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      stt_auto_provider: 'groq',
      providers: [
        sttRow('Local Whisper', 'local', 'needs_setup', { post_setup: 'faster_whisper' }),
        sttRow('Groq', 'groq', 'ready')
      ]
    })

    const { unmount } = renderVoiceSettings()
    const picker = await fieldCombobox('stt.provider')
    await waitFor(() => expect(picker.textContent).toBe('Automatic: Groq'))
    expect(screen.queryByText(/isn’t ready|can run for this agent/)).toBeNull()
    unmount()

    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      stt_auto_provider: 'none',
      providers: [sttRow('Local Whisper', 'local', 'needs_setup', { post_setup: 'faster_whisper' })]
    })
    renderVoiceSettings()
    const none = await fieldCombobox('stt.provider')
    await waitFor(() => expect(none.textContent).toBe('Automatic: nothing ready'))
    expect(await screen.findByText(/No speech-to-text provider can run for this agent yet/)).toBeTruthy()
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
  it('a provider chosen while an earlier pick is in flight is the one that stays', async () => {
    const row = (name: string, sttProvider: string) => ({
      name,
      stt_provider: sttProvider,
      status: 'ready',
      env_vars: [],
      post_setup: null,
      is_active: false,
      tag: ''
    })

    getHermesConfigRecord.mockResolvedValue({
      stt: { enabled: true, provider: 'local', providers: { mycmd: { type: 'command', command: 'mycmd {input}' } } }
    })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      providers: [row('Local Whisper', 'local'), row('Groq', 'groq')]
    })
    let release: (value: unknown) => void = () => {}
    selectToolsetProvider.mockImplementation(() => new Promise(resolve => (release = resolve)))

    renderVoiceSettings()
    const picker = await fieldCombobox('stt.provider')
    await waitFor(() => expect(picker.textContent).toContain('Local Whisper'))
    fireEvent.pointerDown(picker, { button: 0, ctrlKey: false, pointerType: 'mouse' })
    fireEvent.click(await screen.findByRole('option', { name: /Groq/ }))
    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalled())

    // Change your mind while Groq's write is still running: the config.yaml command provider.
    fireEvent.pointerDown(await fieldCombobox('stt.provider'), { button: 0, ctrlKey: false, pointerType: 'mouse' })
    fireEvent.click(await screen.findByRole('option', { name: /mycmd/i }))
    await new Promise(resolve => setTimeout(resolve, 800))
    release({ ok: true })

    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalled())
    await new Promise(resolve => setTimeout(resolve, 200))
    const saved = saveHermesConfig.mock.calls.map(call => call[0] as { stt?: Record<string, unknown> })
    expect(saved.at(-1)?.stt?.provider).toBe('mycmd')
    await waitFor(async () => expect((await fieldCombobox('stt.provider')).textContent).toMatch(/mycmd/i))
  }, 20_000)
  it('of two picks in flight, the later one stays, even across an edit between them', async () => {
    const row = (name: string, sttProvider: string) => ({
      name,
      stt_provider: sttProvider,
      status: 'ready',
      env_vars: [],
      post_setup: null,
      is_active: false,
      tag: ''
    })

    getHermesConfigRecord.mockResolvedValue({ stt: { enabled: true, provider: 'local', language: '' } })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      providers: [row('Local Whisper', 'local'), row('Groq', 'groq'), row('OpenAI', 'openai')]
    })
    const releases: ((value: unknown) => void)[] = []
    selectToolsetProvider.mockImplementation(() => new Promise(resolve => releases.push(resolve)))

    const pick = async (name: RegExp) => {
      fireEvent.pointerDown(await fieldCombobox('stt.provider'), { button: 0, ctrlKey: false, pointerType: 'mouse' })
      fireEvent.click(await screen.findByRole('option', { name }))
    }

    renderVoiceSettings()
    await waitFor(async () => expect((await fieldCombobox('stt.provider')).textContent).toContain('Local Whisper'))
    await pick(/Groq/)
    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledTimes(1))
    await pick(/OpenAI/)
    releases[0]({ ok: true })
    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledTimes(2))

    // Groq's write has landed, OpenAI's is still running: edit Spoken Language and let it save.
    const language = screen
      .queryAllByRole('textbox')
      .find(el => el.closest('[id="setting-field-stt.language"]')) as HTMLInputElement
    fireEvent.change(language, { target: { value: 'en' } })
    await new Promise(resolve => setTimeout(resolve, 800))
    releases[1]({ ok: true })

    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalled())
    await new Promise(resolve => setTimeout(resolve, 200))
    const saved = saveHermesConfig.mock.calls.map(call => call[0] as { stt?: Record<string, unknown> })
    expect(saved.some(patch => patch.stt?.language === 'en')).toBe(true)
    expect(saved.some(patch => patch.stt && 'provider' in patch.stt)).toBe(false)
    expect(selectToolsetProvider.mock.calls.map(call => call[1])).toEqual(['Groq', 'OpenAI'])
    await waitFor(async () => expect((await fieldCombobox('stt.provider')).textContent).toContain('OpenAI'))
  }, 20_000)
  it('a pick the backend refuses rolls the picker back', async () => {
    getHermesConfigRecord.mockResolvedValue({ stt: { enabled: true, provider: 'local' } })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      providers: [
        { name: 'Local Whisper', stt_provider: 'local', status: 'ready', env_vars: [], post_setup: null },
        { name: 'Groq', stt_provider: 'groq', status: 'ready', env_vars: [], post_setup: null }
      ]
    })
    selectToolsetProvider.mockRejectedValue(new Error('refused'))

    renderVoiceSettings()
    const picker = await fieldCombobox('stt.provider')
    await waitFor(() => expect(picker.textContent).toContain('Local Whisper'))
    fireEvent.pointerDown(picker, { button: 0, ctrlKey: false, pointerType: 'mouse' })
    fireEvent.click(await screen.findByRole('option', { name: /Groq/ }))

    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalled())
    await waitFor(async () => expect((await fieldCombobox('stt.provider')).textContent).toContain('Local Whisper'))
    expect(saveHermesConfig).not.toHaveBeenCalled()
  })
  it('when every pick of a burst is refused, the picker returns to what the backend still runs', async () => {
    getHermesConfigRecord.mockResolvedValue({ stt: { enabled: true, provider: 'local' } })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      providers: [
        { name: 'Local Whisper', stt_provider: 'local', status: 'ready', env_vars: [], post_setup: null },
        { name: 'Groq', stt_provider: 'groq', status: 'ready', env_vars: [], post_setup: null },
        { name: 'OpenAI', stt_provider: 'openai', status: 'ready', env_vars: [], post_setup: null }
      ]
    })
    const refusals: ((err: Error) => void)[] = []
    selectToolsetProvider.mockImplementation(() => new Promise((_resolve, reject) => refusals.push(reject)))

    const pick = async (name: RegExp) => {
      fireEvent.pointerDown(await fieldCombobox('stt.provider'), { button: 0, ctrlKey: false, pointerType: 'mouse' })
      fireEvent.click(await screen.findByRole('option', { name }))
    }

    renderVoiceSettings()
    await waitFor(async () => expect((await fieldCombobox('stt.provider')).textContent).toContain('Local Whisper'))
    await pick(/Groq/)
    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledTimes(1))
    await pick(/OpenAI/)
    refusals[0](new Error('refused'))
    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledTimes(2))
    refusals[1](new Error('refused'))

    await waitFor(async () => expect((await fieldCombobox('stt.provider')).textContent).toContain('Local Whisper'))
    expect(saveHermesConfig).not.toHaveBeenCalled()
  }, 20_000)
  it('a provider set by a page edit while picks are in flight is kept and saved', async () => {
    getHermesConfigRecord.mockResolvedValue({
      stt: { enabled: true, provider: 'local', providers: { mycmd: { type: 'command', command: 'mycmd {input}' } } }
    })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      providers: [
        { name: 'Local Whisper', stt_provider: 'local', status: 'ready', env_vars: [], post_setup: null },
        { name: 'Groq', stt_provider: 'groq', status: 'ready', env_vars: [], post_setup: null },
        { name: 'OpenAI', stt_provider: 'openai', status: 'ready', env_vars: [], post_setup: null }
      ]
    })
    const releases: ((value: unknown) => void)[] = []
    selectToolsetProvider.mockImplementation(() => new Promise(resolve => releases.push(resolve)))

    const pick = async (name: RegExp) => {
      fireEvent.pointerDown(await fieldCombobox('stt.provider'), { button: 0, ctrlKey: false, pointerType: 'mouse' })
      fireEvent.click(await screen.findByRole('option', { name }))
    }

    renderVoiceSettings()
    await waitFor(async () => expect((await fieldCombobox('stt.provider')).textContent).toContain('Local Whisper'))
    await pick(/Groq/)
    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledTimes(1))
    await pick(/OpenAI/)
    releases[0]({ ok: true })
    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledTimes(2))
    // A page edit of the key itself (a config.yaml command provider) lands while OpenAI is pending,
    // and OpenAI resolves before that edit's autosave fires.
    await pick(/mycmd/i)
    releases[1]({ ok: true })

    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalled(), { timeout: 3000 })
    const saved = saveHermesConfig.mock.calls.map(call => call[0] as { stt?: Record<string, unknown> })
    expect(saved.at(-1)?.stt?.provider).toBe('mycmd')
    await waitFor(async () => expect((await fieldCombobox('stt.provider')).textContent).toMatch(/mycmd/i))
  }, 20_000)
  it('settings imported while a pick is in flight keep the provider they set, even an earlier pick', async () => {
    getHermesConfigRecord.mockResolvedValue({ stt: { enabled: true, provider: 'local' } })
    getToolsetConfig.mockResolvedValue({
      name: 'stt',
      has_category: true,
      providers: [
        { name: 'Local Whisper', stt_provider: 'local', status: 'ready', env_vars: [], post_setup: null },
        { name: 'Groq', stt_provider: 'groq', status: 'ready', env_vars: [], post_setup: null },
        { name: 'OpenAI', stt_provider: 'openai', status: 'ready', env_vars: [], post_setup: null }
      ]
    })
    const releases: ((value: unknown) => void)[] = []
    selectToolsetProvider.mockImplementation(() => new Promise(resolve => releases.push(resolve)))

    const pick = async (name: RegExp) => {
      fireEvent.pointerDown(await fieldCombobox('stt.provider'), { button: 0, ctrlKey: false, pointerType: 'mouse' })
      fireEvent.click(await screen.findByRole('option', { name }))
    }

    const { container } = renderVoiceSettings()
    await waitFor(async () => expect((await fieldCombobox('stt.provider')).textContent).toContain('Local Whisper'))
    await pick(/Groq/)
    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledTimes(1))
    await pick(/OpenAI/)
    releases[0]({ ok: true })
    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledTimes(2))

    // Import settings that choose Groq while OpenAI is pending; OpenAI lands before the autosave.
    const file = new File([JSON.stringify({ stt: { enabled: true, provider: 'groq' } })], 'settings.json', {
      type: 'application/json'
    })
    fireEvent.change(container.querySelector('input[type="file"]') as HTMLInputElement, { target: { files: [file] } })
    await waitFor(async () => expect((await fieldCombobox('stt.provider')).textContent).toContain('Groq'))
    releases[1]({ ok: true })

    await waitFor(() => expect(saveHermesConfig).toHaveBeenCalled(), { timeout: 3000 })
    const saved = saveHermesConfig.mock.calls.map(call => call[0] as { stt?: Record<string, unknown> })
    expect(saved.at(-1)?.stt?.provider).toBe('groq')
    expect((await fieldCombobox('stt.provider')).textContent).toContain('Groq')
  }, 20_000)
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
