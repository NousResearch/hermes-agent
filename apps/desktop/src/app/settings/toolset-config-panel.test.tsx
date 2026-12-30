import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render as rtlRender, screen, waitFor, within } from '@testing-library/react'
import type { ReactElement } from 'react'
import { MemoryRouter } from 'react-router'
import type * as ReactRouterDom from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ToolsetConfig, WebCapability } from '@/types/hermes'

import { SettingsOwnerContext } from './profile-scope'
// Collect the component graph before the behavioral test deadline starts.
import { ToolsetConfigPanel } from './toolset-config-panel'

// EnvVarField navigates to Settings → Keys via useNavigate, so every render
// needs a router context. The navigate spy asserts the deep-link target.
const navigateSpy = vi.fn()

vi.mock('react-router', async importOriginal => ({
  ...(await importOriginal<typeof ReactRouterDom>()),
  useNavigate: () => navigateSpy
}))

// The inline VoiceProviderFields reads the shared config record through React
// Query, so the panel needs a QueryClientProvider (fresh per render — cached
// config from one test must not leak into the next).
const render = (ui: ReactElement) =>
  rtlRender(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        {ui}
      </QueryClientProvider>
    </MemoryRouter>
  )

const getToolsetConfig = vi.fn()
const getToolsetModels = vi.fn()
const selectToolsetModel = vi.fn()
const selectToolsetProvider = vi.fn()
const setEnvVar = vi.fn()
const deleteEnvVar = vi.fn()
const revealEnvVar = vi.fn()
const runToolsetPostSetup = vi.fn()
const getActionStatus = vi.fn()
const startOAuthLogin = vi.fn()
const pollOAuthSession = vi.fn()
const cancelOAuthSession = vi.fn(async (_sessionId: string, _profile?: unknown) => ({ ok: true }))
const getHermesConfigRecord = vi.fn()
const getHermesConfigSchema = vi.fn()
const saveHermesConfig = vi.fn()
const saveHermesConfigRecord = vi.fn()
const getElevenLabsVoices = vi.fn()

vi.mock('@/hermes', () => ({
  // useHermesConfigRecord (via VoiceProviderFields) reads these from the barrel.
  peekConfigReadOrigin: () => undefined,
  retainConfigReadOrigin: (next: unknown) => next,
  getToolsetConfig: (name: string) => getToolsetConfig(name),
  getToolsetModels: (name: string, provider?: string) => getToolsetModels(name, provider),
  selectToolsetModel: (name: string, model: string, provider?: string) => selectToolsetModel(name, model, provider),
  selectToolsetProvider: (name: string, provider: string, capability?: string) =>
    capability === undefined
      ? selectToolsetProvider(name, provider)
      : selectToolsetProvider(name, provider, capability),
  setEnvVar: (key: string, value: string) => setEnvVar(key, value),
  deleteEnvVar: (key: string) => deleteEnvVar(key),
  revealEnvVar: (key: string) => revealEnvVar(key),
  runToolsetPostSetup: (name: string, key: string) => runToolsetPostSetup(name, key),
  getActionStatus: (name: string, lines?: number) => getActionStatus(name, lines),
  startOAuthLogin: (providerId: string, profile?: unknown) =>
    profile === undefined ? startOAuthLogin(providerId) : startOAuthLogin(providerId, profile),
  pollOAuthSession: (providerId: string, sessionId: string, profile?: unknown) =>
    profile === undefined ? pollOAuthSession(providerId, sessionId) : pollOAuthSession(providerId, sessionId, profile),
  cancelOAuthSession: (sessionId: string, profile?: unknown) =>
    profile === undefined ? cancelOAuthSession(sessionId) : cancelOAuthSession(sessionId, profile),
  getHermesConfigRecord: () => getHermesConfigRecord(),
  getHermesConfigSchema: () => getHermesConfigSchema(),
  saveHermesConfig: (config: unknown) => saveHermesConfig(config),
  saveHermesConfigRecord: (config: unknown, profile?: unknown) => saveHermesConfigRecord(config, profile),
  getElevenLabsVoices: () => getElevenLabsVoices(),
  // use-config-record keys its query cache by scope via profileScopeKey; a
  // scoped panel reaches it, so the full-replacement mock must provide it.
  profileScopeKey: (scope?: { profile?: string; connectionId?: string } | string) =>
    typeof scope === 'object' && scope
      ? `${scope.connectionId ?? ''}::${scope.profile ?? 'default'}`
      : (scope ?? 'default'),
  // @/store/profile (pulled in transitively via use-config-record's
  // normalizeProfileKey import) calls this at module-init; the full-replacement
  // mock must provide it or the module graph throws on load.
  setApiRequestProfile: () => undefined,
  getApiRequestProfile: () => null
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn(),
  notifyError: vi.fn()
}))

// Clearing a key asks through the shared confirm dialog; no dialog host is
// mounted in these render tests, so answer yes inline.
vi.mock('@/store/confirm', () => ({ confirm: vi.fn(async () => true) }))

vi.mock('@/store/activity', () => ({
  upsertDesktopActionTask: vi.fn()
}))

function config(overrides: Partial<ToolsetConfig> = {}): ToolsetConfig {
  return {
    name: 'tts',
    has_category: true,
    active_provider: null,
    providers: [
      {
        name: 'Microsoft Edge TTS',
        badge: 'free',
        tag: 'No API key needed',
        env_vars: [],
        post_setup: null,
        requires_nous_auth: false,
        is_active: false
      },
      {
        name: 'ElevenLabs',
        badge: 'paid',
        tag: 'Most natural voices',
        env_vars: [
          { key: 'ELEVENLABS_API_KEY', prompt: 'ElevenLabs API key', url: 'https://x', default: null, is_set: false }
        ],
        post_setup: null,
        requires_nous_auth: false,
        is_active: false
      }
    ],
    ...overrides
  }
}

beforeEach(() => {
  // Radix menus/selects call these on open; jsdom implements neither, so the
  // dropdown never opens without the stubs (mirrors model-settings.test.tsx).
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
  // cmdk (used by the free-input voice/model combobox) needs ResizeObserver,
  // which jsdom doesn't ship (mirrors searchable-select.test.tsx).
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
  )

  getToolsetConfig.mockResolvedValue(config())
  getToolsetModels.mockResolvedValue({
    name: 'tts',
    has_models: false,
    models: [],
    current: null,
    default: null
  })
  selectToolsetModel.mockResolvedValue({ ok: true, name: 'image_gen', model: 'z-image-turbo' })
  selectToolsetProvider.mockResolvedValue({ ok: true, name: 'tts', provider: 'ElevenLabs' })
  setEnvVar.mockResolvedValue({ ok: true })
  deleteEnvVar.mockResolvedValue({ ok: true })
  getHermesConfigRecord.mockResolvedValue({
    tts: {
      provider: 'edge',
      edge: { voice: 'en-US-AriaNeural' },
      openai: { model: 'gpt-4o-mini-tts', voice: 'alloy' },
      elevenlabs: { voice_id: 'pNInz6obpgDQGcFmaJgB', model_id: 'eleven_multilingual_v2' }
    }
  })
  getHermesConfigSchema.mockResolvedValue({ fields: {}, category_order: [] })
  saveHermesConfig.mockResolvedValue({ ok: true })
  saveHermesConfigRecord.mockResolvedValue({ ok: true })
  getElevenLabsVoices.mockResolvedValue({ available: false, voices: [] })
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('ToolsetConfigPanel', () => {
  it('renders inline voice/model fields for a TTS provider row carrying tts_provider', async () => {
    // The Capabilities gap: provider rows only showed API keys — voice/model
    // settings lived exclusively in Settings → Voice. Rows now carry the
    // backend's tts_provider key and the panel renders the same config
    // fields inline (here: OpenAI TTS Model + OpenAI Voice).
    getToolsetConfig.mockResolvedValue(
      config({
        active_provider: 'OpenAI TTS',
        providers: [
          {
            name: 'OpenAI TTS',
            badge: 'paid',
            tag: 'High quality voices',
            env_vars: [
              { key: 'VOICE_TOOLS_OPENAI_KEY', prompt: 'OpenAI API key', url: 'https://x', default: null, is_set: true }
            ],
            post_setup: null,
            requires_nous_auth: false,
            is_active: true,
            tts_provider: 'openai'
          }
        ]
      })
    )

    render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

    expect(await screen.findByText('OpenAI TTS Model')).toBeTruthy()
    expect(screen.getByText('OpenAI Voice')).toBeTruthy()
    // Voice/model names are free-input comboboxes seeded with the current
    // config value — a custom voice ID must be typeable, not gated by a
    // closed Select.
    const voiceInput = screen.getByDisplayValue('alloy')
    fireEvent.change(voiceInput, { target: { value: 'marin' } })
    await waitFor(() => expect(saveHermesConfigRecord).toHaveBeenCalled(), { timeout: 3000 })

    const saved = saveHermesConfigRecord.mock.calls.at(-1)?.[0] as Record<
      string,
      Record<string, Record<string, string>>
    >

    expect(saved.tts.openai.voice).toBe('marin')
    // Unscoped panel (no Capabilities override) → profile rides as undefined,
    // preserving the active-profile default. A scoped panel forwards its scope.
    expect(saveHermesConfigRecord.mock.calls.at(-1)?.[1]).toBeUndefined()
  })

  it('autosaves the inline voice fields into the profile the panel is scoped to', async () => {
    // The bug: a scoped Capabilities panel (scope selector → profile B) rendered
    // these fields unscoped, so editing B's voice PUT the ACTIVE profile's config.
    getToolsetConfig.mockResolvedValue(
      config({
        active_provider: 'OpenAI TTS',
        providers: [
          {
            name: 'OpenAI TTS',
            badge: 'paid',
            tag: 'High quality voices',
            env_vars: [],
            post_setup: null,
            requires_nous_auth: false,
            is_active: true,
            tts_provider: 'openai'
          }
        ]
      })
    )

    const scope = { profile: 'scout', connectionId: 'gw-2' }
    render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} profile={scope} toolset="tts" />)

    fireEvent.change(await screen.findByDisplayValue('alloy'), { target: { value: 'marin' } })
    await waitFor(() => expect(saveHermesConfigRecord).toHaveBeenCalled(), { timeout: 3000 })

    const [saved, forwarded] = saveHermesConfigRecord.mock.calls.at(-1) as [
      Record<string, Record<string, Record<string, string>>>,
      unknown
    ]

    expect(saved.tts.openai.voice).toBe('marin')
    expect(forwarded).toEqual(scope)
  })

  it('expands a provider on row click and activates it via the explicit button', async () => {
    render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

    // Row click only expands — browsing details must not rewrite config.
    const elevenlabs = await screen.findByRole('button', { name: /ElevenLabs/ })
    fireEvent.click(elevenlabs)
    expect(selectToolsetProvider).not.toHaveBeenCalled()

    // The explicit activation button is what persists the backend choice.
    fireEvent.click(await screen.findByRole('button', { name: /Use this backend/ }))

    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledWith('tts', 'ElevenLabs'))
  })

  it('serializes provider selection while a previous choice is pending', async () => {
    let resolveSelection: (value: { name: string; ok: boolean; provider: string }) => void = () => undefined
    selectToolsetProvider.mockImplementationOnce(
      () =>
        new Promise(resolve => {
          resolveSelection = resolve
        })
    )

    render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

    // Edge auto-expands (first configured provider); activate it explicitly.
    await screen.findByRole('button', { name: /Microsoft Edge TTS/ })
    const useBackend = await screen.findByRole('button', { name: /Use this backend/ })
    fireEvent.click(useBackend)

    await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledWith('tts', 'Microsoft Edge TTS'))
    // While the first selection is pending, the activation CTA is disabled —
    // a second click must not fire another PUT.
    expect(useBackend.hasAttribute('disabled')).toBe(true)
    fireEvent.click(useBackend)
    expect(selectToolsetProvider).toHaveBeenCalledTimes(1)

    resolveSelection({ name: 'tts', ok: true, provider: 'Microsoft Edge TTS' })
    // Edge is now the active backend — its expanded panel shows the active
    // hint instead of the activation button.
    await waitFor(() => expect(screen.getByText('This is your active backend')).toBeTruthy())
  })

  it('shows a backend model catalog for image_gen and persists a pick', async () => {
    getToolsetConfig.mockResolvedValue(
      config({
        name: 'image_gen',
        active_provider: 'FAL.ai',
        providers: [
          {
            name: 'FAL.ai',
            badge: 'paid',
            tag: 'Multi-model image generation',
            env_vars: [],
            post_setup: null,
            requires_nous_auth: false,
            is_active: true
          }
        ]
      })
    )
    getToolsetModels.mockResolvedValue({
      name: 'image_gen',
      has_models: true,
      provider: 'FAL.ai',
      plugin: 'fal',
      models: [
        { id: 'z-image-turbo', display: 'Z-Image Turbo', speed: 'fast', strengths: 'cheap drafts', price: '$0.005' },
        { id: 'flux-2-pro', display: 'FLUX 2 Pro', speed: 'slow', strengths: 'quality', price: '$0.05' }
      ],
      current: 'z-image-turbo',
      default: 'z-image-turbo'
    })

    render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="image_gen" />)

    // Both catalog rows render with their picker metadata.
    expect(await screen.findByText('Z-Image Turbo')).toBeTruthy()
    expect(screen.getByText('FLUX 2 Pro')).toBeTruthy()
    expect(getToolsetModels).toHaveBeenCalledWith('image_gen', 'FAL.ai')

    // Picking a different model persists via the model endpoint.
    fireEvent.click(screen.getByRole('button', { name: /FLUX 2 Pro/ }))
    await waitFor(() => expect(selectToolsetModel).toHaveBeenCalledWith('image_gen', 'flux-2-pro', 'FAL.ai'))
  })

  it('shows default instead of In use on inactive backend models and refreshes a non-default model when activated', async () => {
    let activeProvider = 'Nous Subscription'
    getToolsetConfig.mockImplementation(async () =>
      config({
        active_provider: activeProvider,
        providers: [
          {
            name: 'Nous Subscription',
            badge: 'included',
            tag: 'Managed image generation',
            env_vars: [],
            post_setup: null,
            requires_nous_auth: false,
            is_active: activeProvider === 'Nous Subscription'
          },
          {
            name: 'OpenRouter',
            badge: 'paid',
            tag: 'OpenRouter image catalog',
            env_vars: [],
            post_setup: null,
            requires_nous_auth: false,
            is_active: activeProvider === 'OpenRouter'
          },
          {
            name: 'Legacy Backend',
            badge: 'paid',
            tag: 'Older backend returning current while inactive',
            env_vars: [],
            post_setup: null,
            requires_nous_auth: false,
            is_active: activeProvider === 'Legacy Backend'
          }
        ]
      })
    )
    selectToolsetProvider.mockImplementation(async (_toolset: string, provider: string) => {
      activeProvider = provider
      return { ok: true }
    })
    getToolsetModels.mockImplementation(async (_toolset: string, provider?: string) => {
      if (provider === 'OpenRouter') {
        return {
          name: 'image_gen',
          has_models: true,
          provider: 'OpenRouter',
          plugin: 'openrouter',
          models: [
            { id: 'openai/gpt-5.4-image-2', display: 'OpenAI: GPT-5.4 Image 2', speed: '', strengths: '', price: '' },
            { id: 'google/gemini-3-pro-image', display: 'Google: Gemini 3 Pro Image', speed: '', strengths: '', price: '' }
          ],
          // Inactive returns null; once active, backend returns a non-default configured model so the refetch is proven.
          current: activeProvider === 'OpenRouter' ? 'google/gemini-3-pro-image' : null,
          default: 'openai/gpt-5.4-image-2'
        }
      }

      if (provider === 'Legacy Backend') {
        return {
          name: 'image_gen',
          has_models: true,
          provider: 'Legacy Backend',
          plugin: 'legacy',
          models: [{ id: 'legacy-default', display: 'Legacy Default Model', speed: '', strengths: '', price: '' }],
          // Even if an older backend sends a non-null current while inactive, UI must not show "In use".
          current: 'legacy-default',
          default: 'legacy-default'
        }
      }

      return {
        name: 'image_gen',
        has_models: true,
        provider: 'Nous Subscription',
        plugin: 'nous',
        models: [{ id: 'gpt-image-2.6-starburst', display: 'GPT Image 2.6 Starburst', speed: '', strengths: '', price: '' }],
        current: 'gpt-image-2.6-starburst',
        default: 'gpt-image-2.6-starburst'
      }
    })

    render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="image_gen" />)

    // Active backend shows "In use".
    expect(await screen.findByText('GPT Image 2.6 Starburst')).toBeTruthy()
    expect(screen.getByText('In use')).toBeTruthy()

    // Older backend sending non-null current while inactive still renders "default", never "In use".
    fireEvent.click(screen.getByRole('button', { name: /Legacy Backend/ }))
    const legacyRow = await screen.findByRole('button', { name: /Legacy Default Model/ })
    expect(legacyRow.getAttribute('aria-pressed')).toBe('false')
    expect(screen.queryByText('In use')).toBeNull()
    expect(screen.getByText('default')).toBeTruthy()

    // Inactive OpenRouter returns current: null -> shows "default", never "In use".
    fireEvent.click(screen.getByRole('button', { name: /OpenRouter/ }))
    const defaultRow = await screen.findByRole('button', { name: /OpenAI: GPT-5\.4 Image 2/ })
    expect(defaultRow.getAttribute('aria-pressed')).toBe('false')
    expect(screen.queryByText('In use')).toBeNull()
    expect(screen.getByText('default')).toBeTruthy()

    // Activating OpenRouter re-fetches /models and selects the non-default model returned after activation.
    fireEvent.click(screen.getByRole('button', { name: /Use this backend/ }))
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /Google: Gemini 3 Pro Image/ }).getAttribute('aria-pressed')).toBe('true')
    )
    expect(screen.getByRole('button', { name: /OpenAI: GPT-5\.4 Image 2/ }).getAttribute('aria-pressed')).toBe('false')
    expect(screen.getByText('In use')).toBeTruthy()
    expect(screen.getByText('default')).toBeTruthy()
  })

  it('saves an API key for a provider env var', async () => {
    render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

    // Select the keyed provider so its env vars render.
    const elevenlabs = await screen.findByRole('button', { name: /ElevenLabs/ })
    fireEvent.click(elevenlabs)

    // Open the credential actions menu (Radix opens on pointerdown), then "Set".
    const trigger = await screen.findByRole('button', { name: /^Actions$/ })
    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Set' }))

    const input = await screen.findByPlaceholderText('ElevenLabs API key')
    fireEvent.change(input, { target: { value: 'sk-test-123' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(setEnvVar).toHaveBeenCalledWith('ELEVENLABS_API_KEY', 'sk-test-123'))
  })

  it('expands the active provider on load, not just the first configured one', async () => {
    // ElevenLabs is the active provider per config, even though the keyless
    // Edge TTS provider sorts first and is also "configured". The panel must
    // honor is_active and expand ElevenLabs (so its API-key field renders)
    // rather than defaulting to the first keyless provider. Regression test
    // for the GUI showing the wrong provider selected after relaunch.
    getToolsetConfig.mockResolvedValue(
      config({
        active_provider: 'ElevenLabs',
        providers: [
          {
            name: 'Microsoft Edge TTS',
            badge: 'free',
            tag: 'No API key needed',
            env_vars: [],
            post_setup: null,
            requires_nous_auth: false,
            is_active: false
          },
          {
            name: 'ElevenLabs',
            badge: 'paid',
            tag: 'Most natural voices',
            env_vars: [
              {
                key: 'ELEVENLABS_API_KEY',
                prompt: 'ElevenLabs API key',
                url: 'https://x',
                default: null,
                is_set: true
              }
            ],
            post_setup: null,
            requires_nous_auth: false,
            is_active: true
          }
        ]
      })
    )

    render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

    // The active provider's env-var field only renders when it's the expanded
    // one — so finding it proves ElevenLabs (not Edge TTS) was auto-expanded.
    expect(await screen.findByText('ELEVENLABS_API_KEY')).toBeTruthy()
    // No provider selection was triggered — this is purely reflecting state.
    expect(selectToolsetProvider).not.toHaveBeenCalled()
  })

  it('runs a provider post-setup install hook and tails its log', async () => {
    // A browser-style toolset whose active provider declares a post_setup hook.
    getToolsetConfig.mockResolvedValue(
      config({
        name: 'browser',
        active_provider: 'Lightpanda',
        providers: [
          {
            name: 'Lightpanda',
            badge: 'local',
            tag: 'Zig headless browser spawned by Hermes, text-only (no screenshots)',
            env_vars: [],
            post_setup: 'lightpanda',
            requires_nous_auth: false,
            is_active: true
          }
        ]
      })
    )
    runToolsetPostSetup.mockResolvedValue({ ok: true, pid: 4321, name: 'tools-post-setup', key: 'lightpanda' })
    // First poll: still running; second poll: finished cleanly.
    getActionStatus
      .mockResolvedValueOnce({
        exit_code: null,
        lines: ['Installing Lightpanda...'],
        name: 'tools-post-setup',
        pid: 4321,
        running: true
      })
      .mockResolvedValue({
        exit_code: 0,
        lines: ['Installing Lightpanda...', "Post-setup 'lightpanda' complete"],
        name: 'tools-post-setup',
        pid: 4321,
        running: false
      })

    render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="browser" />)

    fireEvent.click(await screen.findByRole('button', { name: /Run setup/ }))

    await waitFor(() => expect(runToolsetPostSetup).toHaveBeenCalledWith('browser', 'lightpanda'))
    // The install log is tailed inline. The first poll fires after a 1200ms
    // delay (mirrors command-center's poll cadence), so allow >1200ms here.
    await waitFor(() => expect(getActionStatus).toHaveBeenCalledWith('tools-post-setup', 300), {
      timeout: 4000
    })
  })

  it('surfaces a non-zero exit code from the setup process', async () => {
    getToolsetConfig.mockResolvedValue(
      config({
        name: 'browser',
        active_provider: 'Lightpanda',
        providers: [
          {
            name: 'Lightpanda',
            badge: 'local',
            tag: 'Zig headless browser spawned by Hermes, text-only (no screenshots)',
            env_vars: [],
            post_setup: 'lightpanda',
            requires_nous_auth: false,
            is_active: true
          }
        ]
      })
    )
    runToolsetPostSetup.mockResolvedValue({ ok: true, pid: 4321, name: 'tools-post-setup', key: 'lightpanda' })
    // Action finished but failed (non-zero exit).
    getActionStatus.mockResolvedValue({
      exit_code: 1,
      lines: ['Installing...', 'npm ERR! install failed'],
      name: 'tools-post-setup',
      pid: 4321,
      running: false
    })

    render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="browser" />)

    fireEvent.click(await screen.findByRole('button', { name: /Run setup/ }))

    // The failing install log is still tailed and shown; exit_code:1 routes to
    // the error notify branch (asserted via the poll completing on a non-zero
    // status without throwing).
    await waitFor(() => expect(getActionStatus).toHaveBeenCalledWith('tools-post-setup', 300), {
      timeout: 4000
    })
    await waitFor(() => expect(screen.getByText(/npm ERR! install failed/)).toBeTruthy(), {
      timeout: 4000
    })
  })

  describe('readiness pills', () => {
    it('renders the server status instead of assuming keyless rows are Ready', async () => {
      // The false-Ready bug: a logged-out Nous Subscription row and a
      // never-installed local TTS both have zero env vars — the old client
      // heuristic pilled every such row "Ready". The server now sends an
      // honest per-provider status; the pill must follow it.
      getToolsetConfig.mockResolvedValue(
        config({
          providers: [
            {
              name: 'Microsoft Edge TTS',
              badge: 'free',
              tag: 'No API key needed',
              env_vars: [],
              post_setup: null,
              requires_nous_auth: false,
              is_active: true,
              status: 'ready'
            },
            {
              name: 'Nous Subscription',
              badge: 'subscription',
              tag: 'Managed OpenAI TTS',
              env_vars: [],
              post_setup: null,
              requires_nous_auth: true,
              is_active: false,
              status: 'needs_auth'
            },
            {
              name: 'KittenTTS',
              badge: 'local · free',
              tag: 'Lightweight local ONNX TTS',
              env_vars: [],
              post_setup: 'kittentts',
              requires_nous_auth: false,
              is_active: false,
              status: 'needs_setup'
            }
          ]
        })
      )

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

      await screen.findByText('Microsoft Edge TTS')
      // Edge is the active backend — its row pill reads Active (which
      // subsumes Ready); the other rows keep their warn pills.
      expect(screen.getAllByText('Active')).toHaveLength(1)
      expect(screen.queryByText('Ready')).toBeNull()
      expect(screen.getByText('Needs sign-in')).toBeTruthy()
      expect(screen.getByText('Setup required')).toBeTruthy()
    })

    it('falls back to the env-var heuristic when the backend sends no status', async () => {
      // Older backend (no `status` field): keyless rows keep the legacy
      // Ready pill, keyed-and-unset rows keep no pill. Narrow compat path —
      // desktop and backend update on separate clocks.
      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

      await screen.findByText('Microsoft Edge TTS')
      // Default config(): keyless Edge TTS (ready) + unset ElevenLabs (not).
      expect(screen.getAllByText('Ready')).toHaveLength(1)
      expect(screen.queryByText('Needs sign-in')).toBeNull()
      expect(screen.queryByText('Setup required')).toBeNull()
    })

    it('flips a needs_keys provider to Ready locally after its key is saved', async () => {
      getToolsetConfig.mockResolvedValue(
        config({
          active_provider: null,
          providers: [
            {
              name: 'ElevenLabs',
              badge: 'paid',
              tag: 'Most natural voices',
              env_vars: [
                {
                  key: 'ELEVENLABS_API_KEY',
                  prompt: 'ElevenLabs API key',
                  url: 'https://x',
                  default: null,
                  is_set: false
                }
              ],
              post_setup: null,
              requires_nous_auth: false,
              is_active: false,
              status: 'needs_keys'
            }
          ]
        })
      )

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

      expect(await screen.findByText('ELEVENLABS_API_KEY')).toBeTruthy()
      expect(screen.queryByText('Ready')).toBeNull()

      // Save a key: the pill must go Ready from the local envState patch even
      // though the (now stale) server status still says needs_keys.
      const trigger = await screen.findByRole('button', { name: /^Actions$/ })
      fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' })
      fireEvent.click(await screen.findByRole('menuitem', { name: 'Set' }))
      fireEvent.change(await screen.findByPlaceholderText('ElevenLabs API key'), { target: { value: 'sk-live' } })
      fireEvent.click(screen.getByRole('button', { name: 'Save' }))

      await waitFor(() => expect(screen.getByText('Ready')).toBeTruthy())
    })

    it('keeps the server Ready when only an alias credential satisfies the row', async () => {
      // The runtime accepts OPENAI_API_KEY for the voice row's display key
      // VOICE_TOOLS_OPENAI_KEY. The backend therefore reports `ready` while
      // envState has no primary key set; the panel must not replace that with
      // needs_keys from a strict env_vars.every() check.
      getToolsetConfig.mockResolvedValue(
        config({
          active_provider: null,
          providers: [
            {
              name: 'OpenAI',
              badge: 'paid',
              tag: 'Most natural voices',
              env_vars: [
                {
                  key: 'VOICE_TOOLS_OPENAI_KEY',
                  prompt: 'Voice tools OpenAI key',
                  url: 'https://x',
                  default: null,
                  is_set: false
                }
              ],
              post_setup: null,
              requires_nous_auth: false,
              is_active: false,
              status: 'ready'
            }
          ]
        })
      )

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

      expect(await screen.findByText('VOICE_TOOLS_OPENAI_KEY')).toBeTruthy()
      expect(screen.getByText('Ready')).toBeTruthy()
    })

    it('drops a server-ready provider to Needs keys when its key is cleared', async () => {
      // The flip side of trusting the server: a user clearing the key in this
      // panel must update the pill immediately, without waiting for a refetch.
      getToolsetConfig.mockResolvedValue(
        config({
          active_provider: null,
          providers: [
            {
              name: 'ElevenLabs',
              badge: 'paid',
              tag: 'Most natural voices',
              env_vars: [
                {
                  key: 'ELEVENLABS_API_KEY',
                  prompt: 'ElevenLabs API key',
                  url: 'https://x',
                  default: null,
                  is_set: true
                }
              ],
              post_setup: null,
              requires_nous_auth: false,
              is_active: false,
              status: 'ready'
            }
          ]
        })
      )

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

      expect(await screen.findByText('Ready')).toBeTruthy()

      const trigger = await screen.findByRole('button', { name: /^Actions$/ })
      fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' })
      fireEvent.click(await screen.findByRole('menuitem', { name: 'Clear' }))

      await waitFor(() => expect(screen.queryByText('Ready')).toBeNull())
    })
  })

  describe('post-setup installed state', () => {
    it('renders Installed + Re-run setup instead of the primary CTA when the server says ready', async () => {
      // Regression (Windows 11 Capabilities journey): "Run setup" rendered
      // unconditionally, so an already-installed backend still showed the
      // primary install CTA and clicking it re-ran the whole install.
      // status === 'ready' must flip to a resting Installed state.
      getToolsetConfig.mockResolvedValue(
        config({
          name: 'browser',
          active_provider: 'Lightpanda',
          providers: [
            {
              name: 'Lightpanda',
              badge: 'free',
              tag: 'Zig headless browser spawned by Hermes, text-only (no screenshots)',
              env_vars: [],
              post_setup: 'lightpanda',
              requires_nous_auth: false,
              is_active: true,
              status: 'ready'
            }
          ]
        })
      )

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="browser" />)

      await screen.findByText('Lightpanda')
      expect(await screen.findByText('Installed')).toBeTruthy()
      expect(await screen.findByRole('button', { name: /Re-run setup/ })).toBeTruthy()
      expect(screen.queryByRole('button', { name: /^Run setup$/ })).toBeNull()
    })

    it('still runs the hook from the Re-run setup affordance', async () => {
      getToolsetConfig.mockResolvedValue(
        config({
          name: 'browser',
          active_provider: 'Lightpanda',
          providers: [
            {
              name: 'Lightpanda',
              badge: 'free',
              tag: 'Zig headless browser spawned by Hermes, text-only (no screenshots)',
              env_vars: [],
              post_setup: 'lightpanda',
              requires_nous_auth: false,
              is_active: true,
              status: 'ready'
            }
          ]
        })
      )
      runToolsetPostSetup.mockResolvedValue({ ok: true, pid: 4321, name: 'tools-post-setup', key: 'lightpanda' })
      getActionStatus.mockResolvedValue({
        exit_code: 0,
        lines: ['lightpanda already installed, nothing to do'],
        name: 'tools-post-setup',
        pid: 4321,
        running: false
      })

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="browser" />)

      fireEvent.click(await screen.findByRole('button', { name: /Re-run setup/ }))

      await waitFor(() => expect(runToolsetPostSetup).toHaveBeenCalledWith('browser', 'lightpanda'))
    })
  })

  describe('managed Nous provider activation', () => {
    const nousBrowserConfig = () =>
      config({
        name: 'browser',
        active_provider: null,
        providers: [
          {
            name: 'Nous Subscription (Browser Use cloud)',
            badge: 'subscription',
            tag: 'Managed Browser Use billed to your subscription',
            env_vars: [],
            post_setup: null,
            requires_nous_auth: true,
            is_active: false,
            status: 'needs_auth'
          }
        ]
      })

    it('surfaces a sign-in notice when the PUT reports needs_nous_auth', async () => {
      // Regression (Windows 11 Capabilities journey): the GUI wrote
      // browser.cloud_provider but skipped the Portal entitlement handshake,
      // so the managed row silently never activated. The endpoint now
      // reports needs_nous_auth and the panel must surface a sign-in action
      // instead of the misleading "provider selected" success toast.
      const { notify } = await import('@/store/notifications')

      getToolsetConfig.mockResolvedValue(nousBrowserConfig())
      selectToolsetProvider.mockResolvedValue({
        ok: true,
        name: 'browser',
        provider: 'Nous Subscription (Browser Use cloud)',
        needs_nous_auth: true,
        feature: 'browser'
      })

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="browser" />)

      // The single Nous row auto-expands; activate via the explicit button.
      await screen.findByRole('button', { name: /Nous Subscription/ })
      fireEvent.click(await screen.findByRole('button', { name: /Use this backend/ }))

      await waitFor(() =>
        expect(selectToolsetProvider).toHaveBeenCalledWith('browser', 'Nous Subscription (Browser Use cloud)')
      )
      await waitFor(() =>
        expect(notify).toHaveBeenCalledWith(
          expect.objectContaining({
            kind: 'warning',
            action: expect.objectContaining({ label: expect.any(String) })
          })
        )
      )
      // No success toast — the row is not active yet.
      expect(notify).not.toHaveBeenCalledWith(expect.objectContaining({ kind: 'success' }))
    })

    it('drives the existing Nous OAuth device-code flow from the sign-in action and refetches', async () => {
      const { notify } = await import('@/store/notifications')

      getToolsetConfig.mockResolvedValue(nousBrowserConfig())
      selectToolsetProvider.mockResolvedValue({
        ok: true,
        name: 'browser',
        provider: 'Nous Subscription (Browser Use cloud)',
        needs_nous_auth: true,
        feature: 'browser'
      })
      startOAuthLogin.mockResolvedValue({
        flow: 'device_code',
        session_id: 'sess-1',
        user_code: 'NOUS-1234',
        verification_url: 'https://portal.nousresearch.com/device?user_code=NOUS-1234',
        poll_interval: 5,
        expires_in: 600
      })
      pollOAuthSession.mockResolvedValue({ session_id: 'sess-1', status: 'approved' })
      const openSpy = vi.spyOn(window, 'open').mockReturnValue(null)

      try {
        render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="browser" />)

        await screen.findByRole('button', { name: /Nous Subscription/ })
        fireEvent.click(await screen.findByRole('button', { name: /Use this backend/ }))

        // Grab the sign-in action off the warning notification and invoke it —
        // this is the affordance the toast renders as a button.
        await waitFor(() => expect(notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'warning' })))

        const warning = vi
          .mocked(notify)
          .mock.calls.map(call => call[0])
          .find(input => input.kind === 'warning')

        expect(warning?.action).toBeTruthy()
        getToolsetConfig.mockClear()
        warning!.action!.onClick()

        await waitFor(() => expect(startOAuthLogin).toHaveBeenCalledWith('nous'))
        expect(openSpy).toHaveBeenCalledWith(
          'https://portal.nousresearch.com/device?user_code=NOUS-1234',
          '_blank',
          'noopener,noreferrer'
        )
        // Approved poll → the panel refetches the config so status flips.
        await waitFor(() => expect(pollOAuthSession).toHaveBeenCalledWith('nous', 'sess-1'), { timeout: 8000 })
        await waitFor(() => expect(getToolsetConfig).toHaveBeenCalled(), { timeout: 8000 })
      } finally {
        openSpy.mockRestore()
      }
    }, 20000)

    it('shows the plain success toast when the managed row is already entitled', async () => {
      const { notify } = await import('@/store/notifications')

      getToolsetConfig.mockResolvedValue(nousBrowserConfig())
      selectToolsetProvider.mockResolvedValue({
        ok: true,
        name: 'browser',
        provider: 'Nous Subscription (Browser Use cloud)'
      })

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="browser" />)

      await screen.findByRole('button', { name: /Nous Subscription/ })
      fireEvent.click(await screen.findByRole('button', { name: /Use this backend/ }))

      await waitFor(() => expect(notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'success' })))
      expect(startOAuthLogin).not.toHaveBeenCalled()
    })
  })

  describe('API key deep link', () => {
    it('offers "Manage in API Keys" on a set key and navigates to Settings → Keys', async () => {
      getToolsetConfig.mockResolvedValue(
        config({
          active_provider: 'ElevenLabs',
          providers: [
            {
              name: 'ElevenLabs',
              badge: 'paid',
              tag: 'Most natural voices',
              env_vars: [
                {
                  key: 'ELEVENLABS_API_KEY',
                  prompt: 'ElevenLabs API key',
                  url: 'https://x',
                  default: null,
                  is_set: true
                }
              ],
              post_setup: null,
              requires_nous_auth: false,
              is_active: true,
              status: 'ready'
            }
          ]
        })
      )

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

      const trigger = await screen.findByRole('button', { name: /^Actions$/ })
      fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' })
      fireEvent.click(await screen.findByRole('menuitem', { name: 'Manage in API Keys' }))

      await waitFor(() => expect(navigateSpy).toHaveBeenCalledWith('/settings?tab=keys&key=ELEVENLABS_API_KEY'))
    })

    it('keeps the pinned agent and machine when an agent page manages its key', async () => {
      getToolsetConfig.mockResolvedValue(
        config({
          active_provider: 'ElevenLabs',
          providers: [
            {
              name: 'ElevenLabs',
              badge: 'paid',
              tag: 'Most natural voices',
              env_vars: [
                {
                  key: 'ELEVENLABS_API_KEY',
                  prompt: 'ElevenLabs API key',
                  url: 'https://x',
                  default: null,
                  is_set: true
                }
              ],
              post_setup: null,
              requires_nous_auth: false,
              is_active: true,
              status: 'ready'
            }
          ]
        })
      )

      render(
        <SettingsOwnerContext.Provider value={{ connectionId: 'beta', profile: 'ops' }}>
          <ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />
        </SettingsOwnerContext.Provider>
      )

      const trigger = await screen.findByRole('button', { name: /^Actions$/ })
      fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' })
      fireEvent.click(await screen.findByRole('menuitem', { name: 'Manage in API Keys' }))

      await waitFor(() =>
        expect(navigateSpy).toHaveBeenCalledWith(
          '/settings?tab=keys&key=ELEVENLABS_API_KEY&agentProfile=ops&panel=settings&connection=beta'
        )
      )
    })

    it('hides "Manage in API Keys" while the key is unset', async () => {
      // Default config(): ElevenLabs key is not set. An unset key is managed
      // right here via Set — no point bouncing the user to another page.
      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="tts" />)

      // Expand the keyed provider so its env row renders. Wait for the
      // selection to commit: on a freshly loaded panel this races the default
      // provider initializer, and user intent must win that race.
      const elevenLabs = await screen.findByRole('button', { name: /ElevenLabs/ })
      fireEvent.click(elevenLabs)
      await waitFor(() => expect(elevenLabs.getAttribute('aria-expanded')).toBe('true'))

      const trigger = await screen.findByRole('button', { name: /^Actions$/ })
      fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' })

      await screen.findByRole('menuitem', { name: 'Set' })
      expect(screen.queryByRole('menuitem', { name: 'Manage in API Keys' })).toBeNull()
    })
  })

  describe('web capability split', () => {
    function webConfig(overrides: Partial<ToolsetConfig> = {}): ToolsetConfig {
      return {
        name: 'web',
        has_category: true,
        active_provider: 'SearXNG',
        active_search_backend: 'searxng',
        active_extract_backend: 'firecrawl',
        providers: [
          {
            name: 'SearXNG',
            badge: 'free · self-hosted',
            tag: 'Free metasearch',
            env_vars: [],
            post_setup: null,
            requires_nous_auth: false,
            is_active: true,
            status: 'ready',
            web_backend: 'searxng',
            capabilities: ['search']
          },
          {
            name: 'Firecrawl',
            badge: 'paid',
            tag: 'Full search + extract',
            env_vars: [],
            post_setup: null,
            requires_nous_auth: false,
            is_active: true,
            status: 'ready',
            web_backend: 'firecrawl',
            capabilities: ['search', 'extract']
          }
        ],
        ...overrides
      }
    }

    it('hides "Use for Extract" on a search-only provider and wires capability selection', async () => {
      // The panel refetches after a capability pick: second load is the server's truth.
      getToolsetConfig
        .mockResolvedValueOnce(webConfig())
        .mockResolvedValue(webConfig({ active_search_backend: 'firecrawl' }))
      selectToolsetProvider.mockResolvedValue({ ok: true, name: 'web', provider: 'SearXNG', capability: 'search' })

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="web" />)

      // Active/expanded provider is search-only SearXNG.
      await screen.findByText('Search: searxng')
      expect(await screen.findByRole('button', { name: 'Use for Search' })).toBeTruthy()
      expect(screen.queryByRole('button', { name: 'Use for Extract' })).toBeNull()

      // Expand Firecrawl (search + extract) and assign it as the search backend.
      fireEvent.click(screen.getByRole('button', { name: /Firecrawl/ }))
      const useForSearch = await screen.findByRole('button', { name: 'Use for Search' })
      fireEvent.click(useForSearch)

      await waitFor(() => expect(selectToolsetProvider).toHaveBeenCalledWith('web', 'Firecrawl', 'search'))
      await waitFor(() => expect(screen.getByText('Search: firecrawl')).toBeTruthy())
    })

    it('lights the Nous row for a gateway-served capability and the BYOK row for the own-key one', async () => {
      const nous = {
        name: 'Nous Subscription',
        badge: 'subscription',
        tag: 'Managed web search and extract billed to your subscription',
        env_vars: [],
        post_setup: null,
        requires_nous_auth: true,
        managed_nous_feature: 'web',
        is_active: false,
        status: 'ready' as const,
        web_backend: 'firecrawl',
        capabilities: ['search', 'extract'] as WebCapability[]
      }

      // Search through the gateway, extract on the user's own Firecrawl key:
      // both rows share web_backend 'firecrawl', only the *_via_nous flags tell them apart.
      getToolsetConfig.mockResolvedValue(
        webConfig({
          active_search_backend: 'perplexity',
          active_extract_backend: 'firecrawl',
          search_via_nous: true,
          extract_via_nous: false,
          providers: [...webConfig().providers, nous]
        })
      )

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="web" />)

      expect(await screen.findByText('Search: Nous Subscription')).toBeTruthy()
      expect(screen.getByText('Extract: firecrawl')).toBeTruthy()
      const nousRow = screen.getByRole('button', { name: /Nous Subscription/ })
      const byokRow = screen.getByRole('button', { name: /^Firecrawl/ })
      expect(within(nousRow).getByText('Search backend')).toBeTruthy()
      expect(within(nousRow).queryByText('Extract backend')).toBeNull()
      expect(within(byokRow).getByText('Extract backend')).toBeTruthy()
      expect(within(byokRow).queryByText('Search backend')).toBeNull()
    })

    it('marks only the configured row of two sharing one backend name', async () => {
      // Cloud and self-hosted Firecrawl share web_backend 'firecrawl'; the server's is_active says which
      // one's credential is set, and only that row carries the capability pills.
      const selfHosted = {
        ...webConfig().providers[1],
        name: 'Firecrawl Self-Hosted',
        badge: 'free · self-hosted',
        is_active: false,
        status: 'needs_keys' as const
      }

      getToolsetConfig.mockResolvedValue(
        webConfig({ active_search_backend: 'firecrawl', providers: [selfHosted, webConfig().providers[1]] })
      )

      render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="web" />)

      const cloudRow = await screen.findByRole('button', { name: /^Firecrawl(?! Self)/ })
      const selfRow = screen.getByRole('button', { name: /^Firecrawl Self-Hosted/ })
      expect(within(cloudRow).getByText('Search backend')).toBeTruthy()
      expect(within(cloudRow).getByText('Extract backend')).toBeTruthy()
      expect(within(selfRow).queryByText('Search backend')).toBeNull()
      expect(within(selfRow).queryByText('Extract backend')).toBeNull()
    })
  })

  describe('in-app OAuth for credential-bootstrap post_setup rows', () => {
    it('drives xai-oauth device-code sign-in with provider-accurate toast, selectable code, and refresh', async () => {
      const { notify } = await import('@/store/notifications')

      getToolsetConfig.mockResolvedValue(
        config({
          name: 'x_search',
          active_provider: 'xAI Grok OAuth (SuperGrok / Premium+)',
          providers: [
            {
              name: 'xAI Grok OAuth (SuperGrok / Premium+)',
              badge: 'subscription',
              tag: 'Browser login at accounts.x.ai — no API key required',
              env_vars: [],
              post_setup: 'xai_oauth',
              requires_nous_auth: false,
              is_active: true,
              status: 'needs_auth'
            }
          ]
        })
      )
      startOAuthLogin.mockResolvedValue({
        flow: 'device_code',
        session_id: 'xai-sess-1',
        user_code: 'XAI-9999',
        verification_url: 'https://accounts.x.ai/device?user_code=XAI-9999',
        poll_interval: 1,
        expires_in: 600
      })
      pollOAuthSession.mockResolvedValue({ session_id: 'xai-sess-1', status: 'approved' })
      const openSpy = vi.spyOn(window, 'open').mockReturnValue(null)

      try {
        render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="x_search" />)

        const signInBtn = await screen.findByRole('button', { name: 'Sign in' })
        expect(screen.queryByRole('button', { name: /Run setup/i })).toBeNull()

        getToolsetConfig.mockClear()
        fireEvent.click(signInBtn)

        await waitFor(() => expect(startOAuthLogin).toHaveBeenCalledWith('xai-oauth'))
        expect(runToolsetPostSetup).not.toHaveBeenCalled()

        const codeEl = await screen.findByText('XAI-9999')
        expect(codeEl.getAttribute('data-selectable-text')).toBe('true')
        expect(screen.getByRole('button', { name: 'Copy' })).toBeTruthy()

        await waitFor(() => expect(pollOAuthSession).toHaveBeenCalledWith('xai-oauth', 'xai-sess-1'), { timeout: 4000 })
        await waitFor(() =>
          expect(notify).toHaveBeenCalledWith(
            expect.objectContaining({
              kind: 'success',
              title: 'xAI Grok OAuth (SuperGrok / Premium+) connected'
            })
          )
        )
        await waitFor(() => expect(getToolsetConfig).toHaveBeenCalled())
      } finally {
        openSpy.mockRestore()
      }
    })

    it('cancels an in-flight OAuth session on unmount', async () => {
      cancelOAuthSession.mockClear()
      getToolsetConfig.mockResolvedValue(
        config({
          name: 'image_gen',
          active_provider: 'OpenAI (Codex auth)',
          providers: [
            {
              name: 'OpenAI (Codex auth)',
              badge: 'subscription',
              tag: 'ChatGPT / Codex OAuth',
              env_vars: [],
              post_setup: 'openai_codex',
              requires_nous_auth: false,
              is_active: true,
              status: 'needs_auth'
            }
          ]
        })
      )
      startOAuthLogin.mockResolvedValue({
        flow: 'device_code',
        session_id: 'codex-sess-9',
        user_code: 'CDX-4242',
        verification_url: 'https://auth.openai.com/codex/device',
        poll_interval: 5,
        expires_in: 900
      })
      pollOAuthSession.mockResolvedValue({ session_id: 'codex-sess-9', status: 'pending' })
      const openSpy = vi.spyOn(window, 'open').mockReturnValue(null)

      try {
        const view = render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="image_gen" />)
        fireEvent.click(await screen.findByRole('button', { name: 'Sign in' }))
        await screen.findByText('CDX-4242')
        view.unmount()
        expect(cancelOAuthSession).toHaveBeenCalledWith('codex-sess-9')
      } finally {
        openSpy.mockRestore()
      }
    })

    it('cancels the backend OAuth session when pollOAuthSession rejects', async () => {
      cancelOAuthSession.mockClear()
      getToolsetConfig.mockResolvedValue(
        config({
          name: 'x_search',
          active_provider: 'xAI Grok OAuth (SuperGrok / Premium+)',
          providers: [
            {
              name: 'xAI Grok OAuth (SuperGrok / Premium+)',
              badge: 'subscription',
              tag: 'Browser login at accounts.x.ai — no API key required',
              env_vars: [],
              post_setup: 'xai_oauth',
              requires_nous_auth: false,
              is_active: true,
              status: 'needs_auth'
            }
          ]
        })
      )
      startOAuthLogin.mockResolvedValue({
        flow: 'device_code',
        session_id: 'xai-sess-fail',
        user_code: 'XAI-FAIL',
        verification_url: 'https://accounts.x.ai/device',
        poll_interval: 1,
        expires_in: 600
      })
      pollOAuthSession.mockRejectedValueOnce(new Error('network lost'))
      const openSpy = vi.spyOn(window, 'open').mockReturnValue(null)

      try {
        render(<ToolsetConfigPanel onConfiguredChange={vi.fn()} toolset="x_search" />)
        fireEvent.click(await screen.findByRole('button', { name: 'Sign in' }))
        await waitFor(() => expect(cancelOAuthSession).toHaveBeenCalledWith('xai-sess-fail'), { timeout: 4000 })
      } finally {
        openSpy.mockRestore()
      }
    })
  })
})

it('discards an older provider response after a same-scope target refresh', async () => {
  let resolveOld!: (value: ToolsetConfig) => void

  const old = new Promise<ToolsetConfig>(resolve => {
    resolveOld = resolve
  })

  const ready = config({
    name: 'computer_use',
    providers: [
      {
        name: 'cua-driver',
        badge: 'local',
        tag: 'Desktop control',
        env_vars: [],
        post_setup: 'cua_driver',
        requires_nous_auth: false,
        is_active: true,
        status: 'ready'
      }
    ]
  })

  const missing = {
    ...ready,
    providers: ready.providers.map(provider => ({ ...provider, status: 'needs_setup' as const }))
  }

  getToolsetConfig.mockReturnValueOnce(old).mockResolvedValueOnce(missing)

  const { rerender } = render(<ToolsetConfigPanel refreshKey={0} toolset="computer_use" />)
  await waitFor(() => expect(getToolsetConfig).toHaveBeenCalledTimes(1))
  // Keep the router/provider wrappers and component identity across rerenders.
  rerender(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient()}>
        <ToolsetConfigPanel refreshKey={1} toolset="computer_use" />
      </QueryClientProvider>
    </MemoryRouter>
  )
  expect(await screen.findByRole('button', { name: 'Run setup' })).toBeTruthy()
  await act(async () => resolveOld(ready))
  expect(getToolsetConfig).toHaveBeenCalledTimes(2)
  expect(screen.queryByText('Installed')).toBeNull()
  expect(screen.getByRole('button', { name: 'Run setup' })).toBeTruthy()
})
