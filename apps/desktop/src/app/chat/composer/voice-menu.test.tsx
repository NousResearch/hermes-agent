// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { type ReactNode, useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { I18nProvider } from '@/i18n'
import { fetchVoiceLiveStatus, type VoiceChatMode, type VoiceLiveEngineStatus, type VoiceLiveStatus } from '@/lib/voice-live'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayRoute } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $routeRequest } from '@/store/recovery-requests'
import { $speakerBargeIn } from '@/store/voice-live'
import { $wakeWord } from '@/store/wake-word'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from './scope'
import { useVoiceEngineName, VoiceEngineRows } from './voice-engine-rows'
import { VoiceMenu } from './voice-menu'

const { setMode } = vi.hoisted(() => ({ setMode: vi.fn(async (_mode: string) => null) }))

// Only the mode write is replaced (it would hit the gateway); the atoms and
// selectors stay real so the rows read the same state production does.
vi.mock('@/store/voice-live', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  setVoiceChatMode: setMode
}))

vi.mock('@/lib/voice-live', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  fetchVoiceLiveStatus: vi.fn()
}))

const BASE_WAKE = {
  available: true,
  enabled: false,
  listening: false,
  notice: '',
  pending: false,
  phrase: 'hey hermes'
}

beforeEach(() => {
  setMode.mockClear()
  vi.mocked(fetchVoiceLiveStatus).mockReset()
  $speakerBargeIn.set(null)
  $routeRequest.set(null)
  seeds.clear()
  $wakeWord.set(BASE_WAKE)
})

afterEach(() => {
  cleanup()
  $speakerBargeIn.set(null)
  $routeRequest.set(null)
  seeds.clear()
  $wakeWord.set(BASE_WAKE)
})

const GPT_ENGINE: VoiceLiveEngineStatus = { available: true, model: 'gpt-realtime', reason: null, voice: 'alloy' }
const GEMINI_ENGINE: VoiceLiveEngineStatus = {
  available: true,
  model: 'models/gemini-4-live',
  reason: null,
  voice: 'Kore'
}

const noGeminiKey = {
  ...GEMINI_ENGINE,
  available: false,
  reason: 'no Gemini API key (add GEMINI_LIVE_API_KEY in Tools & Keys)'
}

function liveStatus(mode: VoiceChatMode, engines: VoiceLiveStatus['engines']): VoiceLiveStatus {
  return { available: true, engines, mode, model: 'gpt-realtime', reason: null, voice: 'alloy' }
}

/** The requested settings route's query, decoded (URLSearchParams encodes the `config:voice` colon). */
function routeParams(): Record<string, string> {
  return Object.fromEntries(new URL($routeRequest.get()?.path ?? '', 'http://hermes.test').searchParams)
}

// What each owner's backend answers, by profile; the rows read it through the owner-keyed status
// query, so a snapshot seeded for one owner can only ever be seen by that owner.
const seeds = new Map<string, VoiceLiveStatus>()

const seedStatus = (profile: string, status: VoiceLiveStatus) => void seeds.set(profile, status)
const seedActiveStatus = (status: VoiceLiveStatus) => seedStatus($activeGatewayProfile.get(), status)

function Providers({ children }: { children: ReactNode }) {
  const [client] = useState(() => {
    const queries = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    for (const [profile, status] of seeds) {
      queries.setQueryData(['voice-live-status', $activeConnectionId.get() ?? '', profile, 0], status)
    }

    return queries
  })

  return (
    <QueryClientProvider client={client}>
      <I18nProvider configClient={null} initialLocale="en">
        {children}
      </I18nProvider>
    </QueryClientProvider>
  )
}

function renderRows(disabled = false) {
  return render(
    <Providers>
      <DropdownMenu open>
        <DropdownMenuContent>
          <VoiceEngineRows disabled={disabled} />
        </DropdownMenuContent>
      </DropdownMenu>
    </Providers>
  )
}

function geminiRadio(): HTMLElement {
  return screen.getByRole('menuitemradio', { name: /^Gemini Live/ })
}

describe('VoiceMenu wake-word feedback (HADESK-85)', () => {
  const baseProps = {
    autoSpeak: false,
    disabled: false,
    onDictate: vi.fn(),
    onStartConversation: vi.fn(),
    onToggleAutoSpeak: vi.fn(),
    state: { voice: { active: false, enabled: true } } as never,
    voiceStatus: 'idle' as const
  }

  it('shows wake.notice inside the open menu when wake word is unavailable', async () => {
    $wakeWord.set({ ...BASE_WAKE, notice: 'Microphone unavailable' })
    render(
      <Providers>
        <VoiceMenu {...baseProps} />
      </Providers>
    )

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice' }))
    await waitFor(() => {
      expect(screen.getByText('Microphone unavailable')).toBeTruthy()
    })
  })

  it('shows a loading state inside the open menu while wake word is starting', async () => {
    $wakeWord.set({ ...BASE_WAKE, pending: true })
    render(
      <Providers>
        <VoiceMenu {...baseProps} />
      </Providers>
    )

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Voice' }))
    await waitFor(() => {
      expect(screen.getByText('Loading…')).toBeTruthy()
    })
  })
})

describe('VoiceEngineRows missing key navigation (HADESK-87)', () => {
  it('offers an enabled menu item opening Voice settings when live voice is unavailable', () => {
    seedActiveStatus(
      liveStatus('chained', {
        'gpt-live': { ...GPT_ENGINE, available: false, reason: 'Add OPENAI_API_KEY in settings' }
      })
    )
    render(
      <Providers>
        <DropdownMenu open>
          <DropdownMenuContent>
            <VoiceEngineRows disabled={false} />
          </DropdownMenuContent>
        </DropdownMenu>
      </Providers>
    )

    const reason = screen.getByText('Add OPENAI_API_KEY in settings')
    const actionItem = reason.closest('[role="menuitem"]')
    expect(actionItem).not.toBeNull()
    expect(actionItem?.getAttribute('aria-disabled')).not.toBe('true')

    fireEvent.click(actionItem!)
    expect(routeParams()).toMatchObject({ full: '1', tab: 'config:voice' })
  })
})

describe('VoiceEngineRows Gemini Live', () => {
  it('lists no Gemini Live row when the backend reports no gemini engine', () => {
    seedActiveStatus(liveStatus('chained', { 'gpt-live': GPT_ENGINE }))
    renderRows()

    expect(screen.getByRole('menuitemradio', { name: /^GPT-Live/ })).toBeTruthy()
    expect(screen.queryByRole('menuitemradio', { name: /^Gemini Live/ })).toBeNull()
  })

  it('offers an enabled Gemini Live radio that selects the gemini-live mode', () => {
    seedActiveStatus(liveStatus('chained', { 'gpt-live': GPT_ENGINE, 'gemini-live': GEMINI_ENGINE }))
    renderRows()

    expect(geminiRadio().getAttribute('aria-disabled')).not.toBe('true')

    fireEvent.click(geminiRadio())

    expect(setMode).toHaveBeenCalledTimes(1)
    expect(setMode).toHaveBeenCalledWith('gemini-live', expect.objectContaining({ profile: $activeGatewayProfile.get() }))
  })

  it('checks the radio of the mode the backend resolved', () => {
    seedActiveStatus(liveStatus('gemini-live', { 'gpt-live': GPT_ENGINE, 'gemini-live': GEMINI_ENGINE }))
    renderRows()

    expect(geminiRadio().getAttribute('aria-checked')).toBe('true')
    expect(screen.getByRole('menuitemradio', { name: /^GPT-Live/ }).getAttribute('aria-checked')).toBe('false')
  })

  it('disables an unavailable Gemini Live radio and routes its reason row to Voice settings', () => {
    seedActiveStatus(
      liveStatus('chained', {
        'gpt-live': GPT_ENGINE,
        'gemini-live': { ...GEMINI_ENGINE, available: false, reason: 'Add a Gemini key' }
      })
    )
    renderRows()

    expect(geminiRadio().getAttribute('aria-disabled')).toBe('true')

    fireEvent.click(geminiRadio())
    expect(setMode).not.toHaveBeenCalled()

    const row = screen.getByText('Add a Gemini key').closest('[role="menuitem"]')
    expect(row).not.toBeNull()
    expect(row?.getAttribute('aria-disabled')).not.toBe('true')

    fireEvent.click(row!)
    expect(routeParams()).toMatchObject({ full: '1', tab: 'config:voice' })
  })

  it('titles a missing Gemini key row apart from another engine row and routes each differently', () => {
    seedActiveStatus(
      liveStatus('chained', {
        'gpt-live': { ...GPT_ENGINE, available: false, reason: 'Realtime is disabled by policy' },
        'gemini-live': noGeminiKey
      })
    )
    renderRows()

    const geminiRow = screen.getByText(noGeminiKey.reason).closest('[role="menuitem"]')!
    const gptRow = screen.getByText('Realtime is disabled by policy').closest('[role="menuitem"]')!

    expect(geminiRow.textContent).toContain('Add Gemini key')
    expect(gptRow.textContent).toContain('Voice conversation')
    expect(gptRow.textContent).not.toContain('Add Gemini key')

    fireEvent.click(geminiRow)
    expect(routeParams()).toMatchObject({ key: 'GEMINI_LIVE_API_KEY', tab: 'keys' })

    fireEvent.click(gptRow)
    expect(routeParams()).toMatchObject({ full: '1', tab: 'config:voice' })
  })

  it('falls back to the needs-key copy when an unavailable engine gives no reason', () => {
    seedActiveStatus(
      liveStatus('chained', {
        'gpt-live': GPT_ENGINE,
        'gemini-live': { ...GEMINI_ENGINE, available: false, reason: null }
      })
    )
    renderRows()

    expect(screen.getByText('Add a Gemini API key in Tools & Keys to use Gemini Live')).toBeTruthy()
  })

  it('adds no settings rows when every listed engine is available', () => {
    seedActiveStatus(liveStatus('chained', { 'gpt-live': GPT_ENGINE, 'gemini-live': GEMINI_ENGINE }))
    renderRows()

    expect(screen.queryByRole('menuitem')).toBeNull()
  })

  it('disables every radio, chained included, while the menu is disabled', () => {
    seedActiveStatus(liveStatus('chained', { 'gpt-live': GPT_ENGINE, 'gemini-live': GEMINI_ENGINE }))
    renderRows(true)

    for (const radio of screen.getAllByRole('menuitemradio')) {
      expect(radio.getAttribute('aria-disabled')).toBe('true')
    }

    fireEvent.click(geminiRadio())
    expect(setMode).not.toHaveBeenCalled()
  })

  it('selects chained from a live mode', () => {
    seedActiveStatus(liveStatus('gemini-live', { 'gpt-live': GPT_ENGINE, 'gemini-live': GEMINI_ENGINE }))
    renderRows()

    fireEvent.click(screen.getByRole('menuitemradio', { name: /^Speech-to-text/ }))

    expect(setMode).toHaveBeenCalledWith('chained', expect.objectContaining({ profile: $activeGatewayProfile.get() }))
  })
})

describe('VoiceEngineRows owner scope', () => {
  const botScope = { ...MAIN_COMPOSER_SCOPE, connectionId: 'beta', profile: 'ops' }

  function renderBotRows() {
    return render(
      <Providers>
        <ComposerScopeProvider value={botScope}>
          <DropdownMenu open>
            <DropdownMenuContent>
              <VoiceEngineRows disabled={false} />
            </DropdownMenuContent>
          </DropdownMenu>
        </ComposerScopeProvider>
      </Providers>
    )
  }

  it("lists a Bot tile's own backend engines, not the active agent's", async () => {
    seedActiveStatus(liveStatus('chained', { 'gpt-live': GPT_ENGINE }))
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(
      liveStatus('chained', { 'gpt-live': GPT_ENGINE, 'gemini-live': GEMINI_ENGINE })
    )
    renderBotRows()

    expect(await screen.findByRole('menuitemradio', { name: /^Gemini Live/ })).toBeTruthy()
    expect(fetchVoiceLiveStatus).toHaveBeenCalledWith({ connectionId: 'beta', profile: 'ops' }, { fresh: false })
  })

  it('opens the Bot owner keys page from a missing Gemini key row', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(liveStatus('chained', { 'gemini-live': noGeminiKey }))
    renderBotRows()

    fireEvent.click((await screen.findByText(/no Gemini API key/)).closest('[role="menuitem"]')!)

    expect(routeParams()).toEqual({
      agentProfile: 'ops',
      connection: 'beta',
      key: 'GEMINI_LIVE_API_KEY',
      panel: 'settings',
      tab: 'keys'
    })
  })

  it("writes a Bot tile's mode to that tile's owner", async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(
      liveStatus('chained', { 'gpt-live': GPT_ENGINE, 'gemini-live': GEMINI_ENGINE })
    )
    renderBotRows()

    fireEvent.click(await screen.findByRole('menuitemradio', { name: /^Gemini Live/ }))

    expect(setMode).toHaveBeenCalledWith('gemini-live', { connectionId: 'beta', profile: 'ops' })
  })

  it("opens the active agent's keys page when the composer has no pinned owner", () => {
    seedActiveStatus(liveStatus('chained', { 'gemini-live': noGeminiKey }))
    renderRows()

    fireEvent.click(screen.getByText(/no Gemini API key/).closest('[role="menuitem"]')!)

    // The link names the active owner even though the composer has no pin.
    expect(routeParams()).toMatchObject({
      agentProfile: $activeGatewayProfile.get(),
      key: 'GEMINI_LIVE_API_KEY',
      panel: 'settings',
      tab: 'keys'
    })
  })
})

describe('VoiceEngineRows on a shared-primary route', () => {
  const launch = $activeGatewayRoute.get()
  const shown = $activeGatewayProfile.get()

  afterEach(() => {
    $activeGatewayProfile.set(shown)
    $activeGatewayRoute.set(launch)
  })

  it('names the displayed agent for the key link and the mode write, and ignores another owner status', () => {
    $activeGatewayRoute.set('default')
    $activeGatewayProfile.set('venture')
    seedStatus('default', liveStatus('chained', { 'gemini-live': GEMINI_ENGINE }))
    seedStatus('venture', liveStatus('chained', { 'gpt-live': GPT_ENGINE, 'gemini-live': noGeminiKey }))
    renderRows()

    // The launch profile's ready Gemini engine must not enable the radio for the displayed agent.
    expect(geminiRadio().getAttribute('aria-disabled')).toBe('true')

    fireEvent.click(screen.getByText(/no Gemini API key/).closest('[role="menuitem"]')!)
    expect(routeParams()).toMatchObject({ agentProfile: 'venture', key: 'GEMINI_LIVE_API_KEY', tab: 'keys' })

    fireEvent.click(screen.getByRole('menuitemradio', { name: /^Speech-to-text/ }))
    expect(setMode).toHaveBeenCalledWith('chained', expect.objectContaining({ profile: 'venture' }))
  })
})

describe('VoiceEngineRows speaker barge-in', () => {
  const engines = { 'gpt-live': GPT_ENGINE, 'gemini-live': GEMINI_ENGINE }

  it.each(['chained', 'gpt-live'] as const)('is not offered while %s is selected', mode => {
    seedActiveStatus(liveStatus(mode, engines))
    renderRows()

    expect(screen.queryByRole('menuitemcheckbox')).toBeNull()
  })

  it('is not offered when gemini-live is requested but the backend does not report the engine', () => {
    seedActiveStatus(liveStatus('gemini-live', { 'gpt-live': GPT_ENGINE }))
    renderRows()

    expect(screen.queryByRole('menuitemcheckbox')).toBeNull()
  })

  it('shows the checkbox with its hint while gemini-live is selected', () => {
    seedActiveStatus(liveStatus('gemini-live', engines))
    renderRows()

    expect(screen.getByRole('menuitemcheckbox', { name: /Allow speaker barge-in/ })).toBeTruthy()
    expect(screen.getByText(/Use headphones on phones to avoid echo/)).toBeTruthy()
  })

  it('reflects an explicit choice and writes the opposite on click, keeping the menu open', () => {
    seedActiveStatus(liveStatus('gemini-live', engines))
    $speakerBargeIn.set(false)
    renderRows()

    const checkbox = screen.getByRole('menuitemcheckbox')
    expect(checkbox.getAttribute('aria-checked')).toBe('false')

    fireEvent.click(checkbox)

    expect($speakerBargeIn.get()).toBe(true)
    expect(screen.getByRole('menuitemcheckbox').getAttribute('aria-checked')).toBe('true')
    expect(screen.getByRole('menu')).toBeTruthy()

    fireEvent.click(screen.getByRole('menuitemcheckbox'))

    expect($speakerBargeIn.get()).toBe(false)
  })
})

describe('useVoiceEngineName', () => {
  const Wrapper = Providers

  const engineName = () => renderHook(() => useVoiceEngineName(), { wrapper: Wrapper }).result.current

  it('is null until the backend has answered', () => {
    expect(engineName()).toBeNull()
  })

  it.each([
    ['chained', 'speech-to-text'],
    ['gpt-live', 'GPT-Live'],
    ['gemini-live', 'Gemini Live']
  ] as const)('names the %s engine', (mode, name) => {
    seedActiveStatus(liveStatus(mode, { 'gpt-live': GPT_ENGINE, 'gemini-live': GEMINI_ENGINE }))

    expect(engineName()).toBe(name)
  })

  it('names the chained engine when gemini-live is requested but the backend does not offer it', () => {
    seedActiveStatus(liveStatus('gemini-live', { 'gpt-live': GPT_ENGINE }))

    expect(engineName()).toBe('speech-to-text')
  })
})
