// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { fetchVoiceLiveStatus, type VoiceLiveEngineStatus, type VoiceLiveStatus } from '@/lib/voice-live'
import { $voiceLiveCredentialEpochs, voiceLiveOwnerKey } from '@/store/voice-live'

import { VoiceLiveKeyStatus } from './voice-live-key-status'

const navigate = vi.hoisted(() => vi.fn())

vi.mock('react-router', () => ({ useNavigate: () => navigate }))

vi.mock('@/lib/voice-live', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  fetchVoiceLiveStatus: vi.fn()
}))

const MISSING_REASON = 'no Gemini API key (add GEMINI_LIVE_API_KEY in Tools & Keys)'

function statusWith(gemini?: Partial<VoiceLiveEngineStatus>): VoiceLiveStatus {
  const engine: VoiceLiveEngineStatus = {
    available: false,
    model: 'gemini-4-live',
    reason: null,
    voice: 'Kore',
    ...gemini
  }

  return {
    available: false,
    engines: gemini ? { 'gemini-live': engine } : {},
    mode: 'chained',
    model: '',
    reason: null,
    voice: ''
  }
}

function renderStatus(props: Parameters<typeof VoiceLiveKeyStatus>[0]) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(
    <QueryClientProvider client={client}>
      <I18nProvider>
        <VoiceLiveKeyStatus {...props} />
      </I18nProvider>
    </QueryClientProvider>
  )
}

beforeEach(() => {
  $voiceLiveCredentialEpochs.set({})
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('VoiceLiveKeyStatus', () => {
  it('renders nothing until the editor backend answers', () => {
    vi.mocked(fetchVoiceLiveStatus).mockReturnValue(new Promise(() => undefined))

    const { container } = renderStatus({ scope: 'ops' })

    expect(container.textContent).toBe('')
  })

  it('confirms a found key without offering to add one', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(statusWith({ available: true }))

    renderStatus({ scope: 'ops' })

    expect(await screen.findByText(/Gemini key found/)).toBeTruthy()
    expect(screen.queryByText('Add Gemini key')).toBeNull()
  })

  it('asks for a key when Gemini Live has none, without mentioning an OpenAI key as required', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(statusWith({ reason: MISSING_REASON }))

    renderStatus({ scope: 'ops' })

    expect(await screen.findByText(/No Gemini API key yet/)).toBeTruthy()
    expect(screen.getByText('Add Gemini key')).toBeTruthy()
  })

  it('links the missing key to the owning agent and machine', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(statusWith({ reason: MISSING_REASON }))

    renderStatus({
      owner: { connectionId: 'beta', profile: 'ops' },
      scope: { connectionId: 'beta', profile: 'ops' }
    })
    fireEvent.click(await screen.findByText('Add Gemini key'))

    const target = new URL(String(navigate.mock.calls[0]?.[0]), 'http://hermes.test')

    expect(target.pathname).toBe('/settings')
    expect(Object.fromEntries(target.searchParams)).toEqual({
      agentProfile: 'ops',
      connection: 'beta',
      key: 'GEMINI_LIVE_API_KEY',
      panel: 'settings',
      tab: 'keys'
    })
  })

  it('links to the active agent keys when the editor has no pinned owner', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(statusWith({ reason: MISSING_REASON }))

    renderStatus({ scope: undefined })
    fireEvent.click(await screen.findByText('Add Gemini key'))

    const target = new URL(String(navigate.mock.calls[0]?.[0]), 'http://hermes.test')

    expect(Object.fromEntries(target.searchParams)).toEqual({ key: 'GEMINI_LIVE_API_KEY', tab: 'keys' })
  })

  it('links to the edited profile when the editor is scoped but not pinned to an owner', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(statusWith({ reason: MISSING_REASON }))

    renderStatus({ scope: 'ops' })
    fireEvent.click(await screen.findByText('Add Gemini key'))

    const target = new URL(String(navigate.mock.calls[0]?.[0]), 'http://hermes.test')

    expect(Object.fromEntries(target.searchParams)).toEqual({
      agentProfile: 'ops',
      key: 'GEMINI_LIVE_API_KEY',
      panel: 'settings',
      tab: 'keys'
    })
  })

  it('shows a settings problem as the backend words it instead of asking for a key', async () => {
    const reason = 'gemini-4-live does not support thinking_level high; use auto'

    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(statusWith({ reason }))

    renderStatus({ scope: 'ops' })

    expect(await screen.findByText(reason)).toBeTruthy()
    expect(screen.queryByText('Add Gemini key')).toBeNull()
  })

  it('says so when the backend predates Gemini Live', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(statusWith())

    renderStatus({ scope: 'ops' })

    expect(await screen.findByText(/does not offer Gemini Live yet/)).toBeTruthy()
    expect(screen.queryByText('Add Gemini key')).toBeNull()
  })

  it('reads the status of the editor agent, not the chat the window has open', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(statusWith({ available: true }))

    renderStatus({ scope: { connectionId: 'beta', profile: 'ops' } })
    await screen.findByText(/Gemini key found/)

    expect(fetchVoiceLiveStatus).toHaveBeenCalledWith({ connectionId: 'beta', profile: 'ops' }, { fresh: false })
  })

  it('re-reads after a key is saved or cleared elsewhere', async () => {
    vi.mocked(fetchVoiceLiveStatus)
      .mockResolvedValueOnce(statusWith({ reason: MISSING_REASON }))
      .mockResolvedValue(statusWith({ available: true }))

    renderStatus({ scope: 'ops' })
    await screen.findByText('Add Gemini key')
    expect(fetchVoiceLiveStatus).toHaveBeenCalledTimes(1)

    act(() => {
      const key = voiceLiveOwnerKey({ profile: 'ops' })
      const epochs = $voiceLiveCredentialEpochs.get()

      $voiceLiveCredentialEpochs.set({ ...epochs, [key]: (epochs[key] ?? 0) + 1 })
    })

    await waitFor(() => expect(screen.getByText(/Gemini key found/)).toBeTruthy())
    expect(fetchVoiceLiveStatus).toHaveBeenCalledTimes(2)
    expect(screen.queryByText('Add Gemini key')).toBeNull()
  })
})
