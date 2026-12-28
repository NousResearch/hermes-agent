// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { fetchVoiceLiveStatus, type VoiceLiveStatus } from '@/lib/voice-live'
import { clearPendingProviderOAuth, closeManualOnboarding, peekPendingProviderOAuth } from '@/store/onboarding'
import { stubMenuDomApis } from '@/test/jsdom'

import { LiveVoiceAccess } from './live-voice-access'

const engine = (credentials: { apiKey: boolean; subscription: boolean }) => ({
  available: credentials.apiKey || credentials.subscription,
  credentials,
  model: '',
  reason: null,
  source: null,
  voice: ''
})

const status: VoiceLiveStatus = {
  available: true,
  engines: {
    'elevenlabs-live': {
      ...engine({ apiKey: false, subscription: false }),
      auth: 'api_key'
    },
    'gemini-live': {
      ...engine({ apiKey: true, subscription: false }),
      auth: 'api_key'
    },
    'gpt-live': {
      ...engine({ apiKey: true, subscription: true }),
      auth: 'auto'
    },
    'grok-live': {
      ...engine({ apiKey: true, subscription: false }),
      auth: 'auto'
    }
  },
  greeting: true,
  mode: 'gpt-live',
  model: '',
  reason: null,
  selected: 'auto',
  voice: ''
}

vi.mock('@/lib/voice-live', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  fetchVoiceLiveStatus: vi.fn(async () => status)
}))

beforeEach(stubMenuDomApis)

afterEach(() => {
  cleanup()
  clearPendingProviderOAuth()
  closeManualOnboarding()
})

function renderPanel(config: Record<string, string>, onAuthChange = vi.fn()) {
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <LiveVoiceAccess authFor={key => config[key]} onAuthChange={onAuthChange} />
    </I18nProvider>
  )

  return onAuthChange
}

// Auto's chain: each held credential is used when the one before can't take the call.
const EACH = "each used when the one before can't take the call"

const row = async (mode: string) => {
  const panel = await screen.findByTestId('live-voice-access')

  return within(panel.querySelector(`[data-engine="${mode}"]`) as HTMLElement)
}

describe('LiveVoiceAccess', () => {
  it('runs a signed-in engine on the subscription first, the key after, and writes the choice', async () => {
    const onAuthChange = renderPanel({})
    const gpt = await row('gpt-live')

    expect(gpt.getByText('ChatGPT sign-in: connected')).toBeTruthy()
    expect(gpt.getByText('OpenAI API key: added')).toBeTruthy()
    expect(gpt.getByText(`Next call: your ChatGPT plan, then your OpenAI API key, ${EACH}`)).toBeTruthy()
    expect(
      screen.getByText(/Under Auto your own sign-in goes first, then your API key, then Nous credits/)
    ).toBeTruthy()

    fireEvent.click(gpt.getByRole('combobox', { name: 'GPT-Live runs on' }))
    fireEvent.click(await screen.findByRole('option', { name: 'OpenAI API key only' }))
    expect(onAuthChange).toHaveBeenCalledWith('voice.gpt_live.auth', 'api_key')
  })

  it('names the credential each preference leaves the next call on', async () => {
    renderPanel({
      'voice.gpt_live.auth': 'api_key',
      'voice.grok_live.auth': 'subscription'
    })

    expect((await row('gpt-live')).getByText('Next call: your OpenAI API key (billed per minute)')).toBeTruthy()
    // Grok pinned to a subscription nobody signed in to: nothing to start on, and a sign-in to fix it.
    const grok = await row('grok-live')
    expect(
      grok.getByText('Next call: not available with this choice. Sign in, or pick another option above.')
    ).toBeTruthy()
    fireEvent.click(grok.getByRole('button', { name: 'Sign in with xAI' }))
    expect(peekPendingProviderOAuth()).toBe('xai-oauth')
  })

  it('offers each key-only engine no subscription choice, naming that engine and its own key', async () => {
    renderPanel({})
    // Each row names its own engine and key: the ElevenLabs row once read the Gemini sentence.
    const elevenlabs = await row('elevenlabs-live')
    expect(elevenlabs.queryByText(/Gemini/)).toBeNull()
    expect(elevenlabs.getByText('ElevenLabs has no sign-in option: it runs on your ElevenLabs API key.')).toBeTruthy()
    expect(elevenlabs.getByText('ElevenLabs API key: not added')).toBeTruthy()

    const gemini = await row('gemini-live')
    expect(gemini.getByText('Gemini Live has no sign-in option: it runs on your Gemini API key.')).toBeTruthy()
    expect(gemini.queryByRole('combobox')).toBeNull()
    expect(gemini.getByText('Next call: your Gemini API key (billed per minute)')).toBeTruthy()
  })
})

describe('LiveVoiceAccess against other backends and slow replies', () => {
  it('shows nothing for a backend that predates the choice (no credentials reported)', async () => {
    const legacy = {
      ...status,
      engines: {
        'gpt-live': {
          available: true,
          model: '',
          reason: null,
          source: null,
          voice: ''
        }
      }
    }
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValueOnce(legacy)
    renderPanel({})
    await act(async () => undefined)
    expect(screen.queryByTestId('live-voice-access')).toBeNull()
  })

  it('never lets an older read overwrite a newer one (a read begun before a sign-in)', async () => {
    let finishOld: (value: VoiceLiveStatus) => void = () => undefined
    const signedOut = {
      ...status,
      engines: {
        ...status.engines,
        'grok-live': {
          ...status.engines['grok-live']!,
          credentials: { apiKey: true, subscription: false }
        }
      }
    }
    const signedIn = {
      ...status,
      engines: {
        ...status.engines,
        'grok-live': {
          ...status.engines['grok-live']!,
          credentials: { apiKey: true, subscription: true }
        }
      }
    }
    vi.mocked(fetchVoiceLiveStatus)
      .mockImplementationOnce(() => new Promise(resolve => (finishOld = resolve)))
      .mockResolvedValueOnce(signedIn)
    renderPanel({})
    await act(async () => window.dispatchEvent(new Event('focus')))
    expect((await row('grok-live')).getByText('xAI sign-in: connected')).toBeTruthy()
    await act(async () => finishOld(signedOut))
    expect((await row('grok-live')).getByText('xAI sign-in: connected')).toBeTruthy()
  })
})

const nousOnly: VoiceLiveStatus = {
  ...status,
  available: false,
  engines: {
    'elevenlabs-live': {
      ...engine({ apiKey: false, subscription: false }),
      auth: 'api_key'
    },
    'gemini-live': {
      ...engine({ apiKey: false, subscription: false }),
      auth: 'api_key'
    },
    'gpt-live': {
      ...engine({ apiKey: false, subscription: false }),
      auth: 'auto'
    },
    'grok-live': {
      ...engine({ apiKey: false, subscription: false }),
      auth: 'auto'
    }
  },
  mode: 'chained'
}

function portalPanel(selected: string) {
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <LiveVoiceAccess
        authFor={key => (key === 'voice.voice_chat_mode' ? selected : undefined)}
        onAuthChange={vi.fn()}
        portal={{
          fields: [['voice.gemini_live.voice', { type: 'string' }]],
          renderField: ([key]) => <input aria-label={key} key={key} />,
          renderPicker: summary => <span>{summary}</span>
        }}
      />
    </I18nProvider>
  )
}

describe('Portal Voice settings', () => {
  it('keeps prices and requirements visible and opens only the requested setup, including its voice', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValueOnce(nousOnly)
    portalPanel('auto')
    const panel = await screen.findByTestId('live-voice-access')
    expect(panel.querySelectorAll('details:not([open])')).toHaveLength(4)
    expect(panel.textContent).toContain('$0.05')
    expect(panel.textContent).toContain('$0.08')
    const gemini = panel.querySelector('[data-engine="gemini-live"]')!
    fireEvent.click(gemini.querySelector('summary')!)
    expect(screen.getByLabelText('voice.gemini_live.voice').closest('details')?.open).toBe(true)
    expect(panel.querySelectorAll('details[open]')).toHaveLength(1)
  })

  it('puts a pending manual pick first and keeps already configured accounts open', async () => {
    portalPanel('elevenlabs-live')
    const panel = await screen.findByTestId('live-voice-access')
    expect(panel.querySelector('[data-engine]')?.getAttribute('data-engine')).toBe('elevenlabs-live')
    expect(panel.querySelectorAll('details[open]')).toHaveLength(4)
    expect(panel.textContent).toContain('ChatGPT sign-in: connected')
  })
})

describe('LiveVoiceAccess: live voice vs Voice Chat', () => {
  it('says the call button starts Voice Chat and what each live engine needs when none is ready', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValueOnce(nousOnly)
    renderPanel({})

    expect((await screen.findByTestId('voice-call-summary')).textContent).toBe(
      'The call button starts Voice Chat (not live).'
    )
    expect(screen.getByText(/No live voice is set up yet/)).toBeTruthy()
    expect((await row('gpt-live')).getByText('Not set up')).toBeTruthy()
    expect((await row('gpt-live')).getByText('Needs: ChatGPT sign-in or OpenAI API key')).toBeTruthy()
    expect((await row('gemini-live')).getByText('Needs: Gemini API key')).toBeTruthy()
  })

  it('names the live engine the call button starts once one is ready, and marks it ready', async () => {
    renderPanel({})

    expect((await screen.findByTestId('voice-call-summary')).textContent).toBe(
      'The call button starts live voice with GPT-Live.'
    )
    expect(screen.queryByText(/No live voice is set up yet/)).toBeNull()
    expect((await row('gpt-live')).getByText('Ready')).toBeTruthy()
    expect((await row('gpt-live')).queryByTestId('voice-engine-needs')).toBeNull()
    expect((await row('elevenlabs-live')).getByText('Needs: ElevenLabs API key')).toBeTruthy()
  })

  it('says a pinned engine that is not ready leaves calls on Voice Chat', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValueOnce({
      ...nousOnly,
      mode: 'grok-live',
      selected: 'grok-live'
    })
    renderPanel({})

    expect((await screen.findByTestId('voice-call-summary')).textContent).toBe(
      'The call button is set to Grok Voice, which is not ready yet, so calls use Voice Chat.'
    )
  })
})

describe('LiveVoiceAccess: GPT-Live on Nous credits', () => {
  const nousOnly: VoiceLiveStatus = {
    ...status,
    engines: {
      ...status.engines,
      'gpt-live': {
        auth: 'auto',
        available: true,
        credentials: { apiKey: false, nous: true, subscription: false },
        model: 'gpt-live-1.1',
        reason: null,
        source: 'Nous subscription',
        voice: 'cedar'
      }
    }
  }

  afterEach(() => {
    vi.mocked(fetchVoiceLiveStatus).mockImplementation(async () => status)
  })

  it('marks GPT-Live ready on the Nous sign-in alone, and Auto calls on it', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue({ ...nousOnly, mode: 'gpt-live', selected: 'auto' })
    renderPanel({})
    const gpt = await row('gpt-live')

    expect((await screen.findByTestId('voice-call-summary')).textContent).toBe(
      'The call button starts live voice with GPT-Live.'
    )
    expect(gpt.getByText('Ready: signed in to Nous')).toBeTruthy()
    expect(gpt.getByText('Next call: your Nous credits (billed per second)')).toBeTruthy()
  })

  it('says GPT-Live needs a Nous sign-in, a ChatGPT sign-in or a key when it has none', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue({
      ...nousOnly,
      engines: {
        ...nousOnly.engines,
        'gpt-live': {
          ...nousOnly.engines['gpt-live']!,
          available: false,
          credentials: { apiKey: false, nous: false, subscription: false },
          source: null
        }
      }
    })
    renderPanel({})

    expect((await row('gpt-live')).getByText('Needs: Nous sign-in, ChatGPT sign-in or OpenAI API key')).toBeTruthy()
  })

  it('says an expired Nous login refreshes when a call starts', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue({
      ...nousOnly,
      engines: { ...nousOnly.engines, 'gpt-live': { ...nousOnly.engines['gpt-live']!, nousLogin: 'refresh' } }
    })
    renderPanel({})

    expect((await row('gpt-live')).getByText('Nous credits: your Nous login refreshes when a call starts')).toBeTruthy()
  })

  it('runs the next call on Nous credits when the user holds no sign-in or key of their own', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue({ ...nousOnly, selected: 'gpt-live' })
    const onAuthChange = renderPanel({})
    const gpt = await row('gpt-live')

    expect(gpt.getByText('Nous credits: available (paid Nous account)')).toBeTruthy()
    expect(gpt.getByText('Next call: your Nous credits (billed per second)')).toBeTruthy()

    fireEvent.click(gpt.getByRole('combobox', { name: 'GPT-Live runs on' }))
    fireEvent.click(await screen.findByRole('option', { name: 'Nous credits only' }))
    expect(onAuthChange).toHaveBeenCalledWith('voice.gpt_live.auth', 'nous')
  })

  it("puts the user's own sign-in and key before Nous under Auto, and keeps a pinned pick", async () => {
    const withCredentials = (held: { apiKey: boolean; subscription: boolean }): VoiceLiveStatus => ({
      ...nousOnly,
      engines: {
        ...nousOnly.engines,
        'gpt-live': { ...nousOnly.engines['gpt-live']!, credentials: { ...held, nous: true } }
      }
    })

    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(withCredentials({ apiKey: false, subscription: true }))
    renderPanel({})
    expect(
      (await row('gpt-live')).getByText(`Next call: your ChatGPT plan, then your Nous credits, ${EACH}`)
    ).toBeTruthy()
    expect((await row('gpt-live')).getByText('Subscription first, then API key, then Nous')).toBeTruthy()
    cleanup()

    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(withCredentials({ apiKey: true, subscription: false }))
    renderPanel({})
    expect(
      (await row('gpt-live')).getByText(`Next call: your OpenAI API key, then your Nous credits, ${EACH}`)
    ).toBeTruthy()
    cleanup()

    const signedIn = withCredentials({ apiKey: true, subscription: true })
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(signedIn)
    renderPanel({})
    expect(
      (await row('gpt-live')).getByText(
        `Next call: your ChatGPT plan, then your OpenAI API key, then your Nous credits, ${EACH}`
      )
    ).toBeTruthy()
    cleanup()

    renderPanel({ 'voice.gpt_live.auth': 'nous' })
    expect((await row('gpt-live')).getByText('Next call: your Nous credits (billed per second)')).toBeTruthy()
    cleanup()

    renderPanel({ 'voice.gpt_live.auth': 'subscription' })
    expect((await row('gpt-live')).getByText('Next call: your ChatGPT plan')).toBeTruthy()
    expect((await row('gpt-live')).getByText('Ready')).toBeTruthy()
    cleanup()

    renderPanel({ 'voice.gpt_live.auth': 'api_key' })
    expect((await row('gpt-live')).getByText('Next call: your OpenAI API key (billed per minute)')).toBeTruthy()
  })

  it('offers no Nous choice against a backend that does not report Nous credits', async () => {
    renderPanel({})
    const gpt = await row('gpt-live')

    expect(gpt.queryByText(/Nous credits/)).toBeNull()
    fireEvent.click(gpt.getByRole('combobox', { name: 'GPT-Live runs on' }))
    expect(screen.queryByRole('option', { name: 'Nous credits only' })).toBeNull()
  })

  it('offers Nous credits only to the engine the Nous gateway serves', async () => {
    vi.mocked(fetchVoiceLiveStatus).mockResolvedValue(nousOnly)
    renderPanel({})
    const grok = await row('grok-live')

    expect(grok.queryByText(/Nous credits/)).toBeNull()
    fireEvent.click(grok.getByRole('combobox', { name: 'Grok Voice runs on' }))
    expect(screen.queryByRole('option', { name: 'Nous credits only' })).toBeNull()
  })
})
