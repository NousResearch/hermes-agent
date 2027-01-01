// The redesigned Voice page through the real settings page: only the desktop bridge is stubbed.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { createRef } from 'react'
import { MemoryRouter, useSearchParams } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis } from '@/test/jsdom'

import type { ConfigSettings as ConfigSettingsType } from './config-settings'

const VOICE = {
  elevenlabs_live: { voice: 'default' },
  gemini_live: { google_search: false, instructions: '' },
  gpt_live: { auth: 'auto', instructions: '' },
  voice_chat_mode: 'auto'
}

const FIELDS = {
  'voice.elevenlabs_live.voice': { type: 'string' },
  'voice.gemini_live.google_search': { type: 'boolean' },
  'voice.gemini_live.instructions': { type: 'string' },
  'voice.gpt_live.auth': { options: ['auto', 'api_key'], type: 'select' },
  'voice.gpt_live.instructions': { type: 'string' },
  'voice.gpt_live.voice': { type: 'string' },
  'voice.voice_chat_mode': { options: ['auto', 'chained', 'gemini-live', 'elevenlabs-live'], type: 'select' }
}

const engine = (held: { api_key?: boolean; nous?: boolean; subscription?: boolean } = {}) => ({
  available: Object.values(held).some(Boolean),
  credentials: { api_key: false, subscription: false, ...held }
})

const nothingSetUp = {
  engines: {
    'elevenlabs-live': engine(),
    'gemini-live': engine(),
    'gpt-live': engine({ nous: false }),
    'grok-live': engine()
  },
  mode: 'chained',
  ok: true,
  selected: 'auto'
}

const readStatus = vi.fn<() => Promise<unknown>>()
const readDefaults = vi.fn<() => Promise<unknown>>()
const readConfig = vi.fn<() => unknown>()
let ConfigSettings: typeof ConfigSettingsType

beforeAll(async () => {
  ;({ ConfigSettings } = await import('./config-settings'))
}, 60_000)

beforeEach(() => {
  stubMenuDomApis()
  $shellChoice.set(true)
  readStatus.mockReset().mockResolvedValue(nothingSetUp)
  readDefaults.mockReset().mockResolvedValue({ voice: VOICE })
  readConfig.mockReset().mockReturnValue({ voice: VOICE })
  vi.stubGlobal('hermesDesktop', {
    api: vi.fn(async ({ path }: { path: string }) => {
      if (path.startsWith('/api/audio/voice-live/status')) {
        return readStatus()
      }

      if (path.startsWith('/api/config/defaults')) {
        return readDefaults()
      }

      if (path.startsWith('/api/config/schema')) {
        return { fields: FIELDS }
      }

      return path.startsWith('/api/config') ? readConfig() : {}
    })
  })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.unstubAllGlobals()
})

function FieldParam() {
  return <output data-testid="field-param">{useSearchParams()[0].get('field') ?? ''}</output>
}

function openVoicePage(route = '/') {
  render(
    <MemoryRouter initialEntries={[route]}>
      <FieldParam />
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <ConfigSettings activeSectionId="voice" importInputRef={createRef<HTMLInputElement>()} />
      </QueryClientProvider>
    </MemoryRouter>
  )
}

const row = (mode: string) => window.document.querySelector(`[data-engine="${mode}"]`)!
const isOpen = (mode: string) => (row(mode).querySelector('details') ?? row(mode).closest('details'))!.open
const toggle = (mode: string) => fireEvent.click(row(mode).querySelector('summary')!)

const field = <T extends HTMLElement = HTMLTextAreaElement>(key: string, control = 'input, textarea') =>
  window.document.getElementById(`setting-field-${key}`)?.querySelector<T>(control) as T

/** Let React and the browser's queued <details> toggle events run. */
const settle = () => act(() => new Promise(resolve => setTimeout(resolve, 20)))

const statusShown = () => screen.findByText(/The call button starts/)

describe('Voice page rows', () => {
  it('keeps prices and requirements on closed rows and opens only the row the reader picks', async () => {
    openVoicePage()
    await statusShown()
    await settle()

    const modes = ['gpt-live', 'grok-live', 'gemini-live', 'elevenlabs-live']
    expect(modes.filter(isOpen)).toEqual([])
    expect(row('gpt-live').querySelector('summary')!.textContent).toContain('$0.05')
    expect(row('elevenlabs-live').querySelector('summary')!.textContent).toContain('$0.08')

    toggle('gemini-live')
    await settle()
    expect(modes.filter(isOpen)).toEqual(['gemini-live'])
  })

  it('leads with the picked engine and opens every engine that is set up', async () => {
    readConfig.mockReturnValue({ voice: { ...VOICE, voice_chat_mode: 'elevenlabs-live' } })
    readStatus.mockResolvedValue({
      ...nothingSetUp,
      engines: { ...nothingSetUp.engines, 'gpt-live': engine({ subscription: true }) },
      mode: 'elevenlabs-live',
      selected: 'elevenlabs-live'
    })
    openVoicePage()
    await screen.findByText(/The call button is set to ElevenLabs/)
    await settle()

    expect(window.document.querySelector('[data-engine]')).toBe(row('elevenlabs-live'))
    expect(['gpt-live', 'grok-live', 'gemini-live', 'elevenlabs-live'].filter(isOpen)).toEqual([
      'gpt-live',
      'elevenlabs-live'
    ])
  })

  it('stays open when an edit puts the last changed value back to its default, until the reader closes it', async () => {
    openVoicePage()
    await statusShown()
    toggle('gemini-live')
    await settle()

    const editor = field('voice.gemini_live.instructions')
    editor.focus()

    for (const value of ['Speak slowly', '']) {
      fireEvent.change(editor, { target: { value } })
      await settle()
    }

    expect(isOpen('gemini-live')).toBe(true)
    expect(field('voice.gemini_live.instructions')).toBe(editor)
    expect(window.document.activeElement).toBe(editor)

    toggle('gemini-live')
    await settle()
    expect(isOpen('gemini-live')).toBe(false)
  })

  it('opens no row just because the defaults could not be read', async () => {
    readDefaults.mockRejectedValue(new Error('offline'))
    openVoicePage()
    await statusShown()
    await settle()

    expect(['gpt-live', 'grok-live', 'gemini-live', 'elevenlabs-live'].filter(isOpen)).toEqual([])
  })
})

describe('GPT-Live voices on the Voice page (#170142)', () => {
  const statusWith = (held: Parameters<typeof engine>[0]) => ({
    ...nothingSetUp,
    engines: { ...nothingSetUp.engines, 'gpt-live': engine({ nous: false, ...held }) }
  })

  const suggestions = () => screen.queryAllByRole('option').map(option => option.textContent)

  for (const [name, held, offered, missing, ignored] of [
    ['a ChatGPT sign-in', { api_key: true, subscription: true }, 'spruce', 'marin', true],
    ['an API key', { api_key: true }, 'marin', 'spruce', false]
  ] as const) {
    it(`under Auto, offers what ${name} can use${ignored ? ' and says a saved voice is ignored' : ''}`, async () => {
      readConfig.mockReturnValue({ voice: { ...VOICE, gpt_live: { ...VOICE.gpt_live, voice: 'delta' } } })
      readStatus.mockResolvedValue(statusWith(held))
      openVoicePage()
      await statusShown()
      await settle()

      // Opened on the saved voice, the list still offers every other one.
      act(() => field<HTMLInputElement>('voice.gpt_live.voice').focus())
      await waitFor(() => expect(suggestions()).toContain(offered))
      expect(suggestions()).not.toContain(missing)
      expect(Boolean(screen.queryByText(/not available with your ChatGPT sign-in/))).toBe(ignored)
    })
  }

  it('says so when a changed route no longer has the saved voice', async () => {
    const notice = () => screen.queryByText(/only works with a ChatGPT sign-in/)
    const saved = (auth: string, voice = 'spruce') => ({
      voice: { ...VOICE, gpt_live: { ...VOICE.gpt_live, auth, voice } }
    })
    readStatus.mockResolvedValue(statusWith({ api_key: true, nous: true, subscription: true }))

    for (const [auth, voice, shown] of [
      ['auto', 'spruce', false],
      ['api_key', 'spruce', true],
      ['nous', 'spruce', true],
      ['api_key', 'voice_abc123', false]
    ] as const) {
      readConfig.mockReturnValue(saved(auth, voice))
      openVoicePage()
      await statusShown()
      await settle()
      expect(Boolean(notice()), `${voice} on ${auth}`).toBe(shown)
      cleanup()
    }
  })
})

describe('a sign-in choice spelled by hand in config.yaml', () => {
  it.each([
    ['api-key', 'marin', 'spruce'],
    [' API_KEY ', 'marin', 'spruce'],
    ['NOUS', 'marin', 'spruce'],
    ['Subscription', 'spruce', 'marin']
  ])('reads %j as the backend does: offers its voices and keeps the saved one', async (auth, works, ignored) => {
    readStatus.mockResolvedValue({
      ...nothingSetUp,
      engines: { ...nothingSetUp.engines, 'gpt-live': engine({ api_key: true, nous: true, subscription: true }) }
    })

    for (const voice of [works, ignored]) {
      readConfig.mockReturnValue({ voice: { ...VOICE, gpt_live: { ...VOICE.gpt_live, auth, voice } } })
      openVoicePage()
      await statusShown()
      await settle()

      const input = field<HTMLInputElement>('voice.gpt_live.voice')
      expect(Boolean(screen.queryByText(/so calls use/)), `${voice} on ${auth}`).toBe(voice === ignored)
      act(() => input.focus())
      await waitFor(() => expect(screen.queryAllByRole('option').map(option => option.textContent)).toContain(works))
      expect(input.value).toBe(voice)

      if (voice === works) {
        expect(screen.queryAllByRole('option').map(option => option.textContent)).not.toContain(ignored)
      }

      cleanup()
    }
  })
})

describe('Voice page status reads', () => {
  it('leaves the focused editor and the account controls alone when a refresh fails', async () => {
    openVoicePage()
    await statusShown()
    toggle('gpt-live')
    await settle()

    const editor = field('voice.gpt_live.instructions')
    editor.focus()
    readStatus.mockRejectedValue(new Error('offline'))
    await act(async () => window.dispatchEvent(new Event('focus')))
    await settle()

    expect(readStatus.mock.calls.length).toBeGreaterThan(1)
    expect(field('voice.gpt_live.instructions')).toBe(editor)
    expect(window.document.activeElement).toBe(editor)
    expect(screen.getByRole('button', { name: 'Sign in with ChatGPT' })).toBeTruthy()
  })

  it('keeps Call Type and a focused editor in place when the first good status arrives late', async () => {
    const late = Promise.withResolvers<unknown>()
    readStatus.mockResolvedValueOnce(null).mockReturnValueOnce(late.promise)
    openVoicePage()
    const picker = await waitFor(() => {
      const found = field<HTMLButtonElement>('voice.voice_chat_mode', '[role=combobox]')
      expect(found).toBeTruthy()

      return found
    })
    await settle()

    const editor = field('voice.gemini_live.instructions')
    editor.focus()
    await act(async () => window.dispatchEvent(new Event('focus')))
    // Gemini would now lead the list: the row the reader is in must not be moved for it.
    late.resolve({
      ...nothingSetUp,
      available: true,
      engines: { ...nothingSetUp.engines, 'gemini-live': engine({ api_key: true }) },
      mode: 'gemini-live'
    })
    await statusShown()
    await settle()

    expect(field('voice.voice_chat_mode', '[role=combobox]')).toBe(picker)
    expect(field('voice.gemini_live.instructions')).toBe(editor)
    expect(window.document.activeElement).toBe(editor)
  })

  it('lands a field link while the status is still pending, and holds it when the status arrives', async () => {
    Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
    const slow = Promise.withResolvers<unknown>()
    readStatus.mockReturnValue(slow.promise)
    openVoicePage('/?tab=config:voice&field=voice.gemini_live.google_search')

    await waitFor(() => expect(screen.getByTestId('field-param').textContent).toBe(''), { timeout: 3000 })
    const target = window.document.getElementById('setting-field-voice.gemini_live.google_search')!
    expect(isOpen('gemini-live')).toBe(true)
    expect(window.document.activeElement).toBe(target)

    slow.resolve(nothingSetUp)
    await statusShown()
    await settle()
    expect(isOpen('gemini-live')).toBe(true)
    expect(window.document.activeElement).toBe(target)
  })
})
