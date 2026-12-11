import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { createRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'

import type { ConfigSettings as ConfigSettingsType } from './config-settings'

// The STT provider is a backend-owned key: only its pick (or an owned-key write) saves it, and the
// page shows what the backend has. These tests drive the real page against a fake backend whose
// "disk" the plain save merges into and the pick writes, then assert disk and page agree.

const getHermesConfigRecord = vi.fn()
const saveHermesConfig = vi.fn()
const getToolsetConfig = vi.fn()
const selectToolsetProvider = vi.fn()

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual<typeof ConfigApi>('@/api/config')),
  profileScopeKey: (scope?: unknown) => (typeof scope === 'string' && scope.trim()) || 'default',
  getHermesConfigRecord: (profile?: string) => getHermesConfigRecord(profile),
  getHermesConfigSchema: () => Promise.resolve({ fields: {} }),
  saveHermesConfig: (config: unknown, profile?: string, options?: unknown) =>
    saveHermesConfig(config, profile, options),
  getElevenLabsVoices: () => Promise.resolve({ available: false }),
  getTerminalBackends: () => Promise.resolve({ backends: [] }),
  getStatus: () => Promise.resolve({ config_unset: [] }),
  getToolsetConfig: (name: string, scope?: unknown) => getToolsetConfig(name, scope),
  selectToolsetProvider: (name: string, provider: string, model?: string, scope?: unknown) =>
    selectToolsetProvider(name, provider, model, scope),
  setApiRequestProfile: () => {}
}))

const confirm = vi.fn()

vi.mock('@/store/confirm', () => ({ confirm: (request: unknown) => confirm(request) }))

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

  // Radix Select calls scrollIntoView / pointer-capture APIs jsdom lacks.
  for (const [name, value] of [
    ['scrollIntoView', vi.fn()],
    ['hasPointerCapture', vi.fn(() => false)],
    ['releasePointerCapture', vi.fn()]
  ] as const) {
    Object.defineProperty(Element.prototype, name, { configurable: true, value })
  }
}, 60_000)

const ROWS = { 'Local Whisper': 'local', Groq: 'groq', OpenAI: 'openai', 'Mistral Voxtral': 'mistral' } as const
type RowName = keyof typeof ROWS
const LABELS: Record<string, string> = Object.fromEntries(Object.entries(ROWS).map(([name, value]) => [value, name]))

interface Pick {
  name: RowName
  ok: () => void
  refuse: () => void
}

interface Disk {
  stt: Record<string, unknown>
}

let disk: Disk
let picks: Pick[]
let settled: number

function merge(target: Record<string, unknown>, patch: Record<string, unknown>) {
  for (const [key, value] of Object.entries(patch)) {
    const current = target[key]

    if (value && typeof value === 'object' && !Array.isArray(value) && current && typeof current === 'object') {
      merge(current as Record<string, unknown>, value as Record<string, unknown>)
    } else {
      target[key] = value
    }
  }
}

beforeEach(() => {
  disk = {
    stt: {
      enabled: true,
      provider: 'local',
      language: '',
      providers: { mycmd: { type: 'command', command: 'mycmd {input}' } }
    }
  }
  picks = []
  settled = 0
  getHermesConfigRecord.mockImplementation(async () => structuredClone(disk))
  saveHermesConfig.mockImplementation(async (patch: Record<string, unknown>) => {
    merge(disk as unknown as Record<string, unknown>, structuredClone(patch))

    return { ok: true }
  })
  getToolsetConfig.mockResolvedValue({
    name: 'stt',
    has_category: true,
    selection_keys: ['stt.provider'],
    stt_auto_provider: null,
    providers: Object.entries(ROWS).map(([name, value]) => ({
      name,
      stt_provider: value,
      status: 'ready',
      env_vars: [],
      post_setup: null
    }))
  })
  selectToolsetProvider.mockImplementation(
    (_toolset: string, name: RowName) =>
      new Promise((resolve, reject) =>
        picks.push({
          name,
          ok: () => {
            disk.stt.provider = ROWS[name]
            resolve({ ok: true, name: 'stt', provider: name, written: { 'stt.provider': ROWS[name] } })
          },
          refuse: () => reject(new Error(`${name} refused`))
        })
      )
  )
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

async function providerBox(): Promise<HTMLElement> {
  return waitFor(() => {
    const box = screen.queryAllByRole('combobox').find(el => el.closest('[id="setting-field-stt.provider"]'))

    if (!box) {
      throw new Error('no stt.provider picker yet')
    }

    return box
  })
}

async function pick(name: RegExp) {
  fireEvent.pointerDown(await providerBox(), { button: 0, ctrlKey: false, pointerType: 'mouse' })
  fireEvent.click(await screen.findByRole('option', { name }))
}

async function typeLanguage(value: string) {
  const input = await waitFor(() => {
    const found = screen.queryAllByRole('textbox').find(el => el.closest('[id="setting-field-stt.language"]'))

    if (!found) {
      throw new Error('no stt.language field yet')
    }

    return found
  })

  fireEvent.change(input, { target: { value } })
}

/** Resolve the oldest pick still open (it starts once the one before it has resolved); returns its row. */
async function settleNext(ok: boolean): Promise<RowName> {
  const index = settled
  await waitFor(() => expect(picks.length).toBeGreaterThan(index))
  settled += 1
  ;(ok ? picks[index].ok : picks[index].refuse)()

  return picks[index].name
}

const pause = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

/** Everything has landed: no pick open, no autosave pending. */
async function quiesce() {
  await pause(800)
  await waitFor(() => expect(picks.length).toBe(settled))
  await pause(100)
}

const sentProvider = () =>
  saveHermesConfig.mock.calls.some(([patch]) => {
    const stt = (patch as { stt?: Record<string, unknown> }).stt

    return Boolean(stt && 'provider' in stt)
  })

async function expectPageShowsDisk() {
  await waitFor(async () => expect((await providerBox()).textContent).toContain(LABELS[String(disk.stt.provider)]))
}

describe('the STT provider is written only by the backend', () => {
  it('S5: a refused pick with an edit queued behind it never reaches disk', async () => {
    renderVoiceSettings()
    await expectPageShowsDisk()
    await pick(/Groq/)
    await waitFor(() => expect(picks).toHaveLength(1))
    await typeLanguage('en')
    await pause(800)
    await settleNext(false)
    await quiesce()

    expect(disk.stt).toMatchObject({ provider: 'local', language: 'en' })
    expect(sentProvider()).toBe(false)
    await expectPageShowsDisk()
  })

  it('S2b: Groq ok, then OpenAI and Mistral refused, with an edit queued, ends on Groq', async () => {
    renderVoiceSettings()
    await expectPageShowsDisk()
    await pick(/Groq/)
    await waitFor(() => expect(picks).toHaveLength(1))
    await pick(/OpenAI/)
    await pick(/Mistral/)
    await typeLanguage('fr')
    await pause(800)
    await settleNext(true)
    await settleNext(false)
    await settleNext(false)
    await quiesce()

    expect(disk.stt).toMatchObject({ provider: 'groq', language: 'fr' })
    expect(sentProvider()).toBe(false)
    await expectPageShowsDisk()
  })

  it('of two accepted picks with an edit between them, the later one stays', async () => {
    renderVoiceSettings()
    await expectPageShowsDisk()
    await pick(/Groq/)
    await waitFor(() => expect(picks).toHaveLength(1))
    await pick(/OpenAI/)
    await settleNext(true)
    await typeLanguage('en')
    await pause(800)
    await settleNext(true)
    await quiesce()

    expect(disk.stt).toMatchObject({ provider: 'openai', language: 'en' })
    expect(sentProvider()).toBe(false)
    await expectPageShowsDisk()
  })

  it('a config.yaml command provider chosen while a pick is in flight is written after it', async () => {
    renderVoiceSettings()
    await expectPageShowsDisk()
    await pick(/Groq/)
    await waitFor(() => expect(picks).toHaveLength(1))
    await pick(/mycmd/i)
    await settleNext(true)
    await quiesce()

    expect(disk.stt.provider).toBe('mycmd')
    await waitFor(async () => expect((await providerBox()).textContent).toMatch(/mycmd/i))
  })

  it('settings imported while a pick is in flight write their provider after it', async () => {
    const { container } = renderVoiceSettings()
    await expectPageShowsDisk()
    await pick(/Groq/)
    await waitFor(() => expect(picks).toHaveLength(1))
    await pick(/OpenAI/)
    await settleNext(true)
    await waitFor(() => expect(picks).toHaveLength(2))

    const file = new File(
      [JSON.stringify({ stt: { enabled: true, provider: 'groq', language: 'de' } })],
      'settings.json',
      {
        type: 'application/json'
      }
    )
    fireEvent.change(container.querySelector('input[type="file"]') as HTMLInputElement, { target: { files: [file] } })
    await pause(50)
    await settleNext(true)
    await quiesce()

    expect(disk.stt).toMatchObject({ provider: 'groq', language: 'de' })
    await expectPageShowsDisk()
  })

  it('an import the user cancels changes neither the provider nor anything else', async () => {
    disk = { ...disk, toolsets: ['terminal'] } as Disk
    confirm.mockResolvedValue(false)
    const { container } = renderVoiceSettings()
    await expectPageShowsDisk()

    // Clearing Enabled Toolsets asks first; cancelling must stop the provider write too.
    const file = new File(
      [JSON.stringify({ stt: { enabled: true, provider: 'groq' }, toolsets: [] })],
      'settings.json',
      {
        type: 'application/json'
      }
    )
    fireEvent.change(container.querySelector('input[type="file"]') as HTMLInputElement, { target: { files: [file] } })
    await waitFor(() => expect(confirm).toHaveBeenCalled())
    await quiesce()

    expect(saveHermesConfig).not.toHaveBeenCalled()
    expect(disk.stt.provider).toBe('local')
    await expectPageShowsDisk()
  })

  it('over random interleavings of picks (accepted or refused) and edits, disk holds the last accepted pick and the page shows disk', async () => {
    // A small seeded PRNG keeps every run reproducible.
    let seed = 0x5eed

    const random = () => {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff

      return seed / 0x7fffffff
    }

    const names = Object.keys(ROWS) as RowName[]
    let picked = 0
    let refused = 0

    for (let run = 0; run < 8; run += 1) {
      disk = { stt: { enabled: true, provider: 'local', language: '' } }
      picks = []
      settled = 0
      saveHermesConfig.mockClear()
      const { unmount } = renderVoiceSettings()
      await expectPageShowsDisk()

      let expected = 'local'
      let language = ''
      const outcomes: boolean[] = []

      const settle = async () => {
        const ok = outcomes[settled]
        const name = await settleNext(ok)

        if (ok) {
          expected = ROWS[name]
        }
      }

      for (let step = 0; step < 6; step += 1) {
        const roll = random()

        if (roll < 0.45) {
          // Choosing what the picker already shows is no pick at all.
          const shown = (await providerBox()).textContent ?? ''
          const choices = names.filter(candidate => !shown.includes(candidate))
          const name = choices[Math.floor(random() * choices.length)]
          outcomes.push(random() < 0.6)
          picked += 1
          refused += outcomes.at(-1) ? 0 : 1
          await pick(new RegExp(`^${name}`))
        } else if (roll < 0.75) {
          language = ['en', 'fr', 'de', 'ja'][Math.floor(random() * 4)]
          await typeLanguage(language)
        } else if (settled < outcomes.length) {
          await settle()
        }

        await pause(Math.floor(random() * 700))
      }

      while (settled < outcomes.length) {
        await settle()
      }

      await quiesce()

      expect({ run, provider: disk.stt.provider }).toEqual({ run, provider: expected })
      expect({ run, language: disk.stt.language }).toEqual({ run, language })
      expect({ run, sent: sentProvider() }).toEqual({ run, sent: false })
      await expectPageShowsDisk()
      unmount()
    }

    // The interleavings exercised both outcomes.
    expect(picked).toBeGreaterThan(8)
    expect(refused).toBeGreaterThan(1)
  }, 120_000)
})
