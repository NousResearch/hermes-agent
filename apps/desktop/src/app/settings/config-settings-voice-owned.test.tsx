import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { createRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ConfigApi from '@/api/config'
import type * as NotificationsApi from '@/store/notifications'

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
const notifyError = vi.fn()

vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<typeof NotificationsApi>()),
  notifyError: (...args: unknown[]) => notifyError(...args)
}))

vi.mock('@/store/confirm', () => ({ confirm: (request: unknown) => confirm(request) }))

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

  // Radix Select calls scrollIntoView / pointer-capture APIs jsdom lacks.
  for (const [name, value] of [
    ['scrollIntoView', vi.fn()],
    ['hasPointerCapture', vi.fn(() => false)],
    ['releasePointerCapture', vi.fn()]
  ] as const) {
    Object.defineProperty(Element.prototype, name, { configurable: true, value })
  }
}, 60_000)

const ROWS = { 'Local transcription': 'local', Groq: 'groq', OpenAI: 'openai', 'Mistral Voxtral': 'mistral' } as const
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
  confirm.mockReset()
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
  saveHermesConfig.mockImplementation(
    async (patch: Record<string, unknown>, _profile?: string, options?: { unset?: string[][] }) => {
      // As PUT /api/config: unset paths are removed first, then the patch is merged.
      for (const path of options?.unset ?? []) {
        const parent = path
          .slice(0, -1)
          .reduce<Record<string, unknown> | undefined>(
            (node, key) => node?.[key] as Record<string, unknown> | undefined,
            disk as unknown as Record<string, unknown>
          )
        delete parent?.[path.at(-1) as string]
      }

      merge(disk as unknown as Record<string, unknown>, structuredClone(patch))

      return { ok: true }
    }
  )
  getToolsetConfig.mockImplementation(async () => ({
    name: 'stt',
    has_category: true,
    selection_keys: ['stt.provider'],
    // As the backend: an unset provider is autodetect, and it is off with speech-to-text off.
    stt_auto_provider: disk.stt.provider ? null : disk.stt.enabled === false ? 'disabled' : 'groq',
    providers: Object.entries(ROWS).map(([name, value]) => ({
      name,
      stt_provider: value,
      status: 'ready',
      env_vars: [],
      post_setup: null
    }))
  }))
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

let lastClient: QueryClient

function renderVoiceSettings() {
  const client = (lastClient = new QueryClient({ defaultOptions: { queries: { retry: false } } }))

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
  const provider = disk.stt.provider

  await waitFor(async () =>
    expect((await providerBox()).textContent).toContain(provider ? LABELS[String(provider)] : 'Automatic: Groq')
  )
}

async function importFile(container: HTMLElement, imported: unknown) {
  const file = new File([JSON.stringify(imported)], 'settings.json', { type: 'application/json' })
  fireEvent.change(container.querySelector('input[type="file"]') as HTMLInputElement, { target: { files: [file] } })
  await pause(50)
}

async function languageInput(): Promise<HTMLElement> {
  return waitFor(() => {
    const found = screen.queryAllByRole('textbox').find(el => el.closest('[id="setting-field-stt.language"]'))

    if (!found) {
      throw new Error('no stt.language field yet')
    }

    return found
  })
}

/** A small seeded PRNG keeps every interleaving reproducible. */
function seededRandom(start: number) {
  let seed = start

  return () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff

    return seed / 0x7fffffff
  }
}

const LANGUAGES = ['en', 'fr', 'de', 'ja']

interface Interleaving {
  /** Owned writes in the order they were asked for: a pick (by row and outcome) or an import's value. */
  asked: ({ row: RowName; ok: boolean } | { value: unknown })[]
  container: HTMLElement
  language: string
  outcomes: boolean[]
  random: () => number
  ran: { imports: number; picks: number; refused: number; rereads: number; stale: number }
}

const choose = <T,>(model: Interleaving, items: readonly T[]) => items[Math.floor(model.random() * items.length)]

/** The provider the owned writes leave on disk: the last accepted one, in ask order. */
function lastAccepted(model: Interleaving): unknown {
  return model.asked.reduce<unknown>(
    (current, write) => ('value' in write ? (write.value ?? null) : write.ok ? ROWS[write.row] : current),
    'local'
  )
}

async function pickStep(model: Interleaving) {
  const shown = (await providerBox()).textContent ?? ''
  const row = choose(
    model,
    (Object.keys(ROWS) as RowName[]).filter(candidate => !shown.includes(candidate))
  )
  const ok = model.random() < 0.6
  model.outcomes.push(ok)
  model.asked.push({ ok, row })
  model.ran.picks += 1
  model.ran.refused += ok ? 0 : 1
  await pick(new RegExp(`^${row}`))
}

async function editStep(model: Interleaving) {
  model.language = choose(model, LANGUAGES)
  await typeLanguage(model.language)
}

/** A stale handler: an edit fired the moment a pick's answer lands, before React re-renders. */
async function staleEditStep(model: Interleaving) {
  if (settled >= model.outcomes.length) {
    return
  }

  const input = await languageInput()
  await settleNext(model.outcomes[settled])

  for (let i = 0; i < 30; i += 1) {
    await Promise.resolve()
  }

  model.language = choose(model, LANGUAGES)
  fireEvent.change(input, { target: { value: model.language } })
  model.ran.stale += 1
}

async function rereadStep(model: Interleaving) {
  await lastClient.invalidateQueries()
  model.ran.rereads += 1
}

/** An import with the provider present, absent, or explicitly null. */
async function importStep(model: Interleaving) {
  const kind = choose(model, ['present', 'absent', 'null'] as const)
  model.language = choose(model, LANGUAGES)
  const stt: Record<string, unknown> = { enabled: true, language: model.language }

  if (kind !== 'absent') {
    stt.provider = kind === 'null' ? null : ROWS[choose(model, Object.keys(ROWS) as RowName[])]
    model.asked.push({ value: stt.provider })
  }

  model.ran.imports += 1
  await importFile(model.container, { stt })
}

async function settleStep(model: Interleaving) {
  if (settled < model.outcomes.length) {
    await settleNext(model.outcomes[settled])
  }
}

/** Step kinds by cumulative probability. */
const STEPS: [number, (model: Interleaving) => Promise<void>][] = [
  [0.3, pickStep],
  [0.45, editStep],
  [0.55, staleEditStep],
  [0.65, rereadStep],
  [0.8, importStep],
  [1.01, settleStep]
]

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

  it('A: an import without stt leaves the provider on disk', async () => {
    const { container } = renderVoiceSettings()
    await expectPageShowsDisk()
    await importFile(container, { display: { compact: true } })
    await quiesce()

    expect(disk.stt.provider).toBe('local')
    expect(saveHermesConfig.mock.calls.some(([, , options]) => (options?.unset ?? []).length > 0)).toBe(false)
  })

  it('B: an import with stt but no provider leaves the provider on disk', async () => {
    const { container } = renderVoiceSettings()
    await expectPageShowsDisk()
    await importFile(container, { stt: { enabled: true, language: 'de' } })
    await quiesce()

    expect(disk.stt).toMatchObject({ provider: 'local', language: 'de' })
    expect(sentProvider()).toBe(false)
  })

  it('an import writes its provider when the file changed behind a page that already shows it', async () => {
    const { container } = renderVoiceSettings()
    await expectPageShowsDisk()
    disk.stt.provider = 'groq'
    await importFile(container, { stt: { provider: 'local' } })
    await quiesce()

    expect(disk.stt.provider).toBe('local')
    await expectPageShowsDisk()
  })

  it('an import that sets the provider to null unsets it', async () => {
    const { container } = renderVoiceSettings()
    await expectPageShowsDisk()
    await importFile(container, { stt: { provider: null } })
    await quiesce()

    expect('provider' in disk.stt).toBe(false)
    await expectPageShowsDisk()
  })

  it('C: an edit built from the page before an accepted pick re-rendered never reverts it', async () => {
    renderVoiceSettings()
    await expectPageShowsDisk()
    const input = await languageInput()
    await pick(/Groq/)
    await waitFor(() => expect(picks).toHaveLength(1))
    await settleNext(true)

    // The pick's answer has reached the draft, but React has not re-rendered the input yet.
    for (let i = 0; i < 30; i += 1) {
      await Promise.resolve()
    }

    fireEvent.change(input, { target: { value: 'en' } })
    await quiesce()

    expect(disk.stt).toMatchObject({ provider: 'groq', language: 'en' })
    expect(sentProvider()).toBe(false)
    await expectPageShowsDisk()
  })

  it('an import confirmed after a pick landed (stale confirm) keeps the pick when it names no provider', async () => {
    disk = { ...disk, toolsets: ['terminal'] } as Disk
    let answer: (ok: boolean) => void = () => {}
    confirm.mockImplementation(() => new Promise(resolve => (answer = resolve)))
    const { container } = renderVoiceSettings()
    await expectPageShowsDisk()
    await importFile(container, { stt: { language: 'de' }, toolsets: [] })
    await waitFor(() => expect(confirm).toHaveBeenCalled())
    await pick(/Groq/)
    await settleNext(true)
    await pause(100)
    answer(true)
    await quiesce()

    expect(disk.stt).toMatchObject({ provider: 'groq', language: 'de' })
    await expectPageShowsDisk()
  })

  it('F: an import naming the in-flight pick still lands when that pick is refused', async () => {
    const { container } = renderVoiceSettings()
    await expectPageShowsDisk()
    await pick(/Groq/)
    await waitFor(() => expect(picks).toHaveLength(1))
    await importFile(container, { stt: { enabled: true, provider: 'groq', language: 'de' } })
    await settleNext(false)
    await quiesce()

    expect(disk.stt).toMatchObject({ provider: 'groq', language: 'de' })
    await expectPageShowsDisk()
  })

  it('turning speech-to-text off on the page refreshes the Automatic label', async () => {
    delete disk.stt.provider
    const { container } = renderVoiceSettings()
    await expectPageShowsDisk()
    const toggle = await waitFor(() => {
      const found = container.querySelector('[id="setting-field-stt.enabled"] [role="switch"]')

      if (!found) {
        throw new Error('no stt.enabled switch yet')
      }

      return found
    })
    fireEvent.click(toggle)
    await quiesce()

    expect(disk.stt.enabled).toBe(false)
    await waitFor(async () => expect((await providerBox()).textContent).toBe('Automatic (speech-to-text is off)'))
  })

  it('a refused command-provider write says so and leaves the page on disk', async () => {
    renderVoiceSettings()
    await expectPageShowsDisk()
    saveHermesConfig.mockImplementationOnce(async () => ({ ok: false }))
    await pick(/mycmd/i)
    await quiesce()

    expect(disk.stt.provider).toBe('local')
    await waitFor(() => expect(notifyError).toHaveBeenCalled())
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

  it('over random interleavings of picks, edits, stale edits, re-reads and imports, disk holds the last accepted owned write and the page shows disk', async () => {
    const random = seededRandom(0x5eed)
    const ran = { imports: 0, picks: 0, refused: 0, rereads: 0, stale: 0 }

    for (let run = 0; run < 10; run += 1) {
      disk = { stt: { enabled: true, provider: 'local', language: '' } }
      picks = []
      settled = 0
      saveHermesConfig.mockClear()
      const { container, unmount } = renderVoiceSettings()
      await expectPageShowsDisk()

      const model: Interleaving = { asked: [], container, language: '', outcomes: [], random, ran }

      for (let step = 0; step < 8; step += 1) {
        const roll = random()
        await STEPS.find(([upTo]) => roll < upTo)![1](model)
        await pause(Math.floor(random() * 600))
      }

      while (settled < model.outcomes.length) {
        await settleNext(model.outcomes[settled])
      }

      await quiesce()

      expect({ run, provider: disk.stt.provider ?? null }).toEqual({ run, provider: lastAccepted(model) })
      expect({ run, language: disk.stt.language }).toEqual({ run, language: model.language })
      await expectPageShowsDisk()
      unmount()
    }

    // The interleavings exercised every kind of step.
    expect(ran.picks).toBeGreaterThan(8)
    expect(ran.refused).toBeGreaterThan(1)
    expect(ran.imports).toBeGreaterThan(3)
    expect(ran.rereads).toBeGreaterThan(1)
    expect(ran.stale).toBeGreaterThan(0)
  }, 180_000)
})
