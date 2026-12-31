import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getAllSessionMessages, getLatestSessionMessages } from '@/hermes'
import { resolveTranslations } from '@/i18n/registry'
import { setRuntimeI18nLocale } from '@/i18n/runtime'
import { toChatMessages } from '@/lib/chat-messages'
import { rememberDesktopCommandsCatalog, resolveDesktopCommand } from '@/lib/desktop-slash-commands'
import { runExportProfileFlow, runImportProfileFlow } from '@/store/profile-share'
import { $connection } from '@/store/session'
import { dropSessionState } from '@/store/session-states'

import { useHermesConfig } from '../use-hermes-config'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'
import { formatHistory } from './slash-desktop-commands'

// T11 (#134889): Desktop commands the shared gateway refused as `slash.exec`, or that Desktop never
// offered, run on the owner's existing verbs instead.

const rest = vi.hoisted(() => ({ rows: [] as unknown[] }))

vi.mock('@/hermes', () => ({
  getAllSessionMessages: vi.fn(async () => ({ messages: rest.rows, session_id: 'session' })),
  getLatestSessionMessages: vi.fn(async () => ({ messages: rest.rows, session_id: 'session' })),
  getOlderSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getHermesConfig: vi.fn(async () => ({ display: { timestamps: false } })),
  getHermesConfigDefaults: vi.fn(async () => ({})),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  TOOL_OUTPUT_PREVIEW_CHARS: 2048,
  transcribeAudio: vi.fn()
}))

vi.mock('@/store/profile-share', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  runExportProfileFlow: vi.fn(async () => undefined),
  runImportProfileFlow: vi.fn(async () => undefined)
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

// The wording the active shell renders (the redesign by default).
const copy = resolveTranslations('en').promptNotices.desktopCommands

type Responder = (method: string, params?: Record<string, unknown>) => unknown

function gateway(respond: Responder) {
  return vi.fn(async (method: string, params?: Record<string, unknown>) => (respond(method, params) ?? {}) as never)
}

async function mount(requestGateway: ReturnType<typeof gateway>, seedMessages?: unknown[]) {
  let handle: HarnessHandle | null = null
  await actRender(
    <Harness
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway}
      seedMessages={seedMessages}
    />
  )

  return handle!
}

const callsOf = (requestGateway: ReturnType<typeof gateway>, method: string) =>
  requestGateway.mock.calls.filter(([name]) => name === method).map(([, params]) => params)

const renderedText = (handle: HarnessHandle) =>
  handle
    .state()
    .messages.flatMap(message => message.parts.map(part => ('text' in part ? String(part.text) : '')))
    .join('\n')

beforeEach(() => {
  clearSingleFlightSessionResumeState()
  vi.mocked(runExportProfileFlow).mockClear()
  vi.mocked(runImportProfileFlow).mockClear()
  $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as never)
})

afterEach(() => {
  rest.rows = []
  cleanup()
  $connection.set(null)
  dropSessionState(RUNTIME_SESSION_ID)
  vi.restoreAllMocks()
})

const CHECKPOINTS = {
  enabled: true,
  checkpoints: [
    { hash: 'aaaa1111', timestamp: '2026-10-18T10:00:00', message: 'before write_file' },
    { hash: 'bbbb2222', timestamp: '2026-10-18T09:00:00', message: 'before patch' }
  ]
}

describe('/rollback', () => {
  it('lists checkpoints through rollback.list', async () => {
    const requestGateway = gateway(method => (method === 'rollback.list' ? CHECKPOINTS : undefined))
    const handle = await mount(requestGateway)

    await handle.submitText('/rollback')

    expect(callsOf(requestGateway, 'rollback.list')).toEqual([{ session_id: RUNTIME_SESSION_ID }])
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    const text = renderedText(handle)
    expect(text).toContain('1. aaaa1111')
    expect(text).toContain('before patch')
  })

  it('says checkpoints are off when the owner reports them disabled', async () => {
    const requestGateway = gateway(method =>
      method === 'rollback.list' ? { enabled: false, checkpoints: [] } : undefined
    )

    const handle = await mount(requestGateway)

    await handle.submitText('/rollback list')

    expect(renderedText(handle)).toMatch(/checkpoints are not enabled/i)
  })

  it('restores checkpoint N (with --all and a file) through rollback.restore', async () => {
    const requestGateway = gateway(method =>
      method === 'rollback.restore' ? { success: true, restored_to: 'aaaa1111', history_removed: 2 } : undefined
    )

    const handle = await mount(requestGateway)

    await handle.submitText('/rollback 1 --all')
    await handle.submitText('/rollback 2 src/app.py')

    expect(callsOf(requestGateway, 'rollback.restore')).toEqual([
      { session_id: RUNTIME_SESSION_ID, hash: '1', all: true },
      { session_id: RUNTIME_SESSION_ID, hash: '2', file_path: 'src/app.py' }
    ])
    expect(renderedText(handle)).toContain('aaaa1111')
  })

  it('shows a failed restore as an error, and diffs through rollback.diff', async () => {
    const requestGateway = gateway(method => {
      if (method === 'rollback.restore') {
        return { success: false, error: 'Invalid checkpoint number. Use 1-2.' }
      }

      if (method === 'rollback.diff') {
        return { stat: ' a.py | 2 +-', diff: '-old\n+new' }
      }
    })

    const handle = await mount(requestGateway)

    await handle.submitText('/rollback 9')
    await handle.submitText('/rollback diff 1')

    expect(callsOf(requestGateway, 'rollback.diff')).toEqual([{ session_id: RUNTIME_SESSION_ID, hash: '1' }])
    const text = renderedText(handle)
    expect(text).toContain('Invalid checkpoint number')
    expect(text).toContain('+new')
  })

  it('reloads the transcript after a restore that rewound history, but not after a file-only restore', async () => {
    const rows = [
      { role: 'user', content: 'KEPT QUESTION', row_id: 1 },
      { role: 'assistant', content: 'KEPT ANSWER', row_id: 2 },
      { role: 'user', content: 'REMOVED QUESTION', row_id: 3 },
      { role: 'assistant', content: 'REMOVED ANSWER', row_id: 4 }
    ]

    const requestGateway = gateway((method, params) => {
      if (method === 'rollback.restore') {
        return params?.file_path
          ? { success: true, restored_to: 'bbbb2222' }
          : { success: true, restored_to: 'aaaa1111', history_removed: 2 }
      }
    })

    rest.rows = rows.slice(0, 2)

    const handle = await mount(requestGateway, toChatMessages(rows as never))

    await handle.submitText('/rollback 1 src/app.py')
    expect(callsOf(requestGateway, 'session.resume')).toEqual([])
    expect(renderedText(handle)).toContain('REMOVED QUESTION')

    vi.mocked(getLatestSessionMessages).mockClear()
    await handle.submitText('/rollback 1')
    expect(callsOf(requestGateway, 'session.resume')).toEqual([])
    expect(vi.mocked(getLatestSessionMessages)).toHaveBeenCalledTimes(1)
    const text = renderedText(handle)
    expect(text).toContain('KEPT ANSWER')
    expect(text).not.toContain('REMOVED QUESTION')
    expect(text).not.toContain('REMOVED ANSWER')
    expect(text).toContain(copy.rewound('2'))
  })
})

describe('/agents', () => {
  it("reads this session's subagents and background processes from the owner", async () => {
    const requestGateway = gateway(method => {
      if (method === 'subagent.list') {
        return {
          subagents: [{ subagent_id: 'sa-1', depth: 1, goal: 'research the API', status: 'running', tool_count: 3 }]
        }
      }

      if (method === 'process.list') {
        return { processes: [{ session_id: 'proc_1', command: 'npm run dev', status: 'running' }] }
      }
    })

    const handle = await mount(requestGateway)

    await handle.submitText('/tasks')

    expect(callsOf(requestGateway, 'subagent.list')).toEqual([{ session_id: RUNTIME_SESSION_ID }])
    expect(callsOf(requestGateway, 'process.list')).toEqual([{ session_id: RUNTIME_SESSION_ID }])
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    const text = renderedText(handle)
    expect(text).toContain('research the API')
    expect(text).toContain('npm run dev')
  })

  it('says nothing is running when both lists are empty', async () => {
    const requestGateway = gateway(method =>
      method === 'subagent.list' ? { subagents: [] } : method === 'process.list' ? { processes: [] } : undefined
    )

    const handle = await mount(requestGateway)

    await handle.submitText('/agents')

    expect(renderedText(handle)).toMatch(/no active subagents or background processes/i)
  })
})

describe('/config', () => {
  it("shows the profile's client config projection from config.get", async () => {
    const requestGateway = gateway(method =>
      method === 'config.get' ? { config: { display: { skin: 'mono', timestamps: true }, voice: {} } } : undefined
    )

    const handle = await mount(requestGateway)

    await handle.submitText('/config')

    expect(callsOf(requestGateway, 'config.get')).toEqual([{ session_id: RUNTIME_SESSION_ID, key: 'full' }])
    const text = renderedText(handle)
    expect(text).toContain('skin: mono')
    // An empty section (the live projection always carries `voice: {}`) prints no dangling header.
    expect(text).not.toContain('voice:')
    expect(text).toContain(copy.configFooter)
  })

  it('renders the canonical projection in full', async () => {
    const requestGateway = gateway(method =>
      method === 'config.get'
        ? {
            config: {
              display: { skin: 'mono', timestamps: true, details_mode: 'collapsed' },
              approvals: { mode: 'manual', timeout: 60 },
              paste_collapse_threshold: 5,
              paste_collapse_char_threshold: 800,
              voice: { record_key: 'ctrl+b', submit_mode: 'auto' }
            }
          }
        : undefined
    )

    const handle = await mount(requestGateway)

    await handle.submitText('/config')

    const text = renderedText(handle)

    for (const line of [
      'skin: mono',
      'timestamps: true',
      'details_mode: collapsed',
      'mode: manual',
      'timeout: 60',
      'paste_collapse_threshold: 5',
      'paste_collapse_char_threshold: 800',
      'record_key: ctrl+b',
      'submit_mode: auto'
    ]) {
      expect(text).toContain(line)
    }
  })

  it('fails closed on a legacy raw config: only the canonical allowlist renders', async () => {
    // A standalone `hermes serve` answers config.get key=full with the raw effective config.
    const S = 'PROBE-SECRET'

    const requestGateway = gateway(method =>
      method === 'config.get'
        ? {
            config: {
              model: { default: 'm', api_key: S },
              providers: { p: { 'api-key': S } },
              custom_providers: [{ name: 'c', api_key: S }],
              mcp_servers: {
                s: { headers: { Authorization: `Bearer ${S}`, 'X-Api-Key': S, Cookie: `sid=${S}` }, env: { X: S } }
              },
              FAL_KEY: S,
              browser: { cdp_url: `ws://u:${S}@127.0.0.1:9222/`, session_key: S },
              terminal: {
                ssh_private_key: S,
                docker_shared_container_key: S,
                docker_env: { DB_PASS: S, MY_CREDENTIALS: S }
              },
              tools: { web: { key: S, bearer: S, jwt: S, passwd: S, backend: 'x' } },
              platforms: { hooks: [{ url: 'https://h', auth: `Bearer ${S}` }] },
              display: {
                skin: 'mono',
                'api-key': S,
                key: S,
                bearer: S,
                jwt: S,
                passwd: S,
                session_key: S,
                headers: { Authorization: S, 'X-Api-Key': S, Cookie: S },
                image_url: `https://user:${S}@example.com/x`,
                list: [{ auth: `Bearer ${S}`, keep: 'ok', url: `https://u:${S}@h.example/` }]
              },
              voice: { record_key: 'ctrl+b', api_key: S, provider: 'openai' }
            }
          }
        : undefined
    )

    const handle = await mount(requestGateway)

    await handle.submitText('/config')

    const text = renderedText(handle)
    expect(text).toContain('skin: mono')
    expect(text).toContain('record_key: ctrl+b')
    expect(text).toContain('https://example.com/x')
    expect(text).toContain('"keep":"ok"')
    expect(text).not.toContain(S)
    expect(text).not.toContain('provider: openai')
    expect(text).not.toContain('backend: x')
    expect(text).not.toMatch(
      /^\s*(model|providers|custom_providers|mcp_servers|FAL_KEY|browser|terminal|tools|platforms):/m
    )
  })
})

describe('/history', () => {
  it("renders the owner's transcript snapshot", async () => {
    rest.rows = [
      { role: 'user', content: 'first question', id: 1 },
      { role: 'assistant', content: [{ type: 'text', text: 'first answer' }], id: 2 },
      { role: 'tool', content: 'tool noise', id: 3 }
    ]

    const requestGateway = gateway(() => undefined)

    const handle = await mount(requestGateway)

    await handle.submitText('/history')

    // History is a paginated REST read: no session.resume at all (no inlined transcript, no 4130, no attach).
    expect(callsOf(requestGateway, 'session.resume')).toEqual([])
    expect(vi.mocked(getAllSessionMessages)).toHaveBeenCalledWith(
      'rt-abc123',
      undefined,
      expect.objectContaining({ omitToolOutputs: true })
    )
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    const text = renderedText(handle)
    expect(text).toContain(`${copy.historyYou}: first question`)
    expect(text).toContain(`${copy.historyHermes}: first answer`)
    expect(text).not.toContain('tool noise')
  })

  it('prints the owner snapshot when the paged read cannot finish, as in a large compacted coding chat', async () => {
    vi.mocked(getAllSessionMessages).mockRejectedValueOnce(new Error('Session transcript exceeds the safe-load limit'))

    const requestGateway = gateway(method =>
      method === 'session.resume'
        ? {
            messages: [
              { role: 'assistant', content: 'summary 9', row_id: 20810 },
              { role: 'user', content: 'newest', row_id: 20811 },
              { role: 'assistant', content: 'latest reply', row_id: 20812 }
            ]
          }
        : undefined
    )

    const handle = await mount(requestGateway)
    await handle.submitText('/history')

    expect(callsOf(requestGateway, 'session.resume')).toEqual([{ session_id: RUNTIME_SESSION_ID }])
    const text = renderedText(handle)
    expect(text).toContain(`${copy.historyYou}: newest`)
    expect(text).toContain(`${copy.historyHermes}: latest reply`)
    expect(text).not.toContain('error:')
  })

  it('uses the transcript projection: archived turns shown, hidden rows skipped, display_content preferred', () => {
    const history = formatHistory([
      { role: 'user', content: 'ARCHIVED QUESTION', archived: true, row_id: 1 },
      { role: 'assistant', content: 'ARCHIVED ANSWER', archived: true, row_id: 2 },
      { role: 'user', content: 'MODEL ONLY HEARTBEAT', display_kind: 'hidden', row_id: 3 },
      { role: 'user', content: 'MODEL ONLY SKILL BODY', display_content: '/skill question', row_id: 4 },
      { role: 'assistant', content: 'VISIBLE ANSWER', row_id: 5 }
    ] as never)

    expect(history).toContain(`${copy.historyYou}: ARCHIVED QUESTION`)
    expect(history).toContain(`${copy.historyHermes}: ARCHIVED ANSWER`)
    expect(history).toContain(`${copy.historyYou}: /skill question`)
    expect(history).toContain(`${copy.historyHermes}: VISIBLE ANSWER`)
    expect(history).not.toContain('MODEL ONLY')
  })
})

describe('/save writes on the Electron side', () => {
  it('asks the owner for the rendered file (session.export) and saves it through the main process', async () => {
    const saveTextFileAs = vi.fn(async () => ({ saved: true, path: '/home/u/Documents/notes.md' }))

    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { saveTextFileAs }

    const requestGateway = gateway(method =>
      method === 'session.export'
        ? { format: 'md', filename: 'hermes_session_s1.md', content: '# transcript' }
        : undefined
    )

    const handle = await mount(requestGateway)

    await handle.submitText('/save md notes.md redact')

    expect(callsOf(requestGateway, 'session.export')).toEqual([
      { session_id: RUNTIME_SESSION_ID, format: 'md', redact: true }
    ])
    expect(callsOf(requestGateway, 'session.save')).toEqual([])
    expect(saveTextFileAs).toHaveBeenCalledWith(
      expect.objectContaining({ content: '# transcript', defaultPath: 'notes.md' })
    )
    expect(renderedText(handle)).toContain(copy.savedTo('/home/u/Documents/notes.md'))
  })

  it('defaults to json and the owner filename, and reports a cancelled dialog', async () => {
    const saveTextFileAs = vi.fn(async () => ({ saved: false, canceled: true }))

    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { saveTextFileAs }

    const requestGateway = gateway(method =>
      method === 'session.export' ? { format: 'json', filename: 'hermes_session_s1.json', content: '{}' } : undefined
    )

    const handle = await mount(requestGateway)

    await handle.submitText('/save')

    expect(callsOf(requestGateway, 'session.export')).toEqual([{ session_id: RUNTIME_SESSION_ID, format: 'json' }])
    expect(saveTextFileAs).toHaveBeenCalledWith(expect.objectContaining({ defaultPath: 'hermes_session_s1.json' }))
    expect(renderedText(handle)).toContain(copy.saveCancelled)
  })

  it('HADESK-138: falls back to a browser Blob download when saveTextFileAs is unavailable', async () => {
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {}
    const createObjectURL = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:test-export')
    const revokeObjectURL = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => undefined)
    const clicks: string[] = []
    const origCreate = document.createElement.bind(document)
    const createElement = vi.spyOn(document, 'createElement').mockImplementation(((tag: string) => {
      const el = origCreate(tag)

      if (tag === 'a') {
        el.click = () => clicks.push((el as HTMLAnchorElement).download)
      }

      return el
    }) as typeof document.createElement)

    try {
      const requestGateway = gateway(method =>
        method === 'session.export' ? { format: 'md', filename: 'chat.md', content: '# transcript' } : undefined
      )
      const handle = await mount(requestGateway)

      await handle.submitText('/save md')

      expect(createObjectURL).toHaveBeenCalledTimes(1)
      expect(clicks).toEqual(['chat.md'])
      expect(revokeObjectURL).toHaveBeenCalledWith('blob:test-export')
      expect(renderedText(handle)).toContain(copy.savedTo('chat.md'))
    } finally {
      createObjectURL.mockRestore()
      revokeObjectURL.mockRestore()
      createElement.mockRestore()
    }
  })

  it('falls back to the legacy host save only for a plain /save, and says where it wrote', async () => {
    const requestGateway = gateway(method => {
      if (method === 'session.export') {
        throw Object.assign(new Error('Method not found'), { code: -32601 })
      }

      if (method === 'session.save') {
        return { file: '/gateway/saved/raw.json' }
      }
    })

    const handle = await mount(requestGateway)

    await handle.submitText('/save html report.html redact')
    await handle.submitText('/save json redact')
    await handle.submitText('/save md')
    await handle.submitText('/save json mine.json')
    expect(callsOf(requestGateway, 'session.save')).toEqual([])
    expect(renderedText(handle)).not.toContain('/gateway/saved/raw.json')
    expect(renderedText(handle)).toContain(copy.saveLegacyRefused)

    await handle.submitText('/save')
    expect(callsOf(requestGateway, 'session.save')).toEqual([{ session_id: RUNTIME_SESSION_ID }])
    expect(renderedText(handle)).toContain(copy.savedOnHost('/gateway/saved/raw.json'))
  })

  it('rejects an unknown format without a gateway call', async () => {
    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    await handle.submitText('/save pdf')

    expect(callsOf(requestGateway, 'session.export')).toEqual([])
    expect(renderedText(handle)).toContain(copy.saveUsage)
  })
})

describe('/timestamps, /palette', () => {
  it('/timestamps toggles the transcript timestamps locally (UI state, no gateway call)', async () => {
    const { $displayTimestamps } = await import('@/store/display-timestamps')
    $displayTimestamps.set(false)
    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    await handle.submitText('/timestamps on')
    expect($displayTimestamps.get()).toBe(true)
    await handle.submitText('/ts')
    expect($displayTimestamps.get()).toBe(false)
    await handle.submitText('/timestamps status')

    expect(requestGateway.mock.calls.filter(([m]) => m === 'slash.exec' || m === 'command.dispatch')).toEqual([])
    expect(renderedText(handle)).toContain(copy.timestampsOff)
  })

  it('/timestamps is a window override that survives an ordinary config refresh', async () => {
    const { $displayTimestamps } = await import('@/store/display-timestamps')
    $displayTimestamps.set(false)
    const config = renderHook(() => useHermesConfig({ activeSessionIdRef: { current: RUNTIME_SESSION_ID } }))
    const handle = await mount(gateway(() => undefined))

    await handle.submitText('/timestamps on')
    await act(async () => {
      await config.result.current.refreshHermesConfig()
    })

    expect($displayTimestamps.get()).toBe(true)
    await handle.submitText('/timestamps off')
  })

  it('/palette opens the desktop command palette', async () => {
    const { $commandPaletteOpen } = await import('@/store/command-palette')
    $commandPaletteOpen.set(false)
    const handle = await mount(gateway(() => undefined))

    await handle.submitText('/palette')

    expect($commandPaletteOpen.get()).toBe(true)
  })
})

describe('retired command names', () => {
  afterEach(() => rememberDesktopCommandsCatalog(undefined))

  it.each(['/platform', '/snap', '/set_home'])(
    'answers a typed %s with the catalog notice and runs nothing',
    async command => {
      rememberDesktopCommandsCatalog(
        {
          canon: { '/platforms': '/platforms', '/snapshot-x': '/snapshot-x' },
          retired: {
            '/platform': '`/platform` is now `/platforms`.',
            '/set-home': '`/set-home` is now `/sethome`.',
            '/snap': '`/snap` is now `/backup snapshot`.'
          }
        },
        RUNTIME_SESSION_ID
      )
      const requestGateway = gateway(() => undefined)
      const handle = await mount(requestGateway)

      await handle.submitText(`${command} telegram`)

      expect(renderedText(handle)).toMatch(/is now `\/(platforms|backup snapshot|sethome)`/)

      for (const method of ['slash.exec', 'command.dispatch', 'prompt.submit']) {
        expect(callsOf(requestGateway, method)).toEqual([])
      }
    }
  )
})

describe('folded command names', () => {
  // The current backend's catalog: the old spellings are retired, their new forms are live.
  const FOLDED_CATALOG = {
    canon: { '/billing': '/billing', '/pet': '/pet', '/help': '/help' },
    commands: { '/billing': { argument_mode: 'mixed' as const, desktop: null } },
    retired: {
      '/topup': '`/topup` is now `/billing topup`.',
      '/subscription': '`/subscription` is now `/billing upgrade`.',
      '/hatch': '`/hatch` is now `/pet hatch`.',
      '/generate-pet': '`/generate-pet` is now `/pet hatch`.',
      '/commands': '`/commands` is now `/help`.'
    }
  }

  afterEach(() => rememberDesktopCommandsCatalog(undefined))

  it.each(['/topup', '/subscription', '/hatch a cyber fox', '/generate-pet', '/commands'])(
    'answers a typed %s with the catalog notice and runs nothing',
    async typed => {
      const { $petGenerateOpen } = await import('@/store/pet-generate')
      $petGenerateOpen.set(false)
      rememberDesktopCommandsCatalog(FOLDED_CATALOG, RUNTIME_SESSION_ID)
      const requestGateway = gateway(() => undefined)
      const handle = await mount(requestGateway)

      await handle.submitText(typed)

      expect(renderedText(handle)).toMatch(/is now `\/(billing topup|billing upgrade|pet hatch|help)`\./)
      expect($petGenerateOpen.get()).toBe(false)

      for (const method of ['slash.exec', 'command.dispatch', 'prompt.submit']) {
        expect(callsOf(requestGateway, method)).toEqual([])
      }
    }
  )

  it('runs /billing topup on the owner', async () => {
    rememberDesktopCommandsCatalog(FOLDED_CATALOG, RUNTIME_SESSION_ID)
    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    await handle.submitText('/billing topup')

    expect(callsOf(requestGateway, 'slash.exec')).toEqual([expect.objectContaining({ command: 'billing topup' })])
  })

  it.each(['/hatch a cyber fox', '/generate-pet a cyber fox'])(
    'opens the pet generator for %s when the catalog predates `retired` (older backend)',
    async typed => {
      const { $petGenInput, $petGenerateOpen } = await import('@/store/pet-generate')
      $petGenerateOpen.set(false)
      rememberDesktopCommandsCatalog(
        { canon: { '/hatch': '/hatch', '/generate-pet': '/hatch' }, commands: { '/hatch': { desktop: null } } },
        RUNTIME_SESSION_ID
      )
      const requestGateway = gateway(() => undefined)
      const handle = await mount(requestGateway)

      await handle.submitText(typed)

      expect($petGenerateOpen.get()).toBe(true)
      expect($petGenInput.get()).toBe('a cyber fox')
      expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    }
  )

  it('sends /hatch to the backend when the session has no loaded catalog', async () => {
    const { $petGenerateOpen } = await import('@/store/pet-generate')
    $petGenerateOpen.set(false)
    const requestGateway = gateway(method => (method === 'slash.exec' ? { output: 'answered' } : undefined))
    const handle = await mount(requestGateway)

    await handle.submitText('/hatch a cyber fox')

    expect($petGenerateOpen.get()).toBe(false)
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([expect.objectContaining({ command: 'hatch a cyber fox' })])
  })

  it('opens the pet generator for /pet hatch, seeding the typed description', async () => {
    const { $petGenInput, $petGenerateOpen } = await import('@/store/pet-generate')
    $petGenerateOpen.set(false)
    rememberDesktopCommandsCatalog(FOLDED_CATALOG, RUNTIME_SESSION_ID)
    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    await handle.submitText('/pet hatch a cyber fox')

    expect($petGenerateOpen.get()).toBe(true)
    expect($petGenInput.get()).toBe('a cyber fox')
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
  })

  it('disables the active pet on /pet off without calling slash.exec', async () => {
    const { $petInfo, setPetInfo } = await import('@/store/pet')
    const { resetPetGallery } = await import('@/store/pet-gallery')
    resetPetGallery()
    setPetInfo({ enabled: true, slug: 'boba', displayName: 'Boba' })
    rememberDesktopCommandsCatalog(FOLDED_CATALOG, RUNTIME_SESSION_ID)

    const requestGateway = gateway(method => {
      if (method === 'pet.disable') {
        return { ok: true }
      }
      if (method === 'pet.info.meta' || method === 'pet.info') {
        return { enabled: false }
      }

      return undefined
    })
    const handle = await mount(requestGateway)

    await handle.submitText('/pet off')

    expect(callsOf(requestGateway, 'pet.disable')).toHaveLength(1)
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    expect($petInfo.get().enabled).toBe(false)
    expect(renderedText(handle)).toContain('pet hidden')
    resetPetGallery()
  })

  it('toggles the pet on bare /pet and /pet toggle using local gallery state', async () => {
    const { $petInfo, setPetInfo } = await import('@/store/pet')
    const { resetPetGallery } = await import('@/store/pet-gallery')
    resetPetGallery()
    setPetInfo({ enabled: false })
    rememberDesktopCommandsCatalog(FOLDED_CATALOG, RUNTIME_SESSION_ID)

    const requestGateway = gateway(method => {
      if (method === 'pet.gallery') {
        return {
          enabled: false,
          active: 'boba',
          pets: [{ slug: 'boba', displayName: 'Boba', installed: true }]
        }
      }
      if (method === 'pet.select') {
        return { ok: true, slug: 'boba', displayName: 'Boba' }
      }
      if (method === 'pet.disable') {
        return { ok: true }
      }
      if (method === 'pet.info.meta' || method === 'pet.info') {
        return {
          enabled: true,
          slug: 'boba',
          displayName: 'Boba',
          scale: 0.33,
          spritesheetBase64: 'x',
          spritesheetRevision: '1:1'
        }
      }

      return undefined
    })
    const handle = await mount(requestGateway)

    await handle.submitText('/pet')
    expect(callsOf(requestGateway, 'pet.select')).toEqual([expect.objectContaining({ slug: 'boba' })])
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    expect(renderedText(handle)).toContain('pet on (Boba)')

    await handle.submitText('/pet toggle')
    expect(callsOf(requestGateway, 'pet.disable')).toHaveLength(1)
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    expect(renderedText(handle)).toContain('pet hidden')

    setPetInfo({ enabled: false })
    resetPetGallery()
  })

  it('adopts a known slug on /pet <slug> and rejects an unknown slug without calling pet.select', async () => {
    const { setPetInfo } = await import('@/store/pet')
    const { resetPetGallery } = await import('@/store/pet-gallery')
    resetPetGallery()
    setPetInfo({ enabled: false })
    rememberDesktopCommandsCatalog(FOLDED_CATALOG, RUNTIME_SESSION_ID)

    const requestGateway = gateway((method, params) => {
      if (method === 'pet.gallery') {
        expect(params).toEqual(expect.objectContaining({ localOnly: true }))

        return {
          enabled: false,
          active: '',
          pets: [{ slug: 'boba', displayName: 'Boba', installed: true }]
        }
      }
      if (method === 'pet.select') {
        return { ok: true, slug: 'boba', displayName: 'Boba' }
      }
      if (method === 'pet.info.meta' || method === 'pet.info') {
        return {
          enabled: true,
          slug: 'boba',
          displayName: 'Boba',
          scale: 0.33,
          spritesheetBase64: 'x',
          spritesheetRevision: '1:1'
        }
      }

      return undefined
    })
    const handle = await mount(requestGateway)

    await handle.submitText('/pet notapet')
    expect(callsOf(requestGateway, 'pet.select')).toEqual([])
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    expect(renderedText(handle)).toContain('Unknown pet "notapet"')

    await handle.submitText('/pet boba')
    expect(callsOf(requestGateway, 'pet.select')).toEqual([expect.objectContaining({ slug: 'boba' })])
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    expect(renderedText(handle)).toContain('pet: Boba is out')

    setPetInfo({ enabled: false })
    resetPetGallery()
  })
})

describe('/backup on the desktop', () => {
  // The registry's desktop slice of /backup; slash.exec refuses the family (cli_only).
  const offered = resolveDesktopCommand('/backup')?.desktopSubcommands ?? []

  it.each(['', ...offered])('runs `/backup %s` locally, never reaching slash.exec', async sub => {
    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    await handle.submitText(`/backup ${sub}`.trim())

    for (const method of ['slash.exec', 'command.dispatch']) {
      expect(callsOf(requestGateway, method)).toEqual([])
    }
  })

  it.each(['', 'snapshot list'])('answers `/backup %s` with the forms that run here', async arg => {
    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    await handle.submitText(`/backup ${arg}`.trim())

    expect(renderedText(handle)).toContain(copy.backupUsage)
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
  })
})

describe('/backup export and /backup import (profile archives)', () => {
  it('route to the desktop profile share flows on a local gateway', async () => {
    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    await handle.submitText('/backup export work')
    await handle.submitText('/backup import')

    expect(vi.mocked(runExportProfileFlow)).toHaveBeenCalledWith('work')
    expect(vi.mocked(runImportProfileFlow)).toHaveBeenCalledTimes(1)
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
  })

  it('refuse by name on a remote gateway, whose filesystem is not this machine', async () => {
    $connection.set({ mode: 'remote', wsUrl: 'wss://example.test/api/ws' } as never)
    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    await handle.submitText('/backup export')
    await handle.submitText('/backup import')

    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    expect(renderedText(handle)).toContain(copy.exportRemote)
    expect(renderedText(handle)).toContain(copy.importRemote)
  })

  it('allows /backup export via browser archive download in the Webapp while keeping /backup import remote-refused', async () => {
    $connection.set({ mode: 'remote', wsUrl: 'wss://example.test/api/ws' } as never)
    const previousDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...(previousDesktop || {}),
      profile: {
        ...(previousDesktop?.profile || {}),
        downloadArchive: vi.fn(async () => ({ filename: 'work.tar.gz' }))
      }
    } as unknown as Window['hermesDesktop']
    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    try {
      await handle.submitText('/backup export work')
      await handle.submitText('/backup import')

      expect(vi.mocked(runExportProfileFlow)).toHaveBeenCalledWith('work')
      expect(vi.mocked(runImportProfileFlow)).not.toHaveBeenCalled()
      expect(renderedText(handle)).not.toContain(copy.exportRemote)
      expect(renderedText(handle)).toContain(copy.importRemote)
    } finally {
      if (previousDesktop) {
        window.hermesDesktop = previousDesktop
      } else {
        Reflect.deleteProperty(window, 'hermesDesktop')
      }
    }
  })
})

describe('/export and /import across backend versions', () => {
  // Each session answers to its own backend's catalog: an older backend predates `retired`.
  const OLDER_BACKEND_CATALOG = {
    canon: { '/export': '/export', '/import': '/import' },
    commands: { '/export': { desktop: null }, '/import': { desktop: null } }
  }

  const CURRENT_BACKEND_CATALOG = {
    canon: { '/backup': '/backup' },
    retired: {
      '/export': '`/export` is now `/backup export`.',
      '/import': '`/import` is now `/backup import`.'
    }
  }

  afterEach(() => rememberDesktopCommandsCatalog(undefined))

  it('keep the local archive flows when the catalog predates `retired` (older backend)', async () => {
    rememberDesktopCommandsCatalog(OLDER_BACKEND_CATALOG, RUNTIME_SESSION_ID)
    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    await handle.submitText('/export work')
    await handle.submitText('/import')

    expect(vi.mocked(runExportProfileFlow)).toHaveBeenCalledWith('work')
    expect(vi.mocked(runImportProfileFlow)).toHaveBeenCalledTimes(1)
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
  })

  it.each([
    ['', false],
    ['even when an older backend in another session loaded its catalog last', true]
  ])('answer with the rename notice when the backend retired them %s', async (_label, olderLoadedLast) => {
    rememberDesktopCommandsCatalog(CURRENT_BACKEND_CATALOG, RUNTIME_SESSION_ID)

    if (olderLoadedLast) {
      rememberDesktopCommandsCatalog(OLDER_BACKEND_CATALOG, 'session-on-an-older-backend')
    }

    const requestGateway = gateway(() => undefined)
    const handle = await mount(requestGateway)

    await handle.submitText('/export work')
    await handle.submitText('/import')

    expect(renderedText(handle)).toContain('`/export` is now `/backup export`.')
    expect(renderedText(handle)).toContain('`/import` is now `/backup import`.')
    expect(vi.mocked(runExportProfileFlow)).not.toHaveBeenCalled()
    expect(vi.mocked(runImportProfileFlow)).not.toHaveBeenCalled()

    for (const method of ['slash.exec', 'command.dispatch']) {
      expect(callsOf(requestGateway, method)).toEqual([])
    }
  })
})

describe('a command name typed with the other separator', () => {
  afterEach(() => rememberDesktopCommandsCatalog(undefined))

  const remember = (registered: string, sessionId = RUNTIME_SESSION_ID) =>
    rememberDesktopCommandsCatalog(
      {
        canon: { [registered]: registered },
        commands: { [registered]: { argument_mode: 'text', desktop: null } }
      },
      sessionId
    )

  it.each([
    ['/my_tool', '/my-tool'],
    ['/my-tool', '/my_tool']
  ])('submits the registered %s when typed as %s, argument verbatim', async (registered, typed) => {
    remember(registered)
    const requestGateway = gateway(method => (method === 'slash.exec' ? { output: 'ran' } : undefined))
    const handle = await mount(requestGateway)

    await handle.submitText(`${typed} some  Arg`)

    expect(callsOf(requestGateway, 'slash.exec')).toEqual([
      { session_id: RUNTIME_SESSION_ID, command: `${registered.slice(1)} some  Arg` }
    ])
  })

  it.each(['/my_tool', '/my-tool'])('submits %s as typed when both separator spellings are registered', async typed => {
    rememberDesktopCommandsCatalog(
      {
        canon: { '/my-tool': '/my-tool', '/my_tool': '/my_tool' },
        commands: {
          '/my-tool': { argument_mode: 'text', desktop: null },
          '/my_tool': { argument_mode: 'text', desktop: null }
        }
      },
      RUNTIME_SESSION_ID
    )
    const requestGateway = gateway(method => (method === 'slash.exec' ? { output: 'ran' } : undefined))
    const handle = await mount(requestGateway)

    await handle.submitText(`${typed} x`)

    expect(callsOf(requestGateway, 'slash.exec')).toEqual([
      { session_id: RUNTIME_SESSION_ID, command: `${typed.slice(1)} x` }
    ])
  })

  it("submits the spelling the session's own catalog registered, not another profile's", async () => {
    remember('/foo_bar')
    // Another profile's composer loaded its catalog last.
    remember('/foo-bar', 'session-in-profile-b')
    const requestGateway = gateway(method => (method === 'slash.exec' ? { output: 'ran' } : undefined))
    const handle = await mount(requestGateway)

    await handle.submitText('/foo-bar x')

    expect(callsOf(requestGateway, 'slash.exec')).toEqual([{ session_id: RUNTIME_SESSION_ID, command: 'foo_bar x' }])
  })

  it('falls back to command.dispatch under the registered spelling', async () => {
    remember('/my_tool')

    const requestGateway = gateway(method => {
      if (method === 'slash.exec') {
        throw new Error('not a slash command')
      }

      return method === 'command.dispatch' ? { type: 'exec', output: 'ran' } : undefined
    })

    const handle = await mount(requestGateway)

    await handle.submitText('/my-tool some  Arg')

    expect(callsOf(requestGateway, 'command.dispatch')).toEqual([
      { session_id: RUNTIME_SESSION_ID, name: 'my_tool', arg: 'some  Arg' }
    ])
  })
})

describe('desktop command notices follow the app language', () => {
  afterEach(() => setRuntimeI18nLocale('en'))

  it('renders /timestamps, /rollback usage and /history in the active locale', async () => {
    setRuntimeI18nLocale('fr')
    const { $displayTimestamps } = await import('@/store/display-timestamps')
    $displayTimestamps.set(false)
    const handle = await mount(gateway(() => undefined))

    await handle.submitText('/timestamps status')
    await handle.submitText('/rollback diff')
    await handle.submitText('/history')

    const text = renderedText(handle)
    const fr_ = resolveTranslations('fr').promptNotices.desktopCommands
    expect(fr_.timestampsOff).not.toBe(copy.timestampsOff)
    expect(text).toContain(fr_.timestampsOff)
    expect(text).toContain(fr_.rollbackUsage)
    expect(text).toContain(fr_.historyEmpty)
    expect(text).not.toContain(copy.timestampsOff)
  })
})
