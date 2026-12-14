// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage, ChatMessagePart } from '@/lib/chat-messages/types'
import { computeContextLedger, extractSessionMaterials } from '@/lib/session-materials'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import type { ContextBreakdown, UsageStats } from '@/types/hermes'

import type { SessionStatusData } from './use-session-status-data'

const mocks = vi.hoisted(() => ({
  data: null as null | SessionStatusData,
  external: vi.fn(),
  normalize: vi.fn(),
  notify: vi.fn(),
  notifyError: vi.fn(),
  openArtifact: vi.fn(),
  openPreview: vi.fn(),
  paneVisible: true,
  writeClipboard: vi.fn()
}))

vi.mock('./use-session-status-data', () => ({ useSessionStatusData: () => mocks.data }))
vi.mock('@/components/pane-shell/pane-visibility', () => ({ usePaneVisible: () => mocks.paneVisible }))
vi.mock('@/lib/external-link', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  openExternalLink: mocks.external
}))
vi.mock('@/lib/local-preview', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  normalizeOrLocalPreviewTarget: mocks.normalize
}))
vi.mock('@/lib/clipboard', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  writeClipboardText: mocks.writeClipboard
}))
vi.mock('@/store/artifacts', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  openArtifact: mocks.openArtifact
}))
vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  notify: mocks.notify,
  notifyError: mocks.notifyError
}))
vi.mock('@/store/preview', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  openPreview: mocks.openPreview
}))

import { SessionStatusPane } from './index'

const call = (toolName: string, args: Record<string, unknown>, extra: Record<string, unknown> = {}): ChatMessagePart =>
  ({
    type: 'tool-call',
    toolCallId: `${toolName}-${Math.random()}`,
    toolName,
    args,
    argsText: '',
    result: 'ok',
    ...extra
  }) as ChatMessagePart

const msgs = (...parts: ChatMessagePart[]): ChatMessage[] => [
  { id: 'u1', role: 'user', parts: [] },
  { id: 'a1', role: 'assistant', parts }
]

const BREAKDOWN: ContextBreakdown = {
  categories: [
    { color: '', id: 'system', label: 'System', tokens: 2000 },
    { color: '', id: 'rules', label: 'Rules', tokens: 1000 },
    { color: '', id: 'conversation', label: 'Conversation', tokens: 7000 }
  ],
  context_estimated: false,
  context_max: 100_000,
  context_percent: 10,
  context_used: 10_000,
  context_files: [
    { chars: 400, est_tokens: 100, label: 'AGENTS.md', loaded: true, path: '/repo/AGENTS.md', status: 'loaded' },
    { chars: 800, est_tokens: 200, label: 'SOUL.md', loaded: false, path: '/repo/SOUL.md', status: 'missing' }
  ],
  estimated_total: 10_000
}

const USAGE: UsageStats = {
  avg_tps: 42.5,
  cache_hit_pct: 75,
  calls: 3,
  compressions: 2,
  context_max: 100_000,
  context_percent: 10,
  context_used: 10_000,
  cost_usd: 0.123,
  input: 5000,
  output: 1200,
  total: 6200
}

const EMPTY_ITEMS = {
  artifacts: [],
  chat: undefined,
  files: [],
  links: [],
  routines: [],
  total: 0
} as unknown as SessionStatusData['items']

function build(over: Partial<SessionStatusData> = {}, messages: ChatMessage[] = []): SessionStatusData {
  return {
    activeWork: { background: [], needs: [], subagents: [], todos: [] },
    breakdown: BREAKDOWN,
    busy: false,
    compact: { busy: false, onRequest: vi.fn(), pending: false, unavailable: false },
    env: {
      branch: 'main',
      cwd: '/repo/app',
      effort: 'high',
      fast: true,
      model: 'claude-x',
      provider: 'anthropic',
      remote: false,
      yolo: true
    },
    focusedId: 'chat-a',
    items: EMPTY_ITEMS,
    ledger: computeContextLedger(BREAKDOWN, USAGE),
    loading: false,
    materials: extractSessionMaterials(messages),
    owner: { connectionId: undefined, profile: 'default', row: undefined },
    refreshBreakdown: vi.fn(),
    runtimeId: 'rt-a',
    status: 'ready',
    usage: USAGE,
    ...over
  }
}

beforeEach(() => {
  mocks.paneVisible = true
  mocks.data = build()
  mocks.normalize.mockReset().mockResolvedValue({ kind: 'file', source: '/x', url: 'file:///x' })
  mocks.openPreview.mockReset()
  mocks.external.mockReset()
  mocks.writeClipboard.mockReset().mockResolvedValue(undefined)
  mocks.notify.mockReset()
  mocks.notifyError.mockReset()
  mocks.openArtifact.mockReset()
  $selectedStoredSessionId.set('chat-a')
  $activeSessionId.set('rt-a')
})

afterEach(() => {
  cleanup()
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
})

describe('SessionStatusPane', () => {
  it('renders nothing when its pane is hidden', () => {
    mocks.paneVisible = false
    const { container } = render(<SessionStatusPane />)

    expect(container.childElementCount).toBe(0)
  })

  it('shows honest empty states for a fresh draft', () => {
    mocks.data = build({
      breakdown: null,
      compact: { busy: false, onRequest: vi.fn(), pending: false, unavailable: true },
      env: { branch: '', cwd: '', effort: '', fast: false, model: '', provider: '', remote: false, yolo: false },
      focusedId: null,
      ledger: computeContextLedger(null, null),
      runtimeId: null,
      usage: null
    })
    render(<SessionStatusPane />)

    expect(screen.getByText('No context reading yet. Send a message to see it.')).toBeTruthy()
    expect(screen.getByTestId('materials-empty')).toBeTruthy()
    expect(screen.getByText('No folder')).toBeTruthy()
    expect(screen.queryByText('Active work')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Compact' })).toBeNull()
    expect((screen.getByRole('button', { name: 'Refresh' }) as HTMLButtonElement).disabled).toBe(true)
  })

  it('shows calm header metadata, status and a working refresh button', () => {
    render(<SessionStatusPane />)

    expect(screen.getByText('claude-x')).toBeTruthy()
    expect(screen.getByText('YOLO')).toBeTruthy()
    expect(screen.getByText('main')).toBeTruthy()
    expect(screen.getByText('default')).toBeTruthy()
    expect(screen.getByText('Ready')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
    expect(mocks.data?.refreshBreakdown).toHaveBeenCalled()
  })

  it('keeps the full ledger collapsed at rest, opens on Details or segment click, and expands context files', () => {
    const { container } = render(<SessionStatusPane />)
    const context = container.querySelector('.ss-context') as HTMLElement
    const segment = container.querySelector('[data-segment="system"]') as HTMLElement

    // No authoritative compaction threshold reaches the renderer: no needle, no invented label.
    expect(screen.queryByTestId('context-needle')).toBeNull()
    expect(container.querySelector('.ss-threshold')).toBeNull()
    expect(screen.queryByTestId('context-ledger')).toBeNull()
    expect(context.hasAttribute('data-active')).toBe(false)

    // Clicking a ShareBar segment reveals the ledger and highlights that category.
    fireEvent.click(segment)
    expect(screen.getByTestId('context-ledger')).toBeTruthy()
    expect(context.getAttribute('data-active')).toBe('system')

    const row = container.querySelector('[data-row="system"]') as HTMLElement

    expect(row.hasAttribute('data-active')).toBe(true)
    fireEvent.click(row)
    expect(context.hasAttribute('data-active')).toBe(false)

    fireEvent.mouseEnter(segment)
    expect(context.getAttribute('data-active')).toBe('system')
    fireEvent.mouseLeave(segment)
    expect(context.hasAttribute('data-active')).toBe(false)

    expect(screen.queryByTestId('context-files')).toBeNull()
    fireEvent.click(container.querySelector('[data-row="rules"]')!)
    const files = within(screen.getByTestId('context-files'))

    expect(files.getByText('AGENTS.md')).toBeTruthy()
    expect(files.getByText('SOUL.md')).toBeTruthy()
    expect(screen.getAllByText('Conversation')).toHaveLength(2)
    expect(screen.getByText('Setup & rules')).toBeTruthy()
  })

  it('shows glanceable telemetry, full telemetry inside Details, and runs compact', () => {
    render(<SessionStatusPane />)

    expect(screen.getByText(/75%/)).toBeTruthy()
    expect(screen.getByText(/\$0\.123/)).toBeTruthy()

    fireEvent.click(screen.getByTestId('context-details-toggle'))
    const telemetry = within(screen.getByTestId('telemetry'))

    expect(telemetry.getByText('75%')).toBeTruthy()
    expect(telemetry.getByText('42.5 tok/s')).toBeTruthy()
    expect(telemetry.getByText('$0.123')).toBeTruthy()
    expect(telemetry.getByText('2')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Compact' }))
    expect(mocks.data?.compact.onRequest).toHaveBeenCalled()
  })

  it('disables compact while a turn is running', () => {
    mocks.data = build({ compact: { busy: true, onRequest: vi.fn(), pending: false, unavailable: false } })
    render(<SessionStatusPane />)

    expect((screen.getByRole('button', { name: 'Compact' }) as HTMLButtonElement).disabled).toBe(true)
  })

  it('renders active work: needs-you, plan, subagents and background tasks', () => {
    mocks.data = build({
      activeWork: {
        background: [{ id: 'bg1', state: 'running', title: 'pnpm dev', type: 'background' }],
        needs: [{ key: 'approval:1', label: 'rm -rf build' }],
        subagents: [
          { id: 's1', status: 'running', goal: 'Audit deps', startedAt: 0 },
          { id: 's2', status: 'completed', goal: 'Old task', startedAt: 0 }
        ],
        todos: [
          { content: 'Write tests', id: 't1', status: 'completed' },
          { content: 'Ship it', id: 't2', status: 'in_progress' }
        ]
      }
    })
    render(<SessionStatusPane />)

    expect(within(screen.getByTestId('needs-you')).getByText('rm -rf build')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Review' })).toBeTruthy()
    expect(within(screen.getByTestId('plan')).getByText('1/2')).toBeTruthy()
    expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('1')
    expect(screen.getByText('Ship it')).toBeTruthy()
    expect(within(screen.getByTestId('subagents')).getByText('Audit deps')).toBeTruthy()
    expect(screen.queryByText('Old task')).toBeNull()
    expect(within(screen.getByTestId('background')).getByText('pnpm dev')).toBeTruthy()
  })

  it('hides active work when only a finished plan remains', () => {
    mocks.data = build({
      activeWork: {
        background: [],
        needs: [],
        subagents: [],
        todos: [{ content: 'Done', id: 't1', status: 'completed' }]
      }
    })
    render(<SessionStatusPane />)

    expect(screen.queryByText('Active work')).toBeNull()
  })
})

describe('materials', () => {
  const rich = msgs(
    call('write_file', { path: '/repo/src/new.ts' }),
    call('patch', { path: '/repo/src/old.ts' }),
    call('web_extract', { urls: ['https://example.com/docs', 'javascript:alert(1)'] }),
    call('web_search', { query: 'vitest jsdom' }),
    call('skill_view', { name: 'pdf' }),
    call('terminal', { command: 'pnpm test' }, { isError: true }),
    call('vision_analyze', { image_url: '/tmp/shot.png' })
  )

  it('lists files and previews them on click', async () => {
    mocks.data = build({}, rich)
    render(<SessionStatusPane />)

    expect(screen.getByText('Created')).toBeTruthy()
    expect(screen.getByText('Edited')).toBeTruthy()
    await act(async () => {
      fireEvent.click(screen.getByText('new.ts'))
    })
    expect(mocks.normalize).toHaveBeenCalledWith('/repo/src/new.ts', '/repo/app', {
      owner: { connectionId: undefined, profile: 'default' },
      sessionId: 'rt-a'
    })
    expect(mocks.openPreview).toHaveBeenCalledWith(expect.anything(), 'chat-a', 'rt-a', 'default', undefined)
  })

  it('shows outputs, web (https only + searches), skills, shell and tools', async () => {
    mocks.data = build({}, rich)
    render(<SessionStatusPane />)

    await act(async () => {
      fireEvent.click(screen.getByText('shot.png'))
    })
    expect(mocks.normalize).toHaveBeenCalledWith(
      '/tmp/shot.png',
      '/repo/app',
      expect.objectContaining({ sessionId: 'rt-a' })
    )

    fireEvent.click(screen.getByText('example.com/docs'))
    expect(mocks.external).toHaveBeenCalledWith('https://example.com/docs')
    expect(screen.queryByText(/javascript:/)).toBeNull()
    expect(screen.getByText('vitest jsdom')).toBeTruthy()
    expect(screen.getByText('pdf')).toBeTruthy()

    // Shell and Tools stay cleanly on their own pill tabs so the All overview stays calm.
    expect(screen.queryByText('pnpm test')).toBeNull()
    fireEvent.click(window.document.querySelector('[data-chip="shell"]')!)
    expect(screen.getByText('pnpm test')).toBeTruthy()
    expect(screen.getByTestId('shell-flag')).toBeTruthy()

    fireEvent.click(window.document.querySelector('[data-chip="tools"]')!)
    expect(window.document.querySelectorAll('[data-row="tool"]').length).toBeGreaterThan(0)
  })

  it('copies a shell command with transient feedback', async () => {
    mocks.data = build({}, rich)
    render(<SessionStatusPane />)

    fireEvent.click(window.document.querySelector('[data-chip="shell"]')!)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Copy command' }))
    })
    expect(mocks.writeClipboard).toHaveBeenCalledWith('pnpm test')
    expect(screen.getByRole('button', { name: 'Copied' })).toBeTruthy()
  })

  it('copies the full untruncated command and schedules no timer after unmount', async () => {
    const long = `echo ${'x'.repeat(300)}`
    let resolveWrite!: () => void

    mocks.writeClipboard.mockReset().mockReturnValue(new Promise<void>(resolve => (resolveWrite = resolve)))
    mocks.data = build({}, msgs(call('terminal', { command: long })))
    const timers = vi.spyOn(globalThis, 'setTimeout')
    const { unmount } = render(<SessionStatusPane />)

    fireEvent.click(screen.getByRole('button', { name: 'Copy command' }))
    expect(mocks.writeClipboard).toHaveBeenCalledWith(long)
    expect(screen.getByText(`echo ${'x'.repeat(154)}…`)).toBeTruthy()

    unmount()
    await act(async () => resolveWrite())
    // The "Copied" reset timer (1500ms) must never be scheduled once unmounted.
    expect(timers.mock.calls.filter(([, delay]) => delay === 1500)).toHaveLength(0)
    timers.mockRestore()
  })

  it('routes remote http(s) images to the system browser with an accessible URL, never the preview webview', async () => {
    mocks.data = build({}, msgs(call('vision_analyze', { image_url: 'https://cdn.test/a/cat.png' })))
    render(<SessionStatusPane />)

    const row = screen.getByText('cat.png').closest('button')!

    expect(row.getAttribute('aria-label')).toContain('https://cdn.test/a/cat.png')
    await act(async () => {
      fireEvent.click(row)
    })
    expect(mocks.external).toHaveBeenCalledWith('https://cdn.test/a/cat.png')
    expect(mocks.normalize).not.toHaveBeenCalled()
    expect(mocks.openPreview).not.toHaveBeenCalled()
  })

  it('never lists data:/javascript: images as outputs', () => {
    mocks.data = build(
      {},
      msgs(
        call('vision_analyze', { image_url: 'data:image/png;base64,AAAA' }),
        call('vision_analyze', { image_url: 'javascript:alert(1)' })
      )
    )
    render(<SessionStatusPane />)

    expect(screen.queryByText(/AAAA|javascript/)).toBeNull()
    expect(window.document.querySelector('[data-chip="outputs"]')).toBeNull()
  })

  it('opens artifacts through openArtifact so version and owner semantics hold', async () => {
    const items = {
      ...EMPTY_ITEMS,
      artifacts: [
        {
          createdAt: 1,
          id: 'art1',
          kind: 'html',
          language: 'html',
          sessionId: 'chat-a',
          slug: 'p',
          title: 'Landing page',
          updatedAt: 2,
          versions: []
        }
      ]
    } as unknown as SessionStatusData['items']

    mocks.data = build({ items })
    render(<SessionStatusPane />)
    fireEvent.click(screen.getByText('Landing page'))

    expect(mocks.openArtifact).toHaveBeenCalledWith('art1')
    expect(mocks.openPreview).not.toHaveBeenCalled()
  })

  it("does not stat a remote chat's paths on the local host filesystem", async () => {
    mocks.data = build(
      { env: { ...build().env, remote: true }, owner: { connectionId: 'conn-r', profile: 'bot', row: undefined } },
      msgs(call('write_file', { path: 'src/new.ts' }))
    )
    render(<SessionStatusPane />)

    await act(async () => {
      fireEvent.click(screen.getByText('new.ts'))
    })
    expect(mocks.normalize).not.toHaveBeenCalled()
    expect(mocks.openPreview).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'file', path: '/repo/app/src/new.ts' }),
      'chat-a',
      'rt-a',
      'bot',
      'conn-r'
    )
  })

  it('drops a stale async preview once the focused chat has switched', async () => {
    let resolveTarget!: (value: unknown) => void

    mocks.normalize.mockReset().mockReturnValue(new Promise(resolve => (resolveTarget = resolve)))
    mocks.data = build({}, msgs(call('write_file', { path: '/repo/src/new.ts' })))
    render(<SessionStatusPane />)

    fireEvent.click(screen.getByText('new.ts'))
    act(() => $activeSessionId.set('rt-other'))
    await act(async () => resolveTarget({ kind: 'file', source: '/x', url: 'file:///x' }))

    expect(mocks.openPreview).not.toHaveBeenCalled()
  })

  it('drops an async preview that resolves after unmount', async () => {
    let resolveTarget!: (value: unknown) => void

    mocks.normalize.mockReset().mockReturnValue(new Promise(resolve => (resolveTarget = resolve)))
    mocks.data = build({}, msgs(call('write_file', { path: '/repo/src/new.ts' })))
    const { unmount } = render(<SessionStatusPane />)

    fireEvent.click(screen.getByText('new.ts'))
    unmount()
    await act(async () => resolveTarget({ kind: 'file', source: '/x', url: 'file:///x' }))
    expect(mocks.openPreview).not.toHaveBeenCalled()
  })

  it('tells the user when a local path cannot be previewed (directory / missing)', async () => {
    mocks.normalize.mockReset().mockResolvedValue(null)
    mocks.data = build({}, msgs(call('write_file', { path: '/repo/src/gone' })))
    render(<SessionStatusPane />)

    await act(async () => {
      fireEvent.click(screen.getByText('gone'))
    })
    expect(mocks.openPreview).not.toHaveBeenCalled()
    expect(mocks.notify).toHaveBeenCalledWith(expect.objectContaining({ message: '/repo/src/gone' }))
  })

  it('merges and de-duplicates artifacts, indexed files and links', () => {
    const items = {
      ...EMPTY_ITEMS,
      artifacts: [
        {
          createdAt: 1,
          id: 'art1',
          kind: 'html',
          language: 'html',
          sessionId: 'chat-a',
          slug: 'p',
          title: 'Landing page',
          updatedAt: 2,
          versions: []
        }
      ],
      files: [{ id: 'f1', kind: 'image', label: 'shot.png', value: '/tmp/shot.png' }],
      links: [
        { href: 'https://example.com/docs', id: 'l1', kind: 'link', label: 'Docs', value: 'https://example.com/docs' },
        { href: 'https://other.dev/', id: 'l2', kind: 'link', label: 'Other', value: 'https://other.dev/' }
      ]
    } as unknown as SessionStatusData['items']

    mocks.data = build({ items }, rich)
    render(<SessionStatusPane />)

    expect(screen.getByText('Landing page')).toBeTruthy()
    expect(screen.getAllByText('shot.png')).toHaveLength(1)
    expect(screen.getByText('Other')).toBeTruthy()
    expect(screen.queryByText('Docs')).toBeNull()
  })

  it('filters by category chip and only offers non-empty categories', () => {
    mocks.data = build({}, msgs(call('read_file', { path: '/a/b.ts' }), call('terminal', { command: 'ls' })))
    render(<SessionStatusPane />)

    const chips = window.document.querySelectorAll('.ss-chip')

    expect([...chips].map(chip => chip.getAttribute('data-chip'))).toEqual(['all', 'files', 'shell', 'tools'])
    fireEvent.click(window.document.querySelector('[data-chip="shell"]')!)
    expect(screen.queryByText('b.ts')).toBeNull()
    expect(screen.getByText('ls')).toBeTruthy()
  })

  it('toggles search on demand and narrows the rows across all categories', () => {
    const many = msgs(...Array.from({ length: 10 }, (_, i) => call('read_file', { path: `/a/file${i}.ts` })))

    mocks.data = build({}, many)
    render(<SessionStatusPane />)

    expect(screen.queryByPlaceholderText('Search materials')).toBeNull()
    fireEvent.click(screen.getByTestId('materials-search-toggle'))
    fireEvent.change(screen.getByPlaceholderText('Search materials'), { target: { value: 'file7' } })
    expect(screen.getByText('file7.ts')).toBeTruthy()
    expect(screen.queryByText('file3.ts')).toBeNull()

    fireEvent.change(screen.getByPlaceholderText('Search materials'), { target: { value: 'zzz' } })
    expect(screen.getByTestId('materials-filtered-empty')).toBeTruthy()
  })
})

describe('session switching', () => {
  it('resets filter, search and selection when the focused chat changes', () => {
    const many = msgs(
      ...Array.from({ length: 9 }, (_, i) => call('read_file', { path: `/a/file${i}.ts` })),
      call('terminal', { command: 'ls' })
    )

    mocks.data = build({}, many)
    const { container } = render(<SessionStatusPane />)

    fireEvent.click(window.document.querySelector('[data-chip="shell"]')!)
    fireEvent.click(screen.getByTestId('materials-search-toggle'))
    fireEvent.change(screen.getByPlaceholderText('Search materials'), { target: { value: 'ls' } })
    fireEvent.click(container.querySelector('[data-segment="system"]')!)
    expect(container.querySelector('.ss-context')?.getAttribute('data-active')).toBe('system')

    mocks.data = build({ focusedId: 'chat-b' }, many)
    act(() => $selectedStoredSessionId.set('chat-b'))

    expect(window.document.querySelector('[data-chip="all"]')?.getAttribute('aria-pressed')).toBe('true')
    expect(screen.queryByPlaceholderText('Search materials')).toBeNull()
    expect(screen.queryByTestId('context-ledger')).toBeNull()
    expect(container.querySelector('.ss-context')?.hasAttribute('data-active')).toBe(false)
  })

  it('scopes Review focus via real data-session-anchor even with split chats and terminal keep-alive hosts', () => {
    mocks.data = build({
      activeWork: {
        background: [],
        needs: [{ key: 'approval:run', label: 'Needs approval' }],
        subagents: [],
        todos: [
          { content: 'Finished step', id: 'done', status: 'completed' },
          { content: 'Current step', id: 'open', status: 'in_progress' }
        ]
      },
      focusedId: 'chat-a'
    })

    const termHost = window.document.createElement('div')

    termHost.setAttribute('data-pane-host', 'terminal:1')

    const workspace = window.document.createElement('div')

    workspace.setAttribute('data-session-anchor', 'workspace')
    workspace.getBoundingClientRect = () => ({ height: 400, width: 400 }) as DOMRect

    const tile = window.document.createElement('div')

    tile.setAttribute('data-session-anchor', 'session-tile:chat-b')
    tile.getBoundingClientRect = () => ({ height: 400, width: 400 }) as DOMRect

    const primaryStack = window.document.createElement('div')

    primaryStack.setAttribute('data-slot', 'tool-approval-stack')
    const primaryBtn = window.document.createElement('button')

    primaryBtn.textContent = 'Approve A'
    primaryBtn.getBoundingClientRect = () => ({ height: 24, width: 80 }) as DOMRect
    const primaryFocus = vi.spyOn(primaryBtn, 'focus')

    primaryStack.appendChild(primaryBtn)
    workspace.appendChild(primaryStack)

    const siblingStack = window.document.createElement('div')

    siblingStack.setAttribute('data-slot', 'tool-approval-stack')
    const siblingBtn = window.document.createElement('button')

    siblingBtn.textContent = 'Approve B'
    siblingBtn.getBoundingClientRect = () => ({ height: 24, width: 80 }) as DOMRect
    const siblingFocus = vi.spyOn(siblingBtn, 'focus')

    siblingStack.appendChild(siblingBtn)
    tile.appendChild(siblingStack)

    window.document.body.append(termHost, tile, workspace)

    try {
      render(<SessionStatusPane />)
      fireEvent.click(screen.getByRole('button', { name: 'Review' }))
      expect(primaryFocus).toHaveBeenCalledTimes(1)
      expect(siblingFocus).not.toHaveBeenCalled()

      // Completed todos disclosure exposes aria-expanded + clear Hide completed label.
      const toggle = screen.getByRole('button', { name: '+1 completed' })

      expect(toggle.getAttribute('aria-expanded')).toBe('false')
      fireEvent.click(toggle)
      expect(screen.getByRole('button', { name: 'Hide completed' }).getAttribute('aria-expanded')).toBe('true')
    } finally {
      termHost.remove()
      tile.remove()
      workspace.remove()
    }
  })

  it('sizes ShareBar segments proportionally when window limit is unknown', () => {
    mocks.data = build({
      ledger: computeContextLedger(
        {
          categories: [
            { color: 'var(--context-usage-system)', id: 'system', label: 'System', tokens: 1000 },
            { color: 'var(--context-usage-conversation)', id: 'conversation', label: 'Conversation', tokens: 9000 }
          ],
          context_estimated: false,
          context_files: [],
          context_max: 0,
          context_percent: 0,
          context_used: 0,
          estimated_total: 0,
          model: 'test'
        },
        null
      )
    })

    const { container } = render(<SessionStatusPane />)

    expect(screen.getByTestId('context-summary').textContent).toContain('10k')
    expect((container.querySelector('[data-segment="system"]') as HTMLElement).style.width).toBe('10%')
    expect((container.querySelector('[data-segment="conversation"]') as HTMLElement).style.width).toBe('90%')
  })
})
