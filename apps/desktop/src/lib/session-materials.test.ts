import { describe, expect, it } from 'vitest'

import type { ChatMessage, ChatMessagePart } from '@/lib/chat-messages/types'
import type { ContextBreakdown, UsageStats } from '@/types/hermes'

import { computeContextLedger, extractSessionMaterials } from './session-materials'

interface CallOpts {
  isError?: boolean
  interrupted?: boolean
  result?: unknown
  timestamp?: number
  argsText?: string
  storedResultToolName?: string
}

const call = (toolName: string, args: Record<string, unknown> | null, opts: CallOpts = {}): ChatMessagePart =>
  ({
    type: 'tool-call',
    toolCallId: `${toolName}-${Math.random()}`,
    toolName,
    args: args ?? {},
    argsText: opts.argsText ?? (args ? JSON.stringify(args) : ''),
    result: 'result' in opts ? opts.result : 'ok',
    ...(opts.isError ? { isError: true } : {}),
    ...(opts.interrupted ? { interrupted: true } : {}),
    ...(opts.timestamp !== undefined ? { timestamp: opts.timestamp } : {}),
    ...(opts.storedResultToolName ? { storedResultToolName: opts.storedResultToolName } : {})
  }) as ChatMessagePart

const assistant = (...parts: ChatMessagePart[]): ChatMessage => ({ id: `a${parts.length}`, role: 'assistant', parts })

const extract = (...parts: ChatMessagePart[]) => extractSessionMaterials([assistant(...parts)])

describe('extractSessionMaterials', () => {
  it('returns an empty summary for no messages', () => {
    expect(extractSessionMaterials([])).toEqual({
      turns: 0,
      assistantReplies: 0,
      totalToolCalls: 0,
      failedToolCalls: 0,
      files: [],
      web: [],
      skills: [],
      shell: [],
      tools: [],
      media: []
    })
  })

  it('counts turns and replies, ignoring hidden and interim rows', () => {
    const out = extractSessionMaterials([
      { id: 'u1', role: 'user', parts: [] },
      { id: 'u2', role: 'user', parts: [], hidden: true },
      { id: 'a1', role: 'assistant', parts: [] },
      { id: 'a2', role: 'assistant', parts: [], interim: true },
      { id: 'a3', role: 'assistant', parts: [], hidden: true }
    ])

    expect(out.turns).toBe(1)
    expect(out.assistantReplies).toBe(1)
  })

  it('maps file tools to ops and dedupes by path with stable op order', () => {
    const out = extract(
      call('search_files', { path: '/w/a.ts' }),
      call('read_file', { path: '/w/a.ts' }),
      call('patch', { path: '/w/a.ts' }),
      call('write_file', { path: '/w/a.ts' }),
      call('read_file', { path: '/w/a.ts' })
    )

    expect(out.files).toEqual([
      {
        path: '/w/a.ts',
        name: 'a.ts',
        ops: ['created', 'edited', 'read', 'searched'],
        calls: 5,
        lastTimestamp: undefined
      }
    ])
  })

  it('skips empty and "." search paths', () => {
    const out = extract(
      call('search_files', { path: '.' }),
      call('search_files', { path: '  ' }),
      call('search_files', {}),
      call('read_file', { path: '.' })
    )

    expect(out.files.map(f => f.path)).toEqual(['.'])
    expect(out.files[0]?.ops).toEqual(['read'])
  })

  it('normalizes trailing slashes and backslashes when deduping', () => {
    const out = extract(call('search_files', { path: 'src/lib/' }), call('search_files', { path: 'src\\lib' }))

    expect(out.files).toHaveLength(1)
    expect(out.files[0]?.calls).toBe(2)
    expect(out.files[0]?.name).toBe('lib')
  })

  it('parses argsText when args is empty, and survives bad JSON', () => {
    const out = extract(
      { ...call('read_file', null, { argsText: '{"path":"/x/y.md"}' }) } as ChatMessagePart,
      call('read_file', null, { argsText: '{not json' }),
      call('read_file', null, { argsText: '[1,2]' })
    )

    expect(out.files.map(f => f.path)).toEqual(['/x/y.md'])
    expect(out.totalToolCalls).toBe(3)
  })

  it('unwraps the tool_call wrapper', () => {
    const out = extract(
      call('tool_call', {
        calls: [
          { name: 'read_file', arguments: { path: '/a' } },
          { name: 'terminal', arguments: { command: 'ls' } },
          { name: '', arguments: {} },
          'junk'
        ]
      })
    )

    expect(out.files.map(f => f.path)).toEqual(['/a'])
    expect(out.shell.map(s => s.command)).toEqual(['ls'])
    expect(out.tools.map(t => t.name)).toEqual(['read_file', 'terminal'])
    expect(out.totalToolCalls).toBe(2)
  })

  it('treats a wrapper without calls as a plain tool', () => {
    const out = extract(call('tool_call', {}))

    expect(out.tools).toEqual([{ name: 'tool_call', calls: 1, errors: 0, interrupted: 0, inFlight: 0 }])
  })

  it('prefers storedResultToolName for stat attribution', () => {
    const out = extract(call('some_wrapper', { path: '/z' }, { storedResultToolName: 'read_file' }))

    expect(out.files.map(f => f.path)).toEqual(['/z'])
    expect(out.tools[0]?.name).toBe('read_file')
  })

  it('accepts only http(s) urls for web_extract', () => {
    const out = extract(
      call('web_extract', {
        urls: [
          'https://example.com/docs/page',
          'javascript:alert(1)',
          'data:text/html,hi',
          'file:///etc/passwd',
          'ftp://x.test/a',
          'not a url',
          42,
          'http://Example.org/'
        ],
        url: 'https://example.com/docs/page'
      })
    )

    expect(out.web.map(w => w.value).sort()).toEqual(['http://example.org/', 'https://example.com/docs/page'])

    const page = out.web.find(w => w.value.startsWith('https://example.com'))

    expect(page).toMatchObject({ kind: 'url', host: 'example.com', calls: 2 })
    expect(out.web.every(w => /^https?:/.test(w.value))).toBe(true)
  })

  it('records web_search queries as search materials', () => {
    const out = extract(call('web_search', { query: '  vitest   docs ' }), call('web_search', { query: '' }))

    expect(out.web).toEqual([
      { kind: 'search', value: 'vitest docs', label: 'vitest docs', calls: 1, lastTimestamp: undefined }
    ])
  })

  it('extracts skill views and management (operations and name)', () => {
    const out = extract(
      call('skill_view', { name: 'docx' }),
      call('skill_view', { name: 'DOCX' }),
      call('skill_manage', { operations: [{ name: 'a' }, { action: 'x' }, { name: 'b' }], name: 'c' }),
      call('skill_view', {})
    )

    expect(out.skills.map(s => `${s.action}:${s.name}:${s.calls}`).sort()).toEqual([
      'managed:a:1',
      'managed:b:1',
      'managed:c:1',
      'viewed:docx:2'
    ])
  })

  it('collapses terminal commands, caps at 160 chars and flags errors', () => {
    const long = `echo ${'x'.repeat(300)}`

    const out = extract(
      call('terminal', { command: 'ls\n  -la\t/tmp' }, { isError: true }),
      call('terminal', { command: 'ls -la /tmp' }, { interrupted: true }),
      call('terminal', { command: long }),
      call('terminal', { command: '  ' })
    )

    const spread = out.shell.find(s => s.rawCommand === 'ls\n  -la\t/tmp')
    const ls = out.shell.find(s => s.rawCommand === 'ls -la /tmp')
    const capped = out.shell.find(s => s.command.startsWith('echo'))

    // Deduplicated by the trimmed RAW command; the display preview is collapsed.
    expect(spread).toMatchObject({ command: 'ls -la /tmp', calls: 1, hasError: true })
    expect(ls).toMatchObject({ calls: 1, interrupted: true })
    expect(capped?.command.length).toBe(160)
    expect(capped?.command.endsWith('…')).toBe(true)
    expect(capped?.rawCommand).toBe(long)
    expect(out.shell).toHaveLength(3)
  })

  it('extracts vision_analyze images into media', () => {
    const out = extract(
      call('vision_analyze', { image_url: 'https://x.test/pics/cat.png?size=2' }),
      call('vision_analyze', { image_url: 'https://x.test/pics/cat.png?size=2' }),
      call('vision_analyze', {})
    )

    expect(out.media).toEqual([
      {
        id: 'image:https://x.test/pics/cat.png?size=2',
        kind: 'image',
        label: 'cat.png',
        origin: 'remote',
        value: 'https://x.test/pics/cat.png?size=2',
        timestamp: undefined
      }
    ])
  })

  it('rejects unsafe media schemes and never turns data: URIs into paths', () => {
    const out = extractSessionMaterials([
      {
        id: 'u',
        role: 'user',
        parts: [
          call('vision_analyze', { image_url: 'javascript:alert(1)' }),
          call('vision_analyze', { image_url: 'vbscript:msgbox' }),
          call('vision_analyze', { image_url: 'data:image/png;base64,AAAA' }),
          call('vision_analyze', { image_url: '/tmp/ok.png' }),
          call('vision_analyze', { image_url: 'C:\\pics\\win.png' })
        ],
        attachmentRefs: [
          '@image:data:text/html,<script>',
          '@image:javascript:1',
          '@file:data:text/plain,hi',
          '@image:https://x.test/a.png'
        ]
      }
    ])

    expect(out.media.map(m => [m.value, m.origin]).sort()).toEqual([
      ['/tmp/ok.png', 'local'],
      ['C:\\pics\\win.png', 'local'],
      ['https://x.test/a.png', 'remote']
    ])
    expect(out.files).toEqual([])
  })

  it('survives prototype-key tool names without resolving inherited handlers', () => {
    const names = ['__proto__', 'constructor', '__defineGetter__', 'toString', 'hasOwnProperty']

    const out = extract(...names.map(name => call(name, { path: '/x', command: 'ls' })))

    expect(out.totalToolCalls).toBe(names.length)
    expect(out.tools.map(tool => tool.name).sort()).toEqual([...names].sort())
    expect(out.files).toEqual([])
    expect(out.shell).toEqual([])
  })

  it('extracts attachment refs into files and media', () => {
    const out = extractSessionMaterials([
      {
        id: 'u',
        role: 'user',
        parts: [],
        timestamp: 10,
        attachmentRefs: [
          '@file:/tmp/report.pdf',
          '@image:"/tmp/shot one.png"',
          '@file:`/tmp/q.txt`',
          '@file:',
          'bogus',
          '@image:/tmp/shot one.png'
        ]
      }
    ])

    expect(out.files.map(f => f.path).sort()).toEqual(['/tmp/q.txt', '/tmp/report.pdf'])
    expect(out.files[0]?.ops).toEqual(['read'])
    expect(out.media).toHaveLength(1)
    expect(out.media[0]).toMatchObject({
      kind: 'image',
      label: 'shot one.png',
      value: '/tmp/shot one.png',
      timestamp: 10
    })
  })

  it('tallies per-tool stats and failures, sorted by calls then name', () => {
    const out = extract(
      call('zeta', {}),
      call('alpha', {}),
      call('terminal', { command: 'a' }, { isError: true }),
      call('terminal', { command: 'b' }, { interrupted: true, result: undefined }),
      call('terminal', { command: 'c' }, { result: undefined })
    )

    expect(out.tools).toEqual([
      { name: 'terminal', calls: 3, errors: 1, interrupted: 1, inFlight: 1 },
      { name: 'alpha', calls: 1, errors: 0, interrupted: 0, inFlight: 0 },
      { name: 'zeta', calls: 1, errors: 0, interrupted: 0, inFlight: 0 }
    ])
    expect(out.totalToolCalls).toBe(5)
    expect(out.failedToolCalls).toBe(1)
  })

  it('ignores non tool-call parts', () => {
    const out = extract({ type: 'text', text: 'hi' } as ChatMessagePart)

    expect(out.totalToolCalls).toBe(0)
  })

  it('sorts by recency, then calls; untimed rows last', () => {
    const out = extract(
      call('read_file', { path: '/old' }, { timestamp: 1 }),
      call('read_file', { path: '/new' }, { timestamp: 9 }),
      call('read_file', { path: '/untimed' }),
      call('read_file', { path: '/busy' }, { timestamp: 5 }),
      call('read_file', { path: '/busy' }, { timestamp: 5 }),
      call('read_file', { path: '/tie' }, { timestamp: 5 })
    )

    expect(out.files.map(f => f.path)).toEqual(['/new', '/busy', '/tie', '/old', '/untimed'])
    expect(out.files.find(f => f.path === '/busy')?.lastTimestamp).toBe(5)
  })

  it('keeps the newest timestamp even when calls arrive out of order', () => {
    const out = extract(
      call('read_file', { path: '/a' }, { timestamp: 9 }),
      call('read_file', { path: '/a' }, { timestamp: 2 })
    )

    expect(out.files[0]?.lastTimestamp).toBe(9)
  })

  it('does not mutate its input', () => {
    const messages = [assistant(call('read_file', { path: '/a' }))]
    const snapshot = JSON.stringify(messages)

    extractSessionMaterials(messages)
    expect(JSON.stringify(messages)).toBe(snapshot)
  })
})

describe('computeContextLedger', () => {
  const breakdown = (over: Partial<ContextBreakdown> = {}): ContextBreakdown => ({
    categories: [
      { id: 'system_prompt', label: 'System', color: '#111', tokens: 1000 },
      { id: 'tool_definitions', label: 'Tools', color: '#222', tokens: 3000 },
      { id: 'conversation', label: 'Chat', color: '#333', tokens: 6000 },
      { id: 'mystery', label: 'Other', color: '#444', tokens: 500 },
      { id: 'empty', label: 'Empty', color: '#555', tokens: 0 }
    ],
    context_max: 100_000,
    context_percent: 10.5,
    context_used: 10_500,
    estimated_total: 10_400,
    context_estimated: false,
    context_files: [{ label: 'AGENTS.md', path: '/AGENTS.md', chars: 10, est_tokens: 3, loaded: true, status: 'ok' }],
    ...over
  })

  const usage = (over: Partial<UsageStats> = {}): UsageStats => ({
    calls: 4,
    input: 200,
    output: 50,
    total: 250,
    ...over
  })

  it('is all zeros / nulls with no data', () => {
    const out = computeContextLedger(null, null)

    expect(out).toMatchObject({
      used: 0,
      limit: 0,
      percent: 0,
      estimated: false,
      compactionThresholdPercent: 0,
      freeTokens: 0,
      segments: [],
      conversationTokens: 0,
      setupTokens: 0,
      cacheHitPct: null,
      avgTps: null,
      costUsd: null,
      compressions: 0,
      contextFiles: []
    })
  })

  it('groups conversation vs setup and computes shares', () => {
    const out = computeContextLedger(breakdown(), null)

    expect(out.segments.map(s => s.id)).toEqual(['system_prompt', 'tool_definitions', 'conversation', 'mystery'])
    expect(out.conversationSegments.map(s => s.id)).toEqual(['conversation'])
    expect(out.setupSegments.map(s => s.id)).toEqual(['system_prompt', 'tool_definitions', 'mystery'])
    expect(out.conversationTokens).toBe(6000)
    expect(out.setupTokens).toBe(4500)
    expect(out.segments[0]).toMatchObject({ shareOfWindow: 0.01, group: 'setup' })
    expect(out.segments[2]?.shareOfUsed).toBeCloseTo(6000 / 10_500)
    expect(out.contextFiles).toHaveLength(1)
  })

  it('uses the breakdown reading and threshold when there is no measured usage', () => {
    const out = computeContextLedger(breakdown(), null)

    expect(out).toMatchObject({
      used: 10_500,
      limit: 100_000,
      percent: 10.5,
      estimated: false,
      compactionThresholdPercent: 0,
      freeTokens: 89_500
    })
  })

  it('falls back to estimated_total and flags it estimated', () => {
    const out = computeContextLedger(breakdown({ context_used: 0, context_percent: 0 }), null)

    expect(out.used).toBe(10_400)
    expect(out.estimated).toBe(true)
    expect(out.percent).toBeCloseTo(10.4)
  })

  it('prefers the live breakdown over stale usage (post-/compress, Refresh)', () => {
    const out = computeContextLedger(
      breakdown({ context_used: 4_000, context_percent: 4, context_estimated: true }),
      usage({ context_used: 90_000, context_max: 100_000, context_percent: 90, context_estimated: false })
    )

    expect(out).toMatchObject({ used: 4_000, limit: 100_000, percent: 4, estimated: true, freeTokens: 96_000 })
    expect(out.segments[0]?.shareOfWindow).toBeCloseTo(1000 / 100_000)
  })

  it('falls back to usage when the breakdown has no window', () => {
    const out = computeContextLedger(
      breakdown({ context_max: 0, context_used: 0, context_percent: 0 }),
      usage({ context_used: 20_000, context_max: 50_000, context_percent: 40 })
    )

    expect(out).toMatchObject({ used: 20_000, limit: 50_000, percent: 40, freeTokens: 30_000 })
  })

  it('keeps a zero-token conversation segment but drops other empty categories', () => {
    const out = computeContextLedger(
      breakdown({
        categories: [
          { id: 'conversation', label: 'Chat', color: '', tokens: 0 },
          { id: 'rules', label: 'Rules', color: '', tokens: 0 },
          { id: 'skills', label: 'Skills', color: '', tokens: 10 }
        ]
      }),
      null
    )

    expect(out.segments.map(s => s.id)).toEqual(['conversation', 'skills'])
    expect(out.conversationSegments).toHaveLength(1)
  })

  it('rejects negative and non-finite numbers and clamps percent', () => {
    const out = computeContextLedger(
      breakdown({
        categories: [
          { id: 'rules', label: 'Rules', color: '', tokens: Number.POSITIVE_INFINITY },
          { id: 'skills', label: 'Skills', color: '', tokens: -5 },
          { id: 'mcp', label: 'MCP', color: '', tokens: Number.NaN }
        ],
        context_used: Number.POSITIVE_INFINITY,
        estimated_total: 50,
        context_percent: 900
      }),
      usage({
        input: -1,
        output: Number.POSITIVE_INFINITY,
        total: Number.NaN,
        calls: -3,
        compressions: -1,
        cost_usd: -2,
        avg_tps: Number.POSITIVE_INFINITY
      })
    )

    expect(out.segments).toEqual([])
    expect(out).toMatchObject({
      used: 50,
      percent: 100,
      freeTokens: 99_950,
      inputTokens: 0,
      outputTokens: 0,
      totalTokens: 0,
      apiCalls: 0,
      compressions: 0,
      costUsd: null,
      avgTps: null
    })
    expect(computeContextLedger(null, usage({ context_used: -1, context_max: -9, context_percent: -4 }))).toMatchObject(
      { used: 0, limit: 0, percent: 0, freeTokens: 0 }
    )
  })

  it('never invents a compaction threshold', () => {
    expect(
      computeContextLedger(breakdown(), usage({ context_used: 1, context_max: 10 })).compactionThresholdPercent
    ).toBe(0)
  })

  it('tolerates prototype-key category ids', () => {
    const out = computeContextLedger(
      breakdown({
        categories: ['__proto__', 'constructor', 'toString'].map(id => ({ id, label: id, color: '', tokens: 5 }))
      }),
      null
    )

    expect(out.segments.map(s => [s.id, s.group])).toEqual([
      ['__proto__', 'setup'],
      ['constructor', 'setup'],
      ['toString', 'setup']
    ])
    expect(out.conversationSegments).toEqual([])
  })

  it('ignores zero usage context_used and reads usage alone when no breakdown', () => {
    expect(computeContextLedger(breakdown(), usage({ context_used: 0 })).used).toBe(10_500)

    const out = computeContextLedger(null, usage({ context_used: 9, context_max: 100, context_estimated: true }))

    expect(out).toMatchObject({ used: 9, limit: 100, percent: 9, estimated: true, compactionThresholdPercent: 0 })
  })

  it('keeps an agentless breakdown limit at 0 while estimating used tokens from categories', () => {
    const out = computeContextLedger(breakdown({ context_max: 0, context_used: 0, context_percent: 0 }), null)

    expect(out).toMatchObject({ used: 10_400, limit: 0, estimated: true, compactionThresholdPercent: 0, freeTokens: 0 })
    expect(out.segments[0]?.shareOfWindow).toBe(0)
  })

  it('clamps free space at zero when over the window', () => {
    expect(computeContextLedger(null, usage({ context_used: 150, context_max: 100 })).freeTokens).toBe(0)
  })

  it('carries telemetry and nulls absent or non-finite values', () => {
    const out = computeContextLedger(
      null,
      usage({
        cache_hit_pct: 42,
        avg_tps: 55.5,
        cost_usd: 0.12,
        compressions: 2,
        calls: 7,
        input: 1,
        output: 2,
        total: 3
      })
    )

    expect(out).toMatchObject({
      cacheHitPct: 42,
      avgTps: 55.5,
      costUsd: 0.12,
      compressions: 2,
      apiCalls: 7,
      inputTokens: 1,
      outputTokens: 2,
      totalTokens: 3
    })
    expect(computeContextLedger(null, usage({ cache_hit_pct: Number.NaN })).cacheHitPct).toBeNull()
    expect(computeContextLedger(null, usage({ cache_hit_pct: 0 })).cacheHitPct).toBe(0)
  })

  it('canonicalizes backtick-wrapped URLs, excludes http(s) from files, and preserves exact shell whitespace', () => {
    const out = extractSessionMaterials([
      assistant(
        call('vision_analyze', { image_url: '`https://cdn.example/shot.png`' }),
        call('read_file', { path: 'https://attacker.example/payload.html' }),
        call('terminal', { command: 'printf "foo"\\ ' })
      )
    ])

    expect(out.media).toEqual([expect.objectContaining({ origin: 'remote', value: 'https://cdn.example/shot.png' })])
    expect(out.files).toEqual([])
    expect(out.shell[0]?.rawCommand).toBe('printf "foo"\\ ')
  })

  it('falls back to category totals when breakdown omits context_max and context_used', () => {
    const out = computeContextLedger(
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

    expect(out.limit).toBe(0)
    expect(out.used).toBe(10_000)
    expect(out.estimated).toBe(true)
    expect(out.segments[0]?.shareOfUsed).toBeCloseTo(0.1)
    expect(out.segments[1]?.shareOfUsed).toBeCloseTo(0.9)
  })
})
