import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages/types'
import type { CitationSource } from '@/lib/citation-sources'

import { retrievalsBySource } from './report-retrievals'

const PAGE_BYTES = 100_000

const source = (id: string, url: string, excerpt?: string): CitationSource => ({
  excerpt,
  host: new URL(url).host,
  id,
  title: `Source ${id}`,
  url
})

interface Part {
  args?: unknown
  isError?: boolean
  result?: unknown
  timestamp?: number
  toolCallId: string
  toolName: string
  type: 'tool-call'
}

const readPart = (id: string, urls: unknown[], result?: unknown, timestamp = 1_700_000_000): Part => ({
  args: { urls },
  result,
  timestamp,
  toolCallId: id,
  toolName: 'web_extract',
  type: 'tool-call'
})

const pageResult = (url: string, content: string) => JSON.stringify({ results: [{ content, error: null, url }] })

const message = (id: string, parts: unknown[]): ChatMessage =>
  ({ id, parts, role: 'assistant' }) as unknown as ChatMessage

/** A 100 KB page whose listed quote sits at the very end. */
const bigPage = (n: number) => `${'filler words for the page body '.repeat(PAGE_BYTES / 31)} quote number ${n} here`

/** An answer computed with a cold cache: a fresh copy of the sources map. */
const fresh = (messages: readonly ChatMessage[], sources: Map<string, CitationSource | null>) =>
  retrievalsBySource(messages, new Map(sources))

afterEach(() => {
  vi.restoreAllMocks()
})

describe('retrievalsBySource streaming cache', () => {
  it('reads each large page once while a chat streams, with the same answer as a cold read', () => {
    const sources = new Map<string, CitationSource | null>()
    const reads: ChatMessage[] = []

    for (let n = 1; n <= 20; n += 1) {
      const url = `https://example.org/page-${n}`
      sources.set(String(n), source(String(n), url, `quote number ${n}`))
      reads.push(message(`read-${n}`, [readPart(`call-${n}`, [url], pageResult(url, bigPage(n)))]))
    }

    const parse = vi.spyOn(JSON, 'parse')
    const first = retrievalsBySource(reads, sources)
    const coldParses = parse.mock.calls.length

    expect(coldParses).toBeGreaterThanOrEqual(20)
    expect([...first.values()].flat().every(read => read.status === 'ok' && read.quoteFound)).toBe(true)

    // Each streaming tick: a new messages array with a growing assistant reply.
    let messages: readonly ChatMessage[] = reads
    const warm: number[] = []

    for (let tick = 0; tick < 25; tick += 1) {
      messages = [...reads, message('streaming', [{ text: 'x'.repeat(tick), type: 'text' }])]
      parse.mockClear()
      const started = performance.now()
      const answer = retrievalsBySource(messages, sources)
      warm.push(performance.now() - started)

      expect(parse).not.toHaveBeenCalled()
      expect(answer).toEqual(first)
    }

    parse.mockRestore()
    const coldStarted = performance.now()
    const cold = fresh(messages, sources)
    const coldMs = performance.now() - coldStarted

    expect(cold).toEqual(first)
    console.info(
      `[tp66 evidence] 20 x 100 KB reads: cold ${coldMs.toFixed(3)} ms, warm median ${warm.sort((a, b) => a - b)[12].toFixed(4)} ms`
    )
  })

  it('picks up a late result, an error and a retry on the same part object', () => {
    const url = 'https://example.org/density'
    const sources = new Map<string, CitationSource | null>([['1', source('1', url, 'tables')]])
    const part = readPart('late', [url])
    const messages = [message('m', [part])]

    expect(retrievalsBySource(messages, sources).get('1')).toEqual([{ at: 1_700_000_000, status: 'pending' }])

    // The store may settle the part in place: the cached pending entry must not stick.
    part.result = pageResult(url, 'density tables for water')
    expect(retrievalsBySource([...messages], sources).get('1')).toEqual([
      { at: 1_700_000_000, quoteFound: true, status: 'ok' }
    ])

    part.isError = true
    expect(retrievalsBySource([...messages], sources).get('1')).toEqual([{ at: 1_700_000_000, status: 'failed' }])

    part.isError = false
    expect(retrievalsBySource([...messages], sources).get('1')?.[0].at).toBe(1_700_000_000)

    // A retry of the same call restamps it: only the timestamp changes.
    part.timestamp = 1_700_000_500
    expect(retrievalsBySource([...messages], sources).get('1')).toEqual([
      { at: 1_700_000_500, quoteFound: true, status: 'ok' }
    ])

    // Arguments edited to name an unlisted page: the read no longer counts.
    part.args = { urls: ['https://example.com/other'] }
    expect(retrievalsBySource([...messages], sources).has('1')).toBe(false)
  })

  it('picks up a late result delivered as a replacement part', () => {
    const url = 'https://example.org/density'
    const sources = new Map<string, CitationSource | null>([['1', source('1', url)]])
    const pending = readPart('late', [url])

    expect(retrievalsBySource([message('m', [pending])], sources).get('1')?.[0].status).toBe('pending')

    const settled = { ...pending, result: pageResult(url, 'tables') }

    expect(retrievalsBySource([message('m', [settled])], sources).get('1')?.[0].status).toBe('ok')
  })

  it('never reuses one report’s outcome for another report reading the same part', () => {
    const url = 'https://example.org/density'
    const part = readPart('shared', [url], pageResult(url, 'water density tables'))
    const messages = [message('m', [part])]

    const quoted = new Map<string, CitationSource | null>([['1', source('1', url, 'density tables')]])
    const misquoted = new Map<string, CitationSource | null>([['1', source('1', url, 'ice floats')]])
    const otherId = new Map<string, CitationSource | null>([['7', source('7', url)]])

    expect(retrievalsBySource(messages, quoted).get('1')).toEqual([
      { at: 1_700_000_000, quoteFound: true, status: 'ok' }
    ])
    expect(retrievalsBySource(messages, misquoted).get('1')).toEqual([{ at: 1_700_000_000, status: 'ok' }])
    expect([...retrievalsBySource(messages, otherId).keys()]).toEqual(['7'])
    // And back: the first report's answer is unchanged.
    expect(retrievalsBySource(messages, quoted).get('1')?.[0].quoteFound).toBe(true)
  })

  it('keeps transcript order across cached and newly settled reads', () => {
    const url = 'https://example.org/density'
    const sources = new Map<string, CitationSource | null>([['1', source('1', url)]])
    const early = readPart('early', [url], pageResult(url, 'tables'), 100)
    const late = readPart('late', [{ title: 'Density', url }], undefined, 200)
    const messages = [message('a', [early]), message('b', [late])]

    expect(retrievalsBySource(messages, sources).get('1')).toEqual([
      { at: 100, status: 'ok' },
      { at: 200, status: 'pending' }
    ])

    const settled = [message('a', [early]), message('b', [{ ...late, result: JSON.stringify({ error: 'blocked' }) }])]

    expect(retrievalsBySource(settled, sources).get('1')).toEqual([
      { at: 100, status: 'ok' },
      { at: 200, status: 'failed' }
    ])
    expect(retrievalsBySource(settled, sources)).toEqual(fresh(settled, sources))
  })
})
