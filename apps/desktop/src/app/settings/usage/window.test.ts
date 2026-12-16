import { describe, expect, it } from 'vitest'

import type { RequestWindowResponse } from '@/types/hermes'

import { emptyBucket, localInputValue, mergeRequestWindows, windowBounds, windowExport } from './window'

const bucket = (requests: number, input: number, observed = 0, estimated = 0) => ({
  ...emptyBucket(),
  estimated_usd: estimated,
  input_tokens: input,
  observed_usd: observed,
  requests
})

function agentWindow(provider: string, at: number, input: number): RequestWindowResponse {
  return {
    by_kind: { auxiliary: emptyBucket(), child: emptyBucket(), main: bucket(1, input, 0, 0.5) },
    end: 2_000,
    providers: [provider],
    rows: [
      {
        api_calls: 1,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        estimated_usd: 0.5,
        input_tokens: input,
        kind: 'main',
        model: 'm',
        observed_usd: null,
        output_tokens: 0,
        provider,
        reasoning_tokens: 0,
        recorded_at: at,
        source: 'cli',
        task: ''
      }
    ],
    sources: ['cli'],
    start: 1_000,
    total: bucket(1, input, 0, 0.5),
    unrecorded: { replies: 1, sessions: 1 }
  }
}

describe('spend window helpers', () => {
  it('reads a local window that crosses midnight and refuses an inverted or oversized one', () => {
    const before = new Date(2026, 11, 13, 23, 55)
    const after = new Date(2026, 11, 14, 0, 10)
    const bounds = windowBounds(localInputValue(before), localInputValue(after))

    expect(bounds).toEqual({ end: after.getTime() / 1000, start: before.getTime() / 1000 })
    expect(bounds && bounds.end - bounds.start).toBe(15 * 60)
    expect(windowBounds(localInputValue(after), localInputValue(before))).toBeNull()
    expect(windowBounds(localInputValue(new Date(2020, 0, 1)), localInputValue(after))).toBeNull()
    expect(windowBounds('not a time', localInputValue(after))).toBeNull()
  })

  it('folds several agents into one window without double counting and keeps rows in time order', () => {
    const merged = mergeRequestWindows([agentWindow('p-2', 1_500, 30), agentWindow('p-1', 1_200, 10)])

    expect(merged.total.requests).toBe(2)
    expect(merged.total.input_tokens).toBe(40)
    expect(merged.by_kind.main.estimated_usd).toBe(1)
    expect(merged.providers).toEqual(['p-1', 'p-2'])
    expect(merged.rows.map(row => row.recorded_at)).toEqual([1_200, 1_500])
    expect(merged.unrecorded).toEqual({ replies: 2, sessions: 2 })
  })

  it('exports only the redacted rows, times in local ISO form', () => {
    const exported = windowExport(agentWindow('p-1', 1_200, 10), { provider: 'p-1', source: '' })

    expect(exported.filters).toEqual({ provider: 'p-1', source: null })
    expect(Object.keys(exported.rows[0]).sort()).toEqual(Object.keys(agentWindow('p-1', 1_200, 10).rows[0]).sort())
    expect(exported.rows[0].recorded_at).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$/)
  })

  it('never writes a local model path, host or a field the export does not name', () => {
    const window = agentWindow('p-1', 1_200, 10)
    const localPaths = [
      '/home/synthetic-person/private/project/model.gguf',
      'C:\\Users\\synthetic\\models\\x.gguf',
      '~/models/secret',
      'http://192.168.1.9:8080/v1',
      'my-box:11434'
    ]

    window.rows = localPaths.map(model => ({ ...window.rows[0], model, session_id: 'synthetic-session' }))
    window.rows.push({ ...window.rows[0], model: 'anthropic/claude-sonnet-4' })
    window.rows.push({ ...window.rows[0], model: 'anthropic.claude-3-5-sonnet-20241022-v2:0' })
    const text = JSON.stringify(windowExport(window, { provider: '', source: '' }))

    expect(text).not.toContain('synthetic')
    expect(text).not.toContain('192.168')
    expect(text).not.toContain('11434')
    expect(windowExport(window, { provider: '', source: '' }).rows.map(row => row.model)).toEqual([
      ...localPaths.map(() => 'local'),
      'anthropic/claude-sonnet-4',
      'anthropic.claude-3-5-sonnet-20241022-v2:0'
    ])
  })
})
