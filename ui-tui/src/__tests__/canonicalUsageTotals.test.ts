import { beforeEach, expect, it, vi } from 'vitest'

import { createSlashHandler } from '../app/createSlashHandler.js'
import { noteCanonicalCompletion } from '../app/slash/canonicalSessionCommands.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'

const flush = () => new Promise(resolve => setTimeout(resolve, 5))

// The owner's session-cumulative counters (`gateway/session_usage.py::usage_stats`).
const STATS = {
  api_calls: 11,
  compression_count: 1,
  context_length: 128000,
  context_source: 'provider_usage',
  input_tokens: 1100,
  last_prompt_tokens: 900,
  model: 'reads-model',
  output_tokens: 134,
  prompt_tokens: 1100,
  total_tokens: 1234
}

beforeEach(() => {
  resetUiState()
  patchUiState({ sid: 'owner', info: { model: 'm', skills: {}, tools: {} } as any })
})

function harness(stats: Record<string, unknown>) {
  const request = vi.fn(async (method: string) => {
    if (method === 'session.stats') {
      return stats
    }

    throw new Error(`unknown_method: ${method}`)
  })

  const sys = vi.fn()
  const page = vi.fn()
  const panel = vi.fn()

  const slash = createSlashHandler({
    composer: { enqueue: vi.fn() },
    gateway: { gw: { isCanonical: true, request }, rpc: request },
    local: { getHistoryItems: () => [], getLastUserMsg: () => '', maybeWarn: vi.fn() },
    session: { resumeById: vi.fn() },
    slashFlightRef: { current: 0 },
    transcript: { page, panel, send: vi.fn(), setHistoryItems: vi.fn(), sys, trimLastExchange: (x: unknown[]) => x }
  } as any)

  return { page, panel, request, slash, sys }
}

// FINDINGS rows 5/18: main's /usage is ONE "Usage" panel of session totals (all API calls of the
// session, the context line, compressions) — not the messaging gateway's markdown page and not a
// "last turn" panel with a fabricated $0.0000 cost.
it("/usage shows main's session totals panel from the owner's session.stats", async () => {
  const { page, panel, request, slash, sys } = harness(STATS)

  noteCanonicalCompletion('owner', 'adm-1')
  slash('/usage')
  await flush()

  expect(request).toHaveBeenCalledWith('session.stats', { session_id: 'owner' })
  expect(request).not.toHaveBeenCalledWith('slash.exec', expect.anything())
  expect(request).not.toHaveBeenCalledWith('prompt.receipt', expect.anything())
  expect(page).not.toHaveBeenCalled()
  expect(panel).toHaveBeenCalledTimes(1)

  const [title, sections] = panel.mock.calls[0] as [string, { rows: [string, string][]; text?: string }[]]

  expect(title).toBe('Usage')
  // Labels are padded to a fixed column for alignment, so compare on the trimmed label.
  expect(sections[0].rows.map(([k, v]) => [k.trim(), v])).toEqual([
    ['Model', 'reads-model'],
    ['Input tokens', '1,100'],
    ['Output tokens', '134'],
    ['Prompt tokens (total)', '1,100'],
    ['Total tokens', '1,234'],
    ['API calls', '11']
  ])
  expect(sections[1].text).toContain('900 / 128,000 (1%)')
  expect(sections[2].text).toContain('1')
  expect(sys).not.toHaveBeenCalledWith('session totals are not available on the shared gateway yet')
})

// The owner's `session.stats` also carries reasoning / prompt / completion counters; main's CLI
// `/usage` prints those rows, so the panel must render them rather than drop them.
it('/usage prints the reasoning, prompt and completion rows the owner reports', async () => {
  const { panel, slash } = harness({ ...STATS, completion_tokens: 134, prompt_tokens: 45200, reasoning_tokens: 88 })

  slash('/usage')
  await flush()

  expect(panel.mock.calls[0]?.[1][0].rows.map(([k, v]: [string, string]) => [k.trim(), v])).toEqual([
    ['Model', 'reads-model'],
    ['Input tokens', '1,100'],
    ['Output tokens', '134'],
    ['↳ Reasoning (subset)', '88'],
    ['Prompt tokens (total)', '45,200'],
    ['Completion tokens', '134'],
    ['Total tokens', '1,234'],
    ['API calls', '11']
  ])
})

// The owner's stored row also carries session wall-clock and transcript size; main's CLI prints both,
// so the panel must show them rather than describing only this process.
it("/usage prints the session duration and the message count from the owner's row", async () => {
  const { panel, slash } = harness({ ...STATS, message_count: 12, session_started_at: Date.now() / 1000 - 3700 })

  slash('/usage')
  await flush()

  const sections = panel.mock.calls[0]?.[1] as { rows: [string, string][]; text?: string }[]
  const last = sections[0].rows[sections[0].rows.length - 1]

  expect([last[0].trim(), last[1]]).toEqual(['Session duration', '1h 2m'])
  expect(sections.map(s => s.text)).toContain('Messages: 12')
  // The values must clear the longest label: every label is padded past the renderer's 20 columns,
  // which is what stopped 'Prompt tokens (total)' from bumping into its number.
  expect(sections[0].rows.every(([k]) => k.length >= 27)).toBe(true)
})

it('/usage before any API call says so, as main did', async () => {
  const { panel, slash, sys } = harness({ ...STATS, api_calls: 0, total_tokens: 0 })

  slash('/usage')
  await flush()

  expect(panel).not.toHaveBeenCalled()
  expect(sys.mock.calls[0]?.[0]).toMatch(/no API calls/i)
})
