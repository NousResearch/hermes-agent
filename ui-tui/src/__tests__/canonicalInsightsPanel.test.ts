import { JsonRpcGatewayError } from '@hermes/shared/json-rpc-channel'
import { beforeEach, expect, it, vi } from 'vitest'

import { createSlashHandler } from '../app/createSlashHandler.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'

const flush = () => new Promise(resolve => setTimeout(resolve, 5))

// `insights.get`'s `report` (`agent/insights.py::InsightsEngine.generate()`), the shape the verb
// ships for a store with data. Kept short: the panel's own layout is asserted in insightsPanel.test.ts.
const REPORT = {
  activity: {
    active_days: 3,
    by_day: [
      { count: 2, day: 'Mon' },
      { count: 8, day: 'Tue' },
      { count: 0, day: 'Wed' },
      { count: 4, day: 'Thu' },
      { count: 4, day: 'Fri' },
      { count: 0, day: 'Sat' },
      { count: 1, day: 'Sun' }
    ],
    by_hour: Array.from({ length: 24 }, (_, hour) => ({ count: hour === 11 ? 9 : 0, hour })),
    max_streak: 3
  },
  days: 30,
  empty: false,
  models: [{ model: 'swift-1.5-iq3_s', sessions: 372, total_tokens: 960511296 }],
  overview: {
    avg_messages_per_session: 55.8,
    avg_session_duration: 15360,
    date_range_end: 1794750000,
    date_range_start: 1792237319,
    estimated_cost: 1694.75,
    included_cost_sessions: 0,
    total_hours: 4128,
    total_input_tokens: 88265814,
    total_messages: 55393,
    total_output_tokens: 43665119,
    total_sessions: 992,
    total_tool_calls: 29320,
    total_tokens: 4303942966,
    unknown_cost_sessions: 992,
    user_messages: 2971
  },
  platforms: [{ messages: 28476, platform: 'local', sessions: 372, total_tokens: 2831373762 }],
  skills: {
    summary: { distinct_skills_used: 75, total_skill_edits: 14, total_skill_loads: 1273 },
    top_skills: [{ last_used_at: 1794700000, manage_count: 0, skill: 'hermes-agent', view_count: 113 }]
  },
  source_filter: null,
  tools: [{ count: 21549, percentage: 52.8, tool: 'terminal' }],
  top_sessions: [{ date: 'Nov 13', label: 'Most messages', session_id: 'local-037a5490a1', value: '408 msgs' }]
}

function harness(gw: Record<string, unknown>, report: unknown = REPORT) {
  const request = vi.fn(async (method: string) => {
    if (method === 'insights.get') {
      return { days: 30, messages: 55393, report, sessions: 992 }
    }

    if (method === 'slash.exec') {
      return { output: '  ╔══╗\n  ║ Hermes Insights ║\n  ╚══╝\n  Sessions: 992' }
    }

    throw new Error(`unknown_method: ${method}`)
  })

  const sys = vi.fn()
  const page = vi.fn()
  const panel = vi.fn()

  const slash = createSlashHandler({
    composer: { enqueue: vi.fn() },
    gateway: { gw: { isCanonical: true, request, ...gw }, rpc: request },
    local: { getHistoryItems: () => [], getLastUserMsg: () => '', maybeWarn: vi.fn() },
    session: { resumeById: vi.fn() },
    slashFlightRef: { current: 0 },
    transcript: { page, panel, send: vi.fn(), setHistoryItems: vi.fn(), sys, trimLastExchange: (x: unknown[]) => x }
  } as any)

  return { page, panel, request, slash, sys }
}

beforeEach(() => {
  resetUiState()
  patchUiState({ sid: 'owner', info: { model: 'm', skills: {}, tools: {} } as any })
})

it("/insights renders main's report from the owner's insights.get, not the slash worker", async () => {
  const { page, panel, request, slash, sys } = harness({})

  slash('/insights')
  await flush()

  expect(request).toHaveBeenCalledWith('insights.get', { days: 30 })
  expect(request).not.toHaveBeenCalledWith('slash.exec', expect.anything())
  expect(page).not.toHaveBeenCalled()
  expect(panel).toHaveBeenCalledTimes(1)

  const [title, sections] = panel.mock.calls[0] as [
    string,
    Array<{ items?: string[]; rows?: [string, string][]; title?: string }>
  ]

  expect(title).toBe('📊 Hermes Insights')
  expect(sections.map(s => s.title).filter(Boolean)).toEqual([
    '📋 Overview',
    '💰 Cost',
    '🤖 Models Used',
    '📱 Platforms',
    '🔧 Top Tools',
    '🧠 Top Skills',
    '📅 Activity Patterns',
    '🏆 Notable Sessions'
  ])

  // Overview carries the same counters the CLI prints, in its labels.
  expect(sections[0].rows).toEqual([
    ['Window', 'Last 30 days'],
    ['Period', 'Oct 17, 2026 — Nov 15, 2026']
  ])
  expect(sections[1].rows?.map(([k, v]) => [k, v])).toContainEqual(['Total tokens', '4,303,942,966'])
  expect(sections[1].rows?.map(([k]) => k)).toEqual([
    'Sessions',
    'Messages',
    'Tool calls',
    'User messages',
    'Input tokens',
    'Output tokens',
    'Total tokens',
    'Active time',
    'Avg session',
    'Avg msgs/session'
  ])
  expect(sys).not.toHaveBeenCalled()
})

it('/insights passes the window and the source filter through to the verb', async () => {
  const { request, slash } = harness({})

  slash('/insights 90 --source cli')
  await flush()

  expect(request).toHaveBeenCalledWith('insights.get', { days: 90, source: 'cli' })
})

it('/insights with no sessions in the window says so in one line, no panel', async () => {
  const { panel, slash, sys } = harness({}, { days: 30, empty: true })

  slash('/insights')
  await flush()

  expect(panel).not.toHaveBeenCalled()
  expect(sys).toHaveBeenCalledWith('No sessions found in the last 30 days.')
})

it('/insights refuses a non-numeric window without asking the gateway', async () => {
  const { request, slash, sys } = harness({})

  slash('/insights --days thirty')
  await flush()

  expect(request).not.toHaveBeenCalledWith('insights.get', expect.anything())
  expect(sys).toHaveBeenCalledWith('invalid days: thirty')
})

it('/insights on a legacy gateway keeps the slash worker text in the pager', async () => {
  const { page, panel, request, slash } = harness({ isCanonical: false })

  slash('/insights')
  await flush()

  expect(request).toHaveBeenCalledWith('slash.exec', { command: 'insights', session_id: 'owner' })
  expect(request).not.toHaveBeenCalledWith('insights.get', expect.anything())
  expect(panel).not.toHaveBeenCalled()
  expect(page).toHaveBeenCalledTimes(1)
})

it('/insights names itself when the legacy slash worker times out', async () => {
  const sys = vi.fn()

  const slash = createSlashHandler({
    composer: { enqueue: vi.fn() },
    gateway: {
      gw: {
        getLogTail: vi.fn(() => ''),
        isCanonical: false,
        request: vi.fn((method: string) =>
          method === 'slash.exec'
            ? Promise.reject(new JsonRpcGatewayError('slash worker timed out', { code: 5030 }))
            : Promise.reject(new Error('unknown_method'))
        )
      },
      rpc: vi.fn(() => Promise.resolve({}))
    },
    local: { getHistoryItems: () => [], getLastUserMsg: () => '', maybeWarn: vi.fn() },
    session: { resumeById: vi.fn() },
    slashFlightRef: { current: 0 },
    transcript: {
      page: vi.fn(),
      panel: vi.fn(),
      send: vi.fn(),
      setHistoryItems: vi.fn(),
      sys,
      trimLastExchange: (x: unknown[]) => x
    }
  } as any)

  expect(slash('/insights')).toBe(true)
  await vi.waitFor(() => expect(sys).toHaveBeenCalled())

  const line = String(sys.mock.calls.at(-1)?.[0])

  expect(line).toContain('/insights')
  expect(line).toMatch(/timed out/)
})
