import { describe, expect, it } from 'vitest'

import {
  fmtCostLabel,
  fmtDurationCompact,
  type InsightsReport,
  insightsSections,
  parseInsightsArg
} from '../app/slash/insightsPanel.js'

const at = (iso: string) => new Date(iso).getTime() / 1000

const day = (iso: string) => {
  const d = new Date(iso)

  return `${['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][d.getMonth()]} ${String(d.getDate()).padStart(2, '0')}`
}

const REPORT: InsightsReport = {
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
    by_hour: [
      ...Array.from({ length: 24 }, (_, hour) => ({ count: hour === 11 ? 9 : hour === 12 ? 5 : 0, hour })),
      { count: 9, hour: 9 }
    ],
    max_streak: 3
  },
  days: 30,
  empty: false,
  models: [
    { model: 'claude-opus-5-5[1m]', sessions: 206, total_tokens: 1795530499 },
    { model: 'swift-1.5-iq3_s', sessions: 372, total_tokens: 960511296 }
  ],
  overview: {
    avg_messages_per_session: 55.83,
    avg_session_duration: 15360,
    date_range_end: at('2026-11-15T09:00:00'),
    date_range_start: at('2026-10-17T11:41:59'),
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
  platforms: [
    { messages: 28476, platform: 'local', sessions: 372, total_tokens: 2831373762 },
    { messages: 21878, platform: 'subagent', sessions: 296, total_tokens: 997025971 }
  ],
  skills: {
    summary: { distinct_skills_used: 75, total_skill_edits: 14, total_skill_loads: 1273 },
    top_skills: [
      { last_used_at: at('2026-11-14T10:00:00'), manage_count: 0, skill: 'plan-locked-execution', view_count: 170 },
      { last_used_at: at('2026-11-14T10:00:00'), manage_count: 10, skill: 'dalamud-plugin-dev', view_count: 116 }
    ]
  },
  source_filter: null,
  tools: [
    ...Array.from({ length: 16 }, (_, i) => ({ count: 100 - i, percentage: 52.8, tool: `tool_${i}` })),
    { count: 21549, percentage: 52.8, tool: 'terminal' }
  ],
  top_sessions: [
    { date: 'Oct 17', label: 'Longest session', session_id: '20261017_114159_', value: '15.6d' },
    { date: 'Nov 13', label: 'Most messages', session_id: 'local-037a5490a1', value: '408 msgs' }
  ]
}

describe("insightsSections: main's /insights body as Ink panel sections", () => {
  const sections = insightsSections(REPORT)

  it('leads with the CLI box header and the Period line', () => {
    expect(sections[0].rows).toEqual([
      ['Window', 'Last 30 days'],
      ['Period', 'Oct 17, 2026 — Nov 15, 2026']
    ])
  })

  it('shows every Overview counter, the way main labels them', () => {
    expect(sections[1]).toMatchObject({ title: '📋 Overview' })
    expect(sections[1].rows).toEqual([
      ['Sessions', '992'],
      ['Messages', '55,393'],
      ['Tool calls', '29,320'],
      ['User messages', '2,971'],
      ['Input tokens', '88,265,814'],
      ['Output tokens', '43,665,119'],
      ['Total tokens', '4,303,942,966'],
      ['Active time', '~172.0d'],
      ['Avg session', '~4h 16m'],
      ['Avg msgs/session', '55.8']
    ])
  })

  it('shows the non-zero cost buckets and skips an empty one', () => {
    const cost = sections.find(s => s.title === '💰 Cost')

    expect(cost?.rows).toEqual([
      ['Estimated', '~$1694.75'],
      ['Unknown', '992 session(s) (no pricing data)']
    ])

    // A subscription-included count appears in its own row; an unknown of 0 never shows.
    const included = insightsSections({
      ...REPORT,
      overview: { ...REPORT.overview, included_cost_sessions: 42, unknown_cost_sessions: 0 }
    }).find(s => s.title === '💰 Cost')

    expect(included?.rows).toEqual([
      ['Estimated', '~$1694.75'],
      ['Included', '42 session(s) (subscription — no provider invoice)']
    ])
  })

  it("lays the model table at the CLI's column widths", () => {
    const models = sections.find(s => s.title === '🤖 Models Used')

    expect(models?.items).toEqual([
      'Model                          Sessions       Tokens',
      'claude-opus-5-5[1m]                 206 1,795,530,499',
      'swift-1.5-iq3_s                     372  960,511,296'
    ])
  })

  it('drops the Platforms section when the only platform is cli, as main does', () => {
    expect(sections.some(s => s.title === '📱 Platforms')).toBe(true)

    const cliOnly = insightsSections({
      ...REPORT,
      platforms: [{ messages: 10, platform: 'cli', sessions: 1, total_tokens: 10 }]
    })

    expect(cliOnly.some(s => s.title === '📱 Platforms')).toBe(false)

    expect(sections.find(s => s.title === '📱 Platforms')?.items).toEqual([
      'Platform       Sessions   Messages         Tokens',
      'local               372     28,476  2,831,373,762',
      'subagent            296     21,878    997,025,971'
    ])
  })

  it('caps tools at 15 rows and names the remainder', () => {
    const tools = sections.find(s => s.title === '🔧 Top Tools')?.items ?? []

    expect(tools[0]).toBe('Tool                            Calls       %')
    expect(tools).toHaveLength(17)
    expect(tools[16]).toBe('... and 2 more tools')
  })

  it('lists skills with loads, edits, last used, and the summary line', () => {
    const skills = sections.find(s => s.title === '🧠 Top Skills')?.items ?? []

    expect(skills[0]).toBe('Skill                          Loads   Edits   Last used')
    expect(skills[1]).toBe(`plan-locked-execution            170       0      ${day('2026-11-14T10:00:00')}`)
    expect(skills[2]).toBe(`dalamud-plugin-dev               116      10      ${day('2026-11-14T10:00:00')}`)
    expect(skills[3]).toBe('Distinct skills: 75  Loads: 1,273  Edits: 14')
  })

  it('draws the day-of-week bars and the peak-hours line', () => {
    const activity = sections.find(s => s.title === '📅 Activity Patterns')?.items ?? []

    expect(activity.slice(0, 7)).toEqual([
      'Mon  ███             2',
      'Tue  ███████████████ 8',
      'Wed                  0',
      'Thu  ███████         4',
      'Fri  ███████         4',
      'Sat                  0',
      'Sun  █               1'
    ])
    expect(activity.slice(7)).toEqual([
      '',
      'Peak hours: 11AM (9), 9AM (9), 12PM (5)',
      'Active days: 3',
      'Best streak: 3 consecutive days'
    ])
  })

  it('names each notable session with its date and id', () => {
    expect(sections.find(s => s.title === '🏆 Notable Sessions')?.items).toEqual([
      'Longest session      15.6d              (Oct 17, 20261017_114159_)',
      'Most messages        408 msgs           (Nov 13, local-037a5490a1)'
    ])
  })

  it('omits every section the report has no rows for, and keeps the window', () => {
    const bare = insightsSections({ days: 7, empty: false, overview: null, tools: [] })

    expect(bare).toEqual([{ rows: [['Window', 'Last 7 days']] }])
  })

  it('labels the window with the source filter, as main does', () => {
    const rows = insightsSections({ ...REPORT, days: 90, source_filter: 'cli' })[0].rows ?? []

    expect(rows[0]).toEqual(['Window', 'Last 90 days (cli)'])
  })
})

describe("insights formatters match the CLI's", () => {
  it('format_duration_compact: agent/usage_pricing.py, case table from that module', () => {
    for (const [seconds, want] of [
      [0, '0s'],
      [45, '45s'],
      [59.4, '59s'],
      [59.6, '60s'],
      [60, '1m'],
      [90, '2m'],
      [300, '5m'],
      [3599, '60m'],
      [3600, '1h'],
      [3661, '1h 1m'],
      [7325, '2h 2m'],
      [86400, '1.0d'],
      [129600, '1.5d'],
      [604800, '7.0d'],
      [1274400, '14.8d'],
      [14860800, '172.0d']
    ] as Array<[number, string]>) {
      expect(fmtDurationCompact(seconds), `${seconds}s`).toBe(want)
    }
  })

  it('format_cost_label: agent/usage_pricing.py, sub-cent never reads as zero', () => {
    for (const [amount, want] of [
      [0, '$0.00'],
      [0.00004, '~$<0.0001'],
      [0.0001, '~$0.0001'],
      [0.0046, '~$0.0046'],
      [0.00999, '~$0.0100'],
      [0.01, '~$0.01'],
      [0.5, '~$0.50'],
      [1.234, '~$1.23'],
      [1694.75, '~$1694.75'],
      [12345.678, '~$12345.68']
    ] as Array<[number, string]>) {
      expect(fmtCostLabel(amount), String(amount)).toBe(want)
    }
  })
})

describe('parseInsightsArg matches _show_insights', () => {
  it('defaults to 30 days with no filter', () => {
    expect(parseInsightsArg('')).toEqual({ days: 30, invalid: '', source: '' })
  })

  it('takes a bare number as the window', () => {
    expect(parseInsightsArg('90')).toEqual({ days: 90, invalid: '', source: '' })
  })

  it('takes --days and --source in any order, without dropping a flag', () => {
    expect(parseInsightsArg('--days 60 --source cli')).toEqual({ days: 60, invalid: '', source: 'cli' })
    expect(parseInsightsArg('--source subagent 14')).toEqual({ days: 14, invalid: '', source: 'subagent' })
  })

  it("refuses a non-numeric --days value with the CLI's own line", () => {
    expect(parseInsightsArg('--days thirty')).toEqual({ days: 30, invalid: 'thirty', source: '' })
  })

  it('ignores a trailing flag with no value', () => {
    expect(parseInsightsArg('--source')).toEqual({ days: 30, invalid: '', source: '' })
  })
})
