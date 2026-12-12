import { t } from '../../i18n/runtime.js'
import type { PanelSection } from '../../types.js'

/** `insights.get`'s `report` (`tui_gateway/contracts/tools_commands.py::InsightsReport`), which is
 *  `agent/insights.py::InsightsEngine.generate()` on the wire. Declared locally the way
 *  `ToolsShowResult` is in canonicalSessionCommands.ts: the generated contract TS is a shared-app
 *  module, not a package export. */
export interface InsightsOverview {
  avg_messages_per_session?: number
  avg_session_duration?: number
  date_range_end?: number | null
  date_range_start?: number | null
  estimated_cost?: number
  included_cost_sessions?: number
  total_hours?: number
  total_input_tokens?: number
  total_messages?: number
  total_output_tokens?: number
  total_sessions?: number
  total_tool_calls?: number
  total_tokens?: number
  unknown_cost_sessions?: number
  user_messages?: number
}

export interface InsightsModelRow {
  model?: string
  sessions?: number
  total_tokens?: number
}

export interface InsightsPlatformRow {
  messages?: number
  platform?: string
  sessions?: number
  total_tokens?: number
}

export interface InsightsToolRow {
  count?: number
  percentage?: number
  tool?: string
}

export interface InsightsSkillRow {
  last_used_at?: number | null
  manage_count?: number
  skill?: string
  view_count?: number
}

export interface InsightsActivity {
  active_days?: number
  by_day?: Array<{ count?: number; day?: string }>
  by_hour?: Array<{ count?: number; hour?: number }>
  max_streak?: number
}

export interface InsightsTopSession {
  date?: string
  label?: string
  session_id?: string
  value?: string
}

export interface InsightsReport {
  activity?: InsightsActivity | null
  days?: number
  empty?: boolean
  models?: InsightsModelRow[]
  overview?: InsightsOverview | null
  platforms?: InsightsPlatformRow[]
  skills?: {
    summary?: { distinct_skills_used?: number; total_skill_edits?: number; total_skill_loads?: number }
    top_skills?: InsightsSkillRow[]
  } | null
  source_filter?: string | null
  tools?: InsightsToolRow[]
  top_sessions?: InsightsTopSession[]
}

/** The classic CLI's `f"{n:,}"` (C-locale grouping, so table columns stay aligned in every locale). */
const n = (v: null | number | undefined) => Math.round(v ?? 0).toLocaleString('en-US')

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

/** `%b %d`, and `%b %d, %Y` with `year`: `agent/insights.py::_day` and the CLI's period line. */
function fmtDate(ts: number, year = false): string {
  const d = new Date(ts * 1000)

  if (Number.isNaN(d.getTime())) {
    return '?'
  }

  const md = `${MONTHS[d.getMonth()]} ${String(d.getDate()).padStart(2, '0')}`

  return year ? `${MONTHS[d.getMonth()]} ${String(d.getDate()).padStart(2, '0')}, ${d.getFullYear()}` : md
}

/** `agent/usage_pricing.py::format_duration_compact`, so a duration reads the same on both
 *  surfaces: `45s`, `12m`, `3h 5m`, `1.4d`. Python formats with ROUND_HALF_EVEN, `toFixed` rounds
 *  half away from zero: they can only differ on an exact .5 boundary, never on the width. */
export function fmtDurationCompact(seconds: number): string {
  const s = Math.max(0, seconds)

  if (s < 60) {
    return `${s.toFixed(0)}s`
  }

  const minutes = s / 60

  if (minutes < 60) {
    return `${minutes.toFixed(0)}m`
  }

  const hours = minutes / 60

  if (hours < 24) {
    const remaining = Math.trunc(minutes % 60)

    return remaining ? `${Math.trunc(hours)}h ${remaining}m` : `${Math.trunc(hours)}h`
  }

  return `${(hours / 24).toFixed(1)}d`
}

/** `agent/usage_pricing.py::format_cost_label`: zero → `$0.00`, sub-cent → 4 dp (never a
 *  zero-looking label), else `~$1.23`. The insights cost buckets route through it. */
export function fmtCostLabel(amount: number): string {
  const v = Number(amount)

  if (!v) {
    return '$0.00'
  }

  if (v < 0.01) {
    const label = `~$${v.toFixed(4)}`

    return label === '~$0.0000' ? '~$<0.0001' : label
  }

  return `~$${v.toFixed(2)}`
}

/** `agent/insights.py::_bar_chart(values, max_width)`. */
function barsFor(values: number[], maxWidth = 15): string[] {
  const peak = Math.max(...values, 0)

  if (!peak) {
    return values.map(() => '')
  }

  return values.map(v => (v > 0 ? '█'.repeat(Math.max(1, Math.trunc((v / peak) * maxWidth))) : ''))
}

/** `agent/insights.py::_hour12`. */
const hour12 = (hr: number) => `${hr % 12 || 12}${hr < 12 ? 'AM' : 'PM'}`

/** One table line, with the CLI's column widths: fixed `padEnd` for the name column and
 *  `padStart` for every numeric column, so the columns line up at any locale. */
const columns = (cells: Array<[string, number, 'l' | 'r']>) =>
  cells.map(([text, width, align]) => (align === 'l' ? text.padEnd(width) : text.padStart(width))).join(' ')

/** One report section, or `null` when its rows are empty; `insightsSections` assembles them in
 *  main's `/insights` order. Each builder is a phase of `agent/insights.py::format_terminal`,
 *  ported row for row. */
function overviewSection(o: InsightsOverview | null | undefined): PanelSection | null {
  if (!o) {
    return null
  }

  const rows: [string, string][] = [
    [t('slashCmd.session.insights.rowSessions'), n(o.total_sessions)],
    [t('slashCmd.session.insights.rowMessages'), n(o.total_messages)],
    [t('slashCmd.session.insights.rowToolCalls'), n(o.total_tool_calls)],
    [t('slashCmd.session.insights.rowUserMessages'), n(o.user_messages)],
    [t('slashCmd.session.insights.rowInputTokens'), n(o.total_input_tokens)],
    [t('slashCmd.session.insights.rowOutputTokens'), n(o.total_output_tokens)],
    [t('slashCmd.session.insights.rowTotalTokens'), n(o.total_tokens)]
  ]

  if ((o.total_hours ?? 0) > 0) {
    rows.push(
      [t('slashCmd.session.insights.rowActiveTime'), `~${fmtDurationCompact((o.total_hours ?? 0) * 3600)}`],
      [t('slashCmd.session.insights.rowAvgSession'), `~${fmtDurationCompact(o.avg_session_duration ?? 0)}`]
    )
  }

  rows.push([t('slashCmd.session.insights.rowAvgMsgs'), (o.avg_messages_per_session ?? 0).toFixed(1)])

  return { rows, title: t('slashCmd.session.insights.titleOverview') }
}

function costSection(o: InsightsOverview | null | undefined): PanelSection | null {
  // The three cost buckets, non-zero only: an included/unknown count is the honest face of a $0
  // estimate (agent/insights.py::format_terminal's `_cost_lines`).
  const cost: [string, string][] = []
  const estimated = o?.estimated_cost ?? 0

  if (estimated > 0) {
    cost.push([t('slashCmd.session.insights.costEstimated'), fmtCostLabel(estimated)])
  }

  if ((o?.included_cost_sessions ?? 0) > 0) {
    cost.push([
      t('slashCmd.session.insights.costIncludedLabel'),
      t('slashCmd.session.insights.costIncluded', n(o?.included_cost_sessions))
    ])
  }

  if ((o?.unknown_cost_sessions ?? 0) > 0) {
    cost.push([
      t('slashCmd.session.insights.costUnknownLabel'),
      t('slashCmd.session.insights.costUnknown', n(o?.unknown_cost_sessions))
    ])
  }

  return cost.length ? { rows: cost, title: t('slashCmd.session.insights.titleCost') } : null
}

function modelsSection(rows: InsightsModelRow[] | undefined): PanelSection | null {
  const models = rows ?? []

  if (!models.length) {
    return null
  }

  const lines = [
    columns([
      [t('slashCmd.session.insights.colModel'), 30, 'l'],
      [t('slashCmd.session.insights.colSessions'), 8, 'r'],
      [t('slashCmd.session.insights.colTokens'), 12, 'r']
    ])
  ]

  lines.push(
    ...models.map(m =>
      columns([
        [(m.model ?? 'unknown').slice(0, 28), 30, 'l'],
        [n(m.sessions), 8, 'r'],
        [n(m.total_tokens), 12, 'r']
      ])
    )
  )

  return { items: lines, title: t('slashCmd.session.insights.titleModels') }
}

function platformsSection(rows: InsightsPlatformRow[] | undefined): PanelSection | null {
  const platforms = rows ?? []

  // The CLI skips this section when the only platform is `cli` (a plain terminal session).
  if (!(platforms.length > 1 || (platforms.length === 1 && platforms[0]?.platform !== 'cli'))) {
    return null
  }

  const lines = [
    columns([
      [t('slashCmd.session.insights.colPlatform'), 14, 'l'],
      [t('slashCmd.session.insights.colSessions'), 8, 'r'],
      [t('slashCmd.session.insights.colMessages'), 10, 'r'],
      [t('slashCmd.session.insights.colTokens'), 14, 'r']
    ])
  ]

  lines.push(
    ...platforms.map(p =>
      columns([
        [p.platform ?? 'unknown', 14, 'l'],
        [n(p.sessions), 8, 'r'],
        [n(p.messages), 10, 'r'],
        [n(p.total_tokens), 14, 'r']
      ])
    )
  )

  return { items: lines, title: t('slashCmd.session.insights.titlePlatforms') }
}

function toolsSection(rows: InsightsToolRow[] | undefined): PanelSection | null {
  const tools = rows ?? []

  if (!tools.length) {
    return null
  }

  const pct = (v: number | undefined) => `${(v ?? 0).toFixed(1)}%`

  const lines = [
    columns([
      [t('slashCmd.session.insights.colTool'), 28, 'l'],
      [t('slashCmd.session.insights.colCalls'), 8, 'r'],
      [t('slashCmd.session.insights.colPct'), 7, 'r']
    ])
  ]

  lines.push(
    ...tools.slice(0, 15).map(tool =>
      columns([
        [tool.tool ?? '', 28, 'l'],
        [n(tool.count), 8, 'r'],
        [pct(tool.percentage), 7, 'r']
      ])
    )
  )

  if (tools.length > 15) {
    lines.push(t('slashCmd.session.insights.moreTools', String(tools.length - 15)))
  }

  return { items: lines, title: t('slashCmd.session.insights.titleTools') }
}

function skillsSection(skills: InsightsReport['skills']): PanelSection | null {
  const topSkills = skills?.top_skills ?? []

  if (!topSkills.length) {
    return null
  }

  const lines = [
    columns([
      [t('slashCmd.session.insights.colSkill'), 28, 'l'],
      [t('slashCmd.session.insights.colLoads'), 7, 'r'],
      [t('slashCmd.session.insights.colEdits'), 7, 'r'],
      [t('slashCmd.session.insights.colLastUsed'), 11, 'r']
    ])
  ]

  lines.push(
    ...topSkills.slice(0, 10).map(skill =>
      columns([
        [(skill.skill ?? '').slice(0, 28), 28, 'l'],
        [n(skill.view_count), 7, 'r'],
        [n(skill.manage_count), 7, 'r'],
        [skill.last_used_at ? fmtDate(skill.last_used_at) : '—', 11, 'r']
      ])
    )
  )

  const s = skills?.summary

  lines.push(
    t(
      'slashCmd.session.insights.skillsSummary',
      n(s?.distinct_skills_used),
      n(s?.total_skill_loads),
      n(s?.total_skill_edits)
    )
  )

  return { items: lines, title: t('slashCmd.session.insights.titleSkills') }
}

function activitySection(activity: InsightsActivity | null | undefined): PanelSection | null {
  const byDay = activity?.by_day ?? []

  if (!byDay.length) {
    return null
  }

  const bars = barsFor(byDay.map(d => d.count ?? 0))
  const lines = byDay.map((d, i) => `${(d.day ?? '').padEnd(4)} ${bars[i].padEnd(15)} ${n(d.count)}`)

  const busy = (activity?.by_hour ?? [])
    .filter(h => (h.count ?? 0) > 0)
    .slice()
    .sort((a, b) => (b.count ?? 0) - (a.count ?? 0))
    .slice(0, 5)

  if (busy.length) {
    lines.push(
      '',
      t('slashCmd.session.insights.peakHours', busy.map(h => `${hour12(h.hour ?? 0)} (${n(h.count)})`).join(', '))
    )
  }

  if ((activity?.active_days ?? 0) > 0) {
    lines.push(t('slashCmd.session.insights.activeDays', n(activity?.active_days)))
  }

  if ((activity?.max_streak ?? 0) > 1) {
    lines.push(t('slashCmd.session.insights.bestStreak', n(activity?.max_streak)))
  }

  return { items: lines, title: t('slashCmd.session.insights.titleActivity') }
}

function topSessionsSection(rows: InsightsTopSession[] | undefined): PanelSection | null {
  const top = rows ?? []

  if (!top.length) {
    return null
  }

  const lines = top.map(ts =>
    columns([
      [ts.label ?? '', 20, 'l'],
      [ts.value ?? '', 18, 'l'],
      [`(${ts.date ?? '?'}, ${ts.session_id ?? ''})`, 1, 'l']
    ])
  )

  return { items: lines, title: t('slashCmd.session.insights.titleNotable') }
}

/** main's `/insights` body (`agent/insights.py::format_terminal`) as Ink panel sections: the same
 *  sections, the same rows, the same numbers. The CLI draws its own `╔…╝` box; the `Panel`
 *  component owns the frame here, so no box characters are emitted. */
export function insightsSections(r: InsightsReport): PanelSection[] {
  const o = r.overview
  const sections: PanelSection[] = []
  const days = String(r.days ?? 30)
  const source = r.source_filter ?? ''

  // The CLI's box header ("Last 30 days") and its `Period:` line, as the panel's leading rows.
  const head: [string, string][] = [
    [t('slashCmd.session.insights.labelWindow'), t('slashCmd.session.insights.window', days, source)]
  ]

  if (o?.date_range_start && o?.date_range_end) {
    head.push([
      t('slashCmd.session.insights.labelPeriod'),
      t('slashCmd.session.insights.period', fmtDate(o.date_range_start, true), fmtDate(o.date_range_end, true))
    ])
  }

  sections.push({ rows: head })

  for (const section of [
    overviewSection(o),
    costSection(o),
    modelsSection(r.models),
    platformsSection(r.platforms),
    toolsSection(r.tools),
    skillsSection(r.skills),
    activitySection(r.activity),
    topSessionsSection(r.top_sessions)
  ]) {
    if (section) {
      sections.push(section)
    }
  }

  return sections
}/** main's `/insights` argument parsing (`hermes_cli/cli_info_mixin.py::_show_insights`): `--days N`
 *  / a bare `N` set the window, `--source X` filters the platform, and a non-numeric `--days` value
 *  is refused with the CLI's own line. */
export function parseInsightsArg(arg: string): { days: number; invalid: string; source: string } {
  const parts = arg.trim().split(/\s+/).filter(Boolean)
  let days = 30
  let source = ''
  let invalid = ''

  for (let i = 0; i < parts.length; i++) {
    // Each two-token flag consumes `parts[i]` and `parts[i + 1]`: the `++i` lands on the value and
    // the loop's own step moves past it, matching main's `i += 2`.
    if (parts[i] === '--days' && i + 1 < parts.length) {
      const raw = parts[++i]

      if (/^\d+$/.test(raw)) {
        days = Number(raw)
      } else {
        invalid = raw
      }
    } else if (parts[i] === '--source' && i + 1 < parts.length) {
      source = parts[++i]
    } else if (/^\d+$/.test(parts[i])) {
      days = Number(parts[i])
    }
  }

  return { days, invalid, source }
}
