import { totalTokens } from '@/lib/token-usage'
import type {
  AnalyticsDailyEntry,
  AnalyticsModelEntry,
  AnalyticsResponse,
  AnalyticsSkillEntry,
  AnalyticsToolEntry,
  AnalyticsTotals
} from '@/types/hermes'

/** A number a backend may omit; an absent count contributes nothing. */
const n = (value: number | null | undefined): number => value ?? 0

function emptyTotals(): AnalyticsTotals {
  return {
    total_actual_cost: 0,
    total_api_calls: 0,
    total_cache_read: 0,
    total_cache_write: 0,
    total_estimated_cost: 0,
    total_input: 0,
    total_output: 0,
    total_reasoning: 0,
    total_sessions: 0
  }
}

function mergeTotals(parts: readonly AnalyticsResponse[]): AnalyticsTotals {
  return parts.reduce<AnalyticsTotals>((sum, part) => {
    const totals = part.totals

    return {
      total_actual_cost: sum.total_actual_cost + n(totals.total_actual_cost),
      total_api_calls: n(sum.total_api_calls) + n(totals.total_api_calls),
      total_cache_read: n(sum.total_cache_read) + n(totals.total_cache_read),
      total_cache_write: n(sum.total_cache_write) + n(totals.total_cache_write),
      total_estimated_cost: sum.total_estimated_cost + n(totals.total_estimated_cost),
      total_input: n(sum.total_input) + n(totals.total_input),
      total_output: n(sum.total_output) + n(totals.total_output),
      total_reasoning: n(sum.total_reasoning) + n(totals.total_reasoning),
      total_sessions: sum.total_sessions + n(totals.total_sessions)
    }
  }, emptyTotals())
}

function mergeDaily(parts: readonly AnalyticsResponse[]): AnalyticsDailyEntry[] {
  const byDay = new Map<string, AnalyticsDailyEntry>()

  for (const part of parts) {
    for (const entry of part.daily ?? []) {
      const existing = byDay.get(entry.day)

      if (existing) {
        existing.actual_cost += n(entry.actual_cost)
        existing.api_calls += n(entry.api_calls)
        existing.cache_read_tokens += n(entry.cache_read_tokens)
        existing.cache_write_tokens = n(existing.cache_write_tokens) + n(entry.cache_write_tokens)
        existing.estimated_cost += n(entry.estimated_cost)
        existing.input_tokens += n(entry.input_tokens)
        existing.output_tokens += n(entry.output_tokens)
        existing.reasoning_tokens += n(entry.reasoning_tokens)
        existing.sessions += n(entry.sessions)
      } else {
        byDay.set(entry.day, {
          ...entry,
          actual_cost: n(entry.actual_cost),
          api_calls: n(entry.api_calls),
          cache_read_tokens: n(entry.cache_read_tokens),
          cache_write_tokens: n(entry.cache_write_tokens),
          estimated_cost: n(entry.estimated_cost),
          input_tokens: n(entry.input_tokens),
          output_tokens: n(entry.output_tokens),
          reasoning_tokens: n(entry.reasoning_tokens),
          sessions: n(entry.sessions)
        })
      }
    }
  }

  return [...byDay.values()].sort((left, right) => left.day.localeCompare(right.day))
}

function mergeModels(parts: readonly AnalyticsResponse[]): AnalyticsModelEntry[] {
  const byModel = new Map<string, AnalyticsModelEntry>()

  for (const part of parts) {
    for (const entry of part.by_model ?? []) {
      const existing = byModel.get(entry.model)

      if (existing) {
        existing.api_calls += n(entry.api_calls)
        existing.cache_read_tokens = n(existing.cache_read_tokens) + n(entry.cache_read_tokens)
        existing.cache_write_tokens = n(existing.cache_write_tokens) + n(entry.cache_write_tokens)
        existing.estimated_cost += n(entry.estimated_cost)
        existing.input_tokens += n(entry.input_tokens)
        existing.output_tokens += n(entry.output_tokens)
        existing.sessions += n(entry.sessions)
      } else {
        byModel.set(entry.model, {
          ...entry,
          api_calls: n(entry.api_calls),
          cache_read_tokens: n(entry.cache_read_tokens),
          cache_write_tokens: n(entry.cache_write_tokens),
          estimated_cost: n(entry.estimated_cost),
          input_tokens: n(entry.input_tokens),
          output_tokens: n(entry.output_tokens),
          sessions: n(entry.sessions)
        })
      }
    }
  }

  return [...byModel.values()].sort(
    (left, right) =>
      (totalTokens(right) || n(right.api_calls)) - (totalTokens(left) || n(left.api_calls)) ||
      left.model.localeCompare(right.model)
  )
}

function mergeSkills(parts: readonly AnalyticsResponse[]): {
  summary: AnalyticsResponse['skills']['summary']
  top_skills: AnalyticsSkillEntry[]
} {
  const summary = {
    distinct_skills_used: 0,
    total_skill_actions: 0,
    total_skill_edits: 0,
    total_skill_loads: 0
  }
  const bySkill = new Map<string, AnalyticsSkillEntry>()

  for (const part of parts) {
    const partSummary = part.skills?.summary

    if (partSummary) {
      summary.total_skill_actions += n(partSummary.total_skill_actions)
      summary.total_skill_edits += n(partSummary.total_skill_edits)
      summary.total_skill_loads += n(partSummary.total_skill_loads)
    }

    for (const entry of part.skills?.top_skills ?? []) {
      const existing = bySkill.get(entry.skill)

      if (existing) {
        existing.manage_count += n(entry.manage_count)
        existing.total_count += n(entry.total_count)
        existing.view_count += n(entry.view_count)
        existing.last_used_at = Math.max(n(existing.last_used_at), n(entry.last_used_at)) || null
      } else {
        bySkill.set(entry.skill, {
          ...entry,
          manage_count: n(entry.manage_count),
          total_count: n(entry.total_count),
          view_count: n(entry.view_count)
        })
      }
    }
  }

  const topSkills = [...bySkill.values()].sort(
    (left, right) => n(right.total_count) - n(left.total_count) || left.skill.localeCompare(right.skill)
  )

  summary.distinct_skills_used = Math.max(
    summary.distinct_skills_used,
    ...parts.map(part => n(part.skills?.summary?.distinct_skills_used)),
    topSkills.length
  )

  for (const entry of topSkills) {
    entry.percentage = summary.total_skill_actions > 0 ? (n(entry.total_count) / summary.total_skill_actions) * 100 : 0
  }

  return { summary, top_skills: topSkills }
}

function mergeTools(parts: readonly AnalyticsResponse[]): AnalyticsToolEntry[] | undefined {
  if (!parts.some(part => part.tools)) {
    return undefined
  }

  const byTool = new Map<string, AnalyticsToolEntry>()

  for (const part of parts) {
    for (const entry of part.tools ?? []) {
      const existing = byTool.get(entry.tool)

      if (existing) {
        existing.count += n(entry.count)
      } else {
        byTool.set(entry.tool, { ...entry, count: n(entry.count) })
      }
    }
  }

  const tools = [...byTool.values()].sort(
    (left, right) => n(right.count) - n(left.count) || left.tool.localeCompare(right.tool)
  )
  const total = tools.reduce((sum, entry) => sum + n(entry.count), 0)

  for (const entry of tools) {
    entry.percentage = total > 0 ? (n(entry.count) / total) * 100 : 0
  }

  return tools
}

/** One machine's agents folded into the single answer the Usage page renders: totals summed, daily
 *  rows merged by day (ascending), models and skills merged by name (descending). Empty input is a
 *  well-formed empty period so the page can show its normal no-usage state. */
export function mergeUsageAnalytics(parts: readonly AnalyticsResponse[], periodDays: number): AnalyticsResponse {
  return {
    by_model: mergeModels(parts),
    daily: mergeDaily(parts),
    period_days: periodDays,
    skills: mergeSkills(parts),
    tools: mergeTools(parts),
    totals: mergeTotals(parts)
  }
}
