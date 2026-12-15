import type { CronFreshnessRule, CronRunFreshness } from '@/hermes'

// A digest routine's source-freshness check (cron/freshness.py). The sheet offers a few presets as
// one `<cutoff>:<action>` choice; a rule set elsewhere (another cutoff) keeps its own choice so
// opening and saving the sheet never rewrites it.

export const FRESHNESS_OFF = 'off'

export const FRESHNESS_PRESETS = [FRESHNESS_OFF, 'same_day:warn', 'same_day:hold', '24h:warn', '24h:hold'] as const

export function freshnessChoice(rule?: CronFreshnessRule | null): string {
  return rule?.cutoff ? `${rule.cutoff}:${rule.action === 'hold' ? 'hold' : 'warn'}` : FRESHNESS_OFF
}

export function freshnessRule(choice: string): CronFreshnessRule | null {
  const [cutoff, action] = choice.split(':')

  return choice === FRESHNESS_OFF || !cutoff ? null : { action: action === 'hold' ? 'hold' : 'warn', cutoff }
}

/** How a run's source stood against its rule, when it needs saying: a held run, or a delivered one
 *  whose source was stale or carried no date. A fresh source says nothing. */
export type FreshnessMark = 'held' | 'stale' | 'unknown'

export function freshnessMark(freshness?: CronRunFreshness | null): FreshnessMark | null {
  if (!freshness || freshness.verdict === 'fresh') {
    return null
  }

  return freshness.held ? 'held' : freshness.verdict
}

/** The instant the source dates from: its declared time, else the end of its declared coverage. */
export function freshnessSourceTime(freshness: CronRunFreshness): null | string {
  return freshness.source_time || freshness.coverage_to || null
}
