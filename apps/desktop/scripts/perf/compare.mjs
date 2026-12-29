// Same-VM base-vs-head comparator for Desktop perf runs (.github/workflows/desktop-perf.yml).
//
// Compare `scripts/perf/run.mjs --json` reports captured on the same runner. Each side
// may be several reports (one per interleaved run). Equal-length sides are paired by
// index (base-i with head-i) and judged on the median per-run delta, which cancels the
// VM drift a pair shares; otherwise each side is reduced to per-metric medians:
//   node scripts/perf/compare.mjs --base b1.json [--base b2.json ...] --head h1.json [...] \
//     [--markdown] [--fail-on-regression]
//
// Exit 2 when the reports share no comparable scenario, 1 on a regression with
// --fail-on-regression, else 0.

import { readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { parseArgs } from 'node:util'

import { isMain } from '../utils.mjs'

const COUNT_METRICS = new Set([
  'commits',
  'composer_renders',
  'idle_commits',
  'idle_mounts',
  'idle_renders',
  'idle_wasted_notifies',
  'idle_wasted_renders',
  'scroll_commits',
  'scroll_mounts',
  'scroll_renders',
  'scroll_wasted_renders',
  'sidebar_renders',
  'sidebar_wasted',
  'total_renders',
  'wasted_notifies',
  'wasted_renders'
])

const EVENT_SPIKE_METRICS = new Set(['keystroke_slow_16', 'longtasks_n', 'slow_frames_33'])

// A single worst frame/long task is one sample, not a distribution: show it in the
// report, never gate on it. The pooled percentiles and >50 ms counts carry the verdict.
// Explicit, not `/_max_ms$/`: `multitab`'s `reveal_max_ms` is a real gated timing.
const INFORMATIONAL_METRICS = new Set(['frame_max_ms', 'longtask_max_ms'])

// Counts that only regress when they move by a meaningful number of events.
const MIN_DELTA_METRICS = new Map([['longtasks_over_50', 2]])

// The regression rule. A metric regresses only when the head median clears BOTH a relative
// threshold and an absolute floor; improvements mirror it. Floors are sized from an A/A run
// (one commit against itself, 3 interleaved runs per side, blacksmith-4vcpu under xvfb: run
// 48960993819): each is at least the widest single-run swing seen there, so one noisy
// instance cannot trip a metric even before the median absorbs it.
//   Each class is two independent comparisons (relative, absolute), never an additive mix.
//   counts (render-churn): > +15% and > +5. Deterministic to within 11 per run in the A/A
//     (`commits`), so they keep this tight rule, not the timing floors.
//   event counts (slow frames, slow keystrokes, long tasks): > 1.5x and > +30 (A/A swing: 30).
//   timings: > +30% and > the floor below (A/A single-run swing in brackets).
const TIMING_FLOORS_MS = {
  frame_p95_ms: 12, // [10.5]; #165125 was +26.6
  frame_p99_ms: 13, // [12.4]
  intermut_p95_ms: 20, // [19.9]
  keystroke_p50_ms: 7, // [0.8]
  keystroke_p95_ms: 7, // [6.9]
  keystroke_p99_ms: 7 // [1.7]
}
// Unlisted timings: 12 ms below a 100 ms baseline [11.0 transcript_longtask_max_ms],
// 45 ms from 100 ms up [41.5 reveal_max_ms, 31 transcript_longtask_ms].
const timingFloorMs = (metric, base) => TIMING_FLOORS_MS[metric] ?? (base >= 100 ? 45 : 12)

// `scroll` pools 3 timing sweeps and the workflow pairs its interleaved runs, so a
// scroll p95/p99 is a far steadier statistic than the single-sweep numbers the global
// floors above were tuned on. The A/A run behind them (48960993819) predated `scroll`,
// where single-sweep same-commit p99 swings reached ~20-27 ms; on unchanged scroll code
// the paired p99 deltas in CI runs 51269127578 / 51432971873 were still 11.6 and 12.7 ms.
// These floors sit above that observed paired noise, while a real 60 ms -> 76 ms shift
// (the lane's typical scroll frame) still flags.
const SCROLL_TIMING_FLOORS_MS = {
  frame_p95_ms: 12,
  frame_p99_ms: 15
}

// Reports round metrics to tenths of a ms; comparing in integer tenths prevents
// IEEE-754 drift (e.g. 16.1 - 9.1 === 7.000000000000002) from crossing an exact
// floor or percentage boundary.
const toTenths = n => Math.round(n * 10)
const pastPct = (from, to, pct) => Math.abs(to - from) * 100 > Math.abs(from) * pct

// Each class: [relative %, absolute floor] to regress, [relative %] to improve.
function judge(base, head, regressPct, improvePct, floor) {
  const b = toTenths(base)
  const h = toTenths(head)
  const f = toTenths(floor)

  if (h - b > f && pastPct(b, h, regressPct)) return 'REGRESSED'
  if (b - h > f && pastPct(b, h, improvePct)) return 'improved'

  return 'ok'
}

function classifyMetricDelta(metric, base, head, scenarioName) {
  if (INFORMATIONAL_METRICS.has(metric)) {
    return 'info'
  }

  const minDelta = MIN_DELTA_METRICS.get(metric)

  if (minDelta !== undefined) {
    const moved = toTenths(head) - toTenths(base)

    return moved >= toTenths(minDelta) ? 'REGRESSED' : moved <= -toTenths(minDelta) ? 'improved' : 'ok'
  }

  return COUNT_METRICS.has(metric)
    ? judge(base, head, 15, 15, 5)
    : EVENT_SPIKE_METRICS.has(metric)
      ? judge(base, head, 50, 33, 30)
      : scenarioName === 'scroll' && metric in SCROLL_TIMING_FLOORS_MS
        ? judge(base, head, 20, 20, SCROLL_TIMING_FLOORS_MS[metric])
        : judge(base, head, 30, 25, timingFloorMs(metric, base))
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = sorted.length >> 1

  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

/**
 * Assemble one scenario's rows and regression flag from its comparable metrics.
 * Each measurement is `{ metric, base, head, delta }`, where `delta` is the
 * difference the thresholds judge: the measured delta between runs, or the paired
 * median delta between interleaved runs. `base + delta` is the head the shared
 * floors see; `head` itself is carried only for the report.
 */
function compareScenario(name, measurements) {
  const rows = []
  let regressed = false

  for (const { metric, base, head, delta } of measurements) {
    const status = classifyMetricDelta(metric, base, base + delta, name)
    regressed = regressed || status === 'REGRESSED'
    rows.push({
      base,
      delta,
      deltaPct: base > 0 ? Math.round((delta / base) * 1000) / 10 : null,
      head,
      metric,
      status
    })
  }

  return rows.length > 0 ? { name, regressed, rows } : null
}

/** Fold several `run.mjs --json` reports of one side into one: per scenario, the median of each metric. */
export function mergeReports(reports) {
  const byName = new Map()

  for (const report of reports) {
    for (const { name, metrics } of report?.results ?? []) {
      const merged = byName.get(name) ?? new Map()
      byName.set(name, merged)

      for (const [metric, value] of Object.entries(metrics ?? {})) {
        if (Number.isFinite(value)) {
          merged.set(metric, [...(merged.get(metric) ?? []), value])
        }
      }
    }
  }

  return {
    results: [...byName].map(([name, metrics]) => ({
      metrics: Object.fromEntries([...metrics].map(([metric, values]) => [metric, Math.round(median(values) * 10) / 10])),
      name
    }))
  }
}

/**
 * Compare two `run.mjs --json` reports (`{ results: [{ name, metrics }] }`).
 * Only scenarios present in both reports are compared.
 */
export function compareRuns(baseReport, headReport) {
  const baseByName = new Map((baseReport?.results ?? []).map(r => [r.name, r]))
  const headNames = new Set((headReport?.results ?? []).map(r => r.name))
  const scenarios = []
  const unmatched = []

  for (const baseEntry of baseReport?.results ?? []) {
    if (!headNames.has(baseEntry.name)) {
      unmatched.push(baseEntry.name)
    }
  }

  for (const headEntry of headReport?.results ?? []) {
    const baseEntry = baseByName.get(headEntry.name)

    if (!baseEntry) {
      unmatched.push(headEntry.name)
      continue
    }

    const measurements = []

    for (const [metric, headVal] of Object.entries(headEntry.metrics ?? {})) {
      const baseVal = baseEntry.metrics?.[metric]

      if (Number.isFinite(headVal) && Number.isFinite(baseVal)) {
        measurements.push({
          base: baseVal,
          delta: Math.round((headVal - baseVal) * 10) / 10,
          head: headVal,
          metric
        })
      }
    }

    const scenario = compareScenario(headEntry.name, measurements)

    if (scenario) {
      scenarios.push(scenario)
    } else {
      unmatched.push(headEntry.name)
    }
  }

  return { regressed: scenarios.some(scenario => scenario.regressed), scenarios, unmatched }
}

const scenarioEntry = (report, name) => (report?.results ?? []).find(entry => entry.name === name)

/**
 * Compare interleaved report pairs (`base-i` with `head-i`, the ABBA order
 * `.github/workflows/desktop-perf.yml` runs). Per-run deltas share the VM state a pair
 * was measured under -- load, thermal drift, page cache -- so gating on their median
 * cancels drift that would otherwise look like a one-sided regression (e.g. a single
 * base run whose only long task was 60 ms against two clean 0 ms runs).
 *
 * The report still shows each side's median for visibility; `delta` is the median
 * paired difference, which is what the floors and percentages are judged against.
 */
export function comparePairedRuns(baseReports, headReports) {
  const pairCount = Math.min(baseReports.length, headReports.length)
  const baseNames = new Set(baseReports.flatMap(report => (report?.results ?? []).map(entry => entry.name)))
  const headNames = new Set(headReports.flatMap(report => (report?.results ?? []).map(entry => entry.name)))
  const unmatched = [
    ...new Set([
      ...[...baseNames].filter(name => !headNames.has(name)),
      ...[...headNames].filter(name => !baseNames.has(name))
    ])
  ]
  const scenarios = []

  for (const name of baseNames) {
    if (!headNames.has(name)) {
      continue
    }

    const pairsByMetric = new Map()

    for (let i = 0; i < pairCount; i++) {
      const baseMetrics = scenarioEntry(baseReports[i], name)?.metrics
      const headMetrics = scenarioEntry(headReports[i], name)?.metrics

      if (!baseMetrics || !headMetrics) {
        continue
      }

      for (const [metric, headVal] of Object.entries(headMetrics)) {
        const baseVal = baseMetrics[metric]

        if (Number.isFinite(baseVal) && Number.isFinite(headVal)) {
          const pairs = pairsByMetric.get(metric) ?? []
          pairs.push([baseVal, headVal])
          pairsByMetric.set(metric, pairs)
        }
      }
    }

    const measurements = []

    for (const [metric, pairs] of pairsByMetric) {
      measurements.push({
        base: Math.round(median(pairs.map(([value]) => value)) * 10) / 10,
        delta: Math.round(median(pairs.map(([base, head]) => head - base)) * 10) / 10,
        head: Math.round(median(pairs.map(([, value]) => value)) * 10) / 10,
        metric
      })
    }

    const scenario = compareScenario(name, measurements)

    if (scenario) {
      scenarios.push(scenario)
    } else {
      unmatched.push(name)
    }
  }

  return { paired: true, regressed: scenarios.some(scenario => scenario.regressed), scenarios, unmatched }
}

export function renderMarkdownReport(comparison, options = {}) {
  const baseLabel = options.baseLabel ?? 'base'
  const headLabel = options.headLabel ?? 'head'
  const runUrl = options.runUrl ?? ''
  const emptyComparison = comparison.scenarios.length === 0
  const headline = emptyComparison
    ? '### ⚠️ Desktop Perf Check — No Matching Scenarios'
    : comparison.regressed
      ? '### ⚠️ Desktop Perf Check — Regression Detected'
      : '### ✅ Desktop Perf Check — No Regressions'

  const method = comparison.paired ? 'median of paired per-run deltas' : 'median of runs'
  const lines = [
    headline,
    '',
    `Same-runner comparison (\`${baseLabel}\` → \`${headLabel}\`, production renderer under \`xvfb\`, ${method}). Advisory only — never blocks a release.`
  ]

  if (emptyComparison) {
    lines.push('', 'No overlapping scenarios were found between base and head reports.')
  } else {
    lines.push('', '| Scenario | Metric | Base | Head | Delta | Status |', '|---|---|---:|---:|---:|---|')

    for (const scenario of comparison.scenarios) {
      for (const row of scenario.rows) {
        const sign = row.delta > 0 ? '+' : ''
        const pct = row.deltaPct === null ? '' : ` (${row.deltaPct > 0 ? '+' : ''}${row.deltaPct}%)`
        const badge =
          row.status === 'REGRESSED'
            ? '⚠️ **REGRESSED**'
            : row.status === 'improved'
              ? '🟢 improved'
              : row.status === 'info'
                ? 'ℹ️ info'
                : 'ok'
        lines.push(
          `| \`${scenario.name}\` | \`${row.metric}\` | ${row.base} | ${row.head} | ${sign}${row.delta}${pct} | ${badge} |`
        )
      }
    }
  }

  if (comparison.unmatched?.length) {
    lines.push('', `Unmatched scenarios skipped: ${comparison.unmatched.map(name => `\`${name}\``).join(', ')}`)
  }

  if (runUrl) {
    lines.push('', `[View workflow run](${runUrl})`)
  }

  return `${lines.join('\n')}\n`
}

export function parseCliArgs(argv) {
  const { values } = parseArgs({
    args: argv,
    options: {
      base: { multiple: true, type: 'string' },
      'base-label': { type: 'string' },
      'fail-on-regression': { default: false, type: 'boolean' },
      head: { multiple: true, type: 'string' },
      'head-label': { type: 'string' },
      markdown: { default: false, type: 'boolean' },
      out: { type: 'string' },
      'run-url': { type: 'string' }
    }
  })

  return values
}

function runCli() {
  const flags = parseCliArgs(process.argv.slice(2))

  if (!flags.base?.length || !flags.head?.length) {
    console.error('usage: node scripts/perf/compare.mjs --base <json>... --head <json>... [--markdown] [--fail-on-regression]')
    process.exit(2)
  }

  const load = paths => paths.map(path => JSON.parse(readFileSync(resolve(path), 'utf8')))
  const baseReports = load(flags.base)
  const headReports = load(flags.head)
  // Equal-length sides are the workflow's interleaved base-i/head-i pairs; compare
  // per-run deltas so VM drift shared by a pair cancels. Unequal sides fall back to
  // comparing the per-side medians.
  const comparison =
    baseReports.length === headReports.length
      ? comparePairedRuns(baseReports, headReports)
      : compareRuns(mergeReports(baseReports), mergeReports(headReports))
  const markdown = renderMarkdownReport(comparison, {
    baseLabel: flags['base-label'] ?? 'base',
    headLabel: flags['head-label'] ?? 'head',
    runUrl: flags['run-url'] ?? ''
  })

  if (flags.out) {
    writeFileSync(resolve(flags.out), flags.markdown ? markdown : `${JSON.stringify(comparison, null, 2)}\n`)
  }

  console.log(flags.markdown ? markdown : JSON.stringify(comparison, null, 2))

  if (comparison.scenarios.length === 0) {
    console.error('no overlapping scenarios between base and head reports')
    process.exit(2)
  }

  if (flags['fail-on-regression'] && comparison.regressed) {
    process.exit(1)
  }
}

if (isMain(import.meta.url)) {
  runCli()
}
