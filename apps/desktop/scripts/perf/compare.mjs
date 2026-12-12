// Same-VM base-vs-head comparator and hot-path detector for Desktop perf runs.
//
// Compare two `scripts/perf/run.mjs --json` reports captured on the same runner:
//   node scripts/perf/compare.mjs <base.json> <head.json> [--markdown] [--fail-on-regression]
//
// Detect whether a newline-delimited list of changed repo paths (stdin) hits hot
// Desktop rendering/CSS/state paths:
//   git diff --name-only origin/main...HEAD | node scripts/perf/compare.mjs --detect-hot

import { readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { parseArgs } from 'node:util'

import { isMain } from '../utils.mjs'

const COUNT_METRICS = new Set([
  'commits',
  'sidebar_renders',
  'sidebar_wasted',
  'total_renders',
  'wasted_notifies',
  'wasted_renders'
])

const EVENT_SPIKE_METRICS = new Set(['keystroke_slow_16', 'longtasks_n', 'slow_frames_33'])

const HOT_PERF_PATTERNS = [
  /^apps\/desktop\/src\/.+\.css$/,
  /^apps\/desktop\/src\/components\/assistant-ui\//,
  /^apps\/desktop\/src\/components\/pane-shell\//,
  /^apps\/desktop\/src\/app\/chat\/composer\//,
  /^apps\/desktop\/src\/app\/chat\/sidebar\//,
  /^apps\/desktop\/src\/store\//
]

const TEST_FILE_RE = /\.(?:test|spec)\.[cm]?[jt]sx?$/

export function isHotPerfPath(filePath) {
  const normalized = String(filePath || '')
    .trim()
    .replace(/\\/g, '/')

  if (!normalized || TEST_FILE_RE.test(normalized)) {
    return false
  }

  return HOT_PERF_PATTERNS.some(rx => rx.test(normalized))
}

export function matchHotPerfPaths(files) {
  return files.map(f => String(f || '').trim()).filter(isHotPerfPath)
}

function classifyMetricDelta(metric, base, head) {
  const delta = Math.round((head - base) * 10) / 10
  const deltaPct = base > 0 ? Math.round(((head - base) / base) * 1000) / 10 : null

  if (COUNT_METRICS.has(metric)) {
    const regressed = head > base * 1.15 + 5
    const improved = base > 0 && head < base * 0.85 - 5

    return { delta, deltaPct, status: regressed ? 'REGRESSED' : improved ? 'improved' : 'ok' }
  }

  if (EVENT_SPIKE_METRICS.has(metric)) {
    const regressed = head - base >= 5 && head > base * 1.5
    const improved = base - head >= 5 && head < base * 0.67

    return { delta, deltaPct, status: regressed ? 'REGRESSED' : improved ? 'improved' : 'ok' }
  }

  // Timing metrics (*_ms): tolerate small VM noise while catching real jumps.
  const absFloor = base >= 100 ? 25 : 4
  const regressed = head > base * 1.3 && head - base > absFloor
  const improved = base > 0 && head < base * 0.75 && base - head > absFloor

  return { delta, deltaPct, status: regressed ? 'REGRESSED' : improved ? 'improved' : 'ok' }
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
  let regressed = false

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

    const rows = []
    let scenarioRegressed = false

    for (const [metric, headVal] of Object.entries(headEntry.metrics ?? {})) {
      const baseVal = baseEntry.metrics?.[metric]

      if (!Number.isFinite(headVal) || !Number.isFinite(baseVal)) {
        continue
      }

      const verdict = classifyMetricDelta(metric, baseVal, headVal)
      scenarioRegressed = scenarioRegressed || verdict.status === 'REGRESSED'
      rows.push({
        base: baseVal,
        delta: verdict.delta,
        deltaPct: verdict.deltaPct,
        head: headVal,
        metric,
        status: verdict.status
      })
    }

    if (rows.length > 0) {
      regressed = regressed || scenarioRegressed
      scenarios.push({ name: headEntry.name, regressed: scenarioRegressed, rows })
    } else {
      unmatched.push(headEntry.name)
    }
  }

  return { regressed, scenarios, unmatched }
}

export function renderMarkdownReport(comparison, options = {}) {
  const baseLabel = options.baseLabel ?? 'base'
  const headLabel = options.headLabel ?? 'head'
  const runUrl = options.runUrl ?? ''
  const marker = '<!-- desktop-perf-report -->'
  const emptyComparison = comparison.scenarios.length === 0
  const headline = emptyComparison
    ? '### ⚠️ Desktop Perf Check — No Matching Scenarios'
    : comparison.regressed
      ? '### ⚠️ Desktop Perf Check — Regression Detected'
      : '### ✅ Desktop Perf Check — No Regressions'

  const lines = [
    marker,
    headline,
    '',
    `Same-runner comparison (\`${baseLabel}\` → \`${headLabel}\`, production renderer under \`xvfb\`, median of runs). Advisory only — does not block merge.`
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
          row.status === 'REGRESSED' ? '⚠️ **REGRESSED**' : row.status === 'improved' ? '🟢 improved' : 'ok'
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
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    args: argv,
    options: {
      'base-label': { type: 'string' },
      'detect-hot': { default: false, type: 'boolean' },
      'fail-on-regression': { default: false, type: 'boolean' },
      'head-label': { type: 'string' },
      markdown: { default: false, type: 'boolean' },
      out: { type: 'string' },
      'run-url': { type: 'string' }
    }
  })

  return { flags: values, positional: positionals }
}

function runCli() {
  const { flags, positional } = parseCliArgs(process.argv.slice(2))

  if (flags['detect-hot']) {
    const stdin = readFileSync(0, 'utf8')
    const matched = matchHotPerfPaths(stdin.split(/\r?\n/))
    console.log(JSON.stringify({ hot: matched.length > 0, matched }))
    return
  }

  const [basePath, headPath] = positional

  if (!basePath || !headPath) {
    console.error('usage: node scripts/perf/compare.mjs <base.json> <head.json> [--markdown] [--fail-on-regression]')
    process.exit(2)
  }

  const baseReport = JSON.parse(readFileSync(resolve(basePath), 'utf8'))
  const headReport = JSON.parse(readFileSync(resolve(headPath), 'utf8'))
  const comparison = compareRuns(baseReport, headReport)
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
