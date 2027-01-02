import { spawnSync } from 'node:child_process'
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { comparePairedRuns, compareRuns, mergeReports, parseCliArgs, renderMarkdownReport } from './perf/compare.mjs'

describe('desktop perf same-VM comparator', () => {
  it('flags the #165125 multitab regression (13.3ms / 1 slow -> 39.9ms / 133 slow)', () => {
    const base = {
      results: [
        {
          metrics: { frame_p95_ms: 13.3, frame_p99_ms: 15.1, slow_frames_33: 1 },
          name: 'multitab'
        }
      ]
    }
    const head = {
      results: [
        {
          metrics: { frame_p95_ms: 39.9, frame_p99_ms: 48.2, slow_frames_33: 133 },
          name: 'multitab'
        }
      ]
    }

    const comparison = compareRuns(base, head)

    expect(comparison.regressed).toBe(true)
    expect(comparison.scenarios[0].regressed).toBe(true)
    expect(comparison.scenarios[0].rows.find(r => r.metric === 'frame_p95_ms')?.status).toBe('REGRESSED')
    expect(comparison.scenarios[0].rows.find(r => r.metric === 'slow_frames_33')?.status).toBe('REGRESSED')

    const md = renderMarkdownReport(comparison, { baseLabel: 'abb24703', headLabel: '7847a8e6' })
    expect(md).toContain('Regression Detected')
    expect(md).toContain('`multitab`')
  })

  it('ignores normal VM timing jitter within threshold', () => {
    const base = {
      results: [
        {
          metrics: { frame_p95_ms: 13.0, slow_frames_33: 0 },
          name: 'multitab'
        },
        {
          metrics: { keystroke_p95_ms: 8.4, keystroke_slow_16: 1 },
          name: 'keystroke'
        }
      ]
    }
    const head = {
      results: [
        {
          metrics: { frame_p95_ms: 15.2, slow_frames_33: 2 },
          name: 'multitab'
        },
        {
          metrics: { keystroke_p95_ms: 10.5, keystroke_slow_16: 2 },
          name: 'keystroke'
        }
      ]
    }

    const comparison = compareRuns(base, head)

    expect(comparison.regressed).toBe(false)
    const md = renderMarkdownReport(comparison)
    expect(md).toContain('No Regressions')
  })

  // Per-run numbers from the A/A calibration run (48960993819): one commit against itself,
  // head run 3 an outlier instance. Nothing here is a regression.
  const aaRuns = {
    base: [
      { frame_p95_ms: 24.5, intermut_p95_ms: 49, slow_frames_33: 1, mf95: 23, mslow: 0, reveal: 165.1 },
      { frame_p95_ms: 30.5, intermut_p95_ms: 41, slow_frames_33: 1, mf95: 23, mslow: 0, reveal: 159.7 },
      { frame_p95_ms: 23.7, intermut_p95_ms: 42.1, slow_frames_33: 0, mf95: 23, mslow: 1, reveal: 155 }
    ],
    head: [
      { frame_p95_ms: 24.7, intermut_p95_ms: 48.6, slow_frames_33: 0, mf95: 23, mslow: 1, reveal: 165.1 },
      { frame_p95_ms: 24.6, intermut_p95_ms: 36.5, slow_frames_33: 1, mf95: 22.9, mslow: 0, reveal: 163.6 },
      { frame_p95_ms: 28.9, intermut_p95_ms: 56.4, slow_frames_33: 15, mf95: 33.4, mslow: 30, reveal: 196.5 }
    ]
  }

  const toReport = ({ frame_p95_ms, intermut_p95_ms, slow_frames_33, mf95, mslow, reveal }) => ({
    results: [
      { metrics: { frame_p95_ms, intermut_p95_ms, slow_frames_33 }, name: 'stream' },
      { metrics: { frame_p95_ms: mf95, reveal_max_ms: reveal, slow_frames_33: mslow }, name: 'multitab' }
    ]
  })

  it('keeps an A/A run clean, per run and as medians', () => {
    const medians = compareRuns(mergeReports(aaRuns.base.map(toReport)), mergeReports(aaRuns.head.map(toReport)))
    expect(medians.regressed).toBe(false)

    // Even the outlier instance alone against the calmest base run stays under every floor.
    const worst = compareRuns(toReport(aaRuns.base[0]), toReport(aaRuns.head[2]))
    expect(worst.scenarios.flatMap(s => s.rows).filter(r => r.status === 'REGRESSED')).toEqual([])
  })

  it('still trips on a real regression past the A/A floors', () => {
    const slower = aaRuns.head.map(run => ({ ...run, intermut_p95_ms: run.intermut_p95_ms + 25, mf95: run.mf95 + 14 }))
    const comparison = compareRuns(mergeReports(aaRuns.base.map(toReport)), mergeReports(slower.map(toReport)))
    const status = (scenario, metric) =>
      comparison.scenarios.find(s => s.name === scenario).rows.find(r => r.metric === metric).status

    expect(status('stream', 'intermut_p95_ms')).toBe('REGRESSED') // 42.1 -> 73.6
    expect(status('multitab', 'frame_p95_ms')).toBe('REGRESSED') // 23 -> 37
    expect(status('stream', 'frame_p95_ms')).toBe('ok')
  })

  it('applies the count rule as two separate thresholds: > +15% and > +5', () => {
    const status = (base, head) =>
      compareRuns(
        { results: [{ metrics: { commits: base }, name: 'render-churn' }] },
        { results: [{ metrics: { commits: head }, name: 'render-churn' }] }
      ).scenarios[0].rows[0].status

    expect(status(100, 116)).toBe('REGRESSED') // +16%, +16 (the old additive form needed > 120)
    expect(status(100, 118)).toBe('REGRESSED')
    expect(status(100, 115)).toBe('ok') // exactly +15%: not over it
    expect(status(100, 105)).toBe('ok') // +5 is not > +5
    expect(status(10, 16)).toBe('REGRESSED') // +6, +60%
    expect(status(10, 15)).toBe('ok') // +50% but only +5
    expect(status(1000, 1006)).toBe('ok') // > +5 but only +0.6%
    expect(status(100, 84)).toBe('improved')
    expect(status(100, 95)).toBe('ok')
  })

  it('flags deterministic render-churn regressions tightly', () => {
    const base = {
      results: [
        {
          metrics: { sidebar_renders: 0, total_renders: 4000, wasted_renders: 100 },
          name: 'render-churn'
        }
      ]
    }
    const head = {
      results: [
        {
          metrics: { sidebar_renders: 12, total_renders: 4050, wasted_renders: 140 },
          name: 'render-churn'
        }
      ]
    }

    const comparison = compareRuns(base, head)

    expect(comparison.regressed).toBe(true)
    expect(comparison.scenarios[0].rows.find(r => r.metric === 'sidebar_renders')?.status).toBe('REGRESSED')
    expect(comparison.scenarios[0].rows.find(r => r.metric === 'wasted_renders')?.status).toBe('REGRESSED')
    expect(comparison.scenarios[0].rows.find(r => r.metric === 'total_renders')?.status).toBe('ok')
  })

  it('collects every --base and --head report of an interleaved run', () => {
    const parsed = parseCliArgs(['--markdown', '--base', 'b1.json', '--head', 'h1.json', '--base', 'b2.json', '--base-label', 'abc'])

    expect(parsed.markdown).toBe(true)
    expect(parsed['base-label']).toBe('abc')
    expect(parsed.base).toEqual(['b1.json', 'b2.json'])
    expect(parsed.head).toEqual(['h1.json'])
  })

  it('folds interleaved runs into per-metric medians', () => {
    const run = (p95, renders) => ({ results: [{ metrics: { frame_p95_ms: p95, total_renders: renders }, name: 'multitab' }] })
    const merged = mergeReports([run(22, 4076), run(35, 4076), run(23, 4076)])

    expect(merged.results).toEqual([{ metrics: { frame_p95_ms: 23, total_renders: 4076 }, name: 'multitab' }])
  })

  it('warns on empty overlap and skips non-finite metric values', () => {
    const empty = compareRuns(
      { results: [{ metrics: { frame_p95_ms: 12 }, name: 'stream' }] },
      { results: [{ metrics: { frame_p95_ms: 14 }, name: 'multitab' }] }
    )

    expect(empty.scenarios).toEqual([])
    expect(empty.unmatched).toEqual(['stream', 'multitab'])
    const emptyMd = renderMarkdownReport(empty)
    expect(emptyMd).toContain('No Matching Scenarios')
    expect(emptyMd).not.toContain('No Regressions')
    expect(emptyMd).toContain('`stream`')

    const nonFinite = compareRuns(
      { results: [{ metrics: { a: Number.NaN, b: Number.POSITIVE_INFINITY, c: 10 }, name: 'keystroke' }] },
      { results: [{ metrics: { a: 5, b: 5, c: 11 }, name: 'keystroke' }] }
    )

    expect(nonFinite.scenarios[0].rows.map(r => r.metric)).toEqual(['c'])

    const allInvalid = compareRuns(
      { results: [{ metrics: { frame_p95_ms: 13.3 }, name: 'multitab' }] },
      { results: [{ metrics: { frame_p95_ms: null }, name: 'multitab' }] }
    )

    expect(allInvalid.scenarios).toEqual([])
    expect(allInvalid.unmatched).toEqual(['multitab'])
    expect(renderMarkdownReport(allInvalid)).toContain('No Matching Scenarios')
  })

  it('exits 2, not 0, from a path with spaces when every metric row is filtered out', () => {
    // The CLI as the workflow runs it: compare.mjs copied out beside utils.mjs (here under a
    // directory with a space, which a hand-rolled argv[1] main guard misses), --fail-on-regression.
    const scripts = dirname(fileURLToPath(import.meta.url))
    const root = mkdtempSync(join(tmpdir(), 'perf compare '))

    try {
      mkdirSync(join(root, 'perf'))
      copyFileSync(join(scripts, 'utils.mjs'), join(root, 'utils.mjs'))
      copyFileSync(join(scripts, 'perf', 'compare.mjs'), join(root, 'perf', 'compare.mjs'))
      const report = value => {
        const file = join(root, `${value}.json`)
        writeFileSync(file, JSON.stringify({ results: [{ metrics: { frame_p95_ms: value }, name: 'multitab' }] }))

        return file
      }
      const cli = (...files) =>
        spawnSync(process.execPath, [join(root, 'perf', 'compare.mjs'), ...files, '--markdown', '--fail-on-regression'], {
          encoding: 'utf8'
        })

      const empty = cli('--base', report(13.3), '--head', report(null))
      expect(empty.status).toBe(2)
      expect(empty.stdout).toContain('No Matching Scenarios')
      expect(empty.stdout).not.toContain('No Regressions')

      expect(cli('--base', report(13.3), '--head', report(13.4)).status).toBe(0)
    } finally {
      rmSync(root, { force: true, recursive: true })
    }
  })

  it('flags idle-poll render/remount storms and scroll composer render regressions under the tight count rule', () => {
    const steady = compareRuns(
      {
        results: [
          {
            metrics: {
              idle_commits: 4,
              idle_mounts: 0,
              idle_renders: 6,
              idle_wasted_notifies: 0,
              idle_wasted_renders: 2,
              longtask_max_ms: 0,
              longtasks_n: 0
            },
            name: 'idle-poll'
          },
          {
            metrics: {
              composer_renders: 0,
              frame_p95_ms: 16.7,
              frame_p99_ms: 16.8,
              scroll_commits: 6,
              scroll_mounts: 0,
              scroll_renders: 40,
              scroll_wasted_renders: 8,
              slow_frames_33: 0
            },
            name: 'scroll'
          }
        ]
      },
      {
        results: [
          {
            metrics: {
              idle_commits: 5,
              idle_mounts: 0,
              idle_renders: 8,
              idle_wasted_notifies: 0,
              idle_wasted_renders: 3,
              longtask_max_ms: 0,
              longtasks_n: 0
            },
            name: 'idle-poll'
          },
          {
            metrics: {
              composer_renders: 0,
              frame_p95_ms: 16.8,
              frame_p99_ms: 17.1,
              scroll_commits: 7,
              scroll_mounts: 0,
              scroll_renders: 42,
              scroll_wasted_renders: 9,
              slow_frames_33: 0
            },
            name: 'scroll'
          }
        ]
      }
    )

    expect(steady.regressed).toBe(false)

    const regressed = compareRuns(
      {
        results: [
          {
            metrics: { idle_mounts: 0, idle_renders: 6, longtask_max_ms: 0 },
            name: 'idle-poll'
          },
          {
            metrics: { composer_renders: 0, scroll_renders: 40 },
            name: 'scroll'
          }
        ]
      },
      {
        results: [
          {
            metrics: { idle_mounts: 12, idle_renders: 1866, longtask_max_ms: 140 },
            name: 'idle-poll'
          },
          {
            metrics: { composer_renders: 162, scroll_renders: 310 },
            name: 'scroll'
          }
        ]
      }
    )

    expect(regressed.regressed).toBe(true)
    const idleRows = Object.fromEntries(regressed.scenarios[0].rows.map(r => [r.metric, r.status]))
    expect(idleRows).toEqual({
      idle_mounts: 'REGRESSED',
      idle_renders: 'REGRESSED',
      longtask_max_ms: 'info'
    })
    const scrollRows = Object.fromEntries(regressed.scenarios[1].rows.map(r => [r.metric, r.status]))
    expect(scrollRows).toEqual({
      composer_renders: 'REGRESSED',
      scroll_renders: 'REGRESSED'
    })
  })

  it('shows single-sample max metrics as info and cancels a one-sided paired tail', () => {
    // Same code on both sides. Base run 1 and head run 2 each caught one long task;
    // the paired medians are 0 (max) and +0.1 ms (p99), so neither is a regression.
    const run = (p99, max) => ({ results: [{ metrics: { frame_p99_ms: p99, longtask_max_ms: max }, name: 'scroll' }] })
    const base = [run(16.7, 60), run(16.8, 0), run(16.9, 0)]
    const head = [run(16.6, 58), run(36.0, 53), run(16.9, 0)]

    const comparison = comparePairedRuns(base, head)
    const rows = Object.fromEntries(comparison.scenarios[0].rows.map(r => [r.metric, r]))

    expect(comparison.regressed).toBe(false)
    expect(rows.longtask_max_ms.status).toBe('info')
    expect(rows.longtask_max_ms.base).toBe(0)
    expect(rows.longtask_max_ms.head).toBe(53)
    expect(rows.frame_p99_ms.status).toBe('ok')
  })

  it('flags a genuine uniform p99 shift across paired scroll runs', () => {
    const run = value => ({ results: [{ metrics: { frame_p99_ms: value }, name: 'scroll' }] })
    // The scroll lane's frames sit near 60 ms; a real ~+27% regression is 60 -> 76 ms.
    const base = [60, 60, 60]
    const head = [76, 76, 76]

    const comparison = comparePairedRuns(base.map(run), head.map(run))

    expect(comparison.regressed).toBe(true)
    expect(comparison.scenarios[0].rows[0].status).toBe('REGRESSED')
  })

  it('keeps a 12 ms paired scroll p99 delta below the observed-noise floor', () => {
    const run = value => ({ results: [{ metrics: { frame_p99_ms: value }, name: 'scroll' }] })
    const base = [60, 61, 59]
    const head = [72, 73, 71]

    const comparison = comparePairedRuns(base.map(run), head.map(run))

    expect(comparison.regressed).toBe(false)
    expect(comparison.scenarios[0].rows[0].delta).toBe(12)
    expect(comparison.scenarios[0].rows[0].status).toBe('ok')
  })

  it('flags a real longtasks_over_50 jump but not a single extra task', () => {
    const run = value => ({ results: [{ metrics: { longtasks_over_50: value }, name: 'scroll' }] })
    const status = head => comparePairedRuns([run(0), run(0), run(0)], head.map(run)).scenarios[0].rows[0].status

    expect(status([3, 3, 3])).toBe('REGRESSED')
    expect(status([1, 1, 1])).toBe('ok')
  })

  it('judges paired deltas, not independently subtracted medians', () => {
    const run = value => ({ results: [{ metrics: { frame_p99_ms: value }, name: 'scroll' }] })
    // Unpaired medians are 50 -> 68 (+18 ms, +36%): subtracting them would flag. The
    // per-pair deltas are [0, +18, 0], a median of 0, so the paired rule stays ok.
    const base = [50, 50, 90]
    const head = [50, 68, 90]

    const comparison = comparePairedRuns(base.map(run), head.map(run))
    const row = comparison.scenarios[0].rows[0]

    expect(row.base).toBe(50)
    expect(row.head).toBe(68)
    expect(row.delta).toBe(0)
    expect(row.status).toBe('ok')
    expect(comparison.regressed).toBe(false)
  })

  it("still gates multitab's reveal_max_ms instead of treating it as informational", () => {
    const comparison = compareRuns(
      { results: [{ metrics: { reveal_max_ms: 165 }, name: 'multitab' }] },
      { results: [{ metrics: { reveal_max_ms: 800 }, name: 'multitab' }] }
    )
    const row = comparison.scenarios[0].rows[0]

    expect(row.status).toBe('REGRESSED')
    expect(row.status).not.toBe('info')
    expect(comparison.regressed).toBe(true)
  })

  it('keeps an exact floating-point floor boundary ok in both directions (9.1 -> 16.1 vs 16.2)', () => {
    const run = value => ({ results: [{ metrics: { keystroke_p95_ms: value }, name: 'keystroke' }] })

    expect(compareRuns(run(9.1), run(16.1)).scenarios[0].rows[0].status).toBe('ok')
    expect(compareRuns(run(9.1), run(16.2)).scenarios[0].rows[0].status).toBe('REGRESSED')
    expect(compareRuns(run(16.1), run(9.1)).scenarios[0].rows[0].status).toBe('ok')
    expect(compareRuns(run(16.2), run(9.1)).scenarios[0].rows[0].status).toBe('improved')
  })
})
