import { describe, expect, it } from 'vitest'

import { compareRuns, isHotPerfPath, matchHotPerfPaths, renderMarkdownReport } from './perf/compare.mjs'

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
    expect(md).toContain('<!-- desktop-perf-report -->')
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

  it('detects hot desktop rendering/CSS/state paths and ignores tests and non-desktop files', () => {
    const changed = [
      'apps/desktop/src/app/redesign/portal-shell.css',
      'apps/desktop/src/components/assistant-ui/thread/list.tsx',
      'apps/desktop/src/components/assistant-ui/thread/list.test.tsx',
      'apps/desktop/src/store/session.ts',
      'apps/desktop/src/store/session.test.ts',
      'gateway/run.py',
      'website/docs/README.md'
    ]

    expect(matchHotPerfPaths(changed)).toEqual([
      'apps/desktop/src/app/redesign/portal-shell.css',
      'apps/desktop/src/components/assistant-ui/thread/list.tsx',
      'apps/desktop/src/store/session.ts'
    ])
    expect(isHotPerfPath('apps/desktop/src/app/settings/settings-home.tsx')).toBe(false)
    expect(isHotPerfPath('apps/desktop/src/app/settings/global-overviews.css')).toBe(true)
  })
})
