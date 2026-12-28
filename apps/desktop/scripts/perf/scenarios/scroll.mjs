// Transcript scroll frame pacing & render attribution.
//
// Catches regressions where scrolling a long thread off-bottom and back to
// bottom re-renders the composer (`ChatBar`, `PortalComposer`,
// `ComposerStatusStack`) or drops frames on every scroll boundary crossing.
//
// Timing and attribution run as two separate passes (matching `idle-cost.mjs`):
// Pass 1 records pure rAF frame intervals and long tasks with render counting
// OFF; Pass 2 repeats the identical sweep with `window.__RENDER_COUNTS__` ON.
//
// One discarded warm-up sweep runs first: the first scroll over a long transcript
// reveals `content-visibility` subtrees, lays out code blocks and hydrates lazy
// rows, so measuring it would charge first-reveal work to steady-state scroll.
// Pass 1 then pools 3 sweeps (24 up + 24 down frames each = 144 intervals), so
// the nearest-rank p99 is the third-worst frame instead of the single max. Count
// metrics stay per-sweep medians: a single-sweep base report and a pooled head
// report must not differ by a factor of three for the same scroll behavior.
//
//   node scripts/perf/run.mjs scroll --spawn [--turns 80] [--steps 24]

import { SELECTORS, sleep } from '../lib/cdp.mjs'
import { median, percentile } from '../lib/stats.mjs'

const COMPOSER_COMPONENTS = ['ChatBar', 'PortalComposer', 'ComposerStatusStack', 'ClassicComposerBody']

const QUIESCE = (quietMs, timeoutMs) => `
  (async () => {
    const rc = window.__RENDER_COUNTS__
    if (!rc) return 'no-rc'
    rc.clear()
    rc.start()
    const deadline = Date.now() + ${timeoutMs}
    let last = -1
    let stableSince = Date.now()
    while (Date.now() < deadline) {
      await new Promise(r => setTimeout(r, 100))
      const n = rc.commits()
      if (n !== last) { last = n; stableSince = Date.now(); continue }
      if (Date.now() - stableSince >= ${quietMs}) { rc.stop(); return 'quiet:' + n }
    }
    rc.stop()
    return 'timeout:' + last
  })()
`

const SWEEP = (steps, record) => `
  (async () => {
    const findScroller = () => {
      const seen = new Set()
      const candidates = []
      const add = el => {
        if (el && !seen.has(el)) {
          seen.add(el)
          candidates.push(el)
        }
      }

      add(document.querySelector(${JSON.stringify(SELECTORS.threadViewport)}))
      const content = document.querySelector(${JSON.stringify(SELECTORS.threadContent)})
      add(content)
      let cur = content ? content.parentElement : null
      while (cur) {
        add(cur)
        cur = cur.parentElement
      }

      let best = null
      let bestOverflow = 40
      for (const el of candidates) {
        const overflow = el.scrollHeight - el.clientHeight
        if (overflow > bestOverflow) {
          best = el
          bestOverflow = overflow
        }
      }
      return best
    }

    const scroller = findScroller()
    if (!scroller) return JSON.stringify({ error: 'no-scrollable-thread-viewport' })

    const maxScroll = Math.max(0, scroller.scrollHeight - scroller.clientHeight)
    if (maxScroll < 80) return JSON.stringify({ error: 'thread-not-scrollable:' + maxScroll })

    // Park at bottom and let any initial scroll-state sync settle before measuring.
    scroller.scrollTop = maxScroll
    scroller.dispatchEvent(new Event('scroll', { bubbles: false }))
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))

    const rc = window.__RENDER_COUNTS__
    if (${record} && !rc) return JSON.stringify({ error: 'no-render-counter' })

    const longtasks = []
    let po = null
    if (!${record}) {
      try {
        po = new PerformanceObserver(list => {
          for (const entry of list.getEntries()) longtasks.push(entry.duration)
        })
        po.observe({ entryTypes: ['longtask'] })
      } catch {}
    }

    if (${record}) {
      rc.clear()
      rc.start()
    }

    const frames = []
    let last = performance.now()
    const mark = () => {
      const now = performance.now()
      frames.push(now - last)
      last = now
    }

    const sweepRange = Math.round(maxScroll * 0.7)
    const steps = ${steps}

    // Sweep UP off the bottom (flips $threadScrolledUpBySession -> true).
    for (let i = 1; i <= steps; i++) {
      scroller.scrollTop = Math.max(0, maxScroll - Math.round((sweepRange * i) / steps))
      scroller.dispatchEvent(new Event('scroll', { bubbles: false }))
      await new Promise(r => requestAnimationFrame(r))
      mark()
    }

    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))
    // Reset the frame timer across the pause so the first downward frame does not
    // measure three frames at once and corrupt frame_p99_ms / slow_frames_33.
    last = performance.now()

    // Sweep BACK DOWN to bottom (flips $threadScrolledUpBySession -> false).
    for (let i = 1; i <= steps; i++) {
      scroller.scrollTop = Math.min(maxScroll, maxScroll - sweepRange + Math.round((sweepRange * i) / steps))
      scroller.dispatchEvent(new Event('scroll', { bubbles: false }))
      await new Promise(r => requestAnimationFrame(r))
      mark()
    }

    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))

    if (${record}) {
      rc.stop()
    } else {
      try { po?.disconnect() } catch {}
    }

    const all = ${record} ? rc.report(500) : []
    const composerNames = new Set(${JSON.stringify(COMPOSER_COMPONENTS)})
    const composerRenders = all
      .filter(row => composerNames.has(row.name))
      .reduce((sum, row) => sum + (row.renders ?? 0), 0)

    return JSON.stringify({
      maxScroll,
      sweepRange,
      frames,
      longtasks,
      commits: ${record} ? rc.commits() : 0,
      totalRenders: all.reduce((sum, row) => sum + (row.renders ?? 0), 0),
      wastedRenders: all.reduce((sum, row) => sum + (row.wasted ?? 0), 0),
      totalMounts: all.reduce((sum, row) => sum + (row.mounts ?? 0), 0),
      composerRenders,
      top: all.slice(0, 12)
    })
  })()
`

export default {
  name: 'scroll',
  tier: 'ci',
  description: 'Transcript scroll frame pacing (p95/p99, slow frames) plus scroll & composer render attribution.',
  async run(cdp, opts = {}) {
    const turns = Number(opts.turns ?? 80)
    const steps = Number(opts.steps ?? 24)

    await cdp.send('Runtime.enable')
    await cdp.eval(`window.__PERF_DRIVE__.loadTranscript(${turns})`)

    try {
      // Wait for progressive transcript reveal and content-visibility hydration
      // to go quiet before timing so every pass measures steady-state scroll.
      await sleep(1000)
      await cdp.eval(QUIESCE(1000, 8000))

      // Discard one full sweep: the first reveal/layout/hydration pass is a
      // one-time cost, not scroll frame pacing.
      const warmup = JSON.parse(await cdp.eval(SWEEP(steps, false)))

      if (warmup.error) {
        throw new Error(`scroll warm-up pass failed: ${warmup.error}`)
      }

      // Pass 1: pure timing (render counter OFF), 3 pooled sweeps. Pooling
      // frame intervals turns p99 from "the one worst frame" into the
      // third-worst of 144 (24 up + 24 down per sweep), far less A/A-noisy.
      const timingSweeps = []

      for (let i = 0; i < 3; i++) {
        const sample = JSON.parse(await cdp.eval(SWEEP(steps, false)))

        if (sample.error) {
          throw new Error(`scroll timing pass failed: ${sample.error}`)
        }

        timingSweeps.push(sample)
      }

      const timing = timingSweeps[0]
      const frames = timingSweeps.flatMap(s => s.frames)
      const longtasks = timingSweeps.flatMap(s => s.longtasks)
      // The count metrics predate pooling and a base report may hold one sweep, so
      // they are the median per-sweep count rather than the 3-sweep sum.
      const slowFrames = timingSweeps.map(s => s.frames.filter(f => f > 33).length)
      const longtaskCounts = timingSweeps.map(s => s.longtasks.length)

      // Pass 2: attribution (render counter ON). Take the median of 3 short
      // sweeps so an unrelated periodic background poll landing inside one
      // sweep cannot inflate scroll_renders while real scroll regressions hit
      // every sweep.
      const attrSteps = Math.min(steps, 12)
      const sweeps = []

      for (let i = 0; i < 3; i++) {
        const sample = JSON.parse(await cdp.eval(SWEEP(attrSteps, true)))

        if (sample.error) {
          throw new Error(`scroll attribution pass failed: ${sample.error}`)
        }

        sweeps.push(sample)
      }

      const sortedByRenders = [...sweeps].sort((a, b) => a.totalRenders - b.totalRenders)
      const medianSweep = sortedByRenders[1]
      const round = n => Math.round(n * 10) / 10
      const maxLongtask = longtasks.length ? Math.max(...longtasks) : 0

      return {
        metrics: {
          frame_p95_ms: round(percentile(frames, 0.95)),
          frame_p99_ms: round(percentile(frames, 0.99)),
          frame_max_ms: round(frames.length ? Math.max(...frames) : 0),
          slow_frames_33: Math.round(median(slowFrames)),
          longtasks_n: Math.round(median(longtaskCounts)),
          longtask_max_ms: round(maxLongtask),
          longtasks_over_50: longtasks.filter(d => d > 50).length,
          scroll_commits: Math.round(median(sweeps.map(s => s.commits))),
          scroll_renders: Math.round(median(sweeps.map(s => s.totalRenders))),
          scroll_wasted_renders: Math.round(median(sweeps.map(s => s.wastedRenders))),
          scroll_mounts: Math.round(median(sweeps.map(s => s.totalMounts))),
          composer_renders: Math.round(median(sweeps.map(s => s.composerRenders)))
        },
        detail: {
          frames: frames.length,
          maxScroll: timing.maxScroll,
          sweepRange: timing.sweepRange,
          top: medianSweep.top,
          turns
        }
      }
    } finally {
      await cdp.eval('window.__PERF_DRIVE__.reset()')
    }
  }
}
