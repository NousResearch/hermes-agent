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
//   node scripts/perf/run.mjs scroll --spawn [--turns 80] [--steps 24]

import { SELECTORS, sleep } from '../lib/cdp.mjs'
import { percentile } from '../lib/stats.mjs'

const COMPOSER_COMPONENTS = ['ChatBar', 'PortalComposer', 'ComposerStatusStack', 'ClassicComposer']

const SWEEP = (steps, record) => `
  (async () => {
    const findScroller = () => {
      const candidates = [
        document.querySelector(${JSON.stringify(SELECTORS.threadViewport)}),
        document.querySelector(${JSON.stringify(SELECTORS.threadContent)})
      ].filter(Boolean)

      for (const el of candidates) {
        if (el.scrollHeight > el.clientHeight + 40) return el
      }

      const content = document.querySelector(${JSON.stringify(SELECTORS.threadContent)})
      let cur = content ? content.parentElement : null
      while (cur) {
        if (cur.scrollHeight > cur.clientHeight + 40) return cur
        cur = cur.parentElement
      }

      return null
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
      await sleep(600)

      // Pass 1: pure timing (render counter OFF).
      const timing = JSON.parse(await cdp.eval(SWEEP(steps, false)))

      if (timing.error) {
        throw new Error(`scroll timing pass failed: ${timing.error}`)
      }

      // Pass 2: attribution (render counter ON).
      const attr = JSON.parse(await cdp.eval(SWEEP(steps, true)))

      if (attr.error) {
        throw new Error(`scroll attribution pass failed: ${attr.error}`)
      }

      const round = n => Math.round(n * 10) / 10
      const maxLongtask = timing.longtasks.length ? Math.max(...timing.longtasks) : 0

      return {
        metrics: {
          frame_p95_ms: round(percentile(timing.frames, 0.95)),
          frame_p99_ms: round(percentile(timing.frames, 0.99)),
          slow_frames_33: timing.frames.filter(f => f > 33).length,
          longtasks_n: timing.longtasks.length,
          longtask_max_ms: round(maxLongtask),
          scroll_commits: attr.commits,
          scroll_renders: attr.totalRenders,
          scroll_wasted_renders: attr.wastedRenders,
          scroll_mounts: attr.totalMounts,
          composer_renders: attr.composerRenders
        },
        detail: {
          frames: timing.frames.length,
          maxScroll: timing.maxScroll,
          sweepRange: timing.sweepRange,
          top: attr.top,
          turns
        }
      }
    } finally {
      await cdp.eval('window.__PERF_DRIVE__.reset()')
    }
  }
}
