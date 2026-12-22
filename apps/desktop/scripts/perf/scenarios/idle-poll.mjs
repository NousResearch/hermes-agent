// Quiet idle cost: what does a settled, NON-STREAMING chat cost while the user
// reads or steps away?
//
// `idle-cost.mjs` holds N busy streaming tiles for 6s. That never catches the
// regressions users actually feel on an idle desktop:
//   - 30s/5s background polls republishing deep-equal arrays/Maps into nanostores
//     (full-sidebar repaints + 60–140ms long tasks with 0 DOM changes),
//   - composer placeholder timers re-rendering the entire composer tree every 9.6s,
//   - unexpected component mounts/remounts while sitting idle.
//
// This scenario lets the freshly booted chat settle, then observes a quiet
// 12-second window (spanning the 9.6s placeholder cycle and two 5s poll ticks)
// plus one focus-return event (+ 1.5s settle) to exercise no-op profile/cron
// refreshes without waiting a full 30s timer per run.
//
//   node scripts/perf/run.mjs idle-poll --spawn [--seconds 12]

import { sleep } from '../lib/cdp.mjs'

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

const MEASURE = (quietSeconds, focusSettleMs) => `
  (async () => {
    const rc = window.__RENDER_COUNTS__
    if (!rc) return JSON.stringify({ error: 'no-render-counter' })
    const ac = window.__ATOM_CHURN__

    const longtasks = []
    let po = null
    try {
      po = new PerformanceObserver(list => {
        for (const entry of list.getEntries()) longtasks.push(entry.duration)
      })
      po.observe({ entryTypes: ['longtask'] })
    } catch {}

    rc.clear()
    ac?.clear?.()
    rc.start()
    ac?.start?.()

    const t0 = performance.now()
    await new Promise(r => setTimeout(r, ${quietSeconds} * 1000))

    // Exercise the focus-return refresh path (profiles/cron/plugins) after the
    // 5s visiblePoll cooldown has elapsed, then let any no-op responses settle.
    window.dispatchEvent(new Event('focus'))
    await new Promise(r => setTimeout(r, ${focusSettleMs}))

    const elapsedMs = performance.now() - t0
    rc.stop()
    ac?.stop?.()
    try { po?.disconnect() } catch {}

    const all = rc.report(500)
    const totalRenders = all.reduce((sum, row) => sum + (row.renders ?? 0), 0)
    const wastedRenders = all.reduce((sum, row) => sum + (row.wasted ?? 0), 0)
    const totalMounts = all.reduce((sum, row) => sum + (row.mounts ?? 0), 0)
    const atoms = ac?.report?.(100) ?? []
    const wastedNotifies = atoms.reduce((sum, row) => sum + (row.wasted ?? 0), 0)

    return JSON.stringify({
      elapsedMs: Math.round(elapsedMs),
      commits: rc.commits(),
      totalRenders,
      wastedRenders,
      totalMounts,
      wastedNotifies,
      longtasks,
      top: all.slice(0, 12),
      owners: all.filter(row => (row.stateChanged ?? 0) > 0 && (row.propsChanged ?? 0) === 0).slice(0, 10),
      topAtoms: atoms.filter(row => (row.wasted ?? 0) > 0).slice(0, 10)
    })
  })()
`

export default {
  name: 'idle-poll',
  tier: 'ci',
  description: 'Quiet idle renders, unexpected mounts/remounts, atom churn, and long tasks across poll + focus-return.',
  async run(cdp, opts = {}) {
    const seconds = Number(opts.seconds ?? 12)
    const settleMs = Number(opts.settleMs ?? 1500)
    const focusSettleMs = Number(opts.focusSettleMs ?? 1500)

    await cdp.send('Runtime.enable')
    // Let initial boot/hydration commits go completely quiet so we measure steady-state idle.
    await sleep(settleMs)
    await cdp.eval(QUIESCE(1000, 6000))
    const raw = await cdp.eval(MEASURE(seconds, focusSettleMs))
    const data = JSON.parse(raw)

    if (data.error) {
      throw new Error(`idle-poll requires dev/probe render counter (${data.error})`)
    }

    const maxLongtask = data.longtasks.length ? Math.max(...data.longtasks) : 0

    return {
      metrics: {
        idle_commits: data.commits,
        idle_renders: data.totalRenders,
        idle_wasted_renders: data.wastedRenders,
        idle_mounts: data.totalMounts,
        idle_wasted_notifies: data.wastedNotifies,
        longtasks_n: data.longtasks.length,
        longtask_max_ms: Math.round(maxLongtask * 10) / 10
      },
      detail: {
        elapsedMs: data.elapsedMs,
        owners: data.owners,
        top: data.top,
        topAtoms: data.topAtoms
      }
    }
  }
}
