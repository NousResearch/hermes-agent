// Per-process CPU sampling for the perf harness, via CDP.
//
// The idle-burn story (#127647) lives in processes, not in the renderer: the
// GPU helper burning ~1.5 cores under the SwiftShader pin shows up as near-zero
// renderer cost while a single composited animation renders unthrottled. No
// renderer-side counter can see that, so the scenario needs per-process
// numbers: CDP `SystemInfo.getProcessInfo` (browser-scoped domain) returns
// every Chromium child with its cumulative `cpuTime` in seconds — the metric
// the tracker's rules ask for (CPU-time deltas over fixed windows, not %CPU).
//
// Two transports, tried in order:
//   1. the page-scoped CDP connection the harness already holds (Electron 44
//      refuses the domain there: "only supported on the browser target");
//   2. a fresh connection to the browser-level target from `/json/version`
//      (what the DevTools spec formally scopes the domain to).
// A sample is `{ pid: number, label: string, cpu: number }[]`; cpu is cumulative
// seconds since process start. Callers take two samples and diff them.

import { CDP } from './cdp.mjs'

/** How long to wait for a single CDP round-trip before giving up on a transport. */
const CDP_TIMEOUT_MS = 5000

export function labelForProcess(row) {
  const type = String(row.type ?? '').toLowerCase()
  const name = String(row.name ?? '')

  if (type === 'browser') return 'main'
  if (type === 'gpu' || type.includes('gpu')) return 'gpu'
  if (type === 'renderer') return 'renderer'
  if (type.includes('zygote')) return 'zygote'
  if (type.includes('utility') || type.includes('service')) return name || 'utility'
  return name || type
}

function withTimeout(promise, ms, what) {
  return Promise.race([
    promise,
    new Promise((_, reject) => setTimeout(() => reject(new Error(`${what} timed out after ${ms}ms`)), ms))
  ])
}

async function sampleViaBrowserTarget(port) {
  const version = await withTimeout(
    fetch(`http://127.0.0.1:${port}/json/version`).then(res => res.json()),
    CDP_TIMEOUT_MS,
    '/json/version'
  )
  const browser = await CDP.open(version.webSocketDebuggerUrl, { timeoutMs: CDP_TIMEOUT_MS })

  try {
    return await withTimeout(processInfo(browser), CDP_TIMEOUT_MS, 'SystemInfo.getProcessInfo')
  } finally {
    browser.close()
  }
}

async function processInfo(cdp) {
  if (typeof cdp?.send !== 'function') {
    throw new Error('not a CDP connection')
  }

  const res = await cdp.send('SystemInfo.getProcessInfo')

  if (!res?.processInfo) {
    throw new Error('no processInfo')
  }

  return res.processInfo
}

/**
 * Sample per-process CPU counters for every Chromium child of the instance.
 *
 * @param {import('./cdp.mjs').CDP} cdp the harness's page-scoped CDP connection
 * @param {{port?: number}} [options] `port` is the instance's CDP HTTP port,
 *   used only for the browser-target fallback
 * @returns {Promise<Array<{pid: number, label: string, cpu: number}>>}
 *   cumulative CPU seconds per process; empty when no transport served the
 *   domain (the scenario reports that as "unavailable" instead of guessing)
 */
export async function sampleProcessCpu(cdp, { port } = {}) {
  let rows = null

  try {
    rows = await processInfo(cdp)
  } catch {
    if (port) {
      rows = await sampleViaBrowserTarget(port)
    }
  }

  if (!rows) {
    return []
  }

  return rows
    .filter(row => row.type !== 'other')
    .map(row => ({
      pid: Number(row.id) || null,
      label: labelForProcess(row),
      cpu: Number(row.cpuTime ?? 0)
    }))
}

/**
 * Diff two samples into CPU-second deltas per label. Counters are cumulative per
 * process, so each process is subtracted on its own first: one that exits must not
 * cancel what the others used, and a new one counts from zero. A label with a row
 * that carries no id can only be compared by its sum.
 */
export function diffProcessCpu(before, after) {
  const anonymous = new Set([...before, ...after].filter(proc => proc.pid === null).map(proc => proc.label))

  const totals = rows => {
    const out = new Map()

    for (const { cpu, label, pid } of rows) {
      const key = anonymous.has(label) ? label : pid
      out.set(key, { cpu: (out.get(key)?.cpu ?? 0) + cpu, label })
    }

    return out
  }

  const earlier = totals(before)
  const deltas = {}

  for (const [key, { cpu, label }] of totals(after)) {
    deltas[label] = (deltas[label] ?? 0) + Math.max(0, cpu - (earlier.get(key)?.cpu ?? 0))
  }

  return Object.fromEntries(
    Object.entries(deltas)
      .map(([label, delta]) => [label, Math.round(delta * 100) / 100])
      .sort(([a], [b]) => a.localeCompare(b))
  )
}
