// Connect the harness to a renderer — either an already-running debug instance
// (`attach`) or a freshly spawned, fully isolated one (`startIsolatedInstance`).
//
// The isolated instance is what makes the harness self-contained and unblocks
// the measurement that the single-instance lock used to prevent:
//   · its own --user-data-dir  → its own Electron single-instance lock, so it
//     never collides with (or steals focus from) the user's running `hgui`.
//   · its own HERMES_HOME      → its own backend + sessions, no shared state.
//   · its own --remote-debugging-port → a private CDP endpoint.
//   · HERMES_DESKTOP_BOOT_FAKE=1 → deterministic boot overlay.
// The synthetic scenarios drive `$messages` directly, so no LLM credits are
// spent regardless of the isolated backend.

import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, realpathSync, rmSync } from 'node:fs'
import { createRequire } from 'node:module'
import { homedir, tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { readDesktopLaunchConfig } from '../../../electron/renderer-heap-flags.ts'
import { hasNvidiaProprietaryDriver, wslgLaunchArgs } from '../../../electron/wslg-launch.ts'

import { CDP, requireDriver, sleep } from './cdp.mjs'
import { seedConfigFrom } from './seed-home.mjs'

const require = createRequire(import.meta.url)
const DESKTOP_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..')

async function reachable(url) {
  try {
    await fetch(url)

    return true
  } catch {
    return false
  }
}

async function waitFor(fn, { timeoutMs, label }) {
  const deadline = Date.now() + timeoutMs

  while (Date.now() < deadline) {
    if (await fn()) {
      return
    }

    await sleep(300)
  }

  throw new Error(`timed out after ${timeoutMs}ms waiting for ${label}`)
}

// Resolve the vite CLI entry via its package.json `bin` (Vite 8's `exports`
// blocks importing `vite/bin/vite.js` directly).
function resolveViteBin() {
  const pkgPath = require.resolve('vite/package.json')
  const pkg = JSON.parse(readFileSync(pkgPath, 'utf8'))
  const rel = typeof pkg.bin === 'string' ? pkg.bin : pkg.bin?.vite

  if (!rel) {
    throw new Error('could not resolve the vite CLI from vite/package.json')
  }

  return join(dirname(pkgPath), rel)
}

// Poll the perf driver's `connected()` until the gateway socket is open.
// Returns false if the probe predates this helper or the timeout elapses.
async function waitForConnected(cdp, timeoutMs) {
  const hasProbe = await cdp.eval('typeof window.__PERF_DRIVE__.connected === "function"')

  if (!hasProbe) {
    return false
  }

  const deadline = Date.now() + timeoutMs

  while (Date.now() < deadline) {
    if (await cdp.eval('window.__PERF_DRIVE__.connected()')) {
      return true
    }

    await sleep(500)
  }

  return false
}

function runProcess(command, args, { env } = {}) {
  return new Promise((resolveRun, reject) => {
    const child = spawn(command, args, {
      cwd: DESKTOP_DIR,
      stdio: 'inherit',
      env: env ? { ...process.env, ...env } : process.env
    })
    child.on('error', reject)
    child.on('exit', code => (code === 0 ? resolveRun() : reject(new Error(`${command} ${args[0]} exited ${code}`))))
  })
}

function runNode(scriptRelPath, args = []) {
  return runProcess(process.execPath, [join(DESKTOP_DIR, scriptRelPath), ...args])
}

// Build a production renderer WITH the perf probe included (VITE_PERF_PROBE=1),
// plus the prod electron-main bundle, so the harness can measure a real,
// minified React build instead of the ~3x-slower dev build. Slow (a full vite
// build); do it once, then run/attach many times.
export async function buildProdRenderer() {
  const viteBin = resolveViteBin()
  await runProcess(process.execPath, [viteBin, 'build'], { env: { VITE_PERF_PROBE: '1' } })
  await runNode('scripts/bundle-electron-main.mjs')
}

/** Attach to a renderer already listening on `port` (launched via perf:serve or with --remote-debugging-port). */
export async function attach({ port = 9222, match, driverTimeoutMs = 180000 } = {}) {
  const cdp = await CDP.connect({ port, match })
  // A dev renderer that just started may still be optimizing deps and reloading (over a minute on a
  // loaded host); wait, bounded, for the driver before calling the renderer unusable.
  const deadline = Date.now() + driverTimeoutMs
  let page = null

  while (Date.now() < deadline) {
    page = await cdp
      .eval('({ driver: !!(window.__PERF_DRIVE__ && window.__PERF_DRIVE__.stream), readyState: document.readyState })')
      .catch(error => ({ driver: false, error: String(error?.message ?? error) }))

    if (page.driver) {
      break
    }

    await sleep(500)
  }

  if (!page?.driver) {
    console.error(`perf driver not on the page after ${driverTimeoutMs} ms: ${JSON.stringify(page)}`)
  }

  await requireDriver(cdp)

  return { cdp, teardown: () => cdp.close() }
}

/**
 * Spawn an isolated dev instance (vite + electron), wait for the perf driver,
 * and return `{ cdp, teardown, devUrl, port }`. `teardown` kills both children
 * and removes any temp dirs it created.
 */
// Chromium switches that stop frame-production throttling for a window that
// isn't foregrounded (the perf window usually sits behind the IDE/terminal).
const ANTI_THROTTLE_FLAGS = [
  '--disable-background-timer-throttling',
  '--disable-renderer-backgrounding',
  '--disable-backgrounding-occluded-windows',
  '--disable-features=CalculateNativeWinOcclusion'
]

// Select the normal Desktop backend before the first spawn: a relaunch cannot
// bind the CDP port while the original Electron process is still holding it.
function selectLaunchArgs(args, env) {
  if (process.platform !== 'linux') return args

  let electronFlags = []
  try {
    electronFlags = readDesktopLaunchConfig(readFileSync(join(env.HERMES_HOME, 'config.yaml'), 'utf8')).electronFlags
  } catch {
    // An unseeded home may not yet have a config.
  }

  return wslgLaunchArgs(args, env, process.platform, electronFlags, hasNvidiaProprietaryDriver()) ?? args
}

// Retries EBUSY/EPERM while a just-killed process still holds the home's files.
const REMOVE_HOME = { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }

// A run of the unpackaged electron.exe leaves a Start Menu Electron.lnk (target
// electron.exe, no arguments) that opens a stock Electron window, not Hermes.
// Teardown removes it when the run made it.
const ELECTRON_SHORTCUT =
  process.platform === 'win32' && process.env.APPDATA
    ? join(process.env.APPDATA, 'Microsoft', 'Windows', 'Start Menu', 'Programs', 'Electron.lnk')
    : null

// The app starts its gateway detached so it outlives its launcher
// (hermes_cli/gateway_runtime_start.py). Killing Electron leaves it running on
// the temp home: one leaked gateway, and a home rmSync cannot fully remove, per
// run. The home's gateway.pid record names it.
function stopIsolatedGateway(home, mayHaveStarted) {
  let record
  const deadline = Date.now() + (mayHaveStarted ? 5000 : 0)
  const pause = new Int32Array(new SharedArrayBuffer(4))

  while (true) {
    try {
      record = JSON.parse(readFileSync(join(home, 'gateway.pid'), 'utf8'))
      break
    } catch (err) {
      if (err.code === 'ENOENT' && !mayHaveStarted) return true
      if (Date.now() < deadline) {
        Atomics.wait(pause, 0, 0, Math.min(100, deadline - Date.now()))
        continue
      }
      console.warn(`[perf] cannot read gateway PID record (${err.code || err.message}); preserving home: ${home}`)
      return false
    }
  }

  const pid = record?.pid

  if (record?.kind !== 'hermes-gateway' || !Number.isInteger(pid) || pid <= 0 || !sameDir(record.hermes_home, home)) {
    return
  }

  // A PID can be recycled once the gateway exits: signal only the process the
  // record describes, by the start-time fingerprint gateway/status.py wrote.
  const birth = processBirth(pid)

  if (!Number.isFinite(birth) || !Number.isFinite(record.start_time) || Math.abs(birth - record.start_time) > 200) {
    return
  }

  if (process.platform !== 'win32') {
    try {
      process.kill(pid, 'SIGTERM')
    } catch {
      // already gone
    }

    return
  }

  // /T takes its MCP servers and tool children with it.
  spawnSync('taskkill', ['/T', '/F', '/PID', String(pid)], { stdio: 'ignore', windowsHide: true })
}

const TEARDOWN_GRACE_MS = 5000

// Whether a child we spawned has exited, read without the event loop (a synchronous teardown cannot see
// the 'exit' event): an unreaped child is a zombie, which counts as exited.
function childExited(pid) {
  if (process.platform === 'linux') {
    try {
      return readFileSync(`/proc/${pid}/stat`, 'utf8').replace(/^.*\) /s, '').startsWith('Z')
    } catch {
      return true
    }
  }

  const state = spawnSync('ps', ['-o', 'stat=', '-p', String(pid)], { encoding: 'utf8' }).stdout.trim()

  return state === '' || state.startsWith('Z')
}

/** After SIGTERM: wait up to `graceMs` for `children` to exit, then SIGKILL the ones still running. */
export function killSurvivors(children, graceMs = TEARDOWN_GRACE_MS) {
  if (process.platform === 'win32') {
    return // child.kill() already terminates the process there
  }

  const pause = new Int32Array(new SharedArrayBuffer(4))
  const deadline = Date.now() + graceMs
  let live = children.filter(child => child.pid && child.exitCode === null && child.signalCode === null)

  while (live.length && Date.now() < deadline) {
    Atomics.wait(pause, 0, 0, 100)
    live = live.filter(child => !childExited(child.pid))
  }

  for (const child of live) {
    console.warn(`[perf] pid ${child.pid} still running ${graceMs} ms after SIGTERM (quit guard: a chat still mid-turn?); killing it`)

    try {
      child.kill('SIGKILL')
    } catch {
      // already gone
    }
  }
}

// gateway/status.py's start-time fingerprint: /proc/<pid>/stat field 22 on
// Linux, the process start in centiseconds elsewhere. 200 is its own drift
// tolerance (2 s on either scale). Null when the process is gone.
function processBirth(pid) {
  if (process.platform === 'linux') {
    try {
      const stat = readFileSync(`/proc/${pid}/stat`, 'utf8')

      return Number.parseInt(
        stat
          .slice(stat.lastIndexOf(')') + 1)
          .trim()
          .split(/\s+/)[19],
        10
      )
    } catch {
      return null
    }
  }

  if (process.platform === 'win32') {
    return windowsBirthCentis(pid)
  }

  // macOS: `ps` reports the start to the second.
  const { stdout } = spawnSync('ps', ['-o', 'lstart=', '-p', String(pid)], { encoding: 'utf8' })
  const ms = Date.parse((stdout ?? '').trim())

  return Number.isFinite(ms) ? Math.round(ms / 10) : null
}

// gateway/status.py records a Windows start_time as psutil create_time() in
// centiseconds. Null when the process is gone.
function windowsBirthCentis(pid) {
  const { stdout } = spawnSync(
    'powershell',
    ['-NoProfile', '-Command', `[DateTimeOffset]::new((Get-Process -Id ${pid}).StartTime).ToUnixTimeMilliseconds()`],
    { encoding: 'utf8', windowsHide: true }
  )
  const ms = Number.parseInt(stdout, 10)

  return Number.isFinite(ms) ? Math.round(ms / 10) : null
}

function sameDir(recorded, dir) {
  if (typeof recorded !== 'string') {
    return false
  }

  const canonical = path => {
    let real

    try {
      real = realpathSync.native(path)
    } catch {
      real = resolve(path)
    }

    return process.platform === 'win32' ? real.toLowerCase() : real
  }

  return canonical(recorded) === canonical(dir)
}

/**
 * Spawn an isolated instance and connect the perf driver. Two render modes:
 *   · dev (default): vite dev server + dev electron-main bundle.
 *   · prod (`prod: true`): a production build (call buildProdRenderer first);
 *     electron loads dist/index.html — representative, minified React.
 * `coldStart: true` skips the gateway-connect wait and settle (for launch-time
 * measurement) and returns `timings` (spawn→CDP, spawn→driver) plus renderer
 * boot marks (FCP, time-to-composer).
 */
export async function startIsolatedInstance({
  port = 9222,
  devPort = 5174,
  prod = false,
  coldStart = false,
  hermesHome,
  userDataDir,
  seedConfig = true,
  settleMs = 2500,
  connectTimeoutMs = 90000,
  onElectronStart
} = {}) {
  const children = []
  const tempDirs = []
  let electronShortcutPreexisted = true
  let electronStarted = false

  const mkTemp = prefix => {
    const dir = mkdtempSync(join(tmpdir(), prefix))
    tempDirs.push(dir)

    return dir
  }

  const home = hermesHome ?? mkTemp('hermes-perf-home-')
  const userData = userDataDir ?? mkTemp('hermes-perf-ud-')
  const devUrl = prod ? null : `http://127.0.0.1:${devPort}`

  if (seedConfig && !hermesHome) {
    seedConfigFrom(join(homedir(), '.hermes'), home, resolve(DESKTOP_DIR, '..', '..'))
  }

  const teardown = () => {
    for (const child of children) {
      try {
        child.kill('SIGTERM')
      } catch {
        // already gone
      }
    }

    // Electron's quit guard holds a SIGTERM while a chat is mid-turn (a scenario that could not hand the
    // app back idle says so first). This instance is the harness's own: after a bounded grace, kill what
    // is still there rather than leave it running.
    killSurvivors(children)

    if (!electronShortcutPreexisted) {
      try {
        // The just-killed process can still hold the shortcut it was writing.
        rmSync(ELECTRON_SHORTCUT, { force: true, maxRetries: 10, retryDelay: 100 })
      } catch {
        // best-effort
      }
    }

    // A caller's home (serve.mjs PERF_HERMES_HOME, coldStartSamples) may be
    // shared or real: only the home this instance made has its gateway stopped.
    const preserveHome = tempDirs.includes(home) && stopIsolatedGateway(home, electronStarted) === false

    for (const dir of tempDirs) {
      if (dir === home && preserveHome) continue
      try {
        rmSync(dir, REMOVE_HOME)
      } catch {
        // best-effort
      }
    }
  }

  try {
    if (prod) {
      // Renderer + main are expected pre-built (buildProdRenderer). Cheap to
      // re-bundle main so an isolated run always matches current source.
      await runNode('scripts/bundle-electron-main.mjs')
    } else {
      if (!(await reachable(devUrl))) {
        const viteBin = resolveViteBin()
        const vite = spawn(process.execPath, [viteBin, '--host', '127.0.0.1', '--port', String(devPort)], {
          cwd: DESKTOP_DIR,
          stdio: ['ignore', 'inherit', 'inherit']
        })
        children.push(vite)
        await waitFor(() => reachable(devUrl), { timeoutMs: 60000, label: `vite dev server on :${devPort}` })
      }

      await runNode('scripts/bundle-electron-main.mjs', ['--dev'])
    }

    // Isolated Electron: own --user-data-dir (single-instance lock scope) + own
    // HERMES_HOME (backend + sessions). No DEV_SERVER env in prod → dist load.
    const electronBin = require('electron')
    // NB: do NOT set HERMES_DESKTOP_BOOT_FAKE here — it injects artificial
    // per-phase sleeps into the boot overlay, which inflates cold-start timing
    // (and adds pointless startup latency to the steady-state runs). We want the
    // real boot sequence.
    const env = {
      ...process.env,
      HERMES_HOME: home,
      // The app's dev-CDP resolver (electron/dev-cdp.ts) appends its own
      // remote-debugging-port switch AFTER argv, so on a non-default --port the
      // Chromium flag below loses and the instance binds 9222 anyway. The env
      // override is the supported knob — set it so --port actually wins.
      HERMES_DESKTOP_CDP_PORT: String(port),
      XCURSOR_SIZE: '24'
    }

    if (devUrl) {
      env.HERMES_DESKTOP_DEV_SERVER = devUrl
    }

    electronShortcutPreexisted = ELECTRON_SHORTCUT === null || existsSync(ELECTRON_SHORTCUT)
    const spawnAt = Date.now()
    const args = ['.', `--user-data-dir=${userData}`, `--remote-debugging-port=${port}`, ...ANTI_THROTTLE_FLAGS]
    if (process.platform === 'linux' && (env.ELECTRON_DISABLE_SANDBOX === '1' || env.CI === 'true')) {
      args.push('--no-sandbox')
    }
    const electron = spawn(electronBin, selectLaunchArgs(args, env), {
      cwd: DESKTOP_DIR,
      stdio: ['ignore', 'inherit', 'inherit'],
      env
    })
    children.push(electron)
    electronStarted = Boolean(electron.pid)

    if (electronStarted) {
      onElectronStart?.()
    }

    // Wait for the renderer + perf driver. In prod the target URL is file://,
    // so don't match on the dev port.
    let cdp = null
    let cdpAt = 0
    await waitFor(
      async () => {
        try {
          cdp = await CDP.connect({ port, match: devUrl ? String(devPort) : undefined, timeoutMs: 2000 })
          cdpAt = cdpAt || Date.now()

          return await cdp.eval('!!(window.__PERF_DRIVE__ && window.__PERF_DRIVE__.stream)')
        } catch {
          if (cdp) {
            cdp.close()
            cdp = null
          }

          return false
        }
      },
      { timeoutMs: 120000, label: 'isolated renderer + __PERF_DRIVE__' }
    )
    const driverAt = Date.now()

    try {
      await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: true })
    } catch {
      // Older CDP / not supported — fall back to the anti-throttle flags.
    }

    // Renderer-side boot marks (relative to its own navigation start).
    const bootMarks = await readBootMarks(cdp)
    const timings = {
      spawn_to_cdp_ms: cdpAt ? cdpAt - spawnAt : null,
      spawn_to_driver_ms: driverAt - spawnAt,
      ...bootMarks
    }

    let connected = true

    if (!coldStart) {
      // Steady-state scenarios: wait for the gateway to connect (reconnect churn
      // contaminates frame pacing) and let residual cold-start work drain.
      connected = await waitForConnected(cdp, connectTimeoutMs)

      if (!connected) {
        console.warn(
          `[perf] gateway did not connect within ${connectTimeoutMs}ms — ` +
            'stream/frame numbers may be inflated by reconnect churn.'
        )
      }

      await sleep(settleMs)
    }

    return {
      connected,
      cdp,
      devUrl,
      port,
      prod,
      timings,
      teardown: () => {
        cdp?.close()
        teardown()
      }
    }
  } catch (err) {
    teardown()
    throw err
  }
}

// Representative cold-start sampling. A fresh --user-data-dir means a COLD V8
// code cache and worst-case bundle recompile every run (~+400ms measured); real
// users reuse their profile, so a warm cache is the representative case. We reuse
// ONE profile across runs: run 0 warms the cache (discarded), runs 1..N are the
// warm samples. Each run steps the port so a just-killed instance can't be
// re-attached, and we pause between runs so the single-instance lock releases.
export async function coldStartSamples({ runs = 3, port = 9222, devPort = 5174, prod = false, warm = true } = {}) {
  const pickNumeric = timings => Object.fromEntries(Object.entries(timings).filter(([, v]) => typeof v === 'number'))
  const samples = []

  if (warm) {
    // Shared profile across runs: run 0 warms the V8 code cache (discarded),
    // runs 1..N are the representative warm samples.
    const home = mkdtempSync(join(tmpdir(), 'hermes-perf-cold-home-'))
    const userDataDir = mkdtempSync(join(tmpdir(), 'hermes-perf-cold-ud-'))
    seedConfigFrom(join(homedir(), '.hermes'), home, resolve(DESKTOP_DIR, '..', '..'))

    // Only a launch that spawned Electron can have left a gateway in this home.
    let electronStarted = false

    try {
      for (let i = 0; i <= runs; i++) {
        const inst = await startIsolatedInstance({
          onElectronStart: () => {
            electronStarted = true
          },
          port: port + i,
          devPort: devPort + i,
          prod,
          coldStart: true,
          hermesHome: home,
          userDataDir,
          seedConfig: false
        })

        if (i > 0) {
          samples.push(pickNumeric(inst.timings))
        }

        inst.teardown()
        await sleep(2500) // let the single-instance lock release before reuse
      }
    } finally {
      const preserveHome = stopIsolatedGateway(home, electronStarted) === false

      for (const dir of [home, userDataDir]) {
        if (dir === home && preserveHome) continue
        try {
          rmSync(dir, REMOVE_HOME)
        } catch {
          // best-effort
        }
      }
    }
  } else {
    // Worst case: a fresh profile per run → cold code cache every launch
    // (first-launch-after-install). startIsolatedInstance makes+removes its dirs.
    for (let i = 0; i < runs; i++) {
      const inst = await startIsolatedInstance({ port: port + i, devPort: devPort + i, prod, coldStart: true })
      samples.push(pickNumeric(inst.timings))
      inst.teardown()
      await sleep(2500)
    }
  }

  return samples
}

// Read First Contentful Paint + time-to-composer from the renderer, relative to
// its navigation start (the process-spawn deltas live in `timings`).
async function readBootMarks(cdp) {
  try {
    return await cdp.eval(`(() => {
      const paints = performance.getEntriesByType('paint')
      const fcp = paints.find(p => p.name === 'first-contentful-paint')
      const nav = performance.getEntriesByType('navigation')[0]
      const composer = document.querySelector('[data-slot="composer-rich-input"]')
      // Largest script resource ≈ the (intentionally single) renderer bundle.
      // responseEnd → the script's own decode; the eval cost shows up as the gap
      // between the bundle's responseEnd and domInteractive.
      const scripts = performance.getEntriesByType('resource').filter(r => r.initiatorType === 'script')
      const mainScript = scripts.sort((a, b) => (b.encodedBodySize || 0) - (a.encodedBodySize || 0))[0]
      const round = n => (typeof n === 'number' ? Math.round(n) : null)
      return {
        fcp_ms: fcp ? round(fcp.startTime) : null,
        dom_interactive_ms: nav ? round(nav.domInteractive) : null,
        dom_content_loaded_ms: nav ? round(nav.domContentLoadedEventEnd) : null,
        main_script_kb: mainScript ? round((mainScript.encodedBodySize || 0) / 1024) : null,
        main_script_response_end_ms: mainScript ? round(mainScript.responseEnd) : null,
        nav_to_read_ms: round(performance.now()),
        composer_present: !!composer
      }
    })()`)
  } catch {
    return { fcp_ms: null, dom_interactive_ms: null, composer_present: false }
  }
}

export { DESKTOP_DIR }
