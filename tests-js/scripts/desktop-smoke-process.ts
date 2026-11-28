import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { z } from 'zod'

import { parseSpawnLedger, SPAWN_LEDGER_FILENAME } from '../../apps/desktop/electron/backend-discovery.ts'
import { resolveDesktopHermesHome } from '../../apps/desktop/electron/data-paths.mjs'
import { within } from '../../tests/install/e2e-assets/smoke-env.mjs'

export interface NativeProcess {
  pid: number
  parentPid: number
  executable: string
  command: string
  sourceRoot?: string
  // The app binds its backend to a tree by environment, not only by argv: the
  // installation root leads PYTHONPATH and VIRTUAL_ENV names the venv. Only the
  // platforms that can read a process environment populate these.
  pythonPath?: string
  virtualEnv?: string
  cwd?: string
}

/** The identified listener, with how it was tied to this app (ancestry, this home's ledger,
 * or the canonical gateway this home's `gateway_state.json` names). */
export interface BackendProcess extends NativeProcess {
  ownership: 'child' | 'host-ledger' | 'host-gateway'
  /** For a canonical gateway: the commit it stamped into its own `gateway_state.json` (`code_sha`). */
  codeSha?: string
}

/** What the caller already knows about the app that owns this listener. */
export interface OriginEvidence {
  /** The root the app itself reported resolving, from its own UI/identity channel. */
  appReportedRoot?: string
  /** The commit the expected installation records (`readInstallationCommit`). */
  installedCommit?: string
}

function nativeText(command: string, args: string[]): string {
  return execFileSync(command, args, { encoding: 'utf8', timeout: 30_000, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] }).trim()
}

/** One NAME=value from `ps eww`'s environment tail (values may contain spaces). */
function psEnvValue(environment: string, name: string): string | undefined {
  return new RegExp(`(?:^|\\s)${name}=(.*?)(?=\\s+[A-Za-z_][A-Za-z_0-9]*=|$)`).exec(environment)?.[1]
}

/** Call only after binding the live listener (and bundled resources) to root. */
export function readInstallationCommit(root: string, origin: 'source' | 'bundled'): string {
  // The install drivers export their real git: a fresh-machine leg takes every
  // git off PATH so the product must provision its own, which this observer
  // must not depend on.
  const git: string = process.env.HERMES_E2E_REAL_GIT || 'git'

  const commit = origin === 'source' ? nativeText(git, ['-C', root, 'rev-parse', 'HEAD'])
    : z.object({ payload: z.literal('bundled'), commit: z.string() }).parse(
      JSON.parse(fs.readFileSync(path.join(root, '..', 'install-stamp.json'), 'utf8')),
    ).commit

  return z.string().regex(/^[0-9a-f]{40}$/).parse(commit)
}

/** The file the HEAD -> NEXT legs' synthetic commit adds (installer-common.sh::resolve_update_ref,
 * windows-e2e.ps1::New-NextCommit). */
const SYNTHETIC_NEXT_MARKER = '.hermes-e2e-next'

/** The commit a reused packaged app may still report for an installed source checkout.
 *
 * `hermes update` keeps the packaged app when no desktop build input changed, and that app keeps
 * naming the commit it was built from (hermes_cli/desktop_build_reuse.py). The harness can prove
 * that case only for the synthetic NEXT commit, whose sole change is one marker file: there the
 * parent is the commit the app may report. Any other installed commit, and any bundled install,
 * returns undefined. */
export function reusedDesktopBuildCommit(root: string, origin: 'source' | 'bundled', installed: string): string | undefined {
  if (origin !== 'source') {
    return undefined
  }

  const git: string = process.env.HERMES_E2E_REAL_GIT || 'git'
  const parents = nativeText(git, ['-C', root, 'rev-list', '--parents', '-n', '1', installed]).split(/\s+/).slice(1)

  if (parents.length !== 1) {
    return undefined
  }

  const changed = nativeText(git, ['-C', root, 'diff', '--name-only', parents[0], installed])

  return changed === SYNTHETIC_NEXT_MARKER ? parents[0] : undefined
}

const bundleEnvSchema = z.record(z.string(), z.string().nullable())

export function readBundledBundleEnvFromStamp(stampPath: string): Record<string, string | null> | undefined {
  // Absent for source checkpoints and artifacts built before the stamp carried
  // bundleEnv; treat as "no baked env" and fall back to the pinned home.
  if (!fs.existsSync(stampPath)) {
    return undefined
  }

  const stamp = z.object({ payload: z.literal('bundled'), bundleEnv: bundleEnvSchema.optional() }).parse(
    JSON.parse(fs.readFileSync(stampPath, 'utf8')),
  )

  return stamp.bundleEnv
}

/** The baked runtime defaults/clears of a bundled artifact, recorded in the
 * install stamp so the smoke driver can predict the app's resolved Hermes home
 * without reimplementing the banner. Absent for artifacts built before the
 * stamp carried it, and for source checkpoints. */
export function readBundledBundleEnv(root: string): Record<string, string | null> | undefined {
  return readBundledBundleEnvFromStamp(path.join(root, '..', 'install-stamp.json'))
}

function unescapeMountPath(value: string): string {
  return value.replace(/\\([0-7]{3})/g, (_match: string, octal: string): string => String.fromCharCode(Number.parseInt(octal, 8)))
}

/** The filesystem type of the innermost mount holding `target`, from /proc/self/mountinfo. */
export function linuxMountTypeFor(target: string, mountinfo: string): string | null {
  let best: { point: string; type: string } | null = null

  for (const line of mountinfo.split('\n')) {
    const [mount, filesystem] = line.split(' - ')
    const point = unescapeMountPath(mount?.split(' ')[4] ?? '')
    const relative = path.posix.relative(point, target)

    if (!filesystem || !point || relative.startsWith('..') || path.posix.isAbsolute(relative)) {
      continue
    }

    if (!best || point.length >= best.point.length) {
      best = { point, type: filesystem.split(' ')[0] }
    }
  }

  return best?.type ?? null
}

const windowsProcesses = z.array(z.object({
  ProcessId: z.number(), ParentProcessId: z.number(), ExecutablePath: z.string().nullable(), CommandLine: z.string().nullable(),
}))

export function readNativeProcesses(): NativeProcess[] {
  if (process.platform === 'win32') {
    const rows = windowsProcesses.parse(JSON.parse(nativeText('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command',
      '[Console]::OutputEncoding = [Text.UTF8Encoding]::new(); ConvertTo-Json -Compress -InputObject @(Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine)'])))

    return rows.map((row): NativeProcess => ({ pid: row.ProcessId, parentPid: row.ParentProcessId, executable: row.ExecutablePath ?? '', command: row.CommandLine ?? '' }))
  }

  const table = nativeText('ps', ['-axo', 'pid=,ppid=,comm='])

  return table.split('\n').flatMap((line: string): NativeProcess[] => {
    const match = /^\s*(\d+)\s+(\d+)\s+(.+)$/.exec(line)

    if (!match) {
      return []
    }

    return [{ pid: Number(match[1]), parentPid: Number(match[2]), executable: match[3], command: '' }]
  })
}

export function descendants(processes: NativeProcess[], parentPid: number): NativeProcess[] {
  const owned = new Set<number>([parentPid])

  for (;;) {
    const priorSize = owned.size

    for (const child of processes) {
      if (owned.has(child.parentPid)) {
        owned.add(child.pid)
      }
    }

    if (priorSize === owned.size) {
      return processes.filter((child: NativeProcess): boolean => child.pid !== parentPid && owned.has(child.pid))
    }
  }
}

function linuxListeningPid(port: number, candidates: NativeProcess[]): number[] {
  const inodes = new Set<string>()

  for (const filename of ['/proc/net/tcp', '/proc/net/tcp6']) {
    for (const line of fs.readFileSync(filename, 'utf8').split('\n').slice(1)) {
      const fields = line.trim().split(/\s+/)

      if (fields[3] === '0A' && Number.parseInt(fields[1].split(':')[1], 16) === port) {
        inodes.add(`socket:[${fields[9]}]`)
      }
    }
  }

  return candidates.filter((candidate: NativeProcess): boolean => {
    try {
      const dir = `/proc/${candidate.pid}/fd`

      return fs.readdirSync(dir).some((fd: string): boolean => {
        try { return inodes.has(fs.readlinkSync(path.join(dir, fd))) } catch { return false }
      })
    } catch { return false }
  }).map((candidate: NativeProcess): number => candidate.pid)
}

/** Epoch seconds a live process started (psutil's `create_time` basis), or null when unreadable. */
function processStartTime(pid: number): number | null {
  try {
    if (process.platform === 'linux') {
      // psutil: boot time + field 22 (starttime, clock ticks), read after the `(comm)` field.
      const fields = fs.readFileSync(`/proc/${pid}/stat`, 'utf8').split(')').pop()!.trim().split(/\s+/)
      const bootTime = Number(/^btime\s+(\d+)$/m.exec(fs.readFileSync('/proc/stat', 'utf8'))?.[1])
      const ticks = Number(nativeText('getconf', ['CLK_TCK']))

      return bootTime + Number(fields[19]) / ticks
    }

    if (process.platform === 'darwin') {
      // `Sun Oct  4 15:20:01 2026`, whole seconds. Rendered in UTC: local time
      // repeats an hour when DST ends, which would misdate a backend by 3600 s.
      const lstart = execFileSync('ps', ['-p', String(pid), '-o', 'lstart='], { encoding: 'utf8', timeout: 30_000,
        env: { ...process.env, LC_ALL: 'C', TZ: 'UTC0' }, stdio: ['ignore', 'pipe', 'pipe'] }).trim()

      const started = Date.parse(`${lstart} GMT`) / 1000

      return Number.isNaN(started) ? null : started
    }

    const ms = nativeText('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command',
      `([DateTimeOffset](Get-CimInstance Win32_Process -Filter 'ProcessId=${pid}' -ErrorAction Stop).CreationDate).ToUnixTimeMilliseconds()`])

    return /^\d+$/.test(ms) ? Number(ms) / 1000 : null
  } catch {
    return null
  }
}

const gatewayStateSchema = z.object({
  pid: z.number().int().positive(), kind: z.literal('hermes-gateway'),
  gateway_state: z.string(), start_time: z.number().nullable().optional(),
  code_sha: z.string().nullable().optional(),
}).passthrough()

/** Whether `pid` is still the incarnation `gateway.status._get_process_start_time` recorded:
 * raw `/proc/<pid>/stat` start ticks on Linux, psutil centiseconds elsewhere. An unrecorded
 * start time carries only its PID, as in the product's `_start_times_conflict`. */
function gatewayIncarnationMatches(pid: number, recorded: number | null | undefined): boolean {
  if (recorded === null || recorded === undefined) {
    return true
  }

  if (process.platform === 'linux') {
    try {
      return Number(fs.readFileSync(`/proc/${pid}/stat`, 'utf8').split(')').pop()!.trim().split(/\s+/)[19]) === recorded
    } catch {
      return false
    }
  }

  const started = processStartTime(pid)

  return started !== null && Math.abs(started - recorded / 100) < 2
}

/** The running canonical gateway (`hermes gateway run`) recorded for `homes`. Desktop reaches a
 * local backend through `hermes gateway ensure`, which attaches to that daemon or starts it
 * detached, so it is neither an Electron descendant nor a `serve` spawn-ledger record. */
function canonicalGateways(homes: string[], processes: NativeProcess[]): Map<number, string | undefined> {
  return new Map([...new Set(homes)].flatMap((home: string): Array<[number, string | undefined]> => {
    try {
      const state = gatewayStateSchema.parse(JSON.parse(
        fs.readFileSync(path.join(home, 'gateway_state.json'), 'utf8').replace(/^\uFEFF/, '')))

      const live = state.gateway_state === 'running' && processes.some(candidate => candidate.pid === state.pid)
        && gatewayIncarnationMatches(state.pid, state.start_time)

      return live ? [[state.pid, state.code_sha ?? undefined]] : []
    } catch { return [] /* Missing/unreadable state provides no attachment evidence. */ }
  }))
}

/** Identify the actual listener, not a healthy helper or a command recorded before spawn. */
export function localBackendProcess(port: number, electronPid: number, hermesHome?: string): BackendProcess {
  if (!Number.isInteger(port) || port <= 0 || port > 65535) {
    throw new Error('Invalid backend port')
  }

  const processes = readNativeProcesses()
  const children = descendants(processes, electronPid)
  // An update can automatically reopen the app before this smoke starts. The
  // new window legitimately attaches to that host backend instead of spawning
  // its own child. Registration is only a candidate: the OS listener and the
  // caller's existing installed-tree checks must independently agree.
  let registered: number[] = []
  let gateways = new Map<number, string | undefined>()

  if (hermesHome) {
    // The product writes one machine-root ledger for every profile, and the app
    // reads it at its own resolved root (`main.ts` -> `spawnLedgerPath(HERMES_HOME)`,
    // where a `<root>/profiles/<name>` home resolves to `<root>`).
    const ledgerRoot = resolveDesktopHermesHome({ home: os.homedir(), env: { HERMES_HOME: hermesHome } })
    // A named profile is served by the root's multiplexer; a standalone one by its own gateway.
    gateways = canonicalGateways([hermesHome, ledgerRoot], processes)

    try {
      registered = parseSpawnLedger(fs.readFileSync(path.join(ledgerRoot, SPAWN_LEDGER_FILENAME), 'utf8'))
        .filter(record => record.port === port && processes.some(candidate => candidate.pid === record.pid))
        // A record names a (pid, create_time) incarnation; a reused PID is a different
        // process. Same 2 s tolerance as the product's `_same_incarnation`; a record
        // without a create_time (no psutil) carries only its PID, as in the product.
        .filter((record) => {
          if (record.createTime === null) {
            return true
          }

          const started = processStartTime(record.pid)

          return started !== null && Math.abs(started - record.createTime) < 2
        })
        .map(record => record.pid)
    } catch { /* Missing/unreadable ledger provides no attachment evidence. */ }
  }

  const candidates = processes.filter(candidate => children.includes(candidate) || registered.includes(candidate.pid)
    || gateways.has(candidate.pid))

  let pids: number[]

  if (process.platform === 'win32') {
    pids = z.array(z.number()).parse(JSON.parse(nativeText('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command',
      `ConvertTo-Json -Compress -InputObject @((Get-NetTCPConnection -State Listen -LocalPort ${port} -ErrorAction Stop).OwningProcess | Sort-Object -Unique)`])))
  } else if (process.platform === 'darwin') {
    pids = nativeText('/usr/sbin/lsof', ['-nP', `-iTCP:${port}`, '-sTCP:LISTEN', '-Fp']).split('\n')
      .filter((line: string): boolean => /^p\d+$/.test(line)).map((line: string): number => Number(line.slice(1)))
  } else {
    pids = linuxListeningPid(port, candidates)
  }

  const matches = candidates.filter((child: NativeProcess): boolean => pids.includes(child.pid))

  if (matches.length !== 1) {
    throw new Error(`Expected one Desktop-owned, registered host or canonical gateway backend listener on port ${port}; found ${matches.length}`)
  }

  const ownership = children.includes(matches[0]) ? 'child' : registered.includes(matches[0].pid) ? 'host-ledger' : 'host-gateway'
  const backend: BackendProcess = { ...matches[0], ownership }

  if (ownership === 'host-gateway') {
    backend.codeSha = gateways.get(backend.pid)
  }

  if (process.platform === 'linux') {
    backend.executable = fs.readlinkSync(`/proc/${backend.pid}/exe`)
    backend.cwd = fs.readlinkSync(`/proc/${backend.pid}/cwd`)
    backend.command = fs.readFileSync(`/proc/${backend.pid}/cmdline`, 'utf8').split('\0').filter(Boolean).map((arg: string): string => JSON.stringify(arg)).join(' ')
    backend.sourceRoot = fs.readFileSync(`/proc/${backend.pid}/environ`, 'utf8').split('\0')
      .find((entry: string): boolean => entry.startsWith('HERMES_PYTHON_SRC_ROOT='))?.slice('HERMES_PYTHON_SRC_ROOT='.length)
  } else if (process.platform === 'darwin') {
    backend.command = nativeText('ps', ['-p', String(backend.pid), '-o', 'args='])
    backend.cwd = nativeText('/usr/sbin/lsof', ['-a', '-p', String(backend.pid), '-d', 'cwd', '-Fn'])
      .split('\n').find((line: string): boolean => line.startsWith('n'))?.slice(1)
    const environment = nativeText('ps', ['eww', '-p', String(backend.pid), '-o', 'args='])
    backend.sourceRoot = psEnvValue(environment, 'HERMES_PYTHON_SRC_ROOT')
    backend.pythonPath = psEnvValue(environment, 'PYTHONPATH')
    backend.virtualEnv = psEnvValue(environment, 'VIRTUAL_ENV')
  }

  return backend
}

// Some platforms expose no way to read another process's environment or cwd, so a
// module-launched backend there can never name its tree in argv (Windows: the venv
// launcher hands the interpreter over as a system python). When the listener is a
// descendant of the app, and the caller has already asserted the root that app
// reported resolving, those two facts together are the evidence. A ledger-registered
// host backend is not tied to this app by ancestry, so the app's report says nothing
// about it; it must carry its own argv/env/cwd evidence. Requiring the process
// evidence to be absent keeps this from loosening a platform that can read one.
function appVouchesForBackend(backend: BackendProcess, evidence: OriginEvidence,
  sameTree: (value?: string) => boolean): boolean {
  const processEvidenceUnreadable = backend.cwd === undefined
    && backend.pythonPath === undefined && backend.virtualEnv === undefined

  if (!processEvidenceUnreadable || evidence.appReportedRoot === undefined || !sameTree(evidence.appReportedRoot)) {
    return false
  }

  // A canonical gateway is not the app's descendant (`gateway ensure` starts it detached),
  // and Windows cannot read its cwd, the evidence `main` uses for it. It must vouch for
  // itself: the commit it stamped into its own gateway_state.json is the installed one.
  if (backend.ownership === 'host-gateway') {
    return evidence.installedCommit !== undefined && backend.codeSha === evidence.installedCommit
  }

  return backend.ownership === 'child'
}

export function assertBackendOrigin(backend: BackendProcess, root: string, origin: 'source' | 'bundled',
  evidence: OriginEvidence = {}): void {
  if (origin === 'bundled') {
    if (path.basename(root) !== 'agent-payload' || !within(root, backend.executable)) {
      throw new Error('Bundled backend listener is not running the installed agent-payload interpreter')
    }

    return
  }

  // PM's Windows .cmd fallback encodes the installation-bound bootstrap;
  // POSIX launchers pass that same script directly as Python's -c argument.
  const encoded = /base64\.b64decode\('([A-Za-z0-9+/=]+)'\)/.exec(backend.command)?.[1]
  const command = encoded ? Buffer.from(encoded, 'base64').toString('utf8') : backend.command
  // Source venvs may resolve to system Python; their entry script still lives in the installation.
  const spellings = [root, fs.realpathSync(root)].flatMap((value: string): string[] => [value, JSON.stringify(value).slice(1, -1)])

  const namesInstallRoot = spellings.some((value: string): boolean => {
    const escaped = value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

    return new RegExp(`(?:^|[\\s"'])${escaped}(?:[/\\\\]|[\\s"']|$)`, process.platform === 'win32' ? 'i' : '').test(command)
  })

  const sameTree = (value?: string): boolean => {
    if (value === undefined) {
      return false
    }

    // An unreadable path is no evidence, not a crash: a process cwd can be gone.
    try { return fs.realpathSync(value) === fs.realpathSync(root) } catch { return false }
  }

  // A Python -m entry has no source path in argv. Its live import root is
  // either the captured editable root (Nix) or the process's working directory.
  const moduleLaunch = /(?:^|\s)"?-m"?\s+"?hermes_cli\.main"?(?:\s|$)/.test(command)
    && /^python(?:w|\d+(?:\.\d+)*)?(?:\.exe)?$/i.test(path.basename(backend.executable))

  if (moduleLaunch) {
    // A captured root is authoritative: the launcher told us which tree it bound.
    if (backend.sourceRoot !== undefined) {
      if (!sameTree(backend.sourceRoot)) {
        throw new Error('Source backend listener imports a different source tree'
          + ` (HERMES_PYTHON_SRC_ROOT=${backend.sourceRoot}, expected=${root}, command=${backend.command})`)
      }

      return
    }

    // Without a captured root the backend's cwd is NOT sufficient on its own --
    // the app hands the backend ITS OWN directory (the smoke's home), so a
    // cwd-only inference calls a backend running the installation's own venv
    // interpreter "a different source tree". Accept the launcher cd'ing into the
    // tree, or a command that names it (`<root>/venv/bin/python -m hermes_cli.main`).
    // The app binds the backend to the tree by environment as well as argv:
    // `main.ts` puts the installation root first on the backend's PYTHONPATH and
    // VIRTUAL_ENV names its venv, which is how `import hermes_cli` resolves from
    // the installation. A platform that can read that environment needs no
    // spelling in argv (macOS resolves the venv symlink before spawning); a
    // platform that cannot (Windows) stays strict.
    const joinsInstall = (value?: string): boolean => value !== undefined
      && value.split(path.delimiter).some((entry: string): boolean => entry !== '' && sameTree(entry))

    const usesInstallEnvironment = joinsInstall(backend.pythonPath)
      || (backend.virtualEnv !== undefined && backend.virtualEnv.trim() !== ''
          && sameTree(path.dirname(backend.virtualEnv)))

    const appOwnsBackend = appVouchesForBackend(backend, evidence, sameTree)

    if (!sameTree(backend.cwd) && !namesInstallRoot && !usesInstallEnvironment && !appOwnsBackend) {
      throw new Error('Source backend listener imports a different source tree'
        + ` (cwd=${backend.cwd ?? '(unreadable)'}, HERMES_PYTHON_SRC_ROOT=(unset),`
        + ` executable=${backend.executable}, expected=${root},`
        + ` appReportedRoot=${evidence.appReportedRoot ?? '(unreported)'}, command=${backend.command})`)
    }

    return
  }

  if (!namesInstallRoot) {
    throw new Error('Source backend listener command does not name the expected installed source tree')
  }
}