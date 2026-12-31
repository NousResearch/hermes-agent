/**
 * OS process control, Linux systemd unit refresh, and bundled Python CLI runner
 * used by Stable bundled Desktop upgrade/migration handoffs (HACORE-860).
 */
import { execFile } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'

import {
  type ExistingLinuxBundleInfo,
  type LinuxInstalledStopResult,
  readChromiumSingletonLockPid
} from './linux-appimage-guard'
import type { MacInstalledStopResult } from './mac-applications-guard'
import { type PayloadInfo, payloadPycacheEnv, payloadPythonPath } from './payload-backend'
import { isStableBundledStamp, readPayloadInstallStamp } from './stable-bundle-guard'

const execFileAsync = promisify(execFile)

const PROCESS_STOP_POLL_MS = 150
const PROCESS_STOP_TIMEOUT_MS = 10_000

function sleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}

function isPidAlive(pid: number): boolean {
  if (!Number.isInteger(pid) || pid <= 0) {
    return false
  }

  try {
    process.kill(pid, 0)

    return true
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === 'EPERM'
  }
}

async function waitForPidExit(pid: number, timeoutMs: number): Promise<boolean> {
  const deadline = Date.now() + timeoutMs

  while (Date.now() < deadline) {
    if (!isPidAlive(pid)) {
      return true
    }

    await sleep(PROCESS_STOP_POLL_MS)
  }

  return !isPidAlive(pid)
}

function extractLastJsonObject(stdout: string): unknown {
  const trimmed = stdout.trim()

  if (!trimmed) {
    return null
  }

  try {
    return JSON.parse(trimmed)
  } catch {
    // Fallback if a dependency wrote non-JSON lines before the JSON payload.
  }

  const start = trimmed.lastIndexOf('\n{')

  if (start >= 0) {
    return JSON.parse(trimmed.slice(start + 1))
  }

  return null
}

/**
 * Execute `python -m hermes_cli.bundle_migration <args>` inside the bundled payload's
 * own Python runtime (read-only cache safe on macOS code-signed bundles).
 */
export async function runBundledSourceMigrationCli(
  payload: PayloadInfo,
  args: string[],
  opts: {
    hermesHome: string
    timeoutMs: number
    env?: NodeJS.ProcessEnv
    platform?: NodeJS.Platform
    log: (message: string) => void
  }
): Promise<unknown> {
  const env = opts.env ?? process.env
  const platform = opts.platform ?? process.platform
  const childEnv: NodeJS.ProcessEnv = {
    ...env,
    HERMES_HOME: opts.hermesHome,
    HERMES_RUNTIME_DIR: payload.toolsDir,
    PYTHONPATH: payloadPythonPath(payload),
    ...payloadPycacheEnv(env, platform)
  }

  try {
    const { stdout } = await execFileAsync(payload.storePython, ['-P', '-m', 'hermes_cli.bundle_migration', ...args], {
      cwd: payload.root,
      env: childEnv,
      timeout: opts.timeoutMs,
      maxBuffer: 4 * 1024 * 1024,
      windowsHide: true
    })

    return extractLastJsonObject(stdout)
  } catch (error) {
    const err = error as { stdout?: string; stderr?: string; message?: string }

    if (typeof err.stdout === 'string' && err.stdout.trim()) {
      try {
        const parsed = extractLastJsonObject(err.stdout)

        if (parsed && typeof parsed === 'object') {
          return parsed
        }
      } catch {
        // Fall through to log + throw.
      }
    }

    opts.log(
      `[migration] bundle_migration ${args[0] ?? ''} failed: ${err.stderr?.trim() || err.message || String(error)}`
    )
    throw error
  }
}

/**
 * Parse `/bin/ps -axo pid=,comm=` output (executable path only — never command-line arguments)
 * and return PIDs of the Desktop app itself at `destinationBundlePath`: its main executable under
 * `Contents/MacOS/` and its Electron helpers under `Contents/Frameworks/`. Detached runtimes started
 * from the bundled payload under `Contents/Resources/` (the background gateway's Python) are not the
 * app: they outlive its GUI by design and are never asked to quit or signaled here.
 */
export function filterMacBundlePidsFromPsComm(
  psOutput: string,
  destinationBundlePath: string,
  selfPid: number = process.pid
): number[] {
  const bundleContents = path.posix.join(path.posix.resolve(destinationBundlePath), 'Contents')
  const appPrefixes = ['MacOS', 'Frameworks'].map(dir => path.posix.join(bundleContents, dir, ''))
  const pids: number[] = []

  for (const line of psOutput.split('\n')) {
    const match = /^\s*(\d+)\s+(.*)$/.exec(line)

    if (!match) {
      continue
    }

    const pid = Number(match[1])
    const comm = (match[2] ?? '').trim()

    if (pid !== selfPid && appPrefixes.some(prefix => comm.startsWith(prefix))) {
      pids.push(pid)
    }
  }

  return pids
}

/**
 * Gracefully stop a running older macOS bundle at `/Applications/<bundle>` using Apple Events
 * (`osascript` quit), waiting for its processes to exit so Electron's mover can replace it cleanly.
 */
export async function stopInstalledMacApp(
  destinationBundlePath: string,
  appName: string,
  log: (message: string) => void
): Promise<MacInstalledStopResult> {
  const findRunningPids = async (): Promise<number[]> => {
    try {
      const { stdout } = await execFileAsync('/bin/ps', ['-axo', 'pid=,comm='], { timeout: 5_000 })

      return filterMacBundlePidsFromPsComm(stdout, destinationBundlePath, process.pid)
    } catch {
      return []
    }
  }

  const initialPids = await findRunningPids()

  if (initialPids.length === 0) {
    return { stopped: true }
  }

  log(`[install] requesting graceful quit of running ${destinationBundlePath} (pids: ${initialPids.join(', ')})`)

  try {
    await execFileAsync(
      '/usr/bin/osascript',
      ['-e', `tell application ${JSON.stringify(destinationBundlePath)} to quit`],
      { timeout: 5_000 }
    )
  } catch {
    // Re-query executable paths before signaling so recycled PIDs or unrelated processes are never signaled.
    // SIGINT, not SIGTERM: Hermes may still ask about running chats, and refusing the quit above lands here too.
    const verifiedPids = await findRunningPids()

    for (const pid of verifiedPids) {
      try {
        process.kill(pid, 'SIGINT')
      } catch {
        // Already exited.
      }
    }
  }

  const deadline = Date.now() + PROCESS_STOP_TIMEOUT_MS

  while (Date.now() < deadline) {
    const remaining = await findRunningPids()

    if (remaining.length === 0) {
      log(`[install] stopped running ${appName} in /Applications`)

      return { stopped: true }
    }

    await sleep(PROCESS_STOP_POLL_MS)
  }

  return { stopped: false, error: 'timed out waiting for existing app to quit' }
}

/**
 * Gracefully stop a running older Linux AppImage holding SingletonLock so the upgraded
 * AppImage can take over cleanly.
 */
export async function stopInstalledLinuxApp(
  userDataDir: string,
  _existing: ExistingLinuxBundleInfo,
  log: (message: string) => void
): Promise<LinuxInstalledStopResult> {
  const lockPid = readChromiumSingletonLockPid(userDataDir)

  if (!lockPid || lockPid === process.pid || !isPidAlive(lockPid)) {
    return { stopped: true }
  }

  log(`[install] asking running older AppImage to quit (pid ${lockPid})`)

  try {
    process.kill(lockPid, 'SIGINT') // SIGTERM means the session is ending and skips the question about running chats.
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ESRCH') {
      return { stopped: true }
    }

    return { stopped: false, error: error instanceof Error ? error.message : String(error) }
  }

  const exited = await waitForPidExit(lockPid, PROCESS_STOP_TIMEOUT_MS)

  if (!exited) {
    return { stopped: false, error: `pid ${lockPid} did not exit in time` }
  }

  return { stopped: true }
}

function escapeSystemdDoubleQuoted(value: string): string {
  return value
    .replace(/\\/g, '\\\\')
    .replace(/"/g, '\\"')
    .replace(/%/g, '%%')
    .replace(/\$/g, () => '$$')
}

/** `value` as a quoted word of this unit line: systemd reads `$$` as `$` in commands only. */
function escapeForSystemdLine(line: string, value: string): string {
  const escaped = escapeSystemdDoubleQuoted(value)

  return SYSTEMD_EXEC_LINE.test(line) ? escaped : escaped.replace(/\$\$/g, () => '$')
}

function replaceSpellings(text: string, spellings: string[], replacement: string): string {
  return spellings.reduce((updated, spelling) => updated.split(spelling).join(replacement), text)
}

function replaceQuotedSystemdSegments(line: string, newPayloadRoot: string, prevTrimmed: string): string {
  const newQuoted = escapeForSystemdLine(line, newPayloadRoot)
  // Older releases wrote Environment= values unescaped.
  const previous = [escapeForSystemdLine(line, prevTrimmed), escapeSystemdDoubleQuoted(prevTrimmed), prevTrimmed]

  return line.replace(
    /"((?:\\.|[^"\\])*)"/g,
    (_full, inner: string) => `"${replaceSpellings(inner, previous, newQuoted)}"`
  )
}

function replaceUnquotedSystemdLine(line: string, newPayloadRoot: string, prevTrimmed: string): string {
  const eqIdx = line.indexOf('=')

  if (eqIdx <= 0) {
    return line
  }

  const key = line.slice(0, eqIdx)
  let value = line.slice(eqIdx + 1)

  // Takes the rest of the line without unquoting it; only `%` is doubled.
  if (key.trim() === 'WorkingDirectory') {
    const literal = (dir: string): string => dir.replace(/%/g, '%%')

    return `${key}=${replaceSpellings(value, [literal(prevTrimmed), prevTrimmed], literal(newPayloadRoot))}`
  }

  if (!value.includes(prevTrimmed)) {
    return line
  }

  value = value.split(prevTrimmed).join(newPayloadRoot)

  // If the replacement path introduces spaces into an unquoted ExecStart/Environment line,
  // quote the affected token so systemd does not split the path on whitespace.
  if (/\s/.test(newPayloadRoot)) {
    const trimmedKey = key.trim()

    if (trimmedKey === 'ExecStart' || trimmedKey === 'ExecReload' || trimmedKey === 'ExecStop') {
      const idx = value.indexOf(newPayloadRoot)
      const tail = value.slice(idx + newPayloadRoot.length)
      const suffixMatch = /^([^\s]*)(.*)$/.exec(tail)

      if (idx === 0 && suffixMatch) {
        const fullExe = `${newPayloadRoot}${suffixMatch[1]}`

        return `${key}="${escapeSystemdDoubleQuoted(fullExe)}"${suffixMatch[2]}`
      }
    } else if (trimmedKey === 'Environment' && !value.startsWith('"')) {
      return `${key}="${escapeForSystemdLine(line, value)}"`
    }
  }

  return `${key}=${value}`
}

function unescapeSystemd(value: string): string {
  return value.replace(/\\([\\"])|%(%)|\$(\$)/g, (_full, escaped, percent, dollar) => escaped ?? percent ?? dollar)
}

/** A directory's real path. An already removed payload still resolves through its symlinked parents. */
function canonicalDir(dir: string): string {
  try {
    return fs.realpathSync(dir)
  } catch {
    const parent = path.dirname(dir)

    return parent === dir ? dir : path.join(canonicalDir(parent), path.basename(dir))
  }
}

/**
 * Every spelling of `payloadRoot` the unit uses, longest first. With `/home` linked to `/var/home` the
 * unit names `/var/home/...` while Desktop holds `/home/...`; replacing the shorter one first would
 * rewrite the tail of the longer one and keep its prefix.
 */
function payloadSpellings(unitText: string, payloadRoot: string): string[] {
  const root = payloadRoot.replace(/\/+$/, '')
  const real = canonicalDir(root)
  const tail = `/${path.basename(path.dirname(root))}/${path.basename(root)}`
  const tails = [...new Set([tail, escapeSystemdDoubleQuoted(tail)])].map(escapeRegExp).join('|')
  const spellings = new Set([root])

  for (const line of unitText.split('\n')) {
    for (const match of line.matchAll(new RegExp(`(?:${tails})(?=[/:"'\\s]|$)`, 'g'))) {
      const upTo = line.slice(0, match.index + match[0].length)

      // The text before may hold other paths (`PATH=/usr/bin:/var/home/...`), so try each path start.
      for (const start of upTo.matchAll(/(?<=^|[\s=:"'@+!-])\//g)) {
        const candidate = unescapeSystemd(upTo.slice(start.index))

        if (canonicalDir(candidate) === real) {
          spellings.add(candidate)

          break
        }
      }
    }
  }

  return [...spellings].sort((a, b) => b.length - a.length)
}

function extractReferencedBundlePayloadRoots(unitText: string): string[] {
  const roots = new Set<string>()
  const re = /(?:^|(?<=[=:"']))(\/[^"'\r\n]*?\/hermes\/bundles\/[^/"'\r\n]+\/agent-payload)/gm

  for (const match of unitText.matchAll(re)) {
    // As systemd reads it, and as written: older releases left `%` single in Environment= values.
    // The spelling that names no folder has no install stamp, so the caller drops it.
    roots.add(unescapeSystemd(match[1])).add(match[1])
  }

  return [...roots]
}

/**
 * Rewrite bundle payload paths inside a systemd unit file for ONE verified superseded payload
 * directory, safely handling paths with spaces while never touching unrelated channels (e.g. Canary).
 */
export function rewriteSystemdBundlePayloadPaths(
  unitText: string,
  newPayloadRoot: string,
  previousPayloadDir?: string | null
): string {
  const normalizedNew = newPayloadRoot.replace(/\/+$/, '')
  const prevTrimmed = previousPayloadDir ? previousPayloadDir.replace(/\/+$/, '') : null

  if (!prevTrimmed || prevTrimmed === normalizedNew) {
    return unitText
  }

  return unitText
    .split('\n')
    .map(line => {
      if (line.includes('"')) {
        const quotedPass = replaceQuotedSystemdSegments(line, normalizedNew, prevTrimmed)

        if (quotedPass !== line) {
          return quotedPass
        }
      }

      return replaceUnquotedSystemdLine(line, normalizedNew, prevTrimmed)
    })
    .join('\n')
}

/** The private launcher `hermes gateway install` generates inside a Linux payload's checkout; never shipped. */
const PRIVATE_LAUNCHER_REL = 'hermes-agent/.hermes/bin/hermes'
const SYSTEMD_EXEC_LINE = /^\s*(?:ExecStart|ExecStartPre|ExecStartPost|ExecStop|ExecStopPost|ExecReload)=/
/** The switch scripts/build/launchers.py's posix_launcher ships in `<payload>/bin/hermes`. */
const SHIPPED_RUN_MODULE_SWITCH = /=[ \t]+(['"]?)--run-module\1[ \t]+\]/

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/**
 * Point Exec lines naming `<payloadRoot>`'s generated private launcher at the payload's shipped
 * `bin/hermes`, but only when that private launcher is absent (a fresh unpack never has it). Flags,
 * arguments and the other lines stay byte-for-byte. Fails, leaving the caller to keep the unit, when
 * the shipped launcher is missing or cannot run the unit's `--run-module` hooks.
 */
function retargetMissingPrivateLauncher(unitText: string, payloadRoot: string): { text: string } | { error: string } {
  const root = payloadRoot.replace(/\/+$/, '')
  const privateExe = `${root}/${PRIVATE_LAUNCHER_REL}`
  const publicExe = `${root}/bin/hermes`
  // Only the executable field: right after `Exec*=` and systemd's `-@:+!` prefixes, quoted or bare.
  // Arguments (e.g. `ExecStartPre=/usr/bin/test ! -e "<private>"`) are never touched.
  const exeField = new RegExp(
    `^(\\s*(?:ExecStart|ExecStartPre|ExecStartPost|ExecStop|ExecStopPost|ExecReload)=[-@:+!]*)` +
      `(?:"${escapeRegExp(escapeSystemdDoubleQuoted(privateExe))}"|${escapeRegExp(privateExe)}(?=\\s|$))`
  )
  const quotedPublic = `"${escapeSystemdDoubleQuoted(publicExe)}"`
  let touched = false
  let usesRunModule = false

  const lines = unitText.split('\n').map(line => {
    if (!SYSTEMD_EXEC_LINE.test(line)) {
      return line
    }

    const out = line.replace(
      exeField,
      (match, prefix: string) => prefix + (match.slice(prefix.length).startsWith('"') ? quotedPublic : publicExe)
    )

    if (out !== line) {
      touched = true
      usesRunModule ||= /(?:^|[\s"])--run-module(?=["\s]|$)/.test(line)
    }

    return out
  })

  if (!touched || fs.existsSync(privateExe)) {
    return { text: unitText }
  }

  try {
    if (!fs.statSync(publicExe).isFile()) {
      return { error: `${publicExe} is not a file` }
    }

    fs.accessSync(publicExe, fs.constants.X_OK)

    if (usesRunModule && !SHIPPED_RUN_MODULE_SWITCH.test(fs.readFileSync(publicExe, 'utf8'))) {
      return { error: `${publicExe} does not support --run-module` }
    }
  } catch (error) {
    return { error: `shipped launcher unusable: ${String(error)}` }
  }

  return { text: lines.join('\n') }
}

/** Move the unit off its superseded payload (unless `repairOnly`), then off a launcher the new one lacks. */
function rewriteUnitForPayload(
  unitText: string,
  newPayloadRoot: string,
  opts: { previousPayloadDir?: string | null; repairOnly?: boolean }
): { text: string } | { error: string } {
  let superseded: string[] = []

  if (!opts.repairOnly) {
    superseded = opts.previousPayloadDir
      ? payloadSpellings(unitText, opts.previousPayloadDir)
      : extractReferencedBundlePayloadRoots(unitText)
          .filter(
            root =>
              canonicalDir(root) !== canonicalDir(newPayloadRoot) && isStableBundledStamp(readPayloadInstallStamp(root))
          )
          .flatMap(root => payloadSpellings(unitText, root))
          .sort((a, b) => b.length - a.length)
  }

  let text = superseded.reduce((unit, root) => rewriteSystemdBundlePayloadPaths(unit, newPayloadRoot, root), unitText)

  for (const root of payloadSpellings(text, newPayloadRoot)) {
    const retargeted = retargetMissingPrivateLauncher(text, root)

    if ('error' in retargeted) {
      return retargeted
    }

    text = retargeted.text
  }

  return { text }
}

type UnitRewrite = { unitPath: string; name: string; before: string; after: string }

// Unlike an in-place save, a failed write must never expose a partial unit to systemd.
async function replaceUnit(unitPath: string, expected: string, replacement: string): Promise<void> {
  const { mode } = await fs.promises.stat(unitPath)
  const temp = path.join(path.dirname(unitPath), `.hermes-unit-${randomUUID()}.tmp`)
  const handle = await fs.promises.open(temp, 'wx', 0o600)

  try {
    try {
      await fs.promises.writeFile(handle, replacement, 'utf8')
      await handle.chmod(mode & 0o777)
      await handle.sync()
    } finally {
      await handle.close()
    }

    // Check after staging: even a strict prefix can be a user's edit.
    if ((await fs.promises.readFile(unitPath, 'utf8')) !== expected) {
      throw new Error('unit changed; leaving it untouched')
    }

    await fs.promises.rename(temp, unitPath)
  } catch (error) {
    await fs.promises.rm(temp, { force: true }).catch(() => undefined)
    throw error
  }
}

async function restoreUnitIfOurs(unit: UnitRewrite, log: (message: string) => void): Promise<void> {
  try {
    await replaceUnit(unit.unitPath, unit.after, unit.before)
    log(`[install] restored systemd unit ${unit.name}; will retry next launch`)
  } catch (error) {
    log(`[install] could not restore systemd unit ${unit.name}: ${String(error)}`)
  }
}

/** Restore the prior bytes so the next launch retries the rewrite and reload. */
async function restoreUnreloadedUnits(written: UnitRewrite[], log: (message: string) => void): Promise<void> {
  for (const unit of written) {
    await restoreUnitIfOurs(unit, log)
  }
}

async function reloadUserSystemd(reloadDaemon: (() => Promise<void>) | undefined, log: (m: string) => void) {
  const reload =
    reloadDaemon ??
    (async () => void (await execFileAsync('systemctl', ['--user', 'daemon-reload'], { timeout: 5_000 })))
  let lastError: unknown = null

  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      await reload()

      return true
    } catch (error) {
      // systemctl may be unavailable in headless containers: the unit file is what loads next.
      if ((error as NodeJS.ErrnoException | null)?.code === 'ENOENT') {
        return true
      }

      lastError = error
    }
  }

  log(`[install] systemctl --user daemon-reload failed after retry: ${String(lastError)}`)

  return false
}

/**
 * Refresh a user systemd gateway service ONLY if it points at the superseded Stable
 * unpacked AppImage payload directory (never touching Canary or other channels).
 * `repairOnly` skips the payload move and only retargets units already naming `newPayloadRoot`'s
 * missing private launcher (an install an earlier upgrade left at 203/EXEC).
 */
export async function refreshLinuxBundledGatewayService(
  newPayloadRoot: string,
  opts: {
    homeDir?: string
    env?: NodeJS.ProcessEnv
    previousPayloadDir?: string | null
    repairOnly?: boolean
    reloadDaemon?: () => Promise<void>
    log: (message: string) => void
  }
): Promise<boolean> {
  const env = opts.env ?? process.env
  const homeDir = opts.homeDir ?? os.homedir()
  const configHome = env.XDG_CONFIG_HOME || path.join(homeDir, '.config')
  const unitDir = path.join(configHome, 'systemd', 'user')

  let entries: fs.Dirent[]

  try {
    entries = await fs.promises.readdir(unitDir, { withFileTypes: true })
  } catch (error) {
    const code = (error as NodeJS.ErrnoException | null)?.code

    if (code === 'ENOENT') {
      return true
    }

    opts.log(`[install] could not read systemd user unit dir ${unitDir}: ${String(error)}`)

    return false
  }

  let failedAny = false
  // Units this call rewrote: their prior bytes are restored if systemd never reloads them, so the
  // next launch (upgrade or active repair) sees the same pending rewrite and reloads again.
  const written: UnitRewrite[] = []

  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.startsWith('hermes-gateway') || !entry.name.endsWith('.service')) {
      continue
    }

    const unitPath = path.join(unitDir, entry.name)

    try {
      const text = await fs.promises.readFile(unitPath, 'utf8')
      const result = rewriteUnitForPayload(text, newPayloadRoot, opts)

      if ('error' in result) {
        failedAny = true
        opts.log(`[install] left systemd unit ${entry.name} unchanged: ${result.error}`)
        continue
      }

      const rewritten = result.text

      if (rewritten !== text) {
        await replaceUnit(unitPath, text, rewritten)
        written.push({ unitPath, name: entry.name, before: text, after: rewritten })
        opts.log(`[install] updated systemd unit ${entry.name} to ${newPayloadRoot}`)
      }
    } catch (error) {
      failedAny = true
      opts.log(`[install] could not refresh systemd unit ${entry.name}: ${String(error)}`)
    }
  }

  if (written.length > 0 && !(await reloadUserSystemd(opts.reloadDaemon, opts.log))) {
    failedAny = true
    await restoreUnreloadedUnits(written, opts.log)
  }

  return !failedAny
}

/** Repair a gateway unit an earlier upgrade pointed at `payloadRoot`'s missing private launcher. */
export function repairLinuxBundledGatewayService(
  payloadRoot: string,
  opts: Omit<Parameters<typeof refreshLinuxBundledGatewayService>[1], 'previousPayloadDir' | 'repairOnly'>
): Promise<boolean> {
  return refreshLinuxBundledGatewayService(payloadRoot, { ...opts, repairOnly: true })
}
