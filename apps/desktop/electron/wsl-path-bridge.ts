import { execFile } from 'node:child_process'
import fs from 'node:fs'

// Bridges WSL/POSIX paths into forms the *Windows host* can open, for the case
// where the desktop UI runs on Windows and the gateway runs inside WSL (remote
// mode). Only the Windows-side direction lives here: the native folder dialog's
// defaultPath and the fs read path. The reverse (whatever path the backend
// receives → POSIX) is handled once, gateway-side, in
// hermes_constants.translate_cwd_for_wsl_backend, so it stays picker-agnostic.

const IS_WINDOWS = process.platform === 'win32'
const WIN_DRIVE_RE = /^([A-Za-z]):[\\/]/
// `/mnt/c` and `/mnt/c/...` (drvfs default automount root).
const WSL_MOUNT_RE = /^\/mnt\/([a-z])(?:\/(.*))?$/i

// `/c/...`, `/cygdrive/c/...`, `/mnt/c/...` (Git Bash, Cygwin, drvfs) and the
// `/E:/...` spelling some shells emit for `E:\...` — without the `:` branch a
// perfectly valid Windows path fell through to the WSL branch below and became
// `\\wsl.localhost\<distro>\E:\...`.
//
// The colon form is its own alternative so it can only follow a bare letter,
// and it must be followed by a separator (or end the string). `/E:Users` is a
// valid POSIX filename under WSL, and `/mnt/c:/notes.md` is a POSIX path whose
// directory is literally `c:` — neither is the `C:` drive.
const SHELL_DRIVE_RE = /^\/(?:(?:cygdrive\/|mnt\/)?([a-z])|([a-z]):)(?:\/+|$)/i

let cachedDistro: Promise<string> | undefined
let cachedUncBase: Promise<string> | undefined
let cachedWslAvailability: Promise<boolean> | undefined
let wslAvailabilityRecheckAt = 0

// A registry read that timed out or failed to start is not an answer: ask again
// after this long instead of keeping "no WSL" for the whole run.
const WSL_AVAILABILITY_RETRY_MS = 30_000

const LXSS_ROOTS = [
  ['HKCU', 'HKEY_CURRENT_USER'],
  ['HKLM', 'HKEY_LOCAL_MACHINE']
].map(([short, long]) => ({
  long: `${long}\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Lxss`,
  short: `${short}\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Lxss`
}))

/**
 * True when `reg.exe query <Lxss root> /s` output holds a registered
 * distribution: a non-empty `DistributionName` under an immediate `{guid}`
 * subkey. An empty Lxss shell or a stale `DefaultDistribution` on the root is
 * not a registration. reg.exe prints full HKEY_* names even when queried with
 * the abbreviated hive, so both spellings are accepted.
 */
export function hasRegisteredWslDistribution(output: string, root: { long: string; short: string }): boolean {
  const prefixes = [root.short, root.long].map(prefix => `${prefix.toLowerCase()}\\`)
  let inDistribution = false

  for (const line of output.split(/\r?\n/)) {
    const key = line.trim().toLowerCase()

    if (key.startsWith('hkey_') || key.startsWith('hkcu\\') || key.startsWith('hklm\\')) {
      const prefix = prefixes.find(candidate => key.startsWith(candidate))
      const tail = prefix ? key.slice(prefix.length) : ''
      inDistribution = Boolean(tail) && !tail.includes('\\')
    } else if (inDistribution && /^\s*DistributionName\s+REG_SZ\s+\S/i.test(line)) {
      return true
    }
  }

  return false
}

/**
 * Whether this Windows host has WSL with at least one distribution. Reads the
 * registry only (HKCU first, HKLM fallback): launching the wsl.exe stub or
 * touching a \\\\wsl$ share on a WSL-less host pops the "install WSL" console
 * (#128770). A missing key or an access error is a definite "no" for the run;
 * a timeout or a failed start counts as "no" until it is checked again.
 */
function isWslAvailable(): Promise<boolean> {
  if (wslAvailabilityRecheckAt && Date.now() >= wslAvailabilityRecheckAt) {
    cachedWslAvailability = undefined
    wslAvailabilityRecheckAt = 0
  }

  // File previews, media and pickers can reach the cold bridge together.
  return (cachedWslAvailability ??= probeWslAvailability())
}

function queryWindows(file: string, args: string[], timeout: number, env = process.env): Promise<string> {
  return new Promise((resolve, reject) => {
    const child = execFile(file, args, { encoding: 'utf8', env, timeout, windowsHide: true }, (error, stdout) => {
      if (error) {
        reject(error)
      } else {
        resolve(stdout)
      }
    })
    child.stdin?.end()
  })
}

async function probeWslAvailability(): Promise<boolean> {
  if (!IS_WINDOWS) {
    return true
  }

  let uncertain = false
  for (const root of LXSS_ROOTS) {
    try {
      const output = await queryWindows('reg.exe', ['query', root.short, '/s'], 1000)
      if (hasRegisteredWslDistribution(output, root)) {
        return true
      }
    } catch (error) {
      uncertain ||= !(error instanceof Error && 'code' in error && typeof error.code === 'number')
    }
  }

  if (uncertain) {
    wslAvailabilityRecheckAt = Date.now() + WSL_AVAILABILITY_RETRY_MS
  }
  return false
}

/**
 * WSL path eligibility belongs to the backend profile that produced the path.
 * A single desktop process can keep a local primary backend and a remote pool
 * backend alive simultaneously, so a process-global boolean can bleed between
 * them. Unknown profiles retain the historical local default until Electron
 * resolves and records their actual backend mode.
 */
const DEFAULT_WSL_BRIDGE_PROFILE = 'default'
const wslBridgeProfiles = new Map<string, boolean>()
let activeWslBridgeProfile = DEFAULT_WSL_BRIDGE_PROFILE

function normalizeWslBridgeProfile(profile?: null | string): string {
  return String(profile || '').trim() || DEFAULT_WSL_BRIDGE_PROFILE
}

/** Select the profile used by legacy callers that cannot pass one explicitly. */
export function setActiveGatewayProfile(profile?: null | string): void {
  activeWslBridgeProfile = normalizeWslBridgeProfile(profile)
}

/** Record whether paths returned by one profile belong to this host's WSL. */
export function setWslBridgeProfileState(profile: null | string, active: boolean): void {
  wslBridgeProfiles.set(normalizeWslBridgeProfile(profile), Boolean(active))
}

/** Backward-compatible toggle: update only the current fallback profile. */
export function setWslBridgeActive(active: boolean): void {
  setWslBridgeProfileState(activeWslBridgeProfile, active)
}

/** Whether this profile's backend is local, so its POSIX paths belong to this host. */
function isWslBridgeLocal(profile?: null | string): boolean {
  const key = profile == null ? activeWslBridgeProfile : normalizeWslBridgeProfile(profile)

  return wslBridgeProfiles.get(key) ?? true
}

export async function isWslBridgeActive(profile?: null | string): Promise<boolean> {
  // A local backend doesn't imply this Windows host has WSL; remote
  // profiles short-circuit before the registry query.
  return isWslBridgeLocal(profile) && isWslAvailable()
}

/**
 * Pick the default distro from `wsl.exe -l -q` output.
 *
 * `wsl.exe` emits UTF-16LE without a BOM unless `WSL_UTF8=1` (WSL >= 0.64), so
 * older builds leave NUL bytes between characters even when we ask for utf8 —
 * strip them defensively before splitting. The default distro is the first
 * (`*`-marked, decoration removed by `-q`) entry. See microsoft/WSL#4607.
 */
export function parseDefaultDistro(raw: string): null | string {
  return (
    String(raw || '')
      .replace(/\0/g, '')
      .split(/\r?\n/)
      .map(line => line.replace(/^\*?\s*/, '').trim())
      .find(Boolean) || null
  )
}

/** Default WSL distro name (cached). Falls back to `Ubuntu`. */
export function resolveDefaultWslDistro(): Promise<string> {
  return (cachedDistro ??= probeDefaultDistro())
}

async function probeDefaultDistro(): Promise<string> {
  if (!IS_WINDOWS) {
    return 'Ubuntu'
  }
  try {
    const out = await queryWindows('wsl.exe', ['-l', '-q'], 2000, { ...process.env, WSL_UTF8: '1' })
    return parseDefaultDistro(out) || 'Ubuntu'
  } catch {
    return 'Ubuntu'
  }
}

async function accessible(file: string): Promise<boolean> {
  try {
    await fs.promises.access(file)
    return true
  } catch {
    return false
  }
}

async function probeUncBase(distro: string): Promise<string> {
  const modern = `\\\\wsl.localhost\\${distro}`
  const legacy = `\\\\wsl$\\${distro}`

  return !(await accessible(modern)) && (await accessible(legacy)) ? legacy : modern
}

/**
 * A WSL/POSIX path → a path the Windows host can open: `/mnt/c/...` → `C:\...`
 * (drvfs mount), any other absolute POSIX path → `\\wsl.localhost\<distro>\...`.
 * Non-absolute or already-Windows paths pass through.
 */
export async function wslPosixToWindowsAccessible(
  posixPath: string,
  distro?: string,
  resolveDistro: () => string | Promise<string> = resolveDefaultWslDistro
): Promise<string> {
  const value = String(posixPath || '').trim()
  const normalized = value.replace(/\\/g, '/')

  if (!normalized.startsWith('/')) {
    return value
  }

  const mount = normalized.match(WSL_MOUNT_RE)

  if (mount) {
    const tail = (mount[2] || '').replace(/\//g, '\\')

    return tail ? `${mount[1].toUpperCase()}:\\${tail}` : `${mount[1].toUpperCase()}:\\`
  }

  const relative = normalized.replace(/^\/+/, '').replace(/\//g, '\\')

  const name = distro ?? (await resolveDistro())
  const base = await (cachedUncBase ??= probeUncBase(name))
  return `${base}\\${relative}`
}

/** Native folder dialog `defaultPath`: open a WSL cwd in the Windows picker. */
export async function resolvePickerDefaultPath(
  defaultPath: string | undefined,
  distro?: string,
  profile?: null | string
): Promise<string | undefined> {
  if (!defaultPath) {
    return undefined
  }

  // Remote-gateway POSIX paths can't be opened via wsl.exe — no-op the bridge
  // so the native dialog gets the raw path (it falls back gracefully) instead
  // of triggering a wsl.exe spawn / install prompt. (#66433)
  if (!isWslBridgeLocal(profile)) {
    return defaultPath
  }

  const value = String(defaultPath).trim()

  if (!value.startsWith('/') || WIN_DRIVE_RE.test(value)) {
    return defaultPath
  }

  // `/mnt/<drive>` maps to the drive itself and needs no WSL; any other POSIX
  // path waits on a registered distribution.
  return WSL_MOUNT_RE.test(value.replace(/\\/g, '/')) || (await isWslAvailable())
    ? wslPosixToWindowsAccessible(value, distro)
    : defaultPath
}

/**
 * Git Bash / Cygwin / drvfs drive spelling (`/c/...`, `/cygdrive/c/...`,
 * `/mnt/c/...`) → the native `C:/...` path, but only when that native file
 * exists. Native attachments use this spelling even while a local backend has
 * WSL bridging on, and the WSL fallback would look for them under
 * `\\wsl.localhost\<distro>\c\...`. The existence check keeps a real
 * single-letter WSL directory (`/e/projects`) on the WSL bridge.
 */
export async function shellDriveToNativePath(
  value: string,
  exists: (path: string) => boolean | Promise<boolean> = accessible
): Promise<null | string> {
  const drive = value.match(SHELL_DRIVE_RE)

  if (!drive) {
    return null
  }

  // Group 1 is the slash spelling at any prefix depth; group 2 is the bare
  // `C:` colon spelling, which has no prefix.
  const letter = drive[1] ?? drive[2]

  const nativePath = `${letter.toUpperCase()}:/${value.slice(drive[0].length)}`

  return (await exists(nativePath)) ? nativePath : null
}

/** fs read path: on Windows, make a WSL cwd readable via its UNC / drive form. */
export async function resolveLocalReadPath(dirPath: string, distro?: string, profile?: null | string): Promise<string> {
  const value = String(dirPath || '').trim()

  if (!IS_WINDOWS || !value.startsWith('/')) {
    return value
  }

  const owner = profile ?? activeWslBridgeProfile
  const nativeDrivePath = await shellDriveToNativePath(value)
  if (nativeDrivePath) {
    return nativeDrivePath
  }

  return (await isWslBridgeActive(owner)) ? wslPosixToWindowsAccessible(value, distro) : value
}
