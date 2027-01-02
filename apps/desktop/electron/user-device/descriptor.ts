// What this computer looks like to a remote agent: OS name + version, the POSIX
// shell `device.exec` runs (Git Bash on Windows), the start/temp dirs in that
// shell's path form, and whether cua-driver (computer use) is installed. Host
// facts arrive through `DescriptorHost` so each platform's branch is testable
// on any machine.
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import type { UserDeviceDescriptor } from '../../../shared/src/user-device'
import { windowsGitCandidates, windowsGitEnv } from '../git-binary-candidates'

import { detectHardware, type HardwareHost } from './hardware'

type DeviceOs = UserDeviceDescriptor['os']

export interface DescriptorHost extends HardwareHost {
  hostname: string
  username: string
  home: string
  tmpdir: string
  /** `os.release()`: the kernel / NT build string. */
  release: string
  /** `os.version()`: on Windows the product name ("Windows 10 Pro"). */
  version: string
  appVersion: string
  /** `<hermes home>/tools`, where PM installs cua-driver and Git. */
  hermesToolsDirs: string[]
  bundledToolsDir?: null | string
  exists: (file: string) => boolean
}

export function realDescriptorHost(
  partial: Pick<DescriptorHost, 'appVersion' | 'bundledToolsDir' | 'findOnPath' | 'hermesToolsDirs'>
): DescriptorHost {
  return {
    arch: process.arch,
    cores: os.cpus().length,
    cpuModel: os.cpus()[0]?.model ?? '',
    env: process.env,
    exists: file => {
      try {
        return fs.statSync(file).isFile()
      } catch {
        return false
      }
    },
    home: os.homedir(),
    hostname: os.hostname(),
    memoryBytes: os.totalmem(),
    platform: process.platform,
    readText: file => fs.readFileSync(file, 'utf8'),
    readdir: dir => fs.readdirSync(dir),
    release: os.release(),
    run: (file, args) => execFileSync(file, args, { encoding: 'utf8', timeout: 5000, windowsHide: true }),
    tmpdir: os.tmpdir(),
    username: os.userInfo().username,
    version: os.version(),
    ...partial
  }
}

const OS_OF: Partial<Record<NodeJS.Platform, DeviceOs>> = { darwin: 'macos', win32: 'windows' }

export const deviceOs = (platform: NodeJS.Platform): DeviceOs => OS_OF[platform] ?? 'linux'

/** Windows 11 still reports "Windows 10" in its product name; build 22000+ is 11. */
function windowsVersion(host: DescriptorHost): string {
  const build = Number(host.release.split('.')[2] || 0)
  const product = (host.version || 'Windows').trim()
  const named = build >= 22000 ? product.replace(/^Windows 10\b/, 'Windows 11') : product

  return `${named} (build ${host.release})`
}

function macosVersion(host: DescriptorHost): string {
  try {
    return `macOS ${host.run('sw_vers', ['-productVersion']).trim()}`
  } catch {
    return `macOS (Darwin ${host.release})`
  }
}

function linuxVersion(host: DescriptorHost): string {
  try {
    const text = host.readText('/etc/os-release')
    const pretty = /^PRETTY_NAME=(.*)$/m.exec(text)?.[1] ?? ''

    return pretty.replace(/^["']|["']$/g, '').trim() || `Linux ${host.release}`
  } catch {
    return `Linux ${host.release}`
  }
}

const VERSION_OF: Record<DeviceOs, (host: DescriptorHost) => string> = {
  linux: linuxVersion,
  macos: macosVersion,
  windows: windowsVersion
}

/** Git for Windows keeps git.exe in `<root>\cmd` (or `<root>\bin`) and bash.exe in `<root>\bin`. */
function gitBashFor(gitExe: string): string {
  return path.win32.join(path.win32.dirname(path.win32.dirname(gitExe)), 'bin', 'bash.exe')
}

/**
 * Git Bash, found through the same Git candidates the app's own git use takes.
 * A bare `bash.exe` PATH hit is never taken: System32's is WSL, not Git Bash.
 */
export function windowsGitBash(host: DescriptorHost): null | string {
  const fsView = { existsSync: host.exists, readdirSync: host.readdir }
  const gits = windowsGitCandidates(windowsGitEnv(host.env, host.bundledToolsDir), fsView)
  const onPath = host.findOnPath('git.exe')

  return [...gits, ...(onPath ? [onPath] : [])].map(gitBashFor).find(host.exists) ?? null
}

/** Bash, never a bare `/bin/sh`: the backend's device scripts use `builtin`, `source` and arrays, which dash lacks. */
function posixShell(host: DescriptorHost): null | string {
  return ['/bin/bash', '/usr/bin/bash'].find(host.exists) ?? host.findOnPath('bash')
}

/** The executable `device.exec` spawns, or null (Windows without Git for Windows). */
export function deviceShell(host: DescriptorHost): null | string {
  return deviceOs(host.platform) === 'windows' ? windowsGitBash(host) : posixShell(host)
}

/** `C:\Users\me` → `/c/Users/me` on Windows (Git Bash form); POSIX paths unchanged. */
export function shellPath(nativePath: string, platform: NodeJS.Platform): string {
  if (platform !== 'win32') {
    return nativePath
  }

  const match = /^([A-Za-z]):[\\/]?(.*)$/.exec(nativePath)

  if (!match) {
    return nativePath.replace(/\\/g, '/')
  }

  const rest = match[2].replace(/\\/g, '/').replace(/\/$/, '')

  return `/${match[1].toLowerCase()}${rest ? `/${rest}` : ''}`
}

const CUA_DRIVER_NAMES = ['cua-driver', 'cua-driver.exe']

/** Inside an install. On macOS the app bundle comes first: its signature holds the screen and input permissions. */
export const CUA_DRIVER_FILES = [path.join('CuaDriver.app', 'Contents', 'MacOS', 'cua-driver'), ...CUA_DRIVER_NAMES]

/**
 * The cua-driver shipped in a bundled payload, else the newest PM install under a Hermes tools
 * dir, else cua-driver on PATH. The bundled copy comes first, as the bundled Git does in
 * `windowsGitCandidates`: it matches this app's version, while a PM copy in a user tools dir can
 * be left over from an older install. The pinned PM copy wins over PATH, as it does for the
 * backend's own driver (`resolve_cua_driver_cmd`): a stale driver left on PATH (`~/.local/bin`)
 * may predate the runtime contract the backend speaks.
 */
export function findCuaDriver(host: DescriptorHost): null | string {
  const roots = host.bundledToolsDir ? [host.bundledToolsDir, ...host.hermesToolsDirs] : host.hermesToolsDirs

  for (const root of roots) {
    let entries: string[]

    try {
      entries = host.readdir(root)
    } catch {
      continue
    }

    const found = entries
      .filter(entry => entry.startsWith('cua-driver-'))
      .sort((a, b) => b.localeCompare(a, undefined, { numeric: true }))
      .flatMap(entry => CUA_DRIVER_FILES.map(name => path.join(root, entry, name)))
      .find(host.exists)

    if (found) {
      return found
    }
  }

  return CUA_DRIVER_NAMES.map(name => host.findOnPath(name)).find(Boolean) ?? null
}

/** A tool Hermes can supply: the folder that has it, and the commands that show this computer has its own. */
export interface DeviceTool {
  commands: string[]
  dir: string
}

/** PM's folder name for each, and where its commands are in it outside Windows (there: at the top). */
export const DEVICE_TOOLS = [
  { bin: 'bin', commands: ['python3', 'python'], entry: 'python-' },
  { bin: 'bin', commands: ['node'], entry: 'node-' },
  { bin: '', commands: ['uv'], entry: 'uv-' },
  { bin: '', commands: ['rg'], entry: 'ripgrep-' },
  // Windows has Git Bash instead, whose Git is always on PATH.
  { bin: 'bin', commands: ['git'], entry: 'portable-git-' }
]

/** The newest complete copy of each tool under the PM tools dirs, earlier dirs first. */
export function findDeviceTools(host: Pick<DescriptorHost, 'exists' | 'platform' | 'readdir'>, roots: string[]): DeviceTool[] {
  const windows = host.platform === 'win32'
  const listed = roots.map(root => {
    try {
      return { entries: host.readdir(root), root }
    } catch {
      return { entries: [], root }
    }
  })

  return DEVICE_TOOLS.flatMap(({ bin, commands, entry }) => {
    const dir = listed
      .flatMap(({ entries, root }) =>
        entries
          .filter(name => name.startsWith(entry))
          .sort((a, b) => b.localeCompare(a, undefined, { numeric: true }))
          .map(name => path.join(root, name, windows ? '' : bin))
      )
      .find(folder => host.exists(path.join(folder, windows ? `${commands[0]}.exe` : commands[0])))

    return dir ? [{ commands, dir }] : []
  })
}

export interface DeviceFacts {
  descriptor: Omit<UserDeviceDescriptor, 'mode'>
  /** What commands get when this computer has no working copy of its own. */
  tools: DeviceTool[]
  /** The spawnable shell, native path (null: commands cannot run). */
  shellExecutable: null | string
  /** The cua-driver commands run with: its dir is prepended to the exec PATH so `cua-driver` names it. */
  cuaDriver: null | string
}

export function detectDeviceFacts(host: DescriptorHost, deviceId: string): DeviceFacts {
  const osName = deviceOs(host.platform)
  const shellExecutable = deviceShell(host)
  const cuaDriver = findCuaDriver(host)

  return {
    cuaDriver,
    descriptor: {
      app_version: host.appVersion,
      arch: host.arch,
      computer_use: cuaDriver !== null,
      cwd: shellPath(host.home, host.platform),
      device_id: deviceId,
      hardware: detectHardware(host),
      home: host.home,
      hostname: host.hostname,
      os: osName,
      os_version: VERSION_OF[osName](host),
      shell: shellExecutable ?? (osName === 'windows' ? 'Git Bash (not installed)' : 'bash (not installed)'),
      shell_available: shellExecutable !== null,
      temp_dir: shellPath(host.tmpdir, host.platform),
      username: host.username
    },
    shellExecutable,
    // Never the app's own copies: a signed app or an AppImage's mount is no place for what an agent installs.
    tools: findDeviceTools(host, host.hermesToolsDirs)
  }
}
