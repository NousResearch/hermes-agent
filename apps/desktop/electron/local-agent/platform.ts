/** What differs between systems around an agent in Light's store: who uses it, the `hermes` command, and
 *  where a full Desktop keeps its own. */
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { promisify } from 'node:util'

import {
  gatewayUnitDirs,
  holdBorrowedPayloadCopy,
  listCompletedAppImageBuilds,
  payloadCopiesRoot,
  payloadDirInUse,
  releasePayloadCopy,
  removeSupersededPayloadCopy
} from '../appimage-payload'
import { provisionCliLinks, removeBundleCliLinks } from '../cli-provision'
import type { PayloadInfo } from '../payload-backend'
import { runChannelPowerShell } from '../updater/channel-native'
import { asciiJson } from '../updater/msix-stage'
import { packagedPayloads } from '../windows-package-alias'

import { discardBuild, linkedInPlace, linkedPayloads, readPayload } from './store'

export interface AgentPlatform {
  /** The folder holding the payload of a full Desktop on this computer, or null. */
  otherApp: (skip: readonly string[]) => Promise<null | string>
  /** Keeps the other app's cleanup off a payload this one borrows. */
  hold: (dir: string) => Promise<boolean>
  release: (dir: string) => void
  /** Whether a process runs from `dir`, or something started at login would. */
  inUse: (dir: string) => Promise<boolean>
  /** Deletes a build nothing uses. False when it stays. */
  discardUnused: (key: string) => Promise<boolean>
  linkCli: (payload: PayloadInfo) => Promise<void> | void
  unlinkCli: () => Promise<void> | void
}

export interface AgentPlatformOptions {
  root: string
  home: string
  hermesHome: string
  env: NodeJS.ProcessEnv
  log: (line: string) => void
}

const run = promisify(execFile)

const readable = (dirs: readonly string[], skip: readonly string[]) =>
  dirs.find(dir => !skip.includes(dir) && readPayload(dir)) ?? null

function namesIn(dir: string): string[] {
  try {
    return fs.readdirSync(dir)
  } catch {
    return []
  }
}

/** Every spelling of `dir` followed by a separator, as a path below it starts. */
async function prefixes(dir: string): Promise<string[]> {
  const real = await fs.promises.realpath(dir).catch(() => dir)

  return [...new Set([dir, real])].map(at => `${at}${path.sep}`)
}

const posixCli = (root: string, binDir: string, log: (line: string) => void) => ({
  linkCli: (payload: PayloadInfo) => provisionCliLinks(payload.commands, binDir, log),
  unlinkCli: () => linkedPayloads(root, binDir).forEach(payload => removeBundleCliLinks(payload, binDir))
})

function linux({ root, home, env, log }: AgentPlatformOptions): AgentPlatform {
  const binDir = path.join(home, '.local', 'bin')
  const serviceUnitDirs = gatewayUnitDirs(env, home)
  const cache = payloadCopiesRoot(env, home)

  return {
    ...posixCli(root, binDir, log),
    otherApp: async skip => {
      const builds = (await listCompletedAppImageBuilds(cache)).filter(
        build => !build.staged && (!build.appImagePath || fs.existsSync(build.appImagePath))
      )
      const inPlace = linkedInPlace(binDir, cache)

      return readable([...builds.map(build => build.dir), ...(inPlace ? [inPlace] : [])], skip)
    },
    hold: holdBorrowedPayloadCopy,
    release: releasePayloadCopy,
    inUse: dir => payloadDirInUse(dir, serviceUnitDirs),
    discardUnused: key =>
      removeSupersededPayloadCopy(
        { plan: { appimage: '', source: '', root, key: '' }, binDir, log, serviceUnitDirs },
        key
      )
  }
}

/** macOS and Windows: the other app's payload is part of the app, so there is no cleanup to hold off. */
function installedApp(
  { root, log }: AgentPlatformOptions,
  seams: Pick<AgentPlatform, 'linkCli' | 'unlinkCli'> & {
    otherApps: () => string[]
    /** What runs now, as program paths. */
    programs: () => Promise<string[]>
    /** The text of everything that can start a gateway at login. */
    loginItems: () => string[]
  }
): AgentPlatform {
  // Windows compares paths without regard to case; macOS volumes usually do too.
  const fold = (text: string) => text.toLowerCase()

  const inUse = async (dir: string) => {
    const at = (await prefixes(dir)).map(fold)
    const programs = (await seams.programs()).map(fold)

    return (
      programs.some(program => at.some(prefix => program.startsWith(prefix))) ||
      seams.loginItems().some(text => at.some(prefix => fold(text).includes(prefix)))
    )
  }

  return {
    linkCli: seams.linkCli,
    unlinkCli: seams.unlinkCli,
    otherApp: async skip => readable(seams.otherApps(), skip),
    hold: async () => true,
    release: () => undefined,
    inUse,
    discardUnused: async key => {
      const dir = path.join(root, key)

      try {
        if (await inUse(dir)) {
          log(`[local-agent] keeping ${dir}: something still runs from it`)

          return false
        }

        await discardBuild(root, key)

        return true
      } catch (error) {
        log(`[local-agent] keeping ${dir}: ${String(error)}`)

        return false
      }
    }
  }
}

function darwin(options: AgentPlatformOptions): AgentPlatform {
  const { root, home, log } = options
  const agents = path.join(home, 'Library', 'LaunchAgents')

  return installedApp(options, {
    ...posixCli(root, path.join(home, '.local', 'bin'), log),
    otherApps: () =>
      ['/Applications', path.join(home, 'Applications')].flatMap(folder =>
        namesIn(folder)
          .filter(name => name.endsWith('.app'))
          .map(name => path.join(folder, name, 'Contents', 'Resources'))
          .filter(dir => fs.existsSync(path.join(dir, 'agent-payload')))
      ),
    programs: async () =>
      (await run('/bin/ps', ['-axww', '-o', 'comm='], { maxBuffer: 16 * 1024 ** 2 })).stdout.split('\n'),
    loginItems: () =>
      namesIn(agents)
        .filter(name => name.startsWith('ai.hermes.') && name.endsWith('.plist'))
        .map(name => fs.readFileSync(path.join(agents, name), 'utf8').replaceAll('&amp;', '&'))
  })
}

const RUNNING_PROGRAMS_PS = String.raw`
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
Get-Process | ForEach-Object { try { $_.Path } catch {} } | Where-Object { $_ } | Select-Object -Unique
`

/** Adds or removes one folder of the user's PATH, last so that a Hermes the user installed comes first. The stored
 *  value keeps its %VARIABLES% and its type. Setting any variable tells running programs about the change. */
const USER_PATH_PS = String.raw`
$ErrorActionPreference='Stop'
$p=[Console]::In.ReadToEnd() | ConvertFrom-Json
$key=[Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
$kind=if ($key.GetValueNames() -contains 'Path') { $key.GetValueKind('Path') } else { 'ExpandString' }
$parts=@(([string]$key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')) -split ';' | Where-Object { $_ })
$rest=@($parts | Where-Object { $_.TrimEnd('\') -ne $p.folder })
if ($p.add -eq ($rest.Count -lt $parts.Count)) { exit 0 }
if ($p.add) { $rest += $p.folder }
$key.SetValue('Path', ($rest -join ';'), $kind)
[Environment]::SetEnvironmentVariable('HERMES_LIGHT_PATH_CHANGED', $null, 'User')
`

/** A junction, which needs no privilege, so the folder on PATH stays the same across updates. */
const CURRENT = 'current'

function readScript(file: string): string {
  const raw = fs.readFileSync(file)

  return raw.toString(raw[0] === 0xff && raw[1] === 0xfe ? 'utf16le' : 'utf8')
}

function win32(options: AgentPlatformOptions): AgentPlatform {
  const { root, hermesHome, log } = options
  const current = path.join(root, CURRENT)
  const folder = path.join(current, 'bin')
  const setUserPath = (add: boolean) => runChannelPowerShell(USER_PATH_PS, asciiJson({ add, folder }))

  return installedApp(options, {
    linkCli: async payload => {
      try {
        fs.rmSync(current, { force: true })
        fs.symlinkSync(payload.root, current, 'junction')
        await setUserPath(true)
      } catch (error) {
        log(`[local-agent] could not put hermes on PATH: ${String(error)}`)
      }
    },
    unlinkCli: async () => {
      fs.rmSync(current, { force: true })
      await setUserPath(false)
    },
    otherApps: () => packagedPayloads(),
    programs: async () => (await runChannelPowerShell(RUNNING_PROGRAMS_PS)).stdout.split(/\r?\n/),
    loginItems: () =>
      [hermesHome, ...namesIn(path.join(hermesHome, 'profiles')).map(name => path.join(hermesHome, 'profiles', name))]
        .map(dir => path.join(dir, 'gateway-service'))
        .flatMap(dir => namesIn(dir).map(name => path.join(dir, name)))
        .filter(file => /\.(vbs|cmd)$/i.test(file))
        .map(readScript)
  })
}

export function agentPlatform(
  options: AgentPlatformOptions,
  platform: NodeJS.Platform = process.platform
): AgentPlatform {
  return platform === 'win32' ? win32(options) : platform === 'darwin' ? darwin(options) : linux(options)
}
