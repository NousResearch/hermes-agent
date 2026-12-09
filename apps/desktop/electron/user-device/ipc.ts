// The hermes:user-device:* IPC surface: an agent's settings page reads/sets
// that agent's mode, the renderer relays the four `device.*` server requests
// (with the agent each came from) and, after the consent card, asks for a
// grant. Main owns the authority (see authority.ts); a mode change is broadcast
// so every window re-declares on its remote connections.
import fs from 'node:fs'
import path from 'node:path'

import { app, BrowserWindow, ipcMain } from 'electron'

import {
  isUserDeviceMode,
  requestUserDeviceAgent,
  type UserDeviceAgent,
  userDeviceAgentKey,
  type UserDeviceMode,
  type UserDeviceState,
  withAgentUserDeviceMode,
  withoutUserDeviceMachine
} from '../../../shared/src/user-device'
import { onConnectionEvicted } from '../connection-caches'
import { applyWindowsMsysBashEnvDefaults } from '../windows-msys-bash-env'

import { UserDeviceAuthority } from './authority'
import { type DescriptorHost, detectDeviceFacts, type DeviceFacts, realDescriptorHost } from './descriptor'
import { runDeviceExec } from './executor'
import { readUserDeviceSettings, USER_DEVICE_SETTINGS_FILE, writeUserDeviceSettings } from './settings'

export const USER_DEVICE_CHANGED_CHANNEL = 'hermes:user-device:changed'

/**
 * Never hand the agent the app's secrets or the package manager's dev env: anything named like a
 * credential (tokens, secrets, passwords, keys), the app's own HERMES_* settings (the remote
 * connection token among them), and npm/pnpm/Electron launch state. PATH, HOME, locale stay.
 */
const STRIPPED_ENV = [
  /TOKEN/i,
  /SECRET/i,
  /PASSWORD/i,
  /PASSWD/i,
  /CREDENTIAL/i,
  /_KEY$/i,
  /^HERMES_/i,
  /^npm_config_/i,
  /^npm_package_/i,
  /^pnpm_config_/i,
  /^ELECTRON_/i
]

export function deviceExecEnv(
  base: NodeJS.ProcessEnv,
  isWindows: boolean,
  cuaDriver: null | string
): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {}

  for (const [key, value] of Object.entries(base)) {
    if (!STRIPPED_ENV.some(pattern => pattern.test(key))) {
      env[key] = value
    }
  }

  // Put the chosen cua-driver first on PATH so `cua-driver call ...` names it, not another copy.
  if (cuaDriver) {
    const pathKey = Object.keys(env).find(key => key.toUpperCase() === 'PATH') ?? 'PATH'

    env[pathKey] = [path.dirname(cuaDriver), env[pathKey]].filter(Boolean).join(path.delimiter)
  }

  return applyWindowsMsysBashEnvDefaults(env, isWindows)
}

export interface UserDeviceIpcDeps {
  hermesHome: string
  findOnPath: (command: string) => null | string
  /** A bundled (Store/MSIX) payload's tools dir, whose Git is a Git Bash candidate. */
  bundledToolsDir?: null | string
  rememberLog: (line: string) => void
  /** Test seam: host facts (default: this machine's). */
  host?: () => DescriptorHost
}

export interface UserDeviceIpcApi {
  dispose: () => void
}

export function registerUserDeviceIpc(deps: UserDeviceIpcDeps): UserDeviceIpcApi {
  const { rememberLog } = deps
  const settingsFile = path.join(app.getPath('userData'), USER_DEVICE_SETTINGS_FILE)
  const settings = readUserDeviceSettings(settingsFile)
  let facts: DeviceFacts | null = null
  const isWindows = process.platform === 'win32'

  const host =
    deps.host ??
    (() =>
      realDescriptorHost({
        appVersion: app.getVersion(),
        bundledToolsDir: deps.bundledToolsDir,
        findOnPath: deps.findOnPath,
        hermesToolsDirs: hermesToolsDirs(deps.hermesHome, process.env, isWindows)
      }))

  // Detection spawns sw_vers and walks tool dirs: once, on first use.
  const currentFacts = () => (facts ??= detectDeviceFacts(host(), settings.deviceId))

  const authority = new UserDeviceAuthority({
    deviceId: settings.deviceId,
    execHost: () => ({
      env: deviceExecEnv(process.env, isWindows, currentFacts().cuaDriver),
      isWindows,
      spawnCwd: currentFacts().descriptor.home
    }),
    agents: settings.agents,
    run: runDeviceExec,
    shell: () => currentFacts().shellExecutable
  })

  const state = (): UserDeviceState => ({ agents: authority.agents, descriptor: currentFacts().descriptor })

  ipcMain.handle('hermes:user-device:state', () => state())

  // Saved first: a failed save rejects with nothing changed here either, as the renderer shows it.
  const save = (agents: Record<string, UserDeviceMode>, apply: () => void) => {
    writeUserDeviceSettings(settingsFile, { ...settings, agents })
    settings.agents = agents
    apply()

    for (const win of BrowserWindow.getAllWindows()) {
      win.webContents.send(USER_DEVICE_CHANGED_CHANNEL, state())
    }
  }

  ipcMain.handle('hermes:user-device:set-mode', (_event, rawAgent: unknown, mode: unknown) => {
    const target = namedAgent(rawAgent)

    if (isUserDeviceMode(mode) && target && mode !== authority.modeFor(target)) {
      save(withAgentUserDeviceMode(authority.agents, target, mode), () => authority.setMode(target, mode))
      rememberLog(`[user-device] execution on this computer for one agent: ${mode}`)
    }

    return state()
  })

  // Deleted: a later agent under the same name starts on the default. Renamed: the setting follows it.
  ipcMain.handle('hermes:user-device:forget-agent', (_event, rawAgent: unknown, rawRenamed: unknown) => {
    const target = namedAgent(rawAgent)

    if (!target) {
      return state()
    }

    const key = userDeviceAgentKey(target)
    const mode = authority.agents[key]
    const { [key]: _gone, ...others } = authority.agents
    const renamed = typeof rawRenamed === 'string' && rawRenamed ? { ...target, profile: rawRenamed } : null
    const agents = renamed && mode ? withAgentUserDeviceMode(others, renamed, mode) : others

    save(agents, () => authority.replaceAgents(agents, [key]))

    return state()
  })

  // The owner is the profile the backend named on the request, never the agent on screen (requestUserDeviceAgent).
  const owner = (rawAgent: unknown, params: unknown) => requestUserDeviceAgent(connectionOf(rawAgent), params)

  ipcMain.handle('hermes:user-device:authorize', (_event, params, rawAgent: unknown) =>
    authority.authorize(params, owner(rawAgent, params))
  )
  ipcMain.handle('hermes:user-device:grant', (_event, rawAgent: unknown, sessionId: unknown, scope: unknown) =>
    authority.grant(
      requestUserDeviceAgent(connectionOf(rawAgent), rawAgent),
      String(sessionId || ''),
      scope === 'session' ? 'session' : 'once'
    )
  )
  ipcMain.handle('hermes:user-device:exec', (_event, params, rawAgent: unknown) =>
    authority.exec(params, owner(rawAgent, params))
  )
  ipcMain.handle('hermes:user-device:cancel', (_event, params, rawAgent: unknown) =>
    authority.cancel(params, owner(rawAgent, params))
  )
  ipcMain.handle('hermes:user-device:release', (_event, params, rawAgent: unknown) =>
    authority.release(params, owner(rawAgent, params))
  )

  // A connection removed or pointed at another machine (`evictConnectionCaches`): its agents' settings and
  // grants were for the machine it named.
  const stopForgetting = onConnectionEvicted(connectionId => {
    const before = authority.agents
    const agents = withoutUserDeviceMachine(before, connectionId)
    const gone = Object.keys(before).filter(key => !(key in agents))
    const unknown = userDeviceAgentKey({ connectionId, profile: null })

    if (!gone.length) {
      authority.replaceAgents(before, [unknown])

      return
    }

    // Revoked here first: the connection is already gone, so a failed save must not keep its grants or stop
    // the caller's own cleanup. Unsaved, the next launch still lists them, for an id nothing names.
    authority.replaceAgents(agents, [...gone, unknown])

    try {
      save(agents, () => {})
    } catch (error) {
      rememberLog(`[user-device] could not forget a removed connection's settings: ${String(error)}`)
    }
  })

  return {
    dispose: () => {
      stopForgetting()
      authority.cancelAll()
    }
  }
}

const text = (value: unknown) => (typeof value === 'string' && value ? value : null)

/** The connection an IPC call names (`null`: this machine's own). */
function connectionOf(raw: unknown): null | string {
  return raw && typeof raw === 'object' ? text((raw as Record<string, unknown>).connectionId) : null
}

/** The `{connectionId, profile}` a settings call names, or null without a profile. */
function namedAgent(raw: unknown): null | UserDeviceAgent {
  const profile = raw && typeof raw === 'object' ? text((raw as Record<string, unknown>).profile) : null

  return profile ? { connectionId: connectionOf(raw), profile } : null
}

/** Where PM installs tools for this user: `<hermes home>/tools`, plus `%LOCALAPPDATA%\hermes\tools` on Windows. */
export function hermesToolsDirs(hermesHome: string, env: NodeJS.ProcessEnv, isWindows: boolean): string[] {
  const dirs = [path.join(hermesHome, 'tools')]

  if (isWindows && env.LOCALAPPDATA) {
    dirs.push(path.join(env.LOCALAPPDATA, 'hermes', 'tools'))
  }

  return dirs.filter((dir, index) => dirs.indexOf(dir) === index && fs.existsSync(dir))
}
