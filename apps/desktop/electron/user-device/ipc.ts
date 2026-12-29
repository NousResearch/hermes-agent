// The hermes:user-device:* IPC surface: an agent's settings page reads/sets
// that agent's mode and the renderer relays the four `device.*` server requests
// (with the agent each came from). Main owns the authority (see authority.ts); a mode change is broadcast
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
  withAgentUserDeviceMode
} from '../../../shared/src/user-device'
import type { CloudAgentRegistry } from '../cloud-agent-auth'
import { onConnectionEvicted } from '../connection-caches'
import type { RegistryConnection } from '../connection-registry'
import { isLightVariant } from '../install-stamp'
import { registerLightRipgrepIpc } from '../light-ripgrep-ipc'
import { lightToolsDir } from '../light-tools'
import { registerLightToolsIpc } from '../light-tools-ipc'
import { mountFreeEnv } from '../relaunch-target'
import { applyWindowsMsysBashEnvDefaults } from '../windows-msys-bash-env'

import { UserDeviceAuthority } from './authority'
import { type DescriptorHost, detectDeviceFacts, type DeviceFacts, realDescriptorHost } from './descriptor'
import { runDeviceExec } from './executor'
import {
  deviceTarget,
  LIGHT_USER_DEVICE_SETTINGS_FILE,
  readUserDeviceSettings,
  USER_DEVICE_SETTINGS_FILE,
  writeUserDeviceSettings
} from './settings'
import { DEVICE_TARGET_CHANGED } from './target'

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
  readConnections?: () => RegistryConnection[]
  portal?: Pick<CloudAgentRegistry, 'agentIdFor' | 'onChange'>
  findOnPath: (command: string) => null | string
  /** A bundled (Store/MSIX) payload's tools dir, whose Git is a Git Bash candidate. */
  bundledToolsDir?: null | string
  rememberLog: (line: string) => void
  /** Test seam: host facts (default: this machine's). */
  host?: () => DescriptorHost
}

export interface UserDeviceIpcApi {
  dispose: () => void
  /** Hermes Light for Windows carries Git, still packed: true once it is ready to run. */
  unpackGit: () => Promise<boolean>
}

export function registerUserDeviceIpc(deps: UserDeviceIpcDeps): UserDeviceIpcApi {
  const { rememberLog } = deps
  const light = isLightVariant()
  const defaultMode = light ? 'off' : 'unset'
  const settingsFile = path.join(
    app.getPath('userData'),
    light ? LIGHT_USER_DEVICE_SETTINGS_FILE : USER_DEVICE_SETTINGS_FILE
  )
  const settings = readUserDeviceSettings(settingsFile, defaultMode)
  let mayAsk = settings.mayAsk !== false
  let facts: DeviceFacts | null = null
  const isWindows = process.platform === 'win32'
  const downloaded = lightToolsDir()

  const host =
    deps.host ??
    (() =>
      realDescriptorHost({
        appVersion: app.getVersion(),
        bundledToolsDir: deps.bundledToolsDir ?? downloaded,
        findOnPath: deps.findOnPath,
        hermesToolsDirs: [
          ...(downloaded ? [downloaded] : []),
          ...hermesToolsDirs(deps.hermesHome, process.env, isWindows)
        ]
      }))

  // Detection spawns sw_vers and walks tool dirs: once, on first use, and again after a Light download.
  const currentFacts = () => (facts ??= detectDeviceFacts(host(), settings.deviceId))

  const authority = new UserDeviceAuthority({
    deviceId: settings.deviceId,
    execHost: () => ({
      env: deviceExecEnv(mountFreeEnv(process.env, currentFacts().shellExecutable ?? ''), isWindows, currentFacts().cuaDriver),
      isWindows,
      spawnCwd: currentFacts().descriptor.home
    }),
    agents: settings.agents,
    defaultMode,
    mayAsk,
    run: runDeviceExec,
    shell: () => currentFacts().shellExecutable
  })

  const targets = new Map(Object.entries(settings.targets ?? {}))

  const state = (): UserDeviceState => ({
    agents: authority.agents,
    defaultMode,
    descriptor: currentFacts().descriptor,
    ...(light ? {} : { mayAsk })
  })

  const broadcast = () => {
    for (const win of BrowserWindow.getAllWindows()) {
      if (win.isDestroyed() || win.webContents.isDestroyed()) {
        continue
      }

      win.webContents.send(USER_DEVICE_CHANGED_CHANNEL, state())
    }
  }

  registerLightRipgrepIpc()
  const tools = registerLightToolsIpc({
    changed: () => {
      facts = null
      broadcast()
    },
    log: rememberLog,
    missing: () => {
      const { computer_use, shell_available } = currentFacts().descriptor

      return [...(shell_available ? [] : ['git' as const]), ...(computer_use ? [] : ['cua-driver' as const])]
    }
  })

  const save = (agents: Record<string, UserDeviceMode>, apply: () => void) => {
    try {
      writeUserDeviceSettings(settingsFile, {
        deviceId: settings.deviceId,
        agents,
        ...(light ? { targets: Object.fromEntries(targets) } : mayAsk ? {} : { mayAsk })
      })
    } catch (error) {
      // Lite: even a failed save must revoke live access, but must never add a new consent.
      if (light) {
        const remaining = authority.agents
        const revoked = Object.keys(remaining).filter(key => !agents[key])

        for (const key of revoked) {
          delete remaining[key]
        }
        authority.replaceAgents(remaining, revoked)
        broadcast()
      }
      throw error
    }
    apply()
    broadcast()
  }

  // A connection removed or pointed at another machine (`evictConnectionCaches`): its agents' settings and
  // grants were for the machine it named.
  const forgetMachines = (ids: Set<string>) => {
    const saved = Object.keys(authority.agents).length

    // Revoke before persisting. A failed save must not stop the connection's other cleanup.
    for (const id of ids) {
      targets.delete(id)
      authority.forgetMachine(id)
    }
    const agents = authority.agents

    if (Object.keys(agents).length === saved) {
      return
    }

    try {
      save(agents, () => {})
    } catch (error) {
      rememberLog(`[user-device] could not forget a removed connection's settings: ${String(error)}`)
    }
  }

  // A silent renewal can move a dashboard URL to a different agent without editing
  // the saved row. Discovery can invalidate a pick, never confer consent on its own.
  const currentTarget = (row: RegistryConnection) => {
    const discovered = row.url && deps.portal?.agentIdFor(row.url)

    if (row.kind === 'cloud' || discovered) {
      if (!discovered || discovered !== (row.cloudMachineId ?? row.portalAgentId)) {
        return null
      }
    }

    return deviceTarget(row)
  }

  // Recheck at IPC too: either registry can change while Light is closed.
  const checkTargets = () => {
    const live = new Map<string, null | string>()

    if (!light) {
      return live
    }

    for (const row of deps.readConnections?.() ?? []) {
      if (row.kind !== 'local') {
        live.set(row.id, currentTarget(row))
      }
    }
    const stale = new Set<string>()

    for (const key of Object.keys(authority.agents)) {
      const [id] = JSON.parse(key) as [string]

      if (!live.has(id) || targets.get(id) !== live.get(id)) {
        stale.add(id)
      }
    }
    if (stale.size) {
      forgetMachines(stale)
    }

    return live
  }

  let unpackChecked = false
  const unpackGit = async () => {
    unpackChecked = true

    return (await tools?.unpackBundled()) ?? false
  }

  ipcMain.handle('hermes:user-device:state', () => {
    checkTargets()

    // Access left on: once per run, so removing the tools is not undone behind the user's back.
    if (!unpackChecked && Object.values(authority.agents).includes('on')) {
      void unpackGit()
    }

    return state()
  })

  ipcMain.handle('hermes:user-device:set-mode', (_event, rawAgent: unknown, mode: unknown, shown: unknown) => {
    const target = namedAgent(rawAgent)

    if (light && mode === 'on') {
      const id = target?.connectionId
      const endpoint = id && checkTargets().get(id)

      if (id && endpoint === null) {
        throw new Error(
          'The Portal agent changed. Pick the agent again in Settings → Gateway before enabling device access.'
        )
      }
      if (!endpoint || endpoint !== shown) {
        throw new Error(DEVICE_TARGET_CHANGED)
      }
      targets.set(id, endpoint)
    }

    if (isUserDeviceMode(mode) && target && mode !== authority.modeFor(target)) {
      save(withAgentUserDeviceMode(authority.agents, target, mode, defaultMode), () => authority.setMode(target, mode))
      rememberLog(`[user-device] execution on this computer for one agent: ${mode}`)

      if (mode === 'on') {
        void unpackGit()
      }
    }

    return state()
  })

  // Desktop's one switch for all agents; Light never asks. A save that fails leaves it where it was.
  ipcMain.handle('hermes:user-device:set-may-ask', (_event, value: unknown) => {
    if (!light && typeof value === 'boolean' && value !== mayAsk) {
      mayAsk = value

      try {
        save(authority.agents, () => authority.setMayAsk(value))
      } catch (error) {
        mayAsk = !value
        throw error
      }

      rememberLog(`[user-device] remote agents may ask to use this computer: ${value}`)
    }

    return state()
  })

  // Deleted: a later agent under the same name starts on the default. Renamed: the setting follows it.
  ipcMain.handle('hermes:user-device:forget-agent', (_event, rawAgent: unknown, rawRenamed: unknown) => {
    const target = namedAgent(rawAgent)

    if (!target) {
      return state()
    }

    checkTargets()
    const key = userDeviceAgentKey(target)
    const mode = authority.agents[key]
    const { [key]: _gone, ...others } = authority.agents
    const renamed = typeof rawRenamed === 'string' && rawRenamed ? { ...target, profile: rawRenamed } : null
    const agents = renamed && mode ? withAgentUserDeviceMode(others, renamed, mode, defaultMode) : others

    save(agents, () => authority.replaceAgents(agents, [key]))

    return state()
  })

  // The owner is the profile the backend named on the request, never the agent on screen (requestUserDeviceAgent).
  const owner = (rawAgent: unknown, params: unknown) => requestUserDeviceAgent(connectionOf(rawAgent), params)

  // Only starting something rechecks the saved gateways: a list that can't be read must not block a stop.
  const checkedOwner = (rawAgent: unknown, params: unknown) => {
    checkTargets()

    return owner(rawAgent, params)
  }

  ipcMain.handle('hermes:user-device:authorize', (_event, params, rawAgent: unknown, consented: unknown) =>
    authority.authorize(params, checkedOwner(rawAgent, params), consented === true)
  )
  ipcMain.handle('hermes:user-device:exec', (_event, params, rawAgent: unknown) =>
    authority.exec(params, checkedOwner(rawAgent, params))
  )
  ipcMain.handle('hermes:user-device:cancel', (_event, params, rawAgent: unknown) =>
    authority.cancel(params, owner(rawAgent, params))
  )
  ipcMain.handle('hermes:user-device:release', (_event, params, rawAgent: unknown) =>
    authority.release(params, owner(rawAgent, params))
  )

  const stopForgetting = onConnectionEvicted(id => forgetMachines(new Set([id])))
  const stopWatching =
    light &&
    deps.portal?.onChange(() => {
      if (!targets.size) {
        return
      }
      try {
        checkTargets()
      } catch {
        // Never let a failed registry read skip revocation or interrupt Portal's own cleanup.
        forgetMachines(new Set(targets.keys()))
        rememberLog('[user-device] could not verify saved gateways after Portal discovery; cleared device access')
      }
    })

  return {
    dispose: () => {
      stopForgetting()
      if (stopWatching) {
        stopWatching()
      }
      authority.cancelAll()
    },
    unpackGit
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
