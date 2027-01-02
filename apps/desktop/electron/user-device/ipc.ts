// The hermes:user-device:* IPC surface: an agent's settings page reads/sets
// that agent's mode and the renderer relays the four `device.*` server requests
// (with the agent each came from). Main owns the authority (see authority.ts); a mode change is broadcast
// so every window re-declares on its remote connections.
import fs from 'node:fs'
import { rm } from 'node:fs/promises'
import path from 'node:path'

import { app, BrowserWindow, ipcMain } from 'electron'

import {
  DEVICE_CANNOT_RUN,
  DEVICE_REFUSED,
  type DeviceAuthorizeRequestParams,
  isUserDeviceMode,
  requestUserDeviceAgent,
  savesUserDeviceAnswer,
  type UserDeviceAgent,
  userDeviceAgentKey,
  type UserDeviceAuthorizeAnswer,
  type UserDeviceMode,
  type UserDeviceState
} from '../../../shared/src/user-device'
import type { CloudAgentRegistry } from '../cloud-agent-auth'
import { onConnectionEvicted } from '../connection-caches'
import type { RegistryConnection } from '../connection-registry'
import { isLightVariant } from '../install-stamp'
import { lightToolsDir } from '../light-tools'
import { registerLightToolsIpc } from '../light-tools-ipc'
import { mountFreeEnv } from '../relaunch-target'
import { applyWindowsMsysBashEnvDefaults } from '../windows-msys-bash-env'

import { GIT_BASH_NEEDED, UserDeviceAuthority } from './authority'
import {
  type DescriptorHost,
  detectDeviceFacts,
  DEVICE_TOOLS,
  type DeviceFacts,
  findDeviceTools,
  realDescriptorHost
} from './descriptor'
import { lacksTool, runDeviceExec } from './executor'
import {
  deviceTarget,
  LIGHT_USER_DEVICE_SETTINGS_FILE,
  readUserDeviceSettings,
  USER_DEVICE_SETTINGS_FILE,
  writeUserDeviceSettings
} from './settings'
import { DEVICE_PORTAL_AGENT_CHANGED, DEVICE_TARGET_CHANGED } from './target'

export { dialedRoute, dialedSource } from './settings'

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

export function deviceExecEnv(base: NodeJS.ProcessEnv, isWindows: boolean): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {}

  for (const [key, value] of Object.entries(base)) {
    if (!STRIPPED_ENV.some(pattern => pattern.test(key))) {
      env[key] = value
    }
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
  const settingsFile = path.join(
    app.getPath('userData'),
    light ? LIGHT_USER_DEVICE_SETTINGS_FILE : USER_DEVICE_SETTINGS_FILE
  )
  const settings = readUserDeviceSettings(settingsFile, light)
  let facts: DeviceFacts | null = null
  const isWindows = process.platform === 'win32'
  const lightTools = lightToolsDir()

  const host =
    deps.host ??
    (() =>
      realDescriptorHost({
        appVersion: app.getVersion(),
        bundledToolsDir: deps.bundledToolsDir ?? lightTools,
        findOnPath: deps.findOnPath,
        hermesToolsDirs: [
          // The toolkit's Python is beside it.
          ...[tools?.toolkitDir(), lightTools].filter(dir => typeof dir === 'string'),
          ...hermesToolsDirs(deps.hermesHome, process.env, isWindows)
        ]
      }))

  // Detection spawns sw_vers and walks tool dirs: once, on first use, and again when the tools change.
  const currentFacts = () => (facts ??= detectDeviceFacts(host(), settings.deviceId))

  /** What this build still has packed counts as this computer's own: `authorize` waits for it. */
  const descriptor = () => {
    const known = currentFacts().descriptor
    const found = light && tools?.packedToolkit() ? { ...known, computer_use: true } : known
    const packed = found.shell_available ? null : tools?.packedGit()

    return packed && !packed.gaveUp ? { ...found, shell: packed.shell, shell_available: true } : found
  }

  const execHost = () => ({
    cuaDriver: currentFacts().cuaDriver,
    env: deviceExecEnv(mountFreeEnv(process.env, currentFacts().shellExecutable ?? ''), isWindows),
    isWindows,
    spawnCwd: currentFacts().descriptor.home,
    tools: currentFacts().tools
  })

  const authority = new UserDeviceAuthority({
    deviceId: settings.deviceId,
    execHost,
    agents: settings.agents,
    run: runDeviceExec,
    shell: () => currentFacts().shellExecutable
  })

  const targets = new Map(Object.entries(settings.targets ?? {}))

  const state = (): UserDeviceState => ({
    agents: authority.agents,
    ...(light ? { boundToGateway: true } : {}),
    descriptor: descriptor()
  })

  const broadcast = () => {
    for (const win of BrowserWindow.getAllWindows()) {
      if (win.isDestroyed() || win.webContents.isDestroyed()) {
        continue
      }

      win.webContents.send(USER_DEVICE_CHANGED_CHANNEL, state())
    }
  }

  // Full Desktop copies its tools out (hundreds of MB) only when neither this computer nor PM's folders have them all.
  // Asked once per run, with the shell code that supplies them. Light needs no answer: nobody else has its cua-driver.
  let lacking: boolean | undefined = light || undefined
  let looking: Promise<void> | undefined
  const look = async () => {
    const shell = currentFacts().shellExecutable
    const managed = hermesToolsDirs(deps.hermesHome, process.env, isWindows)
    const kept = findDeviceTools(host(), managed).map(tool => tool.commands)
    const wanted = DEVICE_TOOLS.map(tool => tool.commands).filter(
      commands => !kept.includes(commands) && !(isWindows && commands.includes('git'))
    )
    lacking = shell !== null && wanted.length > 0 && (await lacksTool(wanted, { ...execHost(), cuaDriver: null, shell, tools: [] }))
  }
  const ready = async () => {
    if (lacking === undefined) {
      await (looking ??= look())
    }
  }

  const tools = registerLightToolsIpc({
    changed: () => {
      facts = null
      broadcast()
    },
    log: rememberLog,
    missing: () => [
      ...(currentFacts().shellExecutable ? [] : ['git' as const]),
      ...(lacking ? ['toolkit' as const] : [])
    ],
    ready
  })

  if (light) {
    // Earlier Light builds downloaded these on request; the toolkit has them.
    const downloads = lightTools && fs.existsSync(lightTools) ? fs.readdirSync(lightTools) : []
    const drivers = downloads.filter(name => name.startsWith('cua-driver-')).map(name => path.join(lightTools!, name))
    for (const old of [path.join(app.getPath('userData'), 'light-ripgrep'), ...drivers]) {
      void rm(old, { force: true, recursive: true }).catch(() => undefined)
    }
  }

  const save = (agents: Record<string, UserDeviceMode>, apply: () => void) => {
    try {
      writeUserDeviceSettings(settingsFile, {
        deviceId: settings.deviceId,
        agents,
        ...(light ? { targets: Object.fromEntries(targets) } : {})
      })
    } catch (error) {
      // Lite: even a failed save must revoke live access, but must never add a new consent.
      if (light) {
        const remaining = authority.agents
        const revoked = Object.keys(remaining).filter(key => remaining[key] === 'on' && agents[key] !== 'on')

        for (const key of revoked) {
          remaining[key] = 'off'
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
  const forgetMachines = (ids: Iterable<string>, keepOff: (id: string) => boolean = () => false) => {
    const before = authority.agents

    // Revoke before persisting. A failed save must not stop the connection's other cleanup.
    for (const id of ids) {
      targets.delete(id)
      authority.forgetMachine(id)
    }

    const off = Object.entries(before).filter(([key, mode]) => mode === 'off' && keepOff(machineOf(key)))

    authority.replaceAgents({ ...authority.agents, ...Object.fromEntries(off) }, [])
    const agents = authority.agents

    if (Object.keys(agents).length === Object.keys(before).length) {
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

    // Only an Allow is bound to the gateway it was given for; a no stays while the connection does.
    for (const [key, mode] of Object.entries(authority.agents)) {
      const id = machineOf(key)

      if (!live.has(id) || (mode === 'on' && targets.get(id) !== live.get(id))) {
        stale.add(id)
      }
    }
    if (stale.size) {
      forgetMachines(stale, id => live.has(id))
    }

    return live
  }

  let unpackChecked = false
  const unpackTools = async (asked = false) => {
    unpackChecked = true
    if (tools && lacking === undefined) {
      await ready()
    }
    await tools?.unpackBundled({ asked })
  }

  ipcMain.handle('hermes:user-device:state', () => {
    checkTargets()

    // Access left on: once per run, so removing the tools is not undone behind the user's back.
    if (!unpackChecked && Object.values(authority.agents).includes('on')) {
      void unpackTools()
    }

    return state()
  })

  ipcMain.handle('hermes:user-device:set-mode', (_event, rawAgent: unknown, mode: unknown, shown: unknown) => {
    const target = namedAgent(rawAgent)

    if (light && mode === 'on') {
      const id = target?.connectionId
      const endpoint = id && checkTargets().get(id)

      if (id && endpoint === null) {
        throw new Error(DEVICE_PORTAL_AGENT_CHANGED)
      }
      if (!endpoint || endpoint !== shown) {
        throw new Error(DEVICE_TARGET_CHANGED)
      }
      targets.set(id, endpoint)
    }

    if (isUserDeviceMode(mode) && target && mode !== authority.modeFor(target)) {
      save({ ...authority.agents, [userDeviceAgentKey(target)]: mode }, () => authority.setMode(target, mode))
      rememberLog(`[user-device] execution on this computer for one agent: ${mode}`)

      if (mode === 'on') {
        void unpackTools(true)
      }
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
    const agents = renamed && mode ? { ...others, [userDeviceAgentKey(renamed)]: mode } : others

    save(agents, () => authority.replaceAgents(agents, [key]))

    return state()
  })

  // The owner is the profile the backend named on the request, never the agent on screen (requestUserDeviceAgent).
  const owner = (rawAgent: unknown, params: unknown) => requestUserDeviceAgent(connectionOf(rawAgent), params)

  // Only starting something rechecks the saved gateways: a list that can't be read must not block a stop.
  const checkedOwner = (rawAgent: unknown, params: unknown) => {
    const live = checkTargets()
    const agent = owner(rawAgent, params)
    const id = light ? agent.connectionId : null
    const current = id && live.get(id)

    // Light: this request's socket may still be on the gateway its saved connection named before.
    if (id && (!current || current !== text((rawAgent as Record<string, unknown>).target))) {
      return { agent, refusal: { code: DEVICE_REFUSED, message: DEVICE_TARGET_CHANGED, ok: false } as const }
    }

    return { agent, refusal: null }
  }

  const authorize = (
    params: DeviceAuthorizeRequestParams,
    rawAgent: unknown,
    allowed: boolean,
    waited = false
  ): Promise<UserDeviceAuthorizeAnswer> | UserDeviceAuthorizeAnswer => {
    const { agent, refusal } = checkedOwner(rawAgent, params)

    if (refusal) {
      return refusal
    }

    // Light: an Allow that is kept is saved first, by `set-mode`, which checks the gateway it was shown for.
    const consented = allowed && !(light && savesUserDeviceAnswer({ boundToGateway: light }, agent))
    const mode = authority.modeFor(agent)

    const granting = mode === 'on' || (mode === 'unset' && consented)
    const git = granting ? tools?.packedGit() : null
    const packed = git && (git.settling || !currentFacts().shellExecutable) ? git : null

    // The app still has to unpack Git: here the agent waits, where a command's own timeout would run out. A try
    // that ended without it is not repeated for an agent, only when the user allows one or asks for it in Safety.
    if (packed) {
      return waited || (packed.gaveUp && !consented)
        ? { code: DEVICE_CANNOT_RUN, message: GIT_BASH_NEEDED, ok: false }
        : unpackTools(consented).then(() => authorize(params, rawAgent, allowed, true))
    }

    // The first agent allowed waits for its tools. If that fails, commands still run with what this computer has.
    if (granting && !waited && tools && (lacking === undefined || tools.packedToolkit(consented))) {
      return unpackTools(consented).then(() => authorize(params, rawAgent, allowed, true))
    }

    return authority.authorize(params, agent, consented)
  }

  ipcMain.handle('hermes:user-device:authorize', (_event, params, rawAgent: unknown, consented: unknown) =>
    authorize(params, rawAgent, consented === true)
  )
  ipcMain.handle('hermes:user-device:exec', (_event, params, rawAgent: unknown) => {
    const { agent, refusal } = checkedOwner(rawAgent, params)

    return refusal ?? authority.exec(params, agent)
  })
  ipcMain.handle('hermes:user-device:cancel', (_event, params, rawAgent: unknown) =>
    authority.cancel(params, owner(rawAgent, params))
  )
  ipcMain.handle('hermes:user-device:release', (_event, params, rawAgent: unknown) =>
    authority.release(params, owner(rawAgent, params))
  )

  // Light, pointed at another machine rather than removed: as in `checkTargets`, a no stays a no.
  const stillSaved = (id: string) => {
    try {
      return light && Boolean(deps.readConnections?.().some(row => row.id === id))
    } catch {
      return false
    }
  }

  const stopForgetting = onConnectionEvicted(id => forgetMachines([id], stillSaved))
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
        forgetMachines([...targets.keys()], () => true)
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
    unpackGit: async () => (await tools?.unpackBundled({ only: 'git' })) ?? false
  }
}

const machineOf = (agentKey: string) => (JSON.parse(agentKey) as [string])[0]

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
