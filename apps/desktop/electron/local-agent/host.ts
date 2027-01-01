/** The real machine behind LocalAgent, and the hooks main.ts calls. */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { app, BrowserWindow, ipcMain, type IpcMainInvokeEvent } from 'electron'

import {
  gatewayUnitDirs,
  holdBorrowedPayloadCopy,
  listCompletedAppImageBuilds,
  payloadCopiesRoot,
  payloadDirInUse,
  releasePayloadCopy,
  removeSupersededPayloadCopy
} from '../appimage-payload'
import { buildDesktopBackendEnv, profileBackendParentEnv } from '../backend-env'
import { createInstalledRuntimeGate, resolvePublishedLauncherInstall } from '../backend-resolution'
import { ensureBundledCliLinks } from '../bundle-launch-handoff'
import { provisionCliLinks, removeBundleCliLinks } from '../cli-provision'
import { type ConnectionRegistry, LOCAL_CONNECTION_ID } from '../connection-registry'
import { keepLeftRemote } from '../desktop-remote-route'
import { createGatewayService, gatewayServiceRunner } from '../gateway-service'
import { INSTALL_STAMP, localAgentSupported, setAddedLocalAgent } from '../install-stamp'
import { runGatewayEnsure } from '../local-gateway'
import {
  closeGatewayTicketBridges,
  holdGatewayTicketBridges,
  releaseGatewayTicketBridges
} from '../local-gateway-python'
import { type PayloadInfo, payloadPycacheEnv, runnableBundledPayload } from '../payload-backend'
import { sendToEveryWindow } from '../presence'
import { ownAppImage } from '../relaunch-target'
import { resolveSourceInstallationBackend } from '../source-backend'
import { checkPayloadStateCompat, formatStateCompatBlockSummary } from '../state-compat-guard'
import { readUpdatesFeedBaseFromConfig } from '../updater/feed-config'

import { DAMAGED, type LifecycleResult, LocalAgent } from './manager'
import { fetchAgentRelease, findAgentRelease, LocalAgentFailure, releaseOrigin } from './release'
import { announceAdded, currentRemote, leaveRemoved, type LocalAgentRouting, openAsPrimary } from './routing'
import { agentStoreRoot, linkedPayloads, readLeftRemote, readPayload, writeLeftRemote } from './store'
import type { LocalAgentAction, LocalAgentAutostart } from './types'

const ACTIONS: readonly LocalAgentAction[] = ['cancel', 'install', 'remove', 'repair', 'start', 'state']
const LIFECYCLE = 'hermes_cli.bundle_migration.local_agent'
const LIFECYCLE_TIMEOUT_MS = 300_000
const OUTCOMES = new Set(['busy', 'failed', 'in-use', 'ok'])
const NO_AUTOSTART: LocalAgentAutostart = { available: false, enabled: false }

export interface LocalAgentDeps {
  enabled: boolean
  hermesHome: string
  cwd: () => string
  log: (line: string) => void
  routing: Omit<LocalAgentRouting, 'keepRemote'>
}

interface Active {
  agent: LocalAgent
  held: boolean
  keepRemote: (id: string) => void
}

let active: Active | null = null

const backendFor = (payload: PayloadInfo, args: string[]) => ({
  command: payload.shim,
  args,
  env: { ...buildDesktopBackendEnv(), HERMES_RUNTIME_DIR: payload.toolsDir }
})

function parseLifecycle({ code, stdout, stderr }: { code: number; stdout: string; stderr: string }): LifecycleResult {
  try {
    const result = JSON.parse(stdout.trim().split('\n').pop() ?? '') as LifecycleResult

    if (OUTCOMES.has(result.status)) {
      return { status: result.status, detail: String(result.detail ?? '') }
    }
  } catch {
    // Reported below with what the helper printed.
  }

  return { status: 'broken', detail: stderr.trim().slice(-500) || `The helper exited with ${code}` }
}

async function otherBundle(root: string, skip: readonly string[]): Promise<null | string> {
  const builds = await listCompletedAppImageBuilds(root)
  const usable = builds.find(
    build =>
      !build.staged &&
      !skip.includes(build.dir) &&
      (!build.appImagePath || fs.existsSync(build.appImagePath)) &&
      readPayload(build.dir)
  )

  return usable?.dir ?? null
}

function handle(channel: string, run: (value: unknown) => Promise<unknown>): void {
  ipcMain.handle(channel, (event: IpcMainInvokeEvent, value: unknown) => {
    const owner = BrowserWindow.fromWebContents(event.sender)

    if (owner?.webContents !== event.sender || event.senderFrame !== event.sender.mainFrame) {
      throw new Error('Only app windows can manage Hermes on this computer')
    }

    return run(value)
  })
}

/** Reads what the user installed, before anything asks where this launch connects. */
export function registerLocalAgent(deps: LocalAgentDeps): void {
  const tag = INSTALL_STAMP?.tag

  if (!deps.enabled || !tag || !localAgentSupported()) {
    return
  }

  const { hermesHome, log } = deps
  const leftFile = path.join(app.getPath('userData'), 'local-agent-left-for.json')
  keepLeftRemote(readLeftRemote(leftFile))

  const keepRemote = (id: string) => {
    // This run moves on even when the next launch cannot be told.
    keepLeftRemote(id)
    writeLeftRemote(leftFile, id)
  }
  const routing = { ...deps.routing, keepRemote }
  const home = os.homedir()
  const root = agentStoreRoot(process.env, home, hermesHome)
  const binDir = path.join(home, '.local', 'bin')
  const unitDirs = gatewayUnitDirs(process.env, home)
  const origin = () =>
    releaseOrigin(readUpdatesFeedBaseFromConfig(path.join(hermesHome, 'config.yaml')), process.resourcesPath)
  const parentEnv = () => profileBackendParentEnv({ hermesHome, profile: 'default' })
  const gate = createInstalledRuntimeGate(process.env, log)
  const activeRoot = path.join(hermesHome, 'hermes-agent')
  let borrowed = ''

  const releaseBorrowed = () => {
    if (borrowed) {
      releasePayloadCopy(borrowed)
      borrowed = ''
    }
  }

  const hasSourceInstall = async () =>
    Boolean(
      (await gate.resolve(activeRoot, () =>
        resolveSourceInstallationBackend(activeRoot, [], { hermesHome, onProbeTimeout: 'accept', log })
      )) ?? (await resolvePublishedLauncherInstall(gate, [], { activeRoot, hermesHome, isWindows: false, log }))
    )

  const agent: LocalAgent = new LocalAgent({
    root,
    tag,
    appImage: ownAppImage(process.execPath, process.env),
    bytecodeCache: payloadPycacheEnv().PYTHONPYCACHEPREFIX,
    findRelease: async () => {
      const base = origin()

      return base ? findAgentRelease(base, tag, process.arch) : null
    },
    releaseFor: async next => {
      const base = origin()

      return base ? fetchAgentRelease(base, next, process.arch) : null
    },
    findExisting: async (skip = []) =>
      (await otherBundle(payloadCopiesRoot(process.env, home), skip)) ?? ((await hasSourceInstall()) ? '' : null),
    hasSourceInstall,
    holdBorrowed: dir => {
      if (borrowed !== dir) {
        releaseBorrowed()
        borrowed = dir
      }

      return holdBorrowedPayloadCopy(dir)
    },
    checkCompatible: async payload => {
      const result = await checkPayloadStateCompat(payload, { hermesHome })

      if (!result.ok) {
        throw new LocalAgentFailure(
          result.stopClass === 'incompatible_saved_state' ? 'incompatible' : 'failed',
          formatStateCompatBlockSummary(result)
        )
      }
    },
    lifecycle: async (payload, command) =>
      parseLifecycle(
        await runGatewayEnsure(
          backendFor(payload, ['--run-module', LIFECYCLE, command, '--store', root]),
          home,
          hermesHome,
          parentEnv(),
          { label: `local agent ${command}`, timeoutMs: LIFECYCLE_TIMEOUT_MS }
        ).catch(error => ({ code: 1, stdout: '', stderr: String(error) }))
      ),
    storeInUse: () => payloadDirInUse(root, unitDirs),
    discardUnused: key =>
      removeSupersededPayloadCopy(
        { plan: { appimage: '', source: '', root, key: '' }, binDir, log, serviceUnitDirs: unitDirs },
        key
      ),
    linkCli: payload => provisionCliLinks(payload.commands, binDir, log),
    unlinkCli: () => linkedPayloads(root, binDir).forEach(payload => removeBundleCliLinks(payload, binDir)),
    freeBytes: async dir => {
      const stats = await fs.promises.statfs(dir)

      return stats.bavail * stats.bsize
    },
    currentRemote: () => currentRemote(routing),
    apply: record => setAddedLocalAgent(record && { fallback: record.fallback, chosen: record.chosen }),
    added: () => announceAdded(routing),
    removed: fallback => leaveRemoved(routing, fallback),
    hold: held => {
      state.held = held

      if (held) {
        holdGatewayTicketBridges()
      } else {
        releaseGatewayTicketBridges()
      }
    },
    forget: () => {
      closeGatewayTicketBridges()
      releaseBorrowed()
    },
    start: () => openAsPrimary(routing, change => agent.withoutFallback(change)),
    changed: next => sendToEveryWindow(BrowserWindow.getAllWindows(), 'hermes:local-agent:changed', next),
    log
  })
  const state: Active = { agent, held: false, keepRemote }
  active = state

  const service = createGatewayService({
    log,
    run: gatewayServiceRunner({
      resolveBackend: async args => {
        const payload = await localAgentPayload()

        return payload ? backendFor(payload, args) : null
      },
      cwd: deps.cwd,
      home: hermesHome,
      parentEnv
    })
  })
  const autostart = async (enabled?: boolean): Promise<LocalAgentAutostart> => {
    if (!agent.ownsAgent) {
      return NO_AUTOSTART
    }

    const status = await (enabled === undefined ? service.get() : service.set(enabled))

    return { available: status.available && !status.managed, enabled: status.enabled }
  }

  handle('hermes:local-agent:act', async value => {
    const action = ACTIONS.find(name => name === value)

    if (!action) {
      throw new Error('Invalid local agent action')
    }

    return agent.act(action)
  })
  handle('hermes:local-agent:autostart', () => autostart())
  handle('hermes:local-agent:set-autostart', value => autostart(value === true))

  void app.whenReady().then(() => agent.catchUp())
}

/** The payload Light runs. Null only for a borrowed source install, or where Light cannot add one. */
async function localAgentPayload(): Promise<PayloadInfo | null> {
  if (!active) {
    return null
  }

  const payload = await active.agent.payload()

  if (active.held) {
    throw new Error('Hermes is being removed from this computer')
  }

  return payload
}

/** A start resolved before removal began must not go on. */
export function assertLocalAgentStartable(backend: { kind: string }): void {
  if (!active) {
    return
  }

  if (active.held) {
    throw new Error('Hermes is being removed from this computer')
  }

  if (backend.kind === 'bootstrap-needed') {
    active.agent.lostSourceInstall()
    throw new Error(DAMAGED)
  }
}

/** The payload a backend start runs. Light's own agent keeps its CLI links itself. */
export async function runnablePayload(
  suppressCli: boolean,
  log: (line: string) => void,
  hermesHome: string,
  progress?: Parameters<typeof runnableBundledPayload>[1]
): Promise<PayloadInfo | null> {
  if (active) {
    return localAgentPayload()
  }

  const payload = await runnableBundledPayload(log, progress)

  if (payload) {
    await ensureBundledCliLinks(payload, suppressCli, log, hermesHome)
  }

  return payload
}

export function localAgentPrimaryChosen(write: (onCommitted: () => void) => unknown): void {
  write(() => {
    active?.agent.forgetFallback()
    active?.keepRemote('')
  })
}

export function localAgentUsed(registry: ConnectionRegistry): ConnectionRegistry {
  if (registry.lastUsed === LOCAL_CONNECTION_ID) {
    active?.agent.chose('lastUsed')
  }

  return registry
}

export const localAgentDefaultChosen = () => active?.agent.chose('default')

export const prepareLocalAgentUpdate = async (version: string, onProgress: (percent: number) => void) => {
  try {
    await active?.agent.prepareUpdate(version, onProgress)
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error)
    throw new Error(`Hermes on this computer could not be updated, so the app was not updated either. ${reason}`)
  }
}
