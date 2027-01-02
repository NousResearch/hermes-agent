/** The real machine behind LocalAgent, and the hooks main.ts calls. */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { app, BrowserWindow, ipcMain, type IpcMainInvokeEvent } from 'electron'

import { buildDesktopBackendEnv, profileBackendParentEnv } from '../backend-env'
import { createInstalledRuntimeGate, resolvePublishedLauncherInstall } from '../backend-resolution'
import { ensureBundledCliLinks } from '../bundle-launch-handoff'
import { type ConnectionRegistry, LOCAL_CONNECTION_ID } from '../connection-registry'
import { releaseTagVersion } from '../feature-flags'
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
import { agentPlatform } from './platform'
import { currentReleaseTag, fetchAgentRelease, findAgentRelease, LocalAgentFailure, releaseOrigin } from './release'
import { announceAdded, currentRemote, leaveRemoved, type LocalAgentRouting, openAsPrimary } from './routing'
import { agentStoreRoot } from './store'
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
  routing: LocalAgentRouting
}

interface Active {
  agent: LocalAgent
  held: boolean
  /** The release full Desktop is at, on this app's channel. */
  currentTag: () => Promise<null | string>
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

  const { hermesHome, log, routing } = deps
  const home = os.homedir()
  const root = agentStoreRoot(process.env, home, hermesHome, tag)
  const platform = agentPlatform({ root, home, hermesHome, env: process.env, log })
  const target = { platform: process.platform, arch: process.arch }
  const origin = () =>
    releaseOrigin(readUpdatesFeedBaseFromConfig(path.join(hermesHome, 'config.yaml')), process.resourcesPath)
  const parentEnv = () => profileBackendParentEnv({ hermesHome, profile: 'default' })
  const gate = createInstalledRuntimeGate(process.env, log)
  const activeRoot = path.join(hermesHome, 'hermes-agent')
  let borrowed = ''

  const releaseBorrowed = () => {
    if (borrowed) {
      platform.release(borrowed)
      borrowed = ''
    }
  }

  const hasSourceInstall = async () =>
    Boolean(
      (await gate.resolve(activeRoot, () =>
        resolveSourceInstallationBackend(activeRoot, [], { hermesHome, onProbeTimeout: 'accept', log })
      )) ?? (await resolvePublishedLauncherInstall(gate, [], { activeRoot, hermesHome, isWindows: process.platform === 'win32', log }))
    )

  const agent: LocalAgent = new LocalAgent({
    root,
    tag,
    appImage: ownAppImage(process.execPath, process.env),
    bytecodeCache: payloadPycacheEnv().PYTHONPYCACHEPREFIX,
    findRelease: async () => {
      const base = origin()

      return base ? findAgentRelease(base, tag, target) : null
    },
    releaseFor: async next => {
      const base = origin()

      return base ? fetchAgentRelease(base, next, target) : null
    },
    findExisting: async (skip = []) => (await platform.otherApp(skip)) ?? ((await hasSourceInstall()) ? '' : null),
    hasSourceInstall,
    holdBorrowed: dir => {
      if (borrowed !== dir) {
        releaseBorrowed()
        borrowed = dir
      }

      return platform.hold(dir)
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
    storeInUse: () => platform.inUse(root),
    discardUnused: platform.discardUnused,
    linkCli: platform.linkCli,
    unlinkCli: platform.unlinkCli,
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
  const state: Active = {
    agent,
    held: false,
    currentTag: async () => {
      const base = origin()

      return base ? currentReleaseTag(base, tag, target) : null
    }
  }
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

export function localAgentPrimaryChosen(
  { primary }: ConnectionRegistry,
  write: (onCommitted: () => void) => unknown
): void {
  write(() => active?.agent.primaryChosen(primary))
}

export function localAgentUsed(registry: ConnectionRegistry): ConnectionRegistry {
  if (registry.lastUsed === LOCAL_CONNECTION_ID) {
    active?.agent.chose('lastUsed')
  }

  return registry
}

export const localAgentDefaultChosen = () => active?.agent.chose('default')

/** Before the app updates: have the matching agent ready, or throw so that both stay as they are. */
export async function prepareLocalAgentUpdate(
  version: string | (() => Promise<null | string>),
  onProgress: (percent: number) => void
): Promise<void> {
  if (!active) {
    return
  }

  try {
    const next = typeof version === 'string' ? version : await version()

    if (next) {
      await active.agent.prepareUpdate(next, onProgress)
    }
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error)
    throw new Error(`Hermes on this computer could not be updated, so the app was not updated either. ${reason}`)
  }
}

/** The same for a Windows package, whose own version says nothing about the release: its download address does, or the
 *  channel's current release. */
export const prepareLocalAgentPackageUpdate = (url: string, onProgress: (percent: number) => void): Promise<void> =>
  prepareLocalAgentUpdate(async () => {
    if (!active?.agent.ownsAgent) {
      return null
    }

    const named = /\/releases\/tag\/(?:rc\.\d+-)?([^/]+)\//.exec(url)?.[1]

    return releaseTagVersion(named) ?? releaseTagVersion(await active.currentTag())
  }, onProgress)
