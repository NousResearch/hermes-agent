import fs from 'node:fs'
import path from 'node:path'

import type { BackendLiveness } from './backend-liveness-types'
import { isPidAliveWindows } from './backend-release-gate'
import { isHermesProcess } from './hermes-process'

export type { BackendLiveness }

export interface OwnedBackendProcessLike {
  exitCode?: number | null
  pid?: number
  signalCode?: string | null
}

export interface LocalBackendLivenessOptions {
  /** Max age of `gateway_state.json`'s `updated_at` before Windows PID liveness is treated as unverified. */
  heartbeatStaleMs?: number
  hermesHome: string
  isHermesProcess?: (pid: number) => boolean
  isPidAlive?: (pid: number) => boolean
  now?: () => number
  ownedProcess?: OwnedBackendProcessLike | null
  platform?: NodeJS.Platform
  profile?: string | null
  readFileSync?: (filePath: string, encoding: 'utf8') => string
}

// Mirrors `gateway/status.py`'s `_RUNTIME_STATUS_STALE_TTL_S = 120` (2x the 60s housekeeping tick).
export const LOCAL_GATEWAY_HEARTBEAT_STALE_MS = 120_000

const TERMINAL_GATEWAY_STATES = new Set(['stopped', 'startup_failed'])
const SAFE_PROFILE_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/

interface RawGatewayState {
  gateway_state?: unknown
  pid?: unknown
  served_profiles?: unknown
  updated_at?: unknown
}

function normalizeProfileName(profile: string | null | undefined): string {
  const trimmed = String(profile ?? '').trim()

  if (!trimmed || trimmed === 'default' || !SAFE_PROFILE_NAME_RE.test(trimmed)) {
    return 'default'
  }

  return trimmed
}

function readGatewayStateJson(
  filePath: string,
  readFile: (target: string, encoding: 'utf8') => string
): RawGatewayState | null {
  try {
    const raw = readFile(filePath, 'utf8').replace(/^\uFEFF/, '')
    const parsed = JSON.parse(raw)

    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as RawGatewayState) : null
  } catch {
    return null
  }
}

function parseUpdatedAtMs(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
    // Legacy gateways wrote epoch seconds; tolerate milliseconds too.
    return value > 1e12 ? value : value * 1000
  }

  if (typeof value === 'string' && value.trim()) {
    const parsed = Date.parse(value.trim())

    return Number.isFinite(parsed) ? parsed : null
  }

  return null
}

function recordServesProfile(record: RawGatewayState, profile: string): boolean {
  if (profile === 'default') {
    return true
  }

  if (!Array.isArray(record.served_profiles)) {
    return false
  }

  return record.served_profiles.some(entry => typeof entry === 'string' && entry.trim() === profile)
}

function evaluateGatewayStateRecord(
  record: RawGatewayState,
  deps: {
    heartbeatStaleMs: number
    isHermesProcess: (pid: number) => boolean
    isPidAlive: (pid: number) => boolean
    now: number
    platform: NodeJS.Platform
  }
): BackendLiveness {
  const gatewayState =
    typeof record.gateway_state === 'string' ? record.gateway_state.trim().toLowerCase() || null : null
  const pidNum = Number(record.pid)
  const validPid = Number.isInteger(pidNum) && pidNum > 0
  const updatedAtMs = parseUpdatedAtMs(record.updated_at)
  const heartbeatAgeMs = updatedAtMs !== null ? Math.max(0, deps.now - updatedAtMs) : null
  const heartbeatAgeSeconds = heartbeatAgeMs !== null ? Math.floor(heartbeatAgeMs / 1000) : null

  if (gatewayState && TERMINAL_GATEWAY_STATES.has(gatewayState)) {
    return {
      gatewayState,
      heartbeatAgeSeconds,
      ...(validPid ? { pid: pidNum } : {}),
      state: 'stopped'
    }
  }

  if (!validPid) {
    return { gatewayState, heartbeatAgeSeconds, state: 'unknown' }
  }

  if (!deps.isPidAlive(pidNum)) {
    return { gatewayState, heartbeatAgeSeconds, pid: pidNum, state: 'stopped' }
  }

  if (deps.platform !== 'win32') {
    return {
      gatewayState,
      heartbeatAgeSeconds,
      pid: pidNum,
      state: deps.isHermesProcess(pidNum) ? 'alive' : 'stopped'
    }
  }

  // On Windows, inspecting arbitrary process command lines requires spawning a
  // subprocess (PowerShell/WMIC) that stalls under CPU contention. Pair
  // `process.kill(pid, 0)` with a fresh `updated_at` heartbeat to guard against
  // OS PID recycling without spawning anything.
  const freshHeartbeat = heartbeatAgeMs !== null && heartbeatAgeMs <= deps.heartbeatStaleMs

  return {
    gatewayState,
    heartbeatAgeSeconds,
    pid: pidNum,
    state: freshHeartbeat ? 'alive' : 'unknown'
  }
}

export function probeLocalBackendLiveness({
  heartbeatStaleMs = LOCAL_GATEWAY_HEARTBEAT_STALE_MS,
  hermesHome,
  isHermesProcess: checkHermesProcess = isHermesProcess,
  isPidAlive = isPidAliveWindows,
  now = Date.now,
  ownedProcess = null,
  platform = process.platform,
  profile = 'default',
  readFileSync = (filePath, encoding) => fs.readFileSync(filePath, encoding)
}: LocalBackendLivenessOptions): BackendLiveness {
  if (
    ownedProcess &&
    ownedProcess.exitCode === null &&
    ownedProcess.signalCode === null &&
    typeof ownedProcess.pid === 'number' &&
    Number.isInteger(ownedProcess.pid) &&
    ownedProcess.pid > 0
  ) {
    return { pid: ownedProcess.pid, state: 'alive' }
  }

  const normalizedProfile = normalizeProfileName(profile)
  const evalDeps = {
    heartbeatStaleMs,
    isHermesProcess: checkHermesProcess,
    isPidAlive,
    now: now(),
    platform
  }

  const rootStatePath = path.join(hermesHome, 'gateway_state.json')

  if (normalizedProfile !== 'default') {
    const profileStatePath = path.join(hermesHome, 'profiles', normalizedProfile, 'gateway_state.json')
    const ownRecord = readGatewayStateJson(profileStatePath, readFileSync)
    const ownResult = ownRecord ? evaluateGatewayStateRecord(ownRecord, evalDeps) : null

    if (ownResult?.state === 'alive') {
      return ownResult
    }

    // A multiplexed host gateway serves named profiles from the root home and
    // records them in `served_profiles` rather than writing per-profile files.
    const rootRecord = readGatewayStateJson(rootStatePath, readFileSync)

    if (rootRecord && recordServesProfile(rootRecord, normalizedProfile)) {
      return evaluateGatewayStateRecord(rootRecord, evalDeps)
    }

    return ownResult ?? { state: 'unknown' }
  }

  const rootRecord = readGatewayStateJson(rootStatePath, readFileSync)

  return rootRecord ? evaluateGatewayStateRecord(rootRecord, evalDeps) : { state: 'unknown' }
}

export interface BackendLivenessIpcDeps {
  activeRoute: (
    senderId: number
  ) => { connectionId?: string | null; profile?: string | null; registryScoped?: boolean } | null | undefined
  hermesHome: string
  isValidProfile: (name: string) => boolean
  ownedProcessFor: (profile: string) => OwnedBackendProcessLike | null
  primaryProfile: () => string
  remoteTargetFor: (profile: string, registryScoped: boolean) => boolean
}

export function registerBackendLivenessIpc(
  ipc: {
    handle: (
      channel: string,
      listener: (event: { sender: { id: number } }, profile?: unknown) => Promise<BackendLiveness>
    ) => void
  },
  deps: BackendLivenessIpcDeps
): void {
  ipc.handle('hermes:backend:liveness', async (event, profile) => {
    const route = deps.activeRoute(event.sender.id)

    // Never attribute this machine's local gateway process to a remote registered source.
    if (route?.registryScoped && route.connectionId && route.connectionId !== 'local') {
      return { state: 'unknown' }
    }

    const requested =
      typeof profile === 'string' && profile.trim() ? profile.trim() : route?.profile || deps.primaryProfile()
    const key = deps.isValidProfile(requested) ? requested : 'default'

    if (deps.remoteTargetFor(key, Boolean(route?.registryScoped))) {
      return { state: 'unknown' }
    }

    return probeLocalBackendLiveness({
      hermesHome: deps.hermesHome,
      ownedProcess: deps.ownedProcessFor(key),
      profile: key
    })
  })
}
