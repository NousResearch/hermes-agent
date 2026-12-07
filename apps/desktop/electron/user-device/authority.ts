// Electron main's authority over "Execution on this computer": the mode, the
// grants it minted ({grant → session, scope, expiry}) and the commands it is
// running. Every `device.*` request the renderer relays is judged here — the
// renderer can ask for a grant after the user consents, but only this module
// mints one and `exec` refuses any grant it did not mint for that chat.
import crypto from 'node:crypto'

import {
  DEVICE_CANNOT_RUN,
  DEVICE_NOT_THIS,
  DEVICE_REFUSED,
  type DeviceAuthorizeRequestParams,
  type DeviceAuthorizeResult,
  type DeviceCancelRequestParams,
  type DeviceCancelResult,
  type DeviceExecRequestParams,
  type DeviceExecResult,
  type DeviceGrantScope,
  type DeviceReleaseRequestParams,
  type DeviceReleaseResult,
  type UserDeviceAnswer,
  type UserDeviceAuthorizeAnswer,
  type UserDeviceMode
} from '../../../shared/src/user-device'

import type { DeviceExecSpec, RunningDeviceExec } from './executor'

/** How long a grant lives: a once-grant covers one tool call, a session grant one working day. */
export const GRANT_TTL_S: Record<DeviceGrantScope, number> = { once: 15 * 60, session: 12 * 60 * 60 }

const DEFAULT_TIMEOUT_S = 180
const MAX_TIMEOUT_S = 24 * 60 * 60

export const GIT_BASH_NEEDED =
  'Git for Windows is needed to run commands on this computer. Install it from https://git-scm.com/download/win, then restart Hermes.'

export const BASH_NEEDED = 'Bash is needed to run commands on this computer. Install it, then restart Hermes.'

/** A command in flight, with the chat whose grant started it: only that chat may cancel it. */
interface Running {
  exec: RunningDeviceExec
  sessionId: string
}

interface Grant {
  sessionId: string
  scope: DeviceGrantScope
  expiresAt: number
}

export interface UserDeviceAuthorityDeps {
  deviceId: string
  mode: UserDeviceMode
  /** The shell `exec` spawns; null when none is installed. */
  shell: () => null | string
  /** Everything of the spawn spec that is the host's, not the request's. */
  execHost: () => Pick<DeviceExecSpec, 'env' | 'isWindows' | 'spawnCwd'>
  run: (spec: DeviceExecSpec) => RunningDeviceExec
  now?: () => number
}

const refuse = (message: string) => ({ code: DEVICE_REFUSED, message, ok: false }) as const
const notThis = () => ({ code: DEVICE_NOT_THIS, message: 'This window is a different device.', ok: false }) as const

export class UserDeviceAuthority {
  private grants = new Map<string, Grant>()
  private running = new Map<string, Running>()
  private modeValue: UserDeviceMode
  private readonly now: () => number

  constructor(private readonly deps: UserDeviceAuthorityDeps) {
    this.modeValue = deps.mode
    this.now = deps.now ?? Date.now
  }

  get mode(): UserDeviceMode {
    return this.modeValue
  }

  /** A mode change revokes every grant; Off also stops what is running. */
  setMode(mode: UserDeviceMode) {
    if (mode === this.modeValue) {
      return
    }

    this.modeValue = mode
    this.grants.clear()

    if (mode === 'off') {
      this.cancelAll()
    }
  }

  cancelAll() {
    for (const { exec } of this.running.values()) {
      exec.cancel()
    }
  }

  private foreign(deviceId: string) {
    return deviceId !== this.deps.deviceId
  }

  /** Off: denied. Always: a session grant now. Ask: the renderer shows the consent card. */
  authorize(params: DeviceAuthorizeRequestParams): UserDeviceAuthorizeAnswer {
    if (this.foreign(params.device_id)) {
      return notThis()
    }

    if (this.modeValue === 'off') {
      return { ok: true, result: { denied: true, reason: 'off' } }
    }

    if (this.modeValue === 'always') {
      return { ok: true, result: this.mint(params.session_id, 'session') }
    }

    return { ok: true, result: { ask: true } }
  }

  /** The user allowed the consent card. Refused once the setting is Off. */
  grant(sessionId: string, scope: DeviceGrantScope): UserDeviceAnswer<DeviceAuthorizeResult> {
    if (this.modeValue === 'off') {
      return refuse('Execution on this computer is turned off.')
    }

    return { ok: true, result: this.mint(sessionId, scope) }
  }

  private mint(sessionId: string, scope: DeviceGrantScope): DeviceAuthorizeResult {
    const grant = crypto.randomBytes(24).toString('base64url')
    const ttl = GRANT_TTL_S[scope]

    this.grants.set(grant, { expiresAt: this.now() + ttl * 1000, scope, sessionId })

    return { expires_in_s: ttl, grant, scope }
  }

  /** Null when the grant lets `sessionId` run; else why not. */
  private grantProblem(grant: string, sessionId: string): null | string {
    const entry = this.grants.get(grant)

    if (!entry) {
      return 'Unknown grant: the user has not allowed this action.'
    }

    if (entry.expiresAt <= this.now()) {
      this.grants.delete(grant)

      return 'The grant has expired.'
    }

    return entry.sessionId === sessionId ? null : 'The grant belongs to another chat.'
  }

  async exec(params: DeviceExecRequestParams): Promise<UserDeviceAnswer<DeviceExecResult>> {
    if (this.foreign(params.device_id)) {
      return notThis()
    }

    if (this.modeValue === 'off') {
      return refuse('Execution on this computer is turned off.')
    }

    const problem = this.grantProblem(params.grant, params.session_id)

    if (problem) {
      return refuse(problem)
    }

    // The backend names each exec; a reused live id would orphan the first one from cancel and Off.
    if (this.running.has(params.exec_id)) {
      return refuse('A command with this exec id is already running.')
    }

    const shell = this.deps.shell()

    const host = this.deps.execHost()

    if (!shell) {
      return { code: DEVICE_CANNOT_RUN, message: host.isWindows ? GIT_BASH_NEEDED : BASH_NEEDED, ok: false }
    }

    const timeoutS = Math.min(Math.max(Number(params.timeout_s) || DEFAULT_TIMEOUT_S, 1), MAX_TIMEOUT_S)

    const running = this.deps.run({
      ...host,
      command: params.command,
      cwd: params.cwd,
      login: params.login === true,
      shell,
      stdin: params.stdin,
      timeoutMs: timeoutS * 1000
    })

    this.running.set(params.exec_id, { exec: running, sessionId: params.session_id })

    try {
      return { ok: true, result: await running.done }
    } finally {
      this.running.delete(params.exec_id)
    }
  }

  cancel(params: DeviceCancelRequestParams): UserDeviceAnswer<DeviceCancelResult> {
    if (this.foreign(params.device_id)) {
      return notThis()
    }

    const entry = this.running.get(params.exec_id)
    const owned = entry?.sessionId === params.session_id

    if (owned) {
      entry.exec.cancel()
    }

    return { ok: true, result: { cancelled: owned } }
  }

  release(params: DeviceReleaseRequestParams): UserDeviceAnswer<DeviceReleaseResult> {
    if (this.foreign(params.device_id)) {
      return notThis()
    }

    const entry = this.grants.get(params.grant)
    const released = Boolean(entry && entry.sessionId === params.session_id)

    if (released) {
      this.grants.delete(params.grant)
    }

    return { ok: true, result: { released } }
  }
}
