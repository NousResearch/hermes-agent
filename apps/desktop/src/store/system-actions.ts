import { atom } from 'nanostores'

import type { ProfileScope } from '@/api/client'
import { getActionStatus, getStatus, hermesApi, restartGateway } from '@/hermes'
import { translateNow } from '@/i18n'
import { sharedGatewayProfiles } from '@/lib/shared-gateway-restart'
import { isSignedOutStatus } from '@/lib/signed-out-status'
import {
  type AgentPluginGatewayOwner,
  agentPluginRestartTarget,
  clearAgentPluginRestartAfterGatewayRestart
} from '@/store/agent-plugin-restart'
import { confirm, type ConfirmRequest } from '@/store/confirm'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { notify, notifyError } from '@/store/notifications'
import type { ActionResponse } from '@/types/hermes'

import { connectionTargetKey } from '../../electron/connection-target'

const POLL_ATTEMPTS = 18
const POLL_INTERVAL_MS = 1200
const GATEWAY_RESTART_ACTION = 'gateway-restart'

// True while a gateway restart is in flight — drives the statusbar gateway
// indicator (glyph spinner) so the restart shows up where users already look,
// instead of a toast that vanishes or a generic "Agents running" counter.
export const $gatewayRestarting = atom(false)

// The one gateway a restart is about, captured before anything is read: its status read, its dialog,
// its POST and the polls that complete it must all reach this owner at this endpoint. A switch (or
// an edit pointing the connection id elsewhere) between two of those steps would split them across
// machines — a dialog naming one, a restart landing on another, a third's answer clearing the
// first's warning — so every step re-checks the capture and a moved target is never acted on.
interface RestartTarget {
  endpoint: null | string
  owner: AgentPluginGatewayOwner
  scope?: ProfileScope
}

function registryEndpoint(connectionId: string): null | string {
  const entry = $connectionsRegistry.get()?.connections.find(connection => connection.id === connectionId)

  return entry ? connectionTargetKey(entry) : null
}

function captureRestartTarget(scope?: ProfileScope): RestartTarget {
  const owner = agentPluginRestartTarget(scope)

  return { endpoint: registryEndpoint(owner.connection), owner, scope }
}

// Read in the same tick as the request it guards: the caller's scope resolves to the captured owner now.
function stillTargeted(target: RestartTarget): boolean {
  const now = agentPluginRestartTarget(target.scope)

  return (
    now.connection === target.owner.connection &&
    now.profile === target.owner.profile &&
    registryEndpoint(now.connection) === target.endpoint
  )
}

// Poll a backend action to completion (or a bounded window), throwing on a
// non-zero exit so the caller can surface the failure. In no-service installs
// the child becomes the foreground gateway and never exits, so "still running
// when the window closes" counts as success.
//
// `gateway-restart` is polled against the very backend the restart takes down:
// while the old process exits and the new one binds, requests refuse/fail and
// the in-memory action registry dies with the old process (a 404 or a fresh
// process's `running:false, exit_code:null` is a healthy mid-restart state,
// not a failure). Mid-window refusals are therefore tolerated (#123111) — but
// only an ANSWERED poll proves the replacement backend actually came back, so
// a window refused end to end is a failure, not a silent success: resolving it
// would erase the caller's "restart needed" banner while the gateway stays
// down.
//
// Only the target's own answers count: an unscoped restart's polls follow the
// ambient scope (#71352), so a poll is sent only while that scope still
// resolves to the restarted gateway. Resolves `false` when the target moved and
// never answered: nothing proves the restart, so the caller keeps its warning.
async function awaitAction(name: string, target: RestartTarget): Promise<boolean> {
  let answered = false
  let moved = false
  let lastPollError: unknown = null

  for (let attempt = 0; attempt < POLL_ATTEMPTS; attempt += 1) {
    await new Promise(resolve => window.setTimeout(resolve, POLL_INTERVAL_MS))

    if (!stillTargeted(target)) {
      moved = true

      continue
    }

    let status: Awaited<ReturnType<typeof getActionStatus>>

    try {
      status = await getActionStatus(name, 200, target.scope)
    } catch (err) {
      // The backend accepted the restart POST a moment ago and is now
      // refusing — the expected shape of the restart window itself.
      lastPollError = err

      continue
    }

    answered = true
    lastPollError = null

    if (!status.running && status.exit_code == null) {
      // A fresh process that never saw this action id answers exactly this
      // way; only a recorded non-zero exit is a failure (an entirely
      // unanswered window is handled after the loop).
      continue
    }

    if (!status.running) {
      if (status.exit_code != null && status.exit_code !== 0) {
        throw new Error(translateNow('commandCenter.gatewayRestartFailed'))
      }

      return true
    }
  }

  if (answered || moved) {
    return answered
  }

  // [custom patch, ported] The restart may have taken longer than the poll
  // window (a slow drain with in-flight turns), or every poll may have hit a
  // transitional ensure failure (service identity unverified while the systemd
  // unit is mid-restart). Before declaring failure, keep probing until the
  // replacement backend answers again: a successful answer proves the gateway
  // came back, so a slow-but-successful restart is not misreported as a
  // failure. Only an entirely unanswered window is a real failure.
  for (let attempt = 0; attempt < 25; attempt += 1) {
    await new Promise(resolve => window.setTimeout(resolve, POLL_INTERVAL_MS))
    if (!stillTargeted(target)) {
      return false
    }
    let status: Awaited<ReturnType<typeof getActionStatus>>
    try {
      status = await getActionStatus(name, 200, target.scope)
    } catch (err) {
      lastPollError = err

      continue
    }
    lastPollError = null
    if (!status.running && status.exit_code != null && status.exit_code !== 0) {
      throw new Error(translateNow('commandCenter.gatewayRestartFailed'))
    }
    return true
  }

  throw lastPollError ?? new Error(translateNow('commandCenter.gatewayRestartFailed'))
}

// The registry label of the machine a restart lands on, else this window's.
function restartMachineLabel(target: RestartTarget): string {
  const connectionId = target.owner.connection || $activeConnectionId.get()
  const label = $connectionsRegistry.get()?.connections.find(connection => connection.id === connectionId)?.label

  return label || translateNow('commandCenter.thisDevice')
}

// A yes counts only for the gateway the dialog named.
async function confirmRestartOf(target: RestartTarget, request: ConfirmRequest): Promise<boolean> {
  return (await confirm(request)) && stillTargeted(target)
}

// A restart the user picked from a menu or the palette drops every running turn on the machine, so
// it asks first even when the gateway serves one profile, naming the machine it lands on.
function confirmPlainGatewayRestart(target: RestartTarget): Promise<boolean> {
  return confirmRestartOf(target, {
    title: translateNow('shell.gatewayMenu.restartTitle'),
    description: translateNow('shell.gatewayMenu.restartBody'),
    details: [{ label: translateNow('shell.gatewayMenu.gateway'), value: restartMachineLabel(target) }],
    confirmLabel: translateNow('commandCenter.restartGateway'),
    cancelLabel: translateNow('common.cancel'),
    destructive: true
  })
}

// Under `gateway.multiplex_profiles` the profile in view has no gateway of its
// own: "Restart gateway" restarts the ONE shared multiplexer and every bot on
// this device blips. Ask first, naming them; standalone gateways (and older
// backends that do not report `gateway_shared_with`) keep the silent restart
// unless `askAlways` (a user-picked restart), which asks with the plain copy.
// Resolves the served list when the user confirmed, `null` when nothing is
// shared (and any plain ask was confirmed), `false` when they cancelled or the
// target moved since it was captured (the caller sends nothing then).
export async function confirmSharedGatewayRestart(
  profile?: ProfileScope,
  askAlways = false,
  target: RestartTarget = captureRestartTarget(profile)
): Promise<false | null | string[]> {
  const shared = await readSharedGatewayProfiles(profile)

  // That status describes the captured gateway only while it is still the one targeted.
  if (!stillTargeted(target)) {
    return false
  }

  if (!shared) {
    return askAlways && !(await confirmPlainGatewayRestart(target)) ? false : null
  }

  const ok = await confirmRestartOf(target, {
    title: translateNow('commandCenter.sharedGatewayRestartTitle'),
    description: translateNow('commandCenter.sharedGatewayRestartDescription', shared.join(', ')),
    details: [{ label: translateNow('shell.gatewayMenu.gateway'), value: restartMachineLabel(target) }],
    confirmLabel: translateNow('commandCenter.sharedGatewayRestartConfirm'),
    cancelLabel: translateNow('common.cancel'),
    destructive: true
  })

  return ok ? shared : false
}

async function readSharedGatewayProfiles(profile?: ProfileScope): Promise<null | string[]> {
  try {
    // The gateway being restarted is the one to ask about: `profile`'s, else the active one.
    let status = await getStatus(profile)

    // A Webapp tab whose access token expired since its last gated request reads the signed-out
    // body, which omits the served set. A gated read rotates the cookies; then ask again, so a
    // restart of the shared multiplexer still asks first.
    if (isSignedOutStatus(status)) {
      await hermesApi({ path: '/api/auth/me' })
      status = await getStatus(profile)
    }

    return sharedGatewayProfiles(status)
  } catch {
    // Status unavailable: fall back to the plain restart rather than blocking it.
    return null
  }
}

// Restart the messaging gateway, surfacing progress in the statusbar gateway
// indicator. Self-contained and never rejects, so every trigger — Cmd+K, the
// messaging save/toggle toasts — gets identical feedback from a plain
// `void runGatewayRestart()`, and a failure is the only thing that toasts.
// Resolves `true` when the restart child completed cleanly (callers that keep
// a "restart needed" banner clear it on that signal only). Pass `profile` to
// pin both the restart request and its status polls to one backend owner; the
// ambient scope serves callers without an owner (#71352). Either way the
// owner is captured once, up front, and every later step is bound to it
// (`RestartTarget`). `confirm` is for a restart the user picked from a menu or
// the palette: it always asks first (one dialog, naming the machine and any
// agents sharing its gateway). `onSharedRestart` hears every profile a
// completed shared restart covered, so a caller holding per-profile "restart
// needed" state can clear all of them.
export async function runGatewayRestart(
  profile?: ProfileScope,
  {
    confirm: askAlways = false,
    onSharedRestart
  }: { confirm?: boolean; onSharedRestart?: (profiles: readonly string[]) => void } = {}
): Promise<boolean> {
  const target = captureRestartTarget(profile)
  const shared = await confirmSharedGatewayRestart(profile, askAlways, target)

  if (shared === false || !stillTargeted(target)) {
    return false
  }

  $gatewayRestarting.set(true)

  try {
    const started: ActionResponse = await restartGateway(profile)

    if (!(await awaitAction(started.name, target))) {
      return false
    }

    if (shared) {
      notify({ kind: 'success', message: translateNow('commandCenter.sharedGatewayRestarted', shared.length) })
      onSharedRestart?.(shared)
    }

    clearAgentPluginRestartAfterGatewayRestart(target.owner, shared ?? [])

    return true
  } catch (err) {
    notifyError(err, translateNow('commandCenter.gatewayRestartFailed'))

    return false
  } finally {
    $gatewayRestarting.set(false)
    // The restart took down the process serving this client's own WebSocket
    // (and any action-registry state with it), so leaving recovery to the
    // passive close→backoff machinery lets a Windows close-frame-less drop sit
    // as a zombie until the 45s heartbeat deadline — or until the user
    // relaunches the app. Hand reconnection to the owner that knows how, as a
    // RESTART follow-through: the owner probes the socket first, so a restart
    // that never touched this client's backend doesn't tear a healthy
    // connection down (and one that did gets rebuilt without the manual
    // path's unconditional close). A not-yet-registered handler or a
    // still-down backend rejects and is swallowed (the boot loop keeps
    // retrying regardless).
    void reconnectGateway({ source: 'restart-followthrough' }).catch(() => undefined)
  }
}

// Watch a restart the BACKEND spawned (e.g. after Telegram QR onboarding writes
// credentials) instead of one this app requested. Same indicator, same bounded
// poll, same restart-window tolerance and reconnect follow-through.
export async function watchGatewayRestartOutcome(profile?: ProfileScope): Promise<boolean> {
  const target = captureRestartTarget(profile)

  $gatewayRestarting.set(true)

  try {
    if (!(await awaitAction(GATEWAY_RESTART_ACTION, target))) {
      return false
    }

    clearAgentPluginRestartAfterGatewayRestart(target.owner)

    return true
  } catch {
    return false
  } finally {
    $gatewayRestarting.set(false)
    // Same restart follow-through as the requested flow above: probe-first
    // recovery, never the manual path's unconditional teardown.
    void reconnectGateway({ source: 'restart-followthrough' }).catch(() => undefined)
  }
}
