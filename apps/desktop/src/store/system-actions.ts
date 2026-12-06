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
import { confirmInScope } from '@/store/confirm'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { notify, notifyError } from '@/store/notifications'
import type { ActionResponse } from '@/types/hermes'

const POLL_ATTEMPTS = 18
const POLL_INTERVAL_MS = 1200
const GATEWAY_RESTART_ACTION = 'gateway-restart'

// True while a gateway restart is in flight — drives the statusbar gateway
// indicator (glyph spinner) so the restart shows up where users already look,
// instead of a toast that vanishes or a generic "Agents running" counter.
export const $gatewayRestarting = atom(false)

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
// Resolves the gateway the last answered poll was sent to: an unscoped
// restart's polls follow the ambient profile (#71352), so after a profile
// switch they may have asked a different gateway than the restart did.
async function awaitAction(name: string, profile?: ProfileScope): Promise<AgentPluginGatewayOwner> {
  let answeredBy: AgentPluginGatewayOwner | null = null
  let lastPollError: unknown = null

  for (let attempt = 0; attempt < POLL_ATTEMPTS; attempt += 1) {
    await new Promise(resolve => window.setTimeout(resolve, POLL_INTERVAL_MS))

    // Read in the same tick getActionStatus reads the ambient scope for its route.
    const route = agentPluginRestartTarget(profile)
    let status: Awaited<ReturnType<typeof getActionStatus>>

    try {
      status = await getActionStatus(name, 200, profile)
    } catch (err) {
      // The backend accepted the restart POST a moment ago and is now
      // refusing — the expected shape of the restart window itself.
      lastPollError = err

      continue
    }

    answeredBy = route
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

      return answeredBy
    }
  }

  if (!answeredBy) {
    throw lastPollError ?? new Error(translateNow('commandCenter.gatewayRestartFailed'))
  }

  return answeredBy
}

// Another gateway's answer confirms nothing about the restarted one: clear the restarted gateway's pending
// plugin restarts only when the poll that settled the restart was sent to it.
function clearPluginRestartsIfConfirmed(
  restarted: AgentPluginGatewayOwner,
  answeredBy: AgentPluginGatewayOwner,
  shared: readonly string[] = []
): void {
  if (answeredBy.connection === restarted.connection && answeredBy.profile === restarted.profile) {
    clearAgentPluginRestartAfterGatewayRestart(restarted, shared)
  }
}

// The registry label of the machine a restart lands on: `profile`'s connection, else this window's.
function restartMachineLabel(profile?: ProfileScope): string {
  const connectionId =
    (profile && typeof profile === 'object' ? profile.connectionId : null) ?? $activeConnectionId.get()

  const label = $connectionsRegistry.get()?.connections.find(connection => connection.id === connectionId)?.label

  return label || translateNow('commandCenter.thisDevice')
}

// A restart the user picked from a menu or the palette drops every running turn on the machine, so
// it asks first even when the gateway serves one profile, naming the machine it lands on.
function confirmPlainGatewayRestart(profile?: ProfileScope): Promise<boolean> {
  return confirmInScope({
    title: translateNow('shell.gatewayMenu.restartTitle'),
    description: translateNow('shell.gatewayMenu.restartBody'),
    details: [{ label: translateNow('shell.gatewayMenu.gateway'), value: restartMachineLabel(profile) }],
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
// shared (and any plain ask was confirmed), `false` when they cancelled.
export async function confirmSharedGatewayRestart(
  profile?: ProfileScope,
  askAlways = false
): Promise<false | null | string[]> {
  const shared = await readSharedGatewayProfiles(profile)

  if (!shared) {
    return askAlways && !(await confirmPlainGatewayRestart(profile)) ? false : null
  }

  const ok = await confirmInScope({
    title: translateNow('commandCenter.sharedGatewayRestartTitle'),
    description: translateNow('commandCenter.sharedGatewayRestartDescription', shared.join(', ')),
    details: [{ label: translateNow('shell.gatewayMenu.gateway'), value: restartMachineLabel(profile) }],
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
// ambient scope serves callers without an owner (#71352). `confirm` is for a
// restart the user picked from a menu or the palette: it always asks first
// (one dialog, naming the machine and any agents sharing its gateway).
// `onSharedRestart` hears every profile a completed shared restart covered, so
// a caller holding per-profile "restart needed" state can clear all of them.
export async function runGatewayRestart(
  profile?: ProfileScope,
  {
    confirm: askAlways = false,
    onSharedRestart
  }: { confirm?: boolean; onSharedRestart?: (profiles: readonly string[]) => void } = {}
): Promise<boolean> {
  const shared = await confirmSharedGatewayRestart(profile, askAlways)

  if (shared === false) {
    return false
  }

  $gatewayRestarting.set(true)

  try {
    // Resolved as the restart is sent: the ambient profile can change while it is polled.
    const restarted = agentPluginRestartTarget(profile)
    const started: ActionResponse = await restartGateway(profile)
    const answeredBy = await awaitAction(started.name, profile)

    if (shared) {
      notify({ kind: 'success', message: translateNow('commandCenter.sharedGatewayRestarted', shared.length) })
      onSharedRestart?.(shared)
    }

    clearPluginRestartsIfConfirmed(restarted, answeredBy, shared ?? [])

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
  const restarted = agentPluginRestartTarget(profile)

  $gatewayRestarting.set(true)

  try {
    clearPluginRestartsIfConfirmed(restarted, await awaitAction(GATEWAY_RESTART_ACTION, profile))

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
