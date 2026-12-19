import { announceMcpReload, reloadMcp } from '@/lib/mcp-reload'
import { confirm } from '@/store/confirm'
import { activeGateway } from '@/store/gateway'
import { notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $focusedRuntimeId, $sessionStates, knownOwnerForSession } from '@/store/session-states'

// One user operation owns confirmation and dispatch; reopening a menu cannot
// enqueue another reload while its confirmation or request is outstanding.
const pending = new Set<string>()

function captureTarget(storedSessionId: string, profile?: string) {
  const sessionId = $focusedRuntimeId.get()
  const focusedStoredId = $focusedStoredSessionId.get()
  const state = sessionId ? $sessionStates.get()[sessionId] : undefined
  const owner = knownOwnerForSession(sessionId)
  const gateway = activeGateway()

  if (
    !sessionId ||
    focusedStoredId !== storedSessionId ||
    !gateway ||
    !state ||
    state.storedSessionId !== storedSessionId ||
    state.busy !== false ||
    state.awaitingResponse !== false ||
    state.turnLive !== false ||
    state.needsInput !== false ||
    state.turnStartedAt !== null ||
    state.streamId !== null ||
    !owner ||
    typeof owner === 'string' ||
    !owner.connectionId ||
    (profile !== undefined && owner.profile !== profile)
  ) {
    return null
  }

  return {
    sessionId,
    storedSessionId,
    gateway,
    connectionId: owner.connectionId,
    profile: owner.profile,
    ambientProfile: $activeGatewayProfile.get()
  }
}

/** A normal owner UI action, not a config/auth/install side effect. */
export async function confirmStandaloneMcpReload(storedSessionId: string, profile?: string): Promise<void> {
  const target = captureTarget(storedSessionId, profile)

  if (!target) {
    notify({
      kind: 'warning',
      message: 'MCP reload not started: open this chat on its known owner and wait until it is idle.'
    })

    return
  }

  if (pending.has(target.sessionId)) {
    return
  }

  pending.add(target.sessionId)

  try {
    const confirmed = await confirm({
      title: 'Reload MCP tools for this chat?',
      confirmLabel: 'Reload once',
      description:
        'Reconnect the configured MCP servers on this chat’s owning profile and refresh its cached chats. This can affect other chats of that profile and invalidate prompt cache. No settings are saved and no authentication is started. This does not prove tool exposure has recovered.',
      details: [
        { label: 'Profile', value: target.profile },
        { label: 'Connection', value: target.connectionId },
        { label: 'Session', value: target.sessionId }
      ]
    })

    if (!confirmed) {
      return
    }

    // The modal captures one target. Navigation, rebind, owner change or a
    // newly queued/running turn invalidates it; never substitute current UI state.
    const current = captureTarget(storedSessionId, profile)

    if (
      !current ||
      current.sessionId !== target.sessionId ||
      current.gateway !== target.gateway ||
      current.connectionId !== target.connectionId ||
      current.profile !== target.profile ||
      current.ambientProfile !== target.ambientProfile
    ) {
      notify({
        kind: 'warning',
        message:
          'MCP reload not started: target changed or chat is no longer idle. Open a fresh confirmation; no automatic retry.'
      })

      return
    }

    const outcome = await reloadMcp(target.gateway, target.sessionId)

    if (outcome.status !== 'reloaded') {
      notify({
        kind: 'warning',
        message: 'MCP reload was not acknowledged by the owner. No automatic retry; tool exposure remains unverified.'
      })

      return
    }

    announceMcpReload(outcome)

    if (!outcome.deferred && outcome.unavailable.length === 0) {
      const sessionAcknowledged =
        (outcome.session === 'applied' || outcome.session === 'unchanged') && outcome.sessionServers !== null

      notify({
        kind: sessionAcknowledged ? 'info' : 'warning',
        message: !sessionAcknowledged
          ? 'Reload reply did not confirm this chat’s MCP selection. Tool exposure remains unverified.'
          : `MCP reload acknowledged for ${target.profile} / ${target.sessionId}. Reported servers: ${outcome.sessionServers?.join(', ') || '(none)'}. Verify tool schemas in this same chat; recovery is not established.`
      })
    }
  } catch (error) {
    notifyError(error, 'MCP reload failed; no automatic retry.')
  } finally {
    pending.delete(target.sessionId)
  }
}
