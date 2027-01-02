import { useStore } from '@nanostores/react'
import { useCallback, useMemo } from 'react'

import { $historySignIn, type HistorySignIn } from '@/app/session/hooks/use-session-actions/transcript-reauth'
import { useDelayedLoading } from '@/components/assistant-ui/thread/use-delayed-loading'
import { useI18n } from '@/i18n'
import { $backendTransitions, transitionProfileKey } from '@/store/backend-transition'
import { $hermesStarting } from '@/store/boot'
import { signedOutTitle } from '@/store/connection-names'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { ensureGatewayForAgent } from '@/store/gateway'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { $stoppedGateways, startStoppedGateway } from '@/store/gateway-stopped'
import { $signedOutMachines } from '@/store/machine-sign-in'
import { useMachineState } from '@/store/machine-status'
import { $activeGatewayProfile } from '@/store/profile'
import { $resumeExhaustedSessionId } from '@/store/session'
import { useGatewaySilent } from '@/store/silent-gateways'

export type ChatSignIn = Omit<HistorySignIn, 'storedSessionId'>

export interface ChatConnectionStatus {
  /** The machine is offline/unreachable (not merely reconnecting or restarting). */
  connectionLost: boolean
  /** Saved name of this chat's machine, null when the row has none. */
  connectionName: null | string
  /** This chat's machine cannot take a send (offline, dialing, or a dead resume). */
  connectionUnusable: boolean
  /** The visible composer strip, after a quiet window for normal switches. */
  banner: null | string
  /** The strip is a calm "reconnecting this chat" (the machine answers and a
   *  re-attach is under way), not a failure. */
  reconnecting?: boolean
  /** The machine is only slow: its gateway answers nobody, the connection is kept and goes on by itself. */
  gatewaySilent?: boolean
  /** Immediate reason for read-only history and blocked Enter feedback. */
  notice: null | string
  /** The bounded retry gave up with nothing painted: the full-pane wall owns it. */
  blocksFullPane: boolean
  /** A resume the bounded retry gave up on; a painted chat reports it inline. */
  resumeExhausted: boolean
  /** The chat's machine refused this app's sign-in: the one action that ends it. */
  historySignIn?: ChatSignIn
  /** The machine's gateway was stopped there: start it, then reconnect. */
  startGateway?: () => void
  /** Reconnect this chat's machine and re-arm its parked resume, one click. */
  retry: () => void
}

function isResumeExhausted(isPrimary: boolean, resumeId: null | string, exhaustedSessionId: null | string): boolean {
  return isPrimary && Boolean(resumeId) && exhaustedSessionId === resumeId
}

interface ChatResumeStateInput {
  activeConnectionId: string | null
  connectionId: string | null
  exhaustedSessionId: string | null
  hasPaintedTranscript: boolean
  isPrimary: boolean
  pendingHistorySignIn: HistorySignIn | null
  resumeError?: string
  resumeId: string | null
}

/** A terminal history refusal belongs to this selected chat, independently of
 *  the ordinary resume retry budget and its remembered-navigation policy. */
function chatResumeState({
  activeConnectionId,
  connectionId,
  exhaustedSessionId,
  hasPaintedTranscript,
  isPrimary,
  pendingHistorySignIn,
  resumeError,
  resumeId
}: ChatResumeStateInput) {
  const historySignIn =
    isPrimary &&
    pendingHistorySignIn?.storedSessionId === resumeId &&
    (!pendingHistorySignIn.connectionId || pendingHistorySignIn.connectionId === (connectionId ?? activeConnectionId))
      ? pendingHistorySignIn
      : undefined
  const resumeExhausted = isResumeExhausted(isPrimary, resumeId, exhaustedSessionId)

  return {
    blocksFullPane: Boolean(resumeExhausted || historySignIn) && !hasPaintedTranscript,
    historySignIn,
    resumeExhausted,
    resumeFailed: Boolean(resumeError || resumeExhausted || historySignIn)
  }
}

/** The sign-in for a chat whose machine is down because it refused this app, not because it is unreachable. */
function machineSignIn(
  signedOut: Readonly<Record<string, () => void>>,
  connectionId: null | string,
  connectionLost: boolean
): ChatSignIn | undefined {
  const signIn = connectionLost && connectionId ? signedOut[connectionId] : undefined

  return signIn && connectionId ? { connectionId, pending: false, signIn } : undefined
}

function isRestarting(transition: string | undefined): boolean {
  return transition === 'restarting'
}

function machineLost(state: string, restarting: boolean): boolean {
  return !restarting && (state === 'closed' || state === 'error')
}

function machineUnusable(state: string, restarting: boolean, resumeFailed: boolean): boolean {
  return !restarting && (state === 'closed' || state === 'error' || state === 'connecting' || resumeFailed)
}

function isWindowMachine(
  connectionId: null | string,
  activeConnectionId: null | string,
  primary: null | string
): boolean {
  return !connectionId || connectionId === 'local' || connectionId === (activeConnectionId ?? primary)
}

function connectionNotice({
  connectionLost,
  connectionName,
  gatewayStopped,
  hasPaintedTranscript,
  historySignIn,
  restarting,
  resumeError,
  resumeExhausted,
  t
}: {
  gatewayStopped: boolean
  connectionName: null | string
  connectionLost: boolean
  hasPaintedTranscript: boolean
  historySignIn: ChatSignIn | undefined
  restarting: boolean
  resumeError: string | undefined
  resumeExhausted: boolean
  t: ReturnType<typeof useI18n>['t']
}): null | string {
  if (historySignIn) {
    return signedOutTitle(historySignIn.connectionId)
  }

  if (restarting) {
    return null
  }

  if (gatewayStopped) {
    return t.boot.errors.gatewayStopped(connectionName ?? '')
  }

  if (connectionLost) {
    return t.desktop.machineUnreachable(connectionName ?? '')
  }

  return (resumeError || resumeExhausted) && hasPaintedTranscript ? t.desktop.sessionReconnectFailed : null
}

/** The calm line for a machine whose connection is open while its gateway answers nobody. */
function silenceNotice(
  silent: boolean,
  state: string,
  failure: null | string,
  t: ReturnType<typeof useI18n>['t']
): null | string {
  return silent && state === 'open' && !failure ? t.notifications.errors.gatewayNoReply : null
}

/** Retry for one chat: re-arm its resume, and redial only a machine that is
 *  not open (or when there is no resume to re-arm). An open machine is healthy
 *  transport; tearing its socket down would stall every other chat on it for
 *  one stuck resume. A secondary/remote machine is re-dialed on its own, never
 *  through the window's primary socket. */
function retryChat({
  connectionId,
  isWindow,
  onRetryResume,
  profile,
  resumeId,
  state
}: {
  connectionId: null | string
  isWindow: boolean
  onRetryResume: (sessionId: string) => void
  profile: string
  resumeId: null | string
  state: string
}): void {
  if (resumeId) {
    onRetryResume(resumeId)
  }

  if (state === 'open' && resumeId) {
    return
  }

  if (isWindow) {
    void reconnectGateway().catch(() => undefined)

    return
  }

  void ensureGatewayForAgent(connectionId, profile, { wake: true }).catch(() => undefined)
}

/** The composer's own pull of the machine flag: a helper, so ChatBar's branch
 *  budget stays flat. */
export function composerConnectionUnusable(connection: ChatConnectionStatus | undefined): boolean {
  return connection?.connectionUnusable ?? false
}

/** The machine a lost chat waits for, when its gateway was stopped there. */
function useStoppedMachine(connectionId: null | string, connectionLost: boolean): null | string {
  const activeConnectionId = useStore($activeConnectionId)
  const registry = useStore($connectionsRegistry)
  const machineId = connectionId ?? activeConnectionId ?? registry?.primary ?? ''

  return useStore($stoppedGateways).includes(machineId) && connectionLost ? machineId : null
}

/**
 * This chat surface's OWN machine, not the window's ambient gateway: a tile
 * owned by a dead secondary must disable its Send and say so even while the
 * primary gateway is open. A null id is the window's own machine, keyed on its
 * live gateway exactly as the sidebar dot reads it.
 *
 * A planned backend restart (`restarting`) is not an unreachable machine: its
 * sends queue in the chat until the same backend returns, so the notice and
 * read-only transcript stand down for its duration.
 *
 * `notice` reports a machine that cannot answer now, or a painted session
 * whose resume failed. The transcript stays visible under both — the composer
 * strip carries the error instead of a full-pane wall.
 */
export function useChatConnectionStatus({
  connectionId,
  hasPaintedTranscript,
  isPrimary,
  onRetryResume,
  ownerConnectionId,
  ownerRoute,
  profile,
  resumeError,
  resumePending = false,
  resumeId
}: {
  connectionId: null | string | undefined
  hasPaintedTranscript: boolean
  isPrimary: boolean
  onRetryResume: (sessionId: string) => void
  ownerConnectionId: null | string | undefined
  ownerRoute?: null | { profile?: null | string }
  resumeError: string | undefined
  resumeId: null | string
  resumePending?: boolean
  profile: null | string | undefined
}): ChatConnectionStatus {
  const { t } = useI18n()
  const resolvedConnectionId = connectionId ?? ownerConnectionId ?? null
  const resolvedProfile = profile ?? ownerRoute?.profile
  const state = useMachineState(resolvedConnectionId)
  const connections = useStore($connectionsRegistry)
  const activeConnectionId = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayProfile)
  const transition = useStore($backendTransitions)[transitionProfileKey(resolvedProfile || activeProfile)]?.kind
  const starting = useStore($hermesStarting)
  const restarting = isRestarting(transition)
  const exhaustedSessionId = useStore($resumeExhaustedSessionId)
  const pendingHistorySignIn = useStore($historySignIn)
  const signedOutMachines = useStore($signedOutMachines)
  const effectiveProfile = String(resolvedProfile || activeProfile).trim() || 'default'
  // The bounded auto-retry in use-route-resume gave up on this routed session
  // (gateway RPC + REST fallback failed through every attempt). Gated on the
  // route matching so a stale latch from another session can't blank this one.
  const { blocksFullPane, historySignIn, resumeExhausted, resumeFailed } = chatResumeState({
    activeConnectionId,
    connectionId: resolvedConnectionId,
    exhaustedSessionId,
    hasPaintedTranscript,
    isPrimary,
    pendingHistorySignIn,
    resumeError,
    resumeId
  })
  // An open socket does not mean a displayed transcript has a live send target.
  const pending = resumePending || (hasPaintedTranscript && state === 'connecting')
  const connectionName =
    connections?.connections.find(row => row.id === (resolvedConnectionId ?? connections.primary))?.label.trim() || null
  const connectionLost = machineLost(state, restarting)
  const stoppedMachine = useStoppedMachine(resolvedConnectionId, connectionLost)
  const gatewayStopped = stoppedMachine !== null
  const signIn = historySignIn ?? machineSignIn(signedOutMachines, resolvedConnectionId, connectionLost)
  // Connecting (and a dead resume) cannot take a send either; the composer
  // still keeps its draft editable. A restart queues instead.
  const connectionUnusable = machineUnusable(state, restarting, resumeFailed || pending)
  const failure = connectionNotice({
    connectionLost,
    connectionName,
    gatewayStopped,
    hasPaintedTranscript,
    historySignIn: signIn,
    restarting,
    resumeError,
    resumeExhausted,
    t
  })
  // A launch still starting Hermes is waiting for all of it, which the composer says.
  const waiting = pending && ![starting, restarting, resumeFailed, connectionLost].includes(true)
  // Pending on a reachable machine is progress, not an error: say what is
  // happening in calm words. Failures keep their own specific copy.
  const notice = waiting ? t.desktop.chatReconnecting : failure
  const slow = useDelayedLoading(waiting && JSON.stringify([resolvedConnectionId, effectiveProfile, resumeId]), 2_000)
  const silence = silenceNotice(useGatewaySilent(resolvedConnectionId ?? activeConnectionId), state, failure, t)
  const gatewaySilent = silence !== null
  const banner = silence ?? (slow ? notice : failure)
  const retry = useCallback(
    () =>
      retryChat({
        connectionId: resolvedConnectionId,
        isWindow: isWindowMachine(resolvedConnectionId, activeConnectionId, connections?.primary ?? null),
        onRetryResume,
        profile: effectiveProfile,
        resumeId,
        state
      }),
    [activeConnectionId, connections?.primary, effectiveProfile, onRetryResume, resumeId, resolvedConnectionId, state]
  )

  const startGateway = useCallback(
    () => void startStoppedGateway(stoppedMachine, retry).catch(() => undefined),
    [stoppedMachine, retry]
  )

  const reconnecting = (waiting || gatewaySilent) && Boolean(banner)

  // ChatViewContent re-renders for its own atoms; a fresh status object here
  // would defeat ChatBar's memo boundary on every one of those passes.
  return useMemo<ChatConnectionStatus>(
    () => ({
      banner,
      blocksFullPane,
      connectionLost,
      connectionName,
      connectionUnusable,
      gatewaySilent,
      historySignIn: signIn,
      notice,
      reconnecting,
      resumeExhausted,
      retry,
      startGateway: gatewayStopped ? startGateway : undefined
    }),
    [
      banner,
      blocksFullPane,
      connectionLost,
      connectionName,
      connectionUnusable,
      gatewaySilent,
      signIn,
      notice,
      reconnecting,
      resumeExhausted,
      retry,
      gatewayStopped,
      startGateway
    ]
  )
}
