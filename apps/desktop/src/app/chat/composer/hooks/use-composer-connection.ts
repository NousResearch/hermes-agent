import { useStore } from '@nanostores/react'

import {
  $backendTransitions,
  type BackendTransitionKind,
  changesBackend,
  transitionProfileKey
} from '@/store/backend-transition'
import { notify } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState } from '@/store/session'

import { shouldDisableComposerInput } from '../composer-utils'
import { enterLocked } from '../paused-reply'

/** A typed draft hides the placeholder. Explain a blocked Enter without clearing it. */
export function composerEnterGuard({ disabled, replyPaused, sessionLoading, notice, placeholder, loading, title, blockPendingPaste }: {
  disabled: boolean
  replyPaused: boolean
  sessionLoading: boolean
  notice?: null | string
  placeholder: string
  loading: string
  title: string
  blockPendingPaste: () => boolean
}) {
  return (hasLivePayload: boolean) => {
    const locked = enterLocked(disabled, replyPaused)

    if (!locked && !sessionLoading) {
      return blockPendingPaste()
    }

    if (hasLivePayload) {
      notify({ id: 'composer-send-blocked', title, message: notice ?? (locked ? placeholder : loading) })
    }

    return true
  }
}

/**
 * The composer's view of its connection. `gatewayDisabled` is the chat's own
 * verdict (no open gateway). `backendTransition` is the planned transition of
 * the composer's profile, if any (store/backend-transition.ts: a plugin
 * starting, stopping or restarting its backend). It decides what a message
 * does meanwhile, so that none starts on a backend about to go away:
 *
 * - starting / stopping: the profile moves to another backend. The message
 *   stays in the composer until the move is done (use-composer-submit) and the
 *   controls are off; nothing is sent or queued across the change.
 * - restarting: the same backend and its sessions come back. The composer
 *   stays usable with the connection down and the message waits in the chat's
 *   local queue (use-composer-submit, use-composer-queue).
 */
export function useComposerConnection(
  gatewayDisabled: boolean,
  profile: null | string | undefined,
  /** This chat's own machine cannot take a send (offline or still dialing).
   *  Send and its controls are held, but the draft stays editable. */
  connectionUnusable = false
) {
  const gatewayState = useStore($gatewayState)
  const activeProfile = useStore($activeGatewayProfile)
  const backendTransition = useStore($backendTransitions)[transitionProfileKey(profile || activeProfile)]?.kind ?? null

  return {
    backendTransition,
    disabled: (connectionUnusable || gatewayDisabled) && backendTransition !== 'restarting',
    // A dead or dialing machine must not blur the editor: the draft is the one
    // thing a retry cannot restore. Only an `open`-vs-disabled disagreement
    // (the connection atoms still converging) fails closed.
    inputDisabled: connectionUnusable ? false : shouldDisableComposerInput(gatewayDisabled, gatewayState),
    reconnecting: gatewayState !== 'open' || connectionUnusable
  }
}

/**
 * Send and the controls beside it are off while the gateway is away, while the
 * profile moves to another backend, and while a chat switch is still loading its
 * runtime (the attached model/session state is still the outgoing chat's). The
 * input stays usable in every case.
 */
export const controlsDisabled = (
  disabled: boolean,
  backendTransition: BackendTransitionKind | null,
  sessionLoading = false
) => disabled || sessionLoading || changesBackend(backendTransition)

export const shouldDeferCompletionWarmup = (backendTransition: unknown, sessionLoading: unknown): boolean =>
  Boolean(backendTransition || sessionLoading)

export const shouldEnableHistorySuggest = (autopredict: boolean, deferWarmup: boolean): boolean =>
  autopredict && !deferWarmup
