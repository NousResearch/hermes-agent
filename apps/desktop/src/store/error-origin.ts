import { gatewayFailureKind, isGatewayReauthRequired } from '@hermes/shared'

import { isProviderSetupErrorMessage } from '@/lib/provider-setup-errors'

import { $onlyAgent, type AskOwner } from './ask-hermes'

/** Where an error came up: the agent it belongs to, and the page on screen (a router path). */
export interface ErrorOrigin {
  owner: AskOwner
  path: string
}

interface ErrorFacts {
  action?: unknown
  /** False: a new chat would meet the same failure, or there is nothing to fix. */
  askHermes?: false
  detail?: string
  kind: string
  message: string
  /** The agent the error names itself. Without one it is only known when there is just one agent. */
  owner?: AskOwner
  secondaryAction?: unknown
}

// The API's own answer starts with its status, in both shells ("402: {...}").
const ACCOUNT_STATUS_RE = /^(?:Error invoking remote method '[^']+': (?:\w*Error: )?)?40[12]: /

/** Whether `error` was refused for a sign-in or a payment, by its type or status and never by its wording: a
 *  new chat meets the same refusal. */
export function needsAccount(error: unknown): boolean {
  const { message, status } = (error && typeof error === 'object' ? error : {}) as {
    message?: unknown
    status?: unknown
  }

  return (
    isGatewayReauthRequired(error) ||
    status === 401 ||
    status === 402 ||
    (typeof message === 'string' && ACCOUNT_STATUS_RE.test(message))
  )
}

/**
 * The origin of an error Hermes can be asked about, or undefined: not an error, it has a button of its own, the
 * failure is the connection or the missing model a new chat needs, or its agent is not certain. The agent on
 * screen is no answer: a page can be changing another one.
 */
export function errorOrigin(facts: ErrorFacts): ErrorOrigin | undefined {
  const owner = facts.owner ?? $onlyAgent.get()

  if (facts.kind !== 'error' || facts.action || facts.secondaryAction || facts.askHermes === false || !owner) {
    return undefined
  }

  const unreachable = [facts.message, facts.detail].some(
    text => text && (gatewayFailureKind(text) || isProviderSetupErrorMessage(text))
  )

  return unreachable ? undefined : { owner, path: window.location.hash.replace(/^#/, '') || '/' }
}
