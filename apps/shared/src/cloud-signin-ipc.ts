/**
 * Desktop's refused Hermes Cloud sign-in, carried across Electron's IPC as a value, never as text.
 *
 * Main's handler RESOLVES with `cloudSignInIpcSentinel(...)` (a rejected invoke keeps only its
 * message), preload turns the sentinel back into a rejection whose value is the structured
 * `CloudSignInIpcRejection` (a plain object survives contextBridge; an Error's own fields do not),
 * and the renderer types it (`cloudSignInRefusalOf` in src/lib/browser-transport.ts). Only main sets
 * the sentinel, so text a remote machine sends (a JSON-RPC error, a REST body) can never become one.
 */

export const CLOUD_SIGNIN_IPC_KEY = '__hermesCloudSignIn__'

/** What a refused Nous login says: the machine's row and the portal's reason. */
export interface CloudSignInIpcFacts {
  connectionId: string
  detail: string
  reason: string
}

export type CloudSignInIpcSentinel = { [CLOUD_SIGNIN_IPC_KEY]: CloudSignInIpcFacts }

/** The rejection preload hands the renderer: the facts, plus a message for generic readers. */
export interface CloudSignInIpcRejection extends CloudSignInIpcSentinel {
  message: string
  name: 'CloudSignInRequired'
}

export function cloudSignInIpcSentinel(facts: CloudSignInIpcFacts): CloudSignInIpcSentinel {
  return { [CLOUD_SIGNIN_IPC_KEY]: { connectionId: facts.connectionId, detail: facts.detail, reason: facts.reason } }
}

/** The facts a sentinel or rejection carries; null for any other value (an object with more keys
 *  than ours, or the wrong field types, is real data). */
export function cloudSignInIpcFacts(value: unknown): CloudSignInIpcFacts | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return null
  }

  const facts = (value as Record<string, unknown>)[CLOUD_SIGNIN_IPC_KEY] as Partial<CloudSignInIpcFacts> | undefined

  if (
    !facts ||
    typeof facts.connectionId !== 'string' ||
    typeof facts.reason !== 'string' ||
    typeof facts.detail !== 'string'
  ) {
    return null
  }

  return { connectionId: facts.connectionId, detail: facts.detail, reason: facts.reason }
}

/** Preload's half: a resolved sentinel becomes the structured rejection; anything else passes. */
export function unwrapCloudSignInIpc<T>(value: T): T {
  const facts = Object.keys((value ?? {}) as object).length === 1 ? cloudSignInIpcFacts(value) : null

  if (facts) {
    const rejection: CloudSignInIpcRejection = {
      [CLOUD_SIGNIN_IPC_KEY]: facts,
      message: facts.detail,
      name: 'CloudSignInRequired'
    }

    throw rejection
  }

  return value
}
