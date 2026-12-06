import type { HermesApiRequest } from '@/global'

import { CloudRestError } from './cloud-machines-client'

type Api = <T>(request: HermesApiRequest) => Promise<T>

/** No gateway answered at all (neither this computer's nor the window's active connection). */
export const NO_GATEWAY_CODE = 'no_gateway'

const PREFERENCE_MS = 60_000

/** A failure that carried an HTTP status came FROM a gateway; anything else never reached one. */
function answered(error: unknown): boolean {
  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''
  const status = (error as { status?: unknown } | null)?.status

  return typeof status === 'number' || /(?:^|\s)\d{3}:/.test(message)
}

/**
 * Native Desktop's Hermes Cloud transport: the local gateway when it answers (it holds the
 * install's Nous login), else the window's active connection's gateway (a Remote-only window), and a
 * `no_gateway` refusal when neither answers. The gateway that answered last is tried first next time.
 * The local gateway is only ever asked passively: Hermes Cloud never starts or installs a local runtime.
 */
export function routeToAnsweringGateway(api: Api, active: () => null | string, now = Date.now): Api {
  let preferred: null | string = null
  // When the current fallback was CHOSEN, not last used: polls through it must not keep it alive.
  let preferredAt = 0

  const prefer = (connectionId: string) => {
    if (preferred !== connectionId) {
      preferred = connectionId
      preferredAt = now()
    }
  }

  return async <T>(request: HermesApiRequest): Promise<T> => {
    const primary = active()

    // A fallback is only remembered for a minute after it was chosen, so the next read after that
    // asks the local gateway first again and one that came up wins.
    if (preferred !== 'local' && now() - preferredAt > PREFERENCE_MS) {
      preferred = null
    }

    const candidates = [...new Set([preferred, 'local', primary].filter((id): id is string => Boolean(id)))]
    let last: unknown = null

    for (const connectionId of candidates) {
      try {
        const result = await api<T>({
          ...request,
          connectionId,
          ...(connectionId === 'local' ? { passive: true } : {})
        })
        prefer(connectionId)

        return result
      } catch (error) {
        if (answered(error)) {
          prefer(connectionId)

          throw error
        }

        last = error
      }
    }

    const reason = last instanceof Error ? last.message : String(last ?? '')

    throw new CloudRestError(NO_GATEWAY_CODE, reason || 'No Hermes gateway answered.', 0)
  }
}
