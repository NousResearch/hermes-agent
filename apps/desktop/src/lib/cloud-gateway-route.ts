import type { HermesApiRequest } from '@/global'

import { CloudRestError } from './cloud-machines-client'

type Api = <T>(request: HermesApiRequest) => Promise<T>

/** No local gateway answered (none running here, or a remote-only window). */
export const NO_GATEWAY_CODE = 'no_gateway'

/** A failure that carried an HTTP status came FROM a gateway; anything else never reached one. */
function answered(error: unknown): boolean {
  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''
  const status = (error as { status?: unknown } | null)?.status

  return typeof status === 'number' || /(?:^|\s)\d{3}:/.test(message)
}

/**
 * Native Desktop's Hermes Cloud transport: this computer's gateway, which holds the install's Nous
 * login, asked passively (Hermes Cloud never starts or installs a local runtime). There is no other
 * gateway to fall back to: one that does not answer is `no_gateway`, and one too old for the routes
 * says so itself (Desktop and its Hermes update separately).
 */
export function toLocalGateway(api: Api): Api {
  return async <T>(request: HermesApiRequest): Promise<T> => {
    try {
      return await api<T>({ ...request, connectionId: 'local', passive: true })
    } catch (error) {
      if (answered(error)) {
        throw error
      }

      const reason = error instanceof Error ? error.message : String(error ?? '')

      throw new CloudRestError(NO_GATEWAY_CODE, reason || 'No Hermes gateway answered.', 0)
    }
  }
}
