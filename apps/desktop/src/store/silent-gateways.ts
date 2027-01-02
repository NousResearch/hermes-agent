import type { GatewayClientOptions } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'

import { freshGatewayAnswer } from '@/api/fresh-gateway-answer'
import type { HermesConnection } from '@/global'
import { resolveDesktopGatewayWsUrl } from '@/lib/gateway-ws-url'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { machineOrderKey } from '@/store/portal-agent-order'

/**
 * Machines whose gateway answers nobody right now, although this window's socket to it is still open.
 * The connection is kept and everything waiting on it goes on when the gateway does, so this is a
 * machine being slow, never one that is unreachable.
 */
export const $silentGateways = atom<ReadonlySet<string>>(new Set())

// Per socket, so one of a machine's sockets ending its check does not speak for another.
const silentSockets = new Map<object, string>()

// A null id is the window's own machine: its saved row, when it has one.
const silentKey = (connectionId: null | string | undefined) =>
  machineOrderKey(connectionId ?? $connectionsRegistry.get()?.primary)

export const useGatewaySilent = (connectionId: null | string): boolean =>
  useStore($silentGateways).has(silentKey(connectionId))

/** The options by which one of this window's sockets tells a stuck gateway from a dead connection. */
export function gatewayLiveness(
  connection: () => HermesConnection | null,
  machine: () => null | string | undefined
): Required<Pick<GatewayClientOptions, 'freshAnswer' | 'onSilence'>> {
  const socket = {}

  return {
    freshAnswer: (step, signal, dialedUrl) =>
      freshGatewayAnswer(step, signal, dialedUrl, () => {
        const dialed = connection()

        return dialed
          ? resolveDesktopGatewayWsUrl(window.hermesDesktop, dialed)
          : Promise.reject(new Error('Hermes gateway is not connected'))
      }),
    onSilence: silent => {
      if (silent) {
        silentSockets.set(socket, silentKey(machine()))
      } else if (!silentSockets.delete(socket)) {
        return
      }

      $silentGateways.set(new Set(silentSockets.values()))
    }
  }
}
