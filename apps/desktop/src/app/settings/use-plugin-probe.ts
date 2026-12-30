import { useCallback, useEffect, useRef, useState } from 'react'

import type { ProbeResult } from './plugin-install-run'

const NO_PROBE: Promise<null> = Promise.resolve(null)

export type GatewayProbe = (repo: string, ref?: string) => Promise<ProbeResult>

/** Inspect a repository once per request. `settled()` lets Install wait on an inspection still running, and a
 *  newer start (or `cancel`) turns every older answer stale, so a late result never paints over newer intent.
 *  Native Desktop inspects in Electron; a renderer without that door (the browser-hosted app) asks the
 *  backend through `gatewayProbe`. With neither, inspection is `unavailable`. */
export function usePluginProbe(unavailableMessage: string, gatewayProbe?: GatewayProbe) {
  const [probe, setProbe] = useState<null | ProbeResult>(null)
  const token = useRef(0)
  const pending = useRef<Promise<null | ProbeResult>>(NO_PROBE)
  // The newest door, read when an inspection starts: a fresh closure each render must not restart one.
  const gateway = useRef(gatewayProbe)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    gateway.current = gatewayProbe
  }, [gatewayProbe])

  // Both inspection doors must read the same requested commit before showing its powers.
  const start = useCallback(
    (repo: string, ref?: string) => {
      const mine = ++token.current
      const probeFn = window.hermesDesktop?.probePluginRepo
      const viaGateway = gateway.current

      const nativeRun = probeFn?.(ref ? { identifier: repo, ref } : { identifier: repo })

      const run: Promise<ProbeResult> = nativeRun
        ? nativeRun.then(async native => {
            if (!native.ok) {
              if (!native.unavailable || !viaGateway) {
                return native
              }

              const host = await viaGateway(repo, ...(ref ? [ref] : []))

              // Desktop code runs here, so the gateway may not choose its commit: it must have read the
              // one that was asked for. An agent plugin runs on that gateway and goes on its word.
              return host.unavailable || (host.desktop && host.sha !== ref?.toLowerCase()) ? native : host
            }

            // Host authority, not the client binary, decides which powers exist. A manifest that declares
            // none has nothing for the host to decide, so that inspection stands on its own as it always
            // did; an unknown declaration asks. Older hosts (no disclosure) and hosts that cannot inspect
            // keep the native inspection and install pending, never with inferred grants.
            if (!native.agent || !viaGateway || native.declaredCapabilities?.length === 0) {
              return native
            }

            const host = await viaGateway(repo, ...(ref ? [ref] : []))

            if (!host.ok || !host.capabilities) {
              return native
            }

            // The host's disclosure, and the commit it read, over the native component detection.
            return { ...native, ...(host.sha ? { sha: host.sha } : {}), capabilities: host.capabilities }
          })
        : viaGateway
          ? viaGateway(repo, ...(ref ? [ref] : []))
          : Promise.resolve({
              ok: false,
              agent: false,
              desktop: false,
              warnings: [],
              unavailable: true,
              error: unavailableMessage
            })

      setProbe(null)
      pending.current = run.then(result => {
        if (mine !== token.current) {
          return null
        }

        setProbe(result)

        return result
      })
    },
    [unavailableMessage]
  )

  const cancel = useCallback(() => {
    token.current += 1
    pending.current = NO_PROBE
    setProbe(null)
  }, [])

  return { probe, start, cancel, settled: () => pending.current }
}
