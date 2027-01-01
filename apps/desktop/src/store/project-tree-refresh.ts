import { atom } from 'nanostores'

import type { HermesGateway } from '@/hermes'
import { activeGateway } from '@/store/gateway'
import { $sidebarShowAllSessions } from '@/store/layout'

// Expanded previews need the complete existing tree window before the renderer
// finds its two recency groups. Keep the normal three-row payload unchanged on
// legacy gateways; S4-capable gateways page 25 chats at a time per project.
export const projectTreePreviewLimit = () => ($sidebarShowAllSessions.get() ? 2000 : 3)
// The all-profiles fan-out reads one database per profile, so it is allowed the
// same headroom as the cross-profile session list rather than the interactive
// default.
export const PROJECT_TREE_REQUEST_TIMEOUT_MS = 60_000

export const $projectTreeLoading = atom(false)

// A change during a read needs a fresh result, even if an otherwise open
// connection dropped the request. Don't retry a slow read without new demand.
const REFRESH_GRACE_MS = 2000
const MAX_PASSES = 3

interface ProjectTreeRefresh {
  current: () => boolean
  invalidate?: () => void
  promise: Promise<boolean>
}

let active: ProjectTreeRefresh | null = null

// A socket replacement can already be reading the same agent's tree.
// Open Folder needs that result without invalidating the replacement.
function currentProjectTreeRead() {
  return active?.current() ? active.promise : undefined
}

export interface OverviewPass {
  latest: () => boolean
  canPublish: () => boolean
  dispatched: () => void
  replacement: boolean
}

export function coalesceProjectTreeRefresh(
  current: () => boolean,
  refresh: (pass: OverviewPass) => Promise<boolean | 'retry'>
): Promise<boolean> {
  if (!current()) {
    return Promise.resolve(false)
  }

  if (active?.current()) {
    active.invalidate?.()

    return active.promise
  }

  // Install the owner before dispatch so same-turn callers share the first read.
  const flight: ProjectTreeRefresh = {
    current,
    promise: Promise.resolve().then(run)
  }

  active = flight
  $projectTreeLoading.set(true)

  return flight.promise

  async function run() {
    const ownsView = () => active === flight && current()
    let outstanding: Promise<unknown> | undefined
    let followUp = false

    try {
      for (let pass = 1; pass <= MAX_PASSES && ownsView(); pass++) {
        const last = pass === MAX_PASSES
        flight.invalidate = undefined
        const retry = Promise.withResolvers<'retry'>()
        let invalidated = false
        let running = true
        let timer: ReturnType<typeof setTimeout> | undefined

        // Changes while the gateway is still announcing its capabilities
        // are covered by the upcoming request. Start the clock at dispatch.
        const dispatched = () => {
          const start = performance.now()
          flight.invalidate = () => {
            invalidated = true
            flight.invalidate = undefined
            if (last) {
              return
            }

            // One spare read can pass a stall. Once the abandoned read
            // settles the slot is available again, even during another stall.
            timer = setTimeout(
              async () => {
                await outstanding
                if (running && ownsView()) {
                  outstanding = read
                  retry.resolve('retry')
                }
              },
              Math.max(0, REFRESH_GRACE_MS - (performance.now() - start))
            )
          }
        }
        const latest = () => !invalidated && ownsView()
        const read = refresh({ latest, canPublish: last ? ownsView : latest, dispatched, replacement: pass > 1 })
        let result: boolean | 'retry'
        try {
          result = await Promise.race([read, retry.promise])
        } finally {
          running = false
          clearTimeout(timer)
        }

        if (!invalidated && result !== 'retry') {
          return result
        }
        if (last) {
          // Steady notifications cannot hold Open Folder or a repo scan
          // forever. Publish a valid snapshot, then catch up separately.
          followUp = true

          // A displayed snapshot is never proof of current folder membership.
          return false
        }
      }

      return false
    } finally {
      if (active === flight) {
        active = null
        if (followUp && current()) {
          void coalesceProjectTreeRefresh(current, refresh)
        } else {
          $projectTreeLoading.set(false)
        }
      }
    }
  }
}

export function isRetryableProjectTreeReadError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return message.includes('request timed out') || message.includes('gateway connection closed')
}

export async function gatewaySupportsProjectSessionsPaging(gateway: HermesGateway): Promise<boolean> {
  await gateway.waitForCapabilities?.()

  return gateway.projectSessionsPaging === true
}

// A dropped read can have a replacement in flight or a new socket with
// no read yet. Join the existing one first. Bound retries under steady churn.
export async function refreshProjectMembership(
  loadProjectTree: () => Promise<boolean>,
  sameOwner: () => boolean
): Promise<boolean> {
  let gateway = activeGateway()
  let fresh = await loadProjectTree()
  for (let attempt = 0; !fresh && attempt < 2 && sameOwner(); attempt++) {
    const next = activeGateway()
    const pending = currentProjectTreeRead()
    if (!pending && (gateway === next || next?.connectionState !== 'open')) {
      break
    }
    gateway = next
    fresh = await (pending ?? loadProjectTree())
  }

  return fresh
}
