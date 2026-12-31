import { atom } from 'nanostores'

export const $projectTreeLoading = atom(false)

// A change during a read needs a fresh result, even if an otherwise open
// connection dropped the request. Don't retry a slow read without new demand.
const REFRESH_GRACE_MS = 2000

interface ProjectTreeRefresh {
  current: () => boolean
  invalidate?: () => void
  promise: Promise<void>
}

let active: ProjectTreeRefresh | null = null

export function coalesceProjectTreeRefresh(
  current: () => boolean,
  refresh: (latest: () => boolean) => Promise<void>
): Promise<void> {
  if (!current()) {
    return Promise.resolve()
  }

  if (active?.current()) {
    active.invalidate?.()

    return active.promise
  }

  // Install the owner before dispatch. All callers in the same turn share
  // the initial read, and all waiters settle with the last requested result.
  const flight: ProjectTreeRefresh = {
    current,
    promise: Promise.resolve().then(run)
  }

  active = flight
  $projectTreeLoading.set(true)

  return flight.promise

  async function run() {
    const ownsView = () => active === flight && current()
    let recovering = false

    try {
      while (ownsView()) {
        const start = performance.now()
        const retry = Promise.withResolvers<void>()
        let invalidated = false
        let timer: ReturnType<typeof setTimeout> | undefined

        flight.invalidate = () => {
          invalidated = true
          flight.invalidate = undefined

          // One replacement can pass a stall. Further notifications still
          // collapse into a trailing read instead of piling up more requests.
          if (!recovering) {
            timer = setTimeout(
              () => {
                recovering = true
                retry.resolve()
              },
              Math.max(0, REFRESH_GRACE_MS - (performance.now() - start))
            )
          }
        }

        try {
          await Promise.race([refresh(() => !invalidated && ownsView()), retry.promise])
        } finally {
          clearTimeout(timer)
        }

        if (!invalidated) {
          return
        }
      }
    } finally {
      if (active === flight) {
        active = null
        $projectTreeLoading.set(false)
      }
    }
  }
}
