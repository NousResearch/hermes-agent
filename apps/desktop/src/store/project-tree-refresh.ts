import { atom } from 'nanostores'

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
export function currentProjectTreeRead() {
  return active?.current() ? active.promise : undefined
}

export function coalesceProjectTreeRefresh(
  current: () => boolean,
  refresh: (latest: () => boolean, canPublish: () => boolean) => Promise<boolean | 'retry'>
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
        const start = performance.now()
        const retry = Promise.withResolvers<'retry'>()
        let invalidated = false
        let running = true
        let timer: ReturnType<typeof setTimeout> | undefined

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

        const latest = () => !invalidated && ownsView()
        const read = refresh(latest, last ? ownsView : latest)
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

          return result === true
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
