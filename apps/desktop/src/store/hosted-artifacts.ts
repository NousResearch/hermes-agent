/**
 * The signed-in person's hosted artifacts, as the gateway keeps them (`/api/hosted-artifacts`). The
 * kept list shows first. The gateway asks the Artifacts service only on a cue from here: the Library
 * opens, the window comes back, Refresh, or this Hermes has just published. There is no timer.
 */
import { atom } from 'nanostores'

import { getHostedArtifacts, type HostedArtifact } from '@/api/hosted-artifacts'

import { $accountFeatures } from './account-features'
import { $activeConnectionId } from './connections'
import { ownerKeyOf } from './library-items'
import { onResetLibraryItems } from './library-items-reset'

export const HOSTED_ARTIFACTS_FEATURE = 'hosted-artifacts'

export interface HostedArtifacts {
  items: HostedArtifact[]
  portalUrl: string
  viewOnly: boolean
  /** The gateway has answered in this window. */
  loaded: boolean
  refreshing: boolean
  /** The service could not be reached: what is listed is what was kept. */
  offline: boolean
  /** A newer list that adds artifacts, held back so nothing moves under the reader. */
  waiting: null | { added: number; items: HostedArtifact[] }
}

export const NO_HOSTED_ARTIFACTS: HostedArtifacts = {
  items: [],
  loaded: false,
  offline: false,
  portalUrl: '',
  refreshing: false,
  viewOnly: true,
  waiting: null
}

export const $hostedArtifacts = atom<Record<string, HostedArtifacts>>({})

const activeOwner = () => ownerKeyOf($activeConnectionId.get())
const held = (owner: string) => $hostedArtifacts.get()[owner] ?? NO_HOSTED_ARTIFACTS

function set(owner: string, change: Partial<HostedArtifacts>): void {
  $hostedArtifacts.set({ ...$hostedArtifacts.get(), [owner]: { ...held(owner), ...change } })
}

const entitled = (owner: string) => Boolean($accountFeatures.get()[owner]?.includes(HOSTED_ARTIFACTS_FEATURE))

/** How many of `next` the reader has not seen: new artifacts, and ones published again since. */
function addedCount(shown: readonly HostedArtifact[], next: readonly HostedArtifact[]): number {
  const seen = new Map(shown.map(item => [item.id, item.head_version]))

  return next.filter(item => (seen.get(item.id) ?? 0) < item.head_version).length
}

const inFlight = new Map<string, Promise<void>>()

/**
 * Read the gateway's list. `open`: the Library opened, so what is kept shows, then the service is asked
 * if a minute has passed. `back`: the window came back. `published`: this Hermes has just published.
 * `refresh`: the person asked. Only `open` and `refresh` move the list at once; the others hold
 * additions in `waiting`. An account without the feature asks nothing.
 */
export function askHostedArtifacts(
  cue: 'back' | 'open' | 'published' | 'refresh',
  owner = activeOwner()
): Promise<void> {
  if (!entitled(owner) || (cue !== 'open' && cue !== 'refresh' && !held(owner).loaded)) {
    return Promise.resolve()
  }

  const running = inFlight.get(owner)

  if (running) {
    // A publish or a Refresh must not be answered by an ask that began before it.
    return cue === 'published' || cue === 'refresh' ? running.then(() => askHostedArtifacts(cue, owner)) : running
  }

  const read = async () => {
    if (cue === 'open' && !held(owner).loaded) {
      const kept = await getHostedArtifacts(owner, 'kept')

      set(owner, { items: kept.items, loaded: true, portalUrl: kept.portal_url, viewOnly: kept.view_only })
    }

    set(owner, { refreshing: true })

    const answer = await getHostedArtifacts(owner, cue === 'published' || cue === 'refresh' ? 'force' : 'check')
    const shown = held(owner).items
    const hold = cue === 'back' || cue === 'published'
    const added = hold && shown.length > 0 ? addedCount(shown, answer.items) : 0

    set(owner, {
      ...(added > 0 ? { waiting: { added, items: answer.items } } : { items: answer.items, waiting: null }),
      loaded: true,
      offline: answer.problem === 'offline',
      portalUrl: answer.portal_url,
      viewOnly: answer.view_only
    })
  }

  const run = read()
    // The gateway itself could not be reached, or predates artifacts: the Library says so for its files.
    .catch(() => undefined)
    .finally(() => {
      inFlight.delete(owner)
      set(owner, { refreshing: false })
    })

  inFlight.set(owner, run)

  return run
}

/** Show the list that was held back. */
export function showWaitingHostedArtifacts(owner = activeOwner()): void {
  const { waiting } = held(owner)

  if (waiting) {
    set(owner, { items: waiting.items, waiting: null })
  }
}

// The feature left an account that had it: one last request lets the gateway drop what it kept, and
// nothing stays here.
$accountFeatures.listen((features, before) => {
  for (const owner of Object.keys(before ?? {})) {
    const had = before?.[owner]?.includes(HOSTED_ARTIFACTS_FEATURE)

    if (had && !features[owner]?.includes(HOSTED_ARTIFACTS_FEATURE)) {
      const { [owner]: _gone, ...rest } = $hostedArtifacts.get()

      $hostedArtifacts.set(rest)
      void getHostedArtifacts(owner, 'kept').catch(() => undefined)
    }
  }
})

onResetLibraryItems(() => $hostedArtifacts.set({}))

export function _resetHostedArtifactsForTests(): void {
  inFlight.clear()
  $hostedArtifacts.set({})
}
