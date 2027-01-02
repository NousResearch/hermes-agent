/**
 * The signed-in person's hosted artifacts, as the gateway keeps them (`/api/hosted-artifacts`). The
 * kept list shows first. The gateway asks the Artifacts service only on a cue from here: the Library
 * opens, the window comes back, Refresh, or this Hermes has just published. There is no timer.
 */
import { getHostedArtifacts, type HostedArtifact } from '@/api/hosted-artifacts'

import { $accountFeatures, refreshAccountFeatures } from './account-features'
import { $activeConnectionId } from './connections'
import { $hostedArtifacts, type HostedArtifacts, NO_HOSTED_ARTIFACTS } from './hosted-artifact-list'
import { ownerKeyOf } from './library-items'
import { onResetLibraryItems } from './library-items-reset'

export const HOSTED_ARTIFACTS_FEATURE = 'hosted-artifacts'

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

/** Moves on whenever a list is dropped: a read begun before that fills nothing. */
let era = 0

/** The account has no artifacts (any more): nothing of them stays, and the owner counts as answered. */
function none(owner: string): void {
  era += 1
  inFlight.delete(owner)
  $hostedArtifacts.set({ ...$hostedArtifacts.get(), [owner]: { ...NO_HOSTED_ARTIFACTS, loaded: true } })
}

/** The gateway says there is nothing to list: the feature is gone from the sign-in, or it predates artifacts. */
const refusedByGateway = (error: unknown) => /(?:^\s*|error:\s*)40[45]\b/i.test(String(error))

/**
 * Read what decides where an artifact's address opens on `owner`: its account's features, then the list
 * the gateway kept. A read that failed is no answer: the owner stays unknown, so an artifact's address
 * keeps waiting instead of opening in the Browser.
 */
export function learnHostedArtifacts(owner = activeOwner()): Promise<void> {
  return refreshAccountFeatures(owner)
    .then(() => (entitled(owner) ? askHostedArtifacts('start', owner) : undefined))
    .then(() => {
      if (!held(owner).loaded && $accountFeatures.get()[owner] && !entitled(owner)) {
        none(owner)
      }
    })
}

/**
 * Read the gateway's list. `start`: the window has connected, so what is kept is read and the service
 * is not asked. `open`: the Library opened, so what is kept shows, then the service is asked if a
 * minute has passed. `back`: the window came back. `published`: this Hermes has just published.
 * `refresh`: the person asked. Only `open` and `refresh` move the list at once; the others hold
 * additions in `waiting`. An account without the feature asks nothing.
 */
export function askHostedArtifacts(
  cue: 'back' | 'open' | 'published' | 'refresh' | 'start',
  owner = activeOwner()
): Promise<void> {
  const { loaded } = held(owner)

  // A publish on a connection this window has not read yet: its account is learned first.
  if (cue === 'published' && !loaded) {
    return learnHostedArtifacts(owner).then(() => (held(owner).portalUrl ? askHostedArtifacts(cue, owner) : undefined))
  }

  // `back` and `published` add to a list that is on hand; `start` only fetches one that is not.
  if (!entitled(owner) || (cue === 'start' ? loaded : !loaded && cue !== 'open' && cue !== 'refresh')) {
    return Promise.resolve()
  }

  const running = inFlight.get(owner)

  if (running) {
    // A publish or a Refresh must not be answered by an ask that began before it.
    return cue === 'published' || cue === 'refresh' ? running.then(() => askHostedArtifacts(cue, owner)) : running
  }

  const began = era

  const read = async () => {
    if (!loaded && cue !== 'refresh') {
      const kept = await getHostedArtifacts(owner, 'kept')

      if (began !== era) {
        return
      }

      set(owner, { items: kept.items, loaded: true, portalUrl: kept.portal_url, viewOnly: kept.view_only })
    }

    if (cue === 'start') {
      return
    }

    set(owner, { refreshing: true })

    const answer = await getHostedArtifacts(owner, cue === 'published' || cue === 'refresh' ? 'force' : 'check')

    if (began !== era) {
      return
    }

    // The service refuses this sign-in: nothing of its artifacts stays, an open one included. Unreachable
    // keeps what was kept.
    if (answer.problem === 'refused') {
      return none(owner)
    }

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
    // The gateway itself could not be reached: the Library says so for its files, and what is listed stays.
    .catch((error: unknown) => {
      if (began === era && refusedByGateway(error)) {
        none(owner)
      }
    })
    .finally(() => {
      if (began === era) {
        inFlight.delete(owner)
        set(owner, { refreshing: false })
      }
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
      none(owner)
      void getHostedArtifacts(owner, 'kept').catch(() => undefined)
    }
  }
})

// A connection that points somewhere else, or a soft gateway switch: what was listed is another
// backend's, and so is the answer of a read under way.
onResetLibraryItems(owner => {
  const { [owner ?? '']: _forgotten, ...rest } = $hostedArtifacts.get()

  era += 1
  inFlight.clear()
  $hostedArtifacts.set(owner ? rest : {})
})

export function _resetHostedArtifactsForTests(): void {
  inFlight.clear()
  $hostedArtifacts.set({})
}
