import { atom } from 'nanostores'

import type { HermesBranchPullRequest, HermesPrStack } from '@/global'
import { scanSessionPullRequests, type SessionInfo } from '@/hermes'
import { desktopGit, desktopGitFor, type GitOwnerRoute } from '@/lib/desktop-git'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { $primaryGatewayGeneration } from '@/store/gateway-primary-route'

/** How a row's PR reads at a glance — and what the sidebar filters on. A
 *  session with no branch, no PR, or an unreachable `gh` is `none`. */
export type PullRequestBucket = 'closed' | 'draft' | 'merged' | 'none' | 'open'

// `gh pr list` is a network call per repo. The sidebar asks on mount, on
// window focus, and whenever the set of repos on screen changes — this keeps
// those from stacking into a burst of identical requests.
const PR_STALE_MS = 60_000

/** Every known PR keyed by `${repoRoot}\n${branch}` — the join a session row
 *  makes with its own `git_repo_root` + `git_branch`. */
export const $pullRequestsByBranch = atom<Record<string, HermesBranchPullRequest>>({})

/** Sessions whose PR isn't on the branch they recorded at start — the checkout
 *  moved mid-conversation, or the work went off to a worktree. Written when the
 *  desktop creates a PR and when one is recovered from a transcript. Holds the
 *  lookup key, not the PR, so state stays live through the same refresh as
 *  everything else. */
export const $prBranchBySession = persistentAtom<Record<string, string>>(
  'hermes.desktop.prBranchBySession',
  {},
  Codecs.stringRecord
)

/** Sessions already scanned for a PR url. A transcript doesn't grow a new PR,
 *  so a miss is permanent and a hit is already in {@link $prBranchBySession} —
 *  either way the session is never scanned again. */
const $prScannedSessions = persistentAtom<string[]>('hermes.desktop.prScannedSessions', [], Codecs.stringArray)

const fetchedAt = new Map<string, number>()
const inFlight = new Set<string>()
let scanUnavailable = false
let scanInFlight = false

// A session sitting on the trunk has no PR of its own, and asking GitHub about
// "main" is how a stranger's fork branch — forks share our branch namespace —
// ends up badged onto it. Never ask.
const TRUNK_BRANCHES = new Set(['dev', 'develop', 'main', 'master', 'trunk'])

export const branchPrKey = (repoRoot: string, branch: string): string => `${repoRoot}\n${branch}`

/** The repo half of a PR key: the path alone for the window's own gateway, else qualified by the
 *  gateway that owns the checkout — two machines can hold the same path with different PRs. */
export const ownedRepoKey = (repoRoot: string, owner?: GitOwnerRoute): string =>
  owner ? `${owner.connectionId}\u0000${owner.profile}\u0000${repoRoot}` : repoRoot
/** A PR known only by number (recovered from a transcript), keyed so it can
 *  share the one map. GitHub answers by number just as happily as by branch. */
export const numberPrKey = (repoRoot: string, number: number): string => `${repoRoot}\n#${number}`

export function sessionPrKey(session: SessionInfo): null | string {
  const stamped = $prBranchBySession.get()[session.id]

  if (stamped) {
    return stamped
  }

  const root = session.git_repo_root
  const branch = session.git_branch

  return root && branch && !TRUNK_BRANCHES.has(branch.toLowerCase()) ? branchPrKey(root, branch) : null
}

/** Bind a session to the branch it just opened a PR from. */
export function stampSessionPrBranch(sessionId: string, repoRoot: string, branch: string): void {
  if (!sessionId || !repoRoot || !branch) {
    return
  }

  $prBranchBySession.set({ ...$prBranchBySession.get(), [sessionId]: branchPrKey(repoRoot, branch) })
}

/** Recover PRs the branch join can't see, from the sessions' own transcripts.
 *  A session that ran in the main checkout and worked in a worktree recorded
 *  `main` (or nothing) as its branch, but it ran `gh pr create` — whose output
 *  is a bare PR url, the one shape that's a claim rather than a mention. Scans
 *  each session at most once, ever. */
export async function recoverSessionPullRequests(sessions: SessionInfo[]): Promise<void> {
  const scanned = new Set($prScannedSessions.get())
  const roots = new Map<string, string>()

  for (const session of sessions) {
    if (session.git_repo_root && !scanned.has(session.id) && !sessionPrKey(session)) {
      roots.set(session.id, session.git_repo_root)
    }
  }

  if (roots.size === 0 || scanUnavailable || scanInFlight) {
    return
  }

  scanInFlight = true

  try {
    const { pull_requests: found, scanned: asked } = await scanSessionPullRequests([...roots.keys()])
    const stamps = { ...$prBranchBySession.get() }

    for (const [id, pr] of Object.entries(found)) {
      const root = roots.get(id)

      if (root) {
        stamps[id] = numberPrKey(root, pr.number)
      }
    }

    $prBranchBySession.set(stamps)
    $prScannedSessions.set([...new Set([...scanned, ...asked])])
  } catch {
    // An older backend has no such route. Stop asking rather than retrying on
    // every list refresh; the branch join still covers the common case.
    scanUnavailable = true
  } finally {
    scanInFlight = false
  }
}

export function pullRequestBucket(pr: HermesBranchPullRequest | undefined): PullRequestBucket {
  if (!pr) {
    return 'none'
  }

  if (pr.state === 'merged') {
    return 'merged'
  }

  if (pr.state === 'closed') {
    return 'closed'
  }

  return pr.draft ? 'draft' : 'open'
}

/** Each opened PR's stack, keyed by {@link prStackKey}. `null` = asked, and it is not in a stack. */
export const $prStacks = atom<Record<string, HermesPrStack | null>>({})

/** When each stack was last answered, and for which PR metadata (`base`, `state`): a retarget or
 *  merge changes the signature and skips the TTL. Failed asks are never stamped, so the next
 *  open or window focus retries them. */
const stackFetched = new Map<string, { at: number; signature: string }>()
const stackInFlight = new Set<string>()

/** A stack belongs to the gateway that answered it: the same path and PR number on another
 *  gateway is another repository, so the primary gateway's generation leads the key. */
export const prStackKey = (repoRoot: string, number: number): string =>
  `${$primaryGatewayGeneration.get()}\u0000${numberPrKey(repoRoot, number)}`

/** Is there anything to navigate: another PR above, below or beside this one? */
export const prStackHasLinks = (stack: HermesPrStack | null | undefined): stack is HermesPrStack =>
  Boolean(stack && (stack.chain.length > 1 || stack.children.length > 0 || stack.ambiguousParents.length > 0))

/** Walk the stack around one PR (a request per hop, only for PRs flagged `stackHint`). Reads
 *  only: nothing is checked out. Same TTL as the badges unless `signature` (the PR's base and
 *  state) changed; an answer that lands after a gateway switch is dropped. */
export async function refreshPrStack(repoRoot: string, number: number, signature = ''): Promise<void> {
  const generation = $primaryGatewayGeneration.get()
  const key = prStackKey(repoRoot, number)
  const review = desktopGit()?.review
  const last = stackFetched.get(key)

  if (!review?.prStack || stackInFlight.has(key)) {
    return
  }

  if (last && last.signature === signature && Date.now() - last.at < PR_STALE_MS) {
    return
  }

  stackInFlight.add(key)

  try {
    const result = await review.prStack(repoRoot, number)

    if ($primaryGatewayGeneration.get() !== generation || !result.ghReady) {
      return
    }

    // A walk that could not read every hop (rate limit, budget) is never stamped, so it is asked
    // again, and never replaces a complete answer for the same PR metadata: a 2/10 must not
    // shrink to a 2/8 because GitHub refused one read.
    if (result.stack?.partial) {
      if (last?.signature === signature && $prStacks.get()[key]) {
        return
      }
    } else {
      stackFetched.set(key, { at: Date.now(), signature })
    }

    const current = `${generation}\u0000`
    const kept = Object.entries($prStacks.get()).filter(([k]) => k.startsWith(current))
    $prStacks.set({ ...Object.fromEntries(kept), [key]: result.stack })
  } catch {
    // No such route on an older backend, or gh failed: left unstamped so it is asked again.
  } finally {
    stackInFlight.delete(key)
  }
}

/** The store key a lookup answers: `#<number>` → {@link numberPrKey}, a branch → {@link branchPrKey}. */
const lookupPrKey = (root: string, lookup: string): string =>
  lookup.startsWith('#') ? numberPrKey(root, Number(lookup.slice(1))) : branchPrKey(root, lookup)

/** Pull PRs for the given lookups, grouped by the repo they live in. Each entry
 *  is a branch name, or `#<number>` for a PR recovered from a transcript. Skips
 *  lookups fetched recently or still in flight — per lookup, not per repo, so
 *  the sidebar asking about one branch never hides another caller's branches
 *  of the same repo (the composer's branch list asks about every lane's).
 *  Goes through the remote-aware git facade, so a desktop pointed at a remote
 *  gateway asks the BACKEND's `gh` about the backend's checkout; with an `owner`
 *  it asks that gateway instead, and files the answers under {@link ownedRepoKey}. */
export async function refreshPullRequests(
  lookupsByRepo: Record<string, string[]>,
  force = false,
  owner?: GitOwnerRoute
): Promise<void> {
  const review = (owner ? desktopGitFor(owner) : desktopGit())?.review

  if (!review?.prList) {
    return
  }

  const now = Date.now()

  const stale = Object.entries(lookupsByRepo)
    .map(([root, lookups]) => {
      const due = [...new Set(lookups)].filter(lookup => {
        const key = lookupPrKey(ownedRepoKey(root, owner), lookup)

        return !inFlight.has(key) && (force || now - (fetchedAt.get(key) ?? 0) > PR_STALE_MS)
      })

      return [root, due] as const
    })
    .filter(([, due]) => due.length > 0)

  await Promise.all(
    stale.map(async ([root, lookups]) => {
      const repoKey = ownedRepoKey(root, owner)
      const keys = lookups.map(lookup => lookupPrKey(repoKey, lookup))
      keys.forEach(key => inFlight.add(key))

      const numbers = lookups.filter(l => l.startsWith('#')).map(l => Number(l.slice(1)))

      try {
        const { prs } = await review.prList(
          root,
          lookups.filter(l => !l.startsWith('#')),
          numbers
        )

        keys.forEach(key => fetchedAt.set(key, Date.now()))

        // Replace what these lookups answered: a PR that closed since the last
        // pull has to disappear, not linger as a stale merge of old and new.
        const asked = new Set(keys)
        const next = Object.fromEntries(Object.entries($pullRequestsByBranch.get()).filter(([key]) => !asked.has(key)))

        for (const pr of prs) {
          next[branchPrKey(repoKey, pr.branch)] = pr

          // The session that recovered it looks it up by number, and its branch
          // may well be someone else's by now (or deleted).
          if (numbers.includes(pr.number)) {
            next[numberPrKey(repoKey, pr.number)] = pr
          }
        }

        $pullRequestsByBranch.set(next)
      } catch {
        // gh missing, unauthenticated, or off-repo — leave what we had.
        keys.forEach(key => fetchedAt.set(key, Date.now()))
      } finally {
        keys.forEach(key => inFlight.delete(key))
      }
    })
  )
}
