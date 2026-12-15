import { atom } from 'nanostores'

import type { HermesHandoffOutcome, HermesHandoffPreview, HermesHandoffTargets } from '@/global'
import { translateNow } from '@/i18n'
import { desktopGit } from '@/lib/desktop-git'
import { pathLeaf } from '@/lib/display-path'
import { cleanPath, isUnderPath } from '@/lib/path-compare'
import { notify } from '@/store/notifications'
import { refreshWorktrees } from '@/store/projects'
import { $sessionStates, isLiveTurnAwaitingEvents } from '@/store/session-states'

/**
 * Moving a chat's branch and uncommitted work between a linked worktree and
 * the main checkout. Git does the transfer (Electron, `git-worktree-transfer`);
 * the chat follows only after the transfer succeeded, and a chat that cannot
 * follow sends the work back, so checkout and chat never disagree.
 */
export interface HandoffRequest {
  /** The chat's working folder; its path below `from` is kept below `to`. */
  cwd: string
  from: string
  /** The checkout name the dialog shows for a move back (the worktree's folder). */
  backName?: string
  /** The focused tile's runtime id; undefined = the primary chat (or its draft). */
  sessionId?: string
  to: string
}

export const $handoffRequest = atom<HandoffRequest | null>(null)

type Rehome = (cwd: string, sessionId?: string) => Promise<boolean>

// The chat controller's re-home (`useCwdActions`), registered while it is
// mounted: a shared status-bar menu reaches it without prop threading.
let rehome: null | Rehome = null

export function setSessionRehome(next: Rehome) {
  rehome = next

  return () => {
    if (rehome === next) {
      rehome = null
    }
  }
}

export const canRehomeSession = () => rehome !== null

export const openHandoff = (request: HandoffRequest) => $handoffRequest.set(request)
export const closeHandoff = () => $handoffRequest.set(null)

/** Which hand-offs the checkout at `cwd` offers; null on a remote backend or a non-repo. */
export async function handoffTargetsFor(cwd: string): Promise<HermesHandoffTargets | null> {
  const lookup = desktopGit()?.handoffTargets

  if (!lookup || !cwd) {
    return null
  }

  return lookup(cwd).catch(() => null)
}

export async function previewHandoff(from: string, to: string): Promise<HermesHandoffPreview> {
  const preview = desktopGit()?.handoffPreview

  if (!preview) {
    throw new Error('Hand-off is not available on this connection')
  }

  return preview(from, to)
}

/** `cwd`'s place below `from`, re-rooted at `to` (a chat in `pkg/` keeps working in `pkg/`). */
export function rebasedCwd(cwd: string, from: string, to: string): string {
  const [source, target] = [cleanPath(from), cleanPath(to)]
  const here = cleanPath(cwd)

  return isUnderPath(source, here) ? `${target}${here.slice(source.length)}` : target
}

/**
 * True when a chat with a running turn works in one of `checkouts`. `nested`
 * lists every checkout of the repo: a chat in `<main>/.worktrees/x` belongs to
 * that worktree, not to the main checkout that contains its folder.
 */
export function chatBusyIn(checkouts: string[], nested: string[]): boolean {
  const owner = (cwd: string) =>
    nested.filter(root => isUnderPath(root, cwd)).sort((a, b) => cleanPath(b).length - cleanPath(a).length)[0]

  return Object.values($sessionStates.get()).some(state => {
    const home = state?.cwd && isLiveTurnAwaitingEvents(state) ? owner(state.cwd) : undefined

    return Boolean(home && checkouts.some(root => isUnderPath(root, home) && isUnderPath(home, root)))
  })
}

const branchLabel = (branch: null | string) => branch ?? translateNow('sidebar.projects.handoff.thisCommit')

/**
 * Run the hand-off, then move the chat. A chat that cannot follow (its
 * backend refused the folder) gets the work moved straight back.
 */
export async function runHandoff(request: HandoffRequest): Promise<HermesHandoffOutcome> {
  const move = desktopGit()?.handoff

  if (!move) {
    throw new Error('Hand-off is not available on this connection')
  }

  const outcome = await move(request.from, request.to)

  if (!outcome.ok) {
    return outcome
  }

  refreshWorktrees()

  const followed = rehome ? await rehome(rebasedCwd(request.cwd, request.from, request.to), request.sessionId) : false

  if (!followed) {
    await move(request.to, request.from)
    refreshWorktrees()
    notify({
      kind: 'warning',
      message: translateNow('sidebar.projects.handoff.rebindFailedBody'),
      title: translateNow('sidebar.projects.handoff.rebindFailedTitle')
    })

    return outcome
  }

  notify({
    kind: 'success',
    message: translateNow('sidebar.projects.handoff.movedBody', branchLabel(outcome.branch), pathLeaf(request.to)),
    title: translateNow('sidebar.projects.handoff.movedTitle')
  })

  return outcome
}
