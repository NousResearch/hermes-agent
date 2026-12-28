import { $pendingPortalProjectForNewChat, clearPendingPortalProjectNewChat } from '@/store/portal-projects'
import { resolveNewSessionCwd } from '@/store/projects'
import { setCurrentCwd, setCurrentCwdExplicit, setCurrentCwdTransient, setNewChatWorkspaceTarget } from '@/store/session'

import { type FreshSessionDraftOptions, normalizeNewChatWorkspaceTarget } from './fresh-draft-options'

/** Seed a fresh draft's workspace from its options (an explicit target, a detached `null`, or the default). */
export function applyFreshDraftWorkspace(options: FreshSessionDraftOptions): void {
  // The project picked on the last draft's composer goes with its folder; `/new` or ⌘N would otherwise file
  // the next chat there while it works somewhere else. (A project's own + arms before it gets here.)
  if ($pendingPortalProjectForNewChat.get()?.fromComposer) {
    clearPendingPortalProjectNewChat()
  }

  const hasWorkspaceTarget = Object.hasOwn(options, 'workspaceTarget') && options.workspaceTarget !== undefined
  const workspaceTarget = hasWorkspaceTarget ? normalizeNewChatWorkspaceTarget(options.workspaceTarget) : undefined
  setNewChatWorkspaceTarget(hasWorkspaceTarget ? workspaceTarget : undefined)
  // #52589 provenance: only a deliberate string workspace target is an explicit
  // cwd choice. A plain new chat (or a detached `null`) is not — its inherited
  // launch/project workspace must yield to a named profile's configured cwd.
  setCurrentCwdExplicit(typeof workspaceTarget === 'string')

  if (!hasWorkspaceTarget) {
    // In a project → the repo's default-branch checkout; not in a project →
    // detached. So cmd-n does not inherit an unrelated linked worktree.
    // Transient: a resolved default is not the user naming a workspace, and
    // remembering it here would make the NEXT new chat inherit it.
    setCurrentCwdTransient(resolveNewSessionCwd())
  } else if (workspaceTarget === null) {
    setCurrentCwdTransient('')
  } else if (typeof workspaceTarget === 'string') {
    setCurrentCwd(workspaceTarget)
  }
}
