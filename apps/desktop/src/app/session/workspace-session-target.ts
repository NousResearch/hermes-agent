import type { MutableRefObject } from 'react'

import { type NewSessionOwner, newSessionOwnerRoute } from '@/app/chat/sidebar/projects/gateway-project-rows'
import { noteCommittedDraftOwner } from '@/store/draft-url-sync'
import { activeGatewayConnectionId, requestGatewayForAgent } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import {
  $activeGatewayProfile,
  $gatewaySwapTarget,
  type AgentProfileRoute,
  currentNewChatIntent,
  ensureGatewayAgent,
  ensureGatewayProfile,
  normalizeProfileKey,
  pinNewChatProfile,
  pinNewChatRoute
} from '@/store/profile'
import { followActiveSessionCwd, projectProfile, resolveNewSessionCwd } from '@/store/projects'
import {
  $freshDraftKey,
  $newChatWorkspaceTargetGeneration,
  $selectedStoredSessionId,
  composerScopeForOwner,
  getComposerSelectionScope,
  type NewChatWorkspaceTarget,
  setCurrentBranch,
  setCurrentCwd,
  setNewChatWorkspaceTarget
} from '@/store/session'

interface WorkspaceSessionOptions {
  activeSessionIdRef: MutableRefObject<string | null>
  followActiveSessionCwd?: (cwd: string) => void | Promise<void>
  onExplicitWorkspace?: (cwd: string) => void
  /** The project's own agent: the draft is created there and its folder resolved there. Without a
   *  connection it is a profile the window's own gateway serves (All profiles, #168349). */
  owner?: NewSessionOwner
  path: null | string
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
  startFreshSessionDraft: (options?: { workspaceTarget: NewChatWorkspaceTarget }) => void
}

export function startWorkspaceSession({
  activeSessionIdRef,
  followActiveSessionCwd: followCwd = followActiveSessionCwd,
  onExplicitWorkspace,
  owner,
  path,
  requestGateway,
  startFreshSessionDraft
}: WorkspaceSessionOptions): void {
  const ownerRoute = owner && newSessionOwnerRoute(owner)

  if (ownerRoute) {
    startOwnedWorkspaceSession(ownerRoute, path, activeSessionIdRef, startFreshSessionDraft)

    return
  }

  // The project tree is rendered under one profile; the "+" belongs to it.
  // Pin that intent now — otherwise desktopSessionCreateParams falls back to
  // $activeGatewayProfile, which a still-settling profile swap can move
  // between this click and Send (#79005). In the All-profiles view only the
  // clicked project can name it.
  const profile = owner?.profile ?? projectProfile()

  if (profile) {
    pinNewChatProfile(profile)
  }

  if (owner) {
    // The composer reads its defaults from the foreground gateway.
    void ensureGatewayProfile(owner.profile).catch(error =>
      notifyError(error, `Failed to open profile "${owner.profile}"`)
    )
  }

  // Home's "+" passes path=null on purpose ("no folder"). That must stay
  // detached — do NOT fall through to resolveNewSessionCwd(), which can still
  // return a default/remembered project folder and re-attach the last repo
  // (digitwo: New session in Home still shows `main`).
  if (path === null) {
    startFreshSessionDraft({ workspaceTarget: null })

    return
  }

  // A worktree lane carries its own path. Empty string (legacy/path-less trunk)
  // can fall back to the active project's root, but null was handled above.
  const explicitTarget = path.trim()
  const target = explicitTarget || resolveNewSessionCwd()

  startFreshSessionDraft(target ? { workspaceTarget: target } : undefined)

  if (!target) {
    return
  }

  const workspaceGeneration = $newChatWorkspaceTargetGeneration.get()

  setCurrentCwd(target)
  void requestGateway<{ branch?: string; cwd?: string }>('config.get', {
    key: 'project',
    cwd: target,
    // The project's profile decides its terminal backend: an ssh project dir is not on this host, and
    // resolving it under the launch profile would normalize it away to the launch cwd.
    ...(profile ? { profile } : {})
  })
    .then(info => {
      if ($newChatWorkspaceTargetGeneration.get() !== workspaceGeneration || activeSessionIdRef.current) {
        return
      }

      const resolved = info.cwd || target

      setCurrentCwd(resolved)
      setNewChatWorkspaceTarget(resolved)
      setCurrentBranch(info.branch || '')

      if (explicitTarget) {
        onExplicitWorkspace?.(resolved)
        void followCwd(resolved)
      }
    })
    .catch(() => {
      if ($newChatWorkspaceTargetGeneration.get() === workspaceGeneration && !activeSessionIdRef.current) {
        setCurrentBranch('')
      }
    })
}

// Match the ordinary agent-new-chat flow: the composer loads its defaults
// from the foreground gateway, so pinning a future session.create is not enough.
function activateWorkspaceDraftOwner(route: AgentProfileRoute): void {
  const targetScope = composerScopeForOwner(route.connectionId, route.profile)
  const activeScope = getComposerSelectionScope()

  // Compare against the foreground profile atom (not activeGatewayRoute().profile,
  // which stays on the primary profile while multiplexed secondary profiles ride
  // the shared socket) and do not skip while an in-flight swap is targeting another agent.
  const alreadyActive =
    activeGatewayConnectionId() === route.connectionId &&
    normalizeProfileKey($activeGatewayProfile.get()) === route.profile &&
    $gatewaySwapTarget.get() === null &&
    (activeScope === '' || activeScope === targetScope)

  if (alreadyActive) {
    noteCommittedDraftOwner(route, currentNewChatIntent())

    return
  }

  const intent = currentNewChatIntent()
  const activation = new AbortController()
  const stopDraft = $freshDraftKey.listen(() => activation.abort())
  const stopSession = $selectedStoredSessionId.listen(sessionId => {
    if (sessionId) {
      activation.abort()
    }
  })

  void ensureGatewayAgent(route.connectionId, route.profile, {
    beforeActivate: () => currentNewChatIntent() === intent,
    rejectIfNotActivated: true,
    signal: activation.signal
  })
    .then(() => {
      if (!activation.signal.aborted && currentNewChatIntent() === intent) {
        noteCommittedDraftOwner(route, intent)
      }
    })
    .catch((error: unknown) => {
      if (!activation.signal.aborted && currentNewChatIntent() === intent) {
        notifyError(error, `Failed to open profile "${route.profile}"`)
      }
    })
    .finally(() => {
      stopDraft()
      stopSession()
    })
}

/** Point the sessionless draft at `target`, a folder on `owner`'s machine, and adopt that machine's spelling of
 *  it. The answer is dropped once the draft moved to another folder or became a chat. */
export function settleDraftFolder(
  owner: { connectionId: null | string; profile: string },
  target: string,
  hasSession: () => boolean
): void {
  const workspaceGeneration = $newChatWorkspaceTargetGeneration.get()

  setCurrentCwd(target)
  void requestGatewayForAgent<{ branch?: string; cwd?: string }>(owner.connectionId, owner.profile, 'config.get', {
    key: 'project',
    cwd: target,
    profile: owner.profile
  })
    .then(info => {
      if ($newChatWorkspaceTargetGeneration.get() !== workspaceGeneration || hasSession()) {
        return
      }

      setCurrentCwd(info.cwd || target)
      setNewChatWorkspaceTarget(info.cwd || target)
      setCurrentBranch(info.branch || '')
    })
    .catch(() => {
      if ($newChatWorkspaceTargetGeneration.get() === workspaceGeneration && !hasSession()) {
        setCurrentBranch('')
      }
    })
}

/** The folder is on the owner's machine: resolve it there, and leave this window's project scope
 *  alone (the same path here can be a different project). */
function startOwnedWorkspaceSession(
  owner: AgentProfileRoute,
  path: null | string,
  activeSessionIdRef: MutableRefObject<string | null>,
  startFreshSessionDraft: WorkspaceSessionOptions['startFreshSessionDraft']
): void {
  const route = pinNewChatRoute(owner)
  const target = path?.trim() || null

  startFreshSessionDraft({ workspaceTarget: target })
  activateWorkspaceDraftOwner(route)

  if (!target) {
    return
  }

  settleDraftFolder(route, target, () => Boolean(activeSessionIdRef.current))
}
