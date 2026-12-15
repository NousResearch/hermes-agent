import { type MutableRefObject, useCallback, useEffect } from 'react'

import { mainDraftOwner } from '@/app/chat/sidebar/provisional-chats'
import { translateNow, useI18n } from '@/i18n'
import type { AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { draftTabFolder, noteDraftTabFolder, resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import { notify, notifyError } from '@/store/notifications'
import { openPortalProjectForFolderMove } from '@/store/portal-projects'
import {
  $currentCwd,
  $newChatWorkspaceTargetGeneration,
  ownerLookupSessionRows,
  setCurrentBranch,
  setCurrentCwd,
  setCurrentCwdExplicit,
  setNewChatWorkspaceTarget
} from '@/store/session'
import { $sessionStates, $sessionTiles } from '@/store/session-states'
import { setSessionRehome } from '@/store/worktree-handoff'
import type { SessionRuntimeInfo } from '@/types/hermes'

interface CwdActionsOptions {
  activeSessionIdRef: MutableRefObject<string | null>
  onSessionRuntimeInfo?: (sessionId: string, info: Pick<SessionRuntimeInfo, 'branch' | 'cwd'>) => void
  requestGateway: <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>
}

// The shared owner refuses a re-home while a turn runs (its frozen policy would change under it).
function cwdChangeError(err: unknown): unknown {
  const busy = (err as { data?: { reason?: string } } | null)?.data?.reason === 'session_busy'

  return busy ? new Error(translateNow('sidebar.projects.moveBusy')) : err
}

// The folder a session works in before a move: the one the client last asked a tab to
// use, else the live runtime readout.
function sessionFolder(runtimeId: string): string {
  return draftTabFolder(runtimeId) ?? $sessionStates.get()[runtimeId]?.cwd ?? ''
}

// The agent whose sidebar block lists a session's row: the sidebar files a row under its
// own connection and served profile. Null when no row is listed for it.
function sessionRowOwner(runtimeId: string): AgentSidebarOwner | null {
  const storedId =
    $sessionTiles.get().find(tile => tile.runtimeId === runtimeId)?.storedSessionId ??
    $sessionStates.get()[runtimeId]?.storedSessionId
  const row = storedId ? ownerLookupSessionRows().find(candidate => candidate.id === storedId) : undefined

  return row ? { connectionId: row.connection_id ?? null, profile: row.profile || 'default' } : null
}

// Open the destination project in the moved chat's own agent block, when it has a row there.
function openMovedChatProject(owner: AgentSidebarOwner | null, from: string, to: string): void {
  if (owner) {
    openPortalProjectForFolderMove(owner, from, to)
  }
}

export function useCwdActions({ activeSessionIdRef, onSessionRuntimeInfo, requestGateway }: CwdActionsOptions) {
  const { t } = useI18n()
  const copy = t.desktop

  const refreshProjectBranch = useCallback(
    async (cwd: string) => {
      const target = cwd.trim()

      if (!target || activeSessionIdRef.current) {
        return
      }

      try {
        const info = await requestGateway<{ branch?: string; cwd?: string }>('config.get', {
          key: 'project',
          cwd: target
        })

        if (!activeSessionIdRef.current && ($currentCwd.get() || target) === (info.cwd || target)) {
          setCurrentBranch(info.branch || '')
        }
      } catch {
        setCurrentBranch('')
      }
    },
    [activeSessionIdRef, requestGateway]
  )

  // Resolves true once the chat (or the new-chat draft) works in `cwd`; false
  // when the backend refused or could only stage the change.
  const rehomeSessionCwd = useCallback(
    async (cwd: string, targetSessionId?: string): Promise<boolean> => {
      const trimmed = cwd.trim()

      if (!trimmed) {
        return false
      }

      // A focused tile names its own runtime id. Otherwise the ref, not the
      // closure-captured prop: this hook's consumers are memoized on a stable
      // actions object, so the prop can still name the previously focused
      // chat. Re-anchoring the wrong session's workspace would point that
      // agent's terminal/file tools at another conversation's project.
      const sessionId = targetSessionId || activeSessionIdRef.current
      // The primary-scoped readouts ($currentCwd/$currentBranch) follow only
      // the primary chat; a tile's own state arrives via onSessionRuntimeInfo.
      const primary = sessionId === activeSessionIdRef.current

      if (!sessionId) {
        const previousCwd = resolveFreshDraftCwd()
        // The main draft's row: the same owner the sidebar lists it under.
        const draftOwner = mainDraftOwner()
        setCurrentCwd(trimmed)
        // A folder chosen here is a deliberate workspace pick (#52589) — the
        // gateway must let it beat a named profile's configured terminal.cwd.
        setCurrentCwdExplicit(true)
        const workspaceGeneration = setNewChatWorkspaceTarget(trimmed)
        openMovedChatProject(draftOwner, previousCwd, trimmed)

        try {
          const info = await requestGateway<{ branch?: string; cwd?: string }>('config.get', {
            key: 'project',
            cwd: trimmed
          })

          if ($newChatWorkspaceTargetGeneration.get() !== workspaceGeneration || activeSessionIdRef.current) {
            return true
          }

          // Adopt the backend's normalized cwd so the persisted workspace and
          // branch stay consistent with what the agent will use.
          if (info.cwd) {
            setCurrentCwd(info.cwd)
            setNewChatWorkspaceTarget(info.cwd)
            // Expand again only if normalizing moved it into another project: the user may
            // have collapsed the one just opened while this request ran.
            openMovedChatProject(draftOwner, trimmed, info.cwd)
          }

          setCurrentBranch(info.branch || '')
        } catch {
          if ($newChatWorkspaceTargetGeneration.get() === workspaceGeneration && !activeSessionIdRef.current) {
            setCurrentBranch('')
          }
        }

        return true
      }

      const previousCwd = sessionFolder(sessionId)

      try {
        const info = await requestGateway<SessionRuntimeInfo>('session.cwd.set', {
          session_id: sessionId,
          cwd: trimmed
        })

        const nextCwd = info.cwd || trimmed

        if (primary) {
          setCurrentCwd(nextCwd)
          setCurrentBranch(info.branch || '')
        }

        noteDraftTabFolder(sessionId, nextCwd)
        openMovedChatProject(sessionRowOwner(sessionId), previousCwd, nextCwd)
        onSessionRuntimeInfo?.(sessionId, { branch: info.branch || '', cwd: nextCwd })

        return true
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err)

        if (!message.includes('unknown method')) {
          notifyError(cwdChangeError(err), copy.cwdChangeFailed)

          return false
        }

        if (primary) {
          setCurrentCwd(trimmed)
          setCurrentBranch('')
        }

        // Staged only: the tab keeps running in its old folder until a restart, so
        // its recorded folder stays put.
        notify({
          kind: 'warning',
          title: copy.cwdStagedTitle,
          message: copy.cwdStagedMessage
        })

        return false
      }
    },
    [activeSessionIdRef, copy, onSessionRuntimeInfo, requestGateway]
  )

  const changeSessionCwd = useCallback(
    async (cwd: string, targetSessionId?: string) => {
      await rehomeSessionCwd(cwd, targetSessionId)
    },
    [rehomeSessionCwd]
  )

  // The worktree hand-off moves the chat only after git moved the work, and
  // must know whether it followed (`store/worktree-handoff.ts`).
  useEffect(() => setSessionRehome(rehomeSessionCwd), [rehomeSessionCwd])

  return { changeSessionCwd, refreshProjectBranch }
}
