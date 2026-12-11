import { type MutableRefObject, useCallback } from 'react'

import { translateNow, useI18n } from '@/i18n'
import { draftTabFolder, noteDraftTabFolder, resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import { notify, notifyError } from '@/store/notifications'
import { openPortalProjectsForFolderMove } from '@/store/portal-projects'
import {
  $currentCwd,
  $newChatWorkspaceTargetGeneration,
  setCurrentBranch,
  setCurrentCwd,
  setCurrentCwdExplicit,
  setNewChatWorkspaceTarget
} from '@/store/session'
import { $sessionStates } from '@/store/session-states'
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

  const changeSessionCwd = useCallback(
    async (cwd: string, targetSessionId?: string) => {
      const trimmed = cwd.trim()

      if (!trimmed) {
        return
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
        setCurrentCwd(trimmed)
        // A folder chosen here is a deliberate workspace pick (#52589) — the
        // gateway must let it beat a named profile's configured terminal.cwd.
        setCurrentCwdExplicit(true)
        const workspaceGeneration = setNewChatWorkspaceTarget(trimmed)
        openPortalProjectsForFolderMove(previousCwd, trimmed)

        try {
          const info = await requestGateway<{ branch?: string; cwd?: string }>('config.get', {
            key: 'project',
            cwd: trimmed
          })

          if ($newChatWorkspaceTargetGeneration.get() !== workspaceGeneration || activeSessionIdRef.current) {
            return
          }

          // Adopt the backend's normalized cwd so the persisted workspace and
          // branch stay consistent with what the agent will use.
          if (info.cwd) {
            setCurrentCwd(info.cwd)
            setNewChatWorkspaceTarget(info.cwd)
            // Expand again only if normalizing moved it into another project: the user may
            // have collapsed the one just opened while this request ran.
            openPortalProjectsForFolderMove(trimmed, info.cwd)
          }

          setCurrentBranch(info.branch || '')
        } catch {
          if ($newChatWorkspaceTargetGeneration.get() === workspaceGeneration && !activeSessionIdRef.current) {
            setCurrentBranch('')
          }
        }

        return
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
        openPortalProjectsForFolderMove(previousCwd, nextCwd)
        onSessionRuntimeInfo?.(sessionId, { branch: info.branch || '', cwd: nextCwd })
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err)

        if (!message.includes('unknown method')) {
          notifyError(cwdChangeError(err), copy.cwdChangeFailed)

          return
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
      }
    },
    [activeSessionIdRef, copy, onSessionRuntimeInfo, requestGateway]
  )

  return { changeSessionCwd, refreshProjectBranch }
}
