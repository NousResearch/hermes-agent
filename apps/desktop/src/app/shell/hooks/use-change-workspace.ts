import { useCallback, useMemo } from 'react'

import { useI18n } from '@/i18n'
import { selectDesktopPaths } from '@/lib/desktop-fs'
import { displayPath } from '@/lib/display-path'
import { notifyError } from '@/store/notifications'
import type { OverviewContribution } from '@/store/overview-contributions'
import { $focusedGroupWorkspace, $groupChatInFront } from '@/store/workspace-focus'

import type { StatusbarMenuItem } from '../statusbar-controls'

interface FocusedTarget {
  focusedOnOtherGateway: boolean
  focusedRuntimeId: null | string
  primaryFocused: boolean
  room?: OverviewContribution
}

/** A picker can outlive its tab, and polling republishes the same room while it is open. */
export async function changeRoomWorkspace(room: OverviewContribution, cwd: string): Promise<void> {
  const current = $focusedGroupWorkspace.get()
  const target = current?.workspace

  if (
    !target ||
    target.busy ||
    current.key !== room.key ||
    current.paneId !== room.paneId ||
    target.cwd !== room.workspace?.cwd ||
    target.connectionId !== room.workspace.connectionId ||
    target.profile !== room.workspace.profile
  ) {
    return
  }

  await target.change(cwd)
}

/**
 * The workspace menu's "Change working directory" item: re-homes the FOCUSED
 * chat, the recovery path for a chat that started in the wrong folder, Bot
 * Chats included (they never reach the sidebar's move-to-project). The picker
 * is remote-aware, so a remote gateway browses its own filesystem. A cold tile
 * has no runtime to re-home, and a tile on another gateway would be browsed on
 * the wrong machine, so the item is hidden for both. Disabled while a turn
 * runs: the backend refuses `session.cwd.set` then.
 */
export function useChangeWorkspaceItem(
  changeSessionCwd: (cwd: string, sessionId?: string) => Promise<void>,
  currentCwd: string,
  busy: boolean,
  { focusedOnOtherGateway, focusedRuntimeId, primaryFocused, room }: FocusedTarget
): StatusbarMenuItem {
  const { t } = useI18n()
  const title = t.rightSidebar.changeCwdTitle
  const targetId = primaryFocused ? undefined : focusedRuntimeId || null

  const changeWorkspace = useCallback(async () => {
    const options = {
      defaultPath: currentCwd || undefined,
      directories: true,
      multiple: false,
      title
    }
    try {
      const owner = room?.workspace
      const [dir] = await (owner
        ? selectDesktopPaths(options, { owner: { connectionId: owner.connectionId, profile: owner.profile } })
        : selectDesktopPaths(options))

      if (!dir) {
        return
      }
      if (room) {
        await changeRoomWorkspace(room, dir)
      } else if (!$groupChatInFront.get()) {
        await changeSessionCwd(dir, targetId ?? undefined)
      }
    } catch (error) {
      notifyError(error, t.desktop.cwdChangeFailed)
    }
  }, [changeSessionCwd, currentCwd, room, t.desktop.cwdChangeFailed, targetId, title])

  return useMemo(
    () => ({
      disabled: busy,
      hidden: !room && (targetId === null || focusedOnOtherGateway),
      id: 'change-workspace-path',
      label: title,
      onSelect: () => void changeWorkspace(),
      title: currentCwd ? displayPath(currentCwd) : undefined
    }),
    [busy, changeWorkspace, currentCwd, focusedOnOtherGateway, room, targetId, title]
  )
}
