import { useStore } from '@nanostores/react'
import type { ComponentProps, MutableRefObject } from 'react'

import { useStoresSelector } from '@/lib/use-session-slice'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { toggleReview } from '@/store/review'
import { $botChatSessionIds, $sessionStates, $sessionTiles, isBotChatSession } from '@/store/session-states'

import { useComposerBranch } from './hooks/use-composer-branch'
import { useComposerScope } from './scope'
import { CodingStatusRow } from './status-stack/coding-row'
import { StatusDrawerContent } from './status-stack/drawer'

interface ComposerCodingRowOptions {
  clearDraft: () => void
  cwd: string | null | undefined
  draftRef: MutableRefObject<string>
  guidedChat: boolean
  /** Runs before an action that takes the user out of the composer (the review pane, a worktree). */
  onLeave?: () => void
  sessionId: string | null | undefined
}

interface ComposerCodingStatusProps extends Omit<ComposerCodingRowOptions, 'onLeave'> {
  collapsed: boolean
  id: string
}

/** The coding row's props for this composer: repo actions follow its scope and carry its draft into
 *  a worktree. Null where the composer shows no repo row (the setup chat, simplified chrome). Shared
 *  by the status drawer and the compact controls sheet, which wrap the row differently. */
export function useComposerCodingRow({
  clearDraft,
  cwd,
  draftRef,
  guidedChat,
  onLeave,
  sessionId
}: ComposerCodingRowOptions): ComponentProps<typeof CodingStatusRow> | null {
  const scope = useComposerScope()
  const showsAdvancedChrome = useStore($showsAdvancedChrome)

  const botChat = useStoresSelector([$botChatSessionIds, $sessionStates, $sessionTiles], () =>
    isBotChatSession(sessionId)
  )

  const { handleBranchOff, handleConvertBranch, handleListBranches, handleSwitchBranch, openInWorktree } =
    useComposerBranch({ clearDraft, cwd, draftRef })

  if (guidedChat || !showsAdvancedChrome) {
    return null
  }

  return {
    onBranchOff: handleBranchOff,
    onConvertBranch: handleConvertBranch,
    onListBranches: handleListBranches,
    // Tiles review their own worktree; main follows the active session.
    onOpen: () => {
      onLeave?.()
      toggleReview(scope.target === 'main' ? null : (cwd ?? null), scope.target)
    },
    onOpenWorktree: path => {
      onLeave?.()
      openInWorktree(path)
    },
    onSwitchBranch: handleSwitchBranch,
    // Companion chats have no repo: hide the row and avoid git/GitHub probes.
    repoPath: botChat ? undefined : cwd,
    sessionId
  }
}

export function ComposerCodingStatus({ collapsed, id, ...options }: ComposerCodingStatusProps) {
  const row = useComposerCodingRow(options)

  if (!row) {
    return null
  }

  return (
    <StatusDrawerContent collapsed={collapsed} id={id}>
      <CodingStatusRow {...row} />
    </StatusDrawerContent>
  )
}
