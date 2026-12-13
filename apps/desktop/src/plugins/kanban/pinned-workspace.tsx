/**
 * Pinned boards are independent main-strip tabs, the same surface as a chat
 * tab (`host.openWorkspace`, center-docked into the workspace zone). Each tab
 * is locked to its slug so two mounted boards do not share `$boardSlug`.
 *
 * Closing the tab unpins. Unpinning closes the tab. A connection switch drops
 * tabs that belong to the gateway just left: REST follows the active
 * connection, so a leftover tab would paint the wrong board.
 */

import { host, useQuery } from '@hermes/plugin-sdk'
import { useEffect } from 'react'

import { $pinnedBoards, boardsKey, fetchBoards, kanbanConnectionScope, setBoardPinned, useKanbanScope } from './api'
import { KanbanBoardPage } from './board'
import { BoardScope } from './board-scope'
import { workspaceTabsAvailable } from './workspace-tabs-available'

const TAB_PREFIX = 'kanban-board'

export function boardTabId(scope: string, slug: string): string {
  return `${TAB_PREFIX}:${scope}:${slug}`
}

const openTabs = new Map<string, { close: () => void; title: string }>()
let closing = false
let titles: Record<string, string> = {}

function slugOf(id: string, scope: string): string | null {
  const prefix = `${TAB_PREFIX}:${scope}:`

  return id.startsWith(prefix) ? id.slice(prefix.length) : null
}

/** Open, front, or retitle one tab per pinned slug on the active connection.
 *  Tabs for any other connection are closed. No-op without `openWorkspace`. */
export function syncPinnedWorkspaceTabs(next?: Record<string, string>): void {
  if (next) {
    titles = next
  }

  if (!workspaceTabsAvailable()) {
    return
  }

  const scope = kanbanConnectionScope()
  const wanted = new Set($pinnedBoards.get())

  for (const [id, tab] of [...openTabs]) {
    const slug = slugOf(id, scope)

    if (slug && wanted.has(slug)) {
      continue
    }

    openTabs.delete(id)
    closing = true

    try {
      tab.close()
    } finally {
      closing = false
    }
  }

  for (const slug of wanted) {
    const id = boardTabId(scope, slug)
    const title = titles[slug] || slug
    const current = openTabs.get(id)

    if (current?.title === title) {
      continue
    }

    const close = host.openWorkspace(id, {
      dock: { pane: 'workspace', pos: 'center' },
      minWidth: '20rem',
      onClose: () => {
        openTabs.delete(id)

        if (!closing) {
          setBoardPinned(slug, false)
        }
      },
      render: () => (
        <BoardScope board={slug}>
          <KanbanBoardPage />
        </BoardScope>
      ),
      title
    })

    openTabs.set(id, { close, title })
  }
}

/** Keep the strip in step with persisted pins. Returns a disposer. */
export function installPinnedWorkspaceTabs(): () => void {
  syncPinnedWorkspaceTabs()
  const stop = $pinnedBoards.listen(() => syncPinnedWorkspaceTabs())

  return () => {
    stop()
    closing = true

    try {
      for (const tab of openTabs.values()) {
        tab.close()
      }
    } finally {
      openTabs.clear()
      closing = false
    }
  }
}

/** Test-only: drop bookkeeping without closing (the mock close is asserted separately). */
export function resetPinnedWorkspaceTabs(): void {
  openTabs.clear()
  titles = {}
  closing = false
}

/** Names arrive with the board list. Mounted for the life of the plugin so a
 *  pin opened before the page does still gets its board name. */
export function PinnedWorkspaceSync() {
  const scope = useKanbanScope()
  const { data } = useQuery({ queryFn: fetchBoards, queryKey: boardsKey(scope), staleTime: 30_000 })

  useEffect(() => {
    if (!data) {
      return
    }

    syncPinnedWorkspaceTabs(
      Object.fromEntries(
        data.boards.map((board: { name?: string; slug: string }) => [board.slug, board.name || board.slug])
      )
    )
  }, [data])

  return null
}
