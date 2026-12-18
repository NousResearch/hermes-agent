import { createContext, type ReactNode, useContext } from 'react'

/** A pinned workspace tab locks its subtree to one board. Absent means the
 *  page follows `$boardSlug`, which is the single full-page selection. */
const BoardScopeContext = createContext<string | undefined>(undefined)

export function BoardScope({ board, children }: { board: string; children: ReactNode }) {
  return <BoardScopeContext.Provider value={board}>{children}</BoardScopeContext.Provider>
}

/** The tab's board, or undefined to follow the global selection. */
export function useScopedBoard(): string | undefined {
  return useContext(BoardScopeContext)
}
