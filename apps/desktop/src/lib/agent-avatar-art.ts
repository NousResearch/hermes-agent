/**
 * The agent avatars' artwork: Figma's 16×16 sheet of 160px cells (DUK4TVmEOoIrej6IJVq6uc, node
 * 17030:3) cut into sixteen 4×4 sub-sheets. The browser decodes a whole image to paint any part of
 * it, so one agent's orb costs one 640px square (1.6 MB decoded) rather than the full 2560px sheet
 * (26 MB). The cuts are lossless and fall on the cell edges.
 */
import { PORTAL_AVATAR_GRID } from '@/store/portal-agent-avatar'

/** Cells along each edge of a sub-sheet, and sub-sheets along each edge of the whole. */
export const AVATAR_SHEET_GRID = 4

const SHEETS = Object.entries(
  import.meta.glob<string>('../assets/agent-avatars/*.webp', { eager: true, import: 'default', query: '?url' })
)
  .sort(([a], [b]) => a.localeCompare(b))
  .map(([, url]) => url)

export interface AgentAvatarArt {
  /** Sub-sheet holding the avatar. */
  url: string
  /** The avatar's cell inside that sub-sheet. */
  column: number
  row: number
}

/** Where avatar `index` (0..255, row by row across the whole artwork) is drawn. */
export function agentAvatarArt(index: number): AgentAvatarArt {
  const column = index % PORTAL_AVATAR_GRID
  const row = Math.floor(index / PORTAL_AVATAR_GRID)
  const sheet = Math.floor(row / AVATAR_SHEET_GRID) * AVATAR_SHEET_GRID + Math.floor(column / AVATAR_SHEET_GRID)

  return { column: column % AVATAR_SHEET_GRID, row: row % AVATAR_SHEET_GRID, url: SHEETS[sheet]! }
}
