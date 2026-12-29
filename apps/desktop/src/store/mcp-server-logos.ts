import { atom } from 'nanostores'

/** Minimal display metadata for one configured MCP server in the active profile.
 *  Populated from the existing `mcp-health` sweep so tool rows in chat never
 *  issue per-row config or status RPCs. */
export interface McpServerLogoInfo {
  iconUrl?: string
  iconUrlDark?: string
  url?: string
}

export const $mcpServerLogos = atom<Readonly<Record<string, McpServerLogoInfo>>>({})

export function setMcpServerLogos(next: Readonly<Record<string, McpServerLogoInfo>>): void {
  $mcpServerLogos.set(next)
}

export function clearMcpServerLogos(): void {
  if (Object.keys($mcpServerLogos.get()).length > 0) {
    $mcpServerLogos.set({})
  }
}
