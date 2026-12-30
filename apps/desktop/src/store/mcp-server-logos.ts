import { atom } from 'nanostores'

import { sanitizeMcpNameComponent } from '@/lib/mcp-cost'

/** Minimal display metadata for one configured MCP server in an owning profile.
 *  Populated from `mcp-health` sweeps and MCP config edits so chat tool rows
 *  never issue per-row config or status RPCs. */
export interface McpServerLogoInfo {
  iconUrl?: string
  iconUrlDark?: string
  url?: string
}

export type McpServerLogoMap = Readonly<Record<string, McpServerLogoInfo>>

const EMPTY_LOGO_MAP: McpServerLogoMap = Object.freeze({})

/** Canonical lookup key matching MCP tool registration (`mcp__<server>__<tool>`). */
export function mcpServerLogoKey(name: string): string {
  return sanitizeMcpNameComponent(name.trim()).toLowerCase()
}

/** Owner key matching `mcp-health`'s `sourceKey` (`connectionId::profile` or `profile`). */
export function mcpServerLogoOwnerKey(
  connectionId: null | string | undefined,
  profile: null | string | undefined
): string {
  const normalizedProfile = (profile ?? '').trim() || 'default'
  const conn = (connectionId ?? '').trim()

  return conn ? `${conn}::${normalizedProfile}` : normalizedProfile
}

export const $mcpServerLogosByOwner = atom<Readonly<Record<string, McpServerLogoMap>>>({})

export function getMcpServerLogosForOwner(ownerKey: string): McpServerLogoMap {
  return $mcpServerLogosByOwner.get()[ownerKey] ?? EMPTY_LOGO_MAP
}

export function setMcpServerLogosForOwner(ownerKey: string, next: McpServerLogoMap): void {
  $mcpServerLogosByOwner.set({
    ...$mcpServerLogosByOwner.get(),
    [ownerKey]: next
  })
}

export function clearMcpServerLogosForOwner(ownerKey: string): void {
  const current = $mcpServerLogosByOwner.get()

  if (!(ownerKey in current)) {
    return
  }

  const next = { ...current }

  delete next[ownerKey]
  $mcpServerLogosByOwner.set(next)
}

export function clearAllMcpServerLogos(): void {
  if (Object.keys($mcpServerLogosByOwner.get()).length > 0) {
    $mcpServerLogosByOwner.set({})
  }
}

export { EMPTY_LOGO_MAP }
