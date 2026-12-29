import type { ConnectorLogoSubject } from '@/components/ui/connector-logo'
import { connectorIconUrl, connectorTitle, connectorToolName } from '@/lib/connector-tools'
import type { McpServerLogoInfo } from '@/store/mcp-server-logos'

/** Parse an MCP tool name (`mcp__<server>__<tool>`), mirroring `connectorToolName`. */
export function mcpToolName(name: string): { action: string; server: string } | null {
  const match = /^mcp__([a-z0-9_-]+)__(.+)$/i.exec(name)

  return match ? { action: match[2].replace(/_/g, ' ').toLowerCase(), server: match[1] } : null
}

/**
 * Resolve the external service subject for a chat tool row, or `null` for
 * built-in local tools (`terminal`, `read_file`, `web_search`, …).
 *
 * Accepts both direct tool names (`connectors__slack__send_message`,
 * `mcp__linear__list_issues`) and `tool_call` batches via `innerToolName`.
 */
export function toolServiceSubject(
  toolName: string,
  innerToolName: string | undefined,
  mcpServers: Readonly<Record<string, McpServerLogoInfo>> = {}
): ConnectorLogoSubject | null {
  const effective = innerToolName || toolName

  const connector = connectorToolName(effective)

  if (connector) {
    return {
      iconUrl: connectorIconUrl(connector.connector),
      name: connector.connector,
      title: connectorTitle(connector.connector)
    }
  }

  const mcp = mcpToolName(effective)

  if (mcp) {
    const meta = mcpServers[mcp.server.toLowerCase()]

    return {
      iconUrl: meta?.iconUrl,
      name: mcp.server,
      title: connectorTitle(mcp.server),
      url: meta?.url
    }
  }

  return null
}
