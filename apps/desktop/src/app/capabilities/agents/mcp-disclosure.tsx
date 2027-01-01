import type { AgentMcpServerDecl } from '@/api/profiles'

import { useMarketCopy } from './market-copy'

const VARIABLE = /\$\{([^}]+)\}/g

/** Show invisible and direction-changing characters as escapes, so the text reads as it runs. */
const visible = (text: string) =>
  text.replace(/[\p{C}\p{Zl}\p{Zp}]/gu, char => `\\u{${char.codePointAt(0)!.toString(16)}}`)

const quoted = (arg: string) => (/^[\w@%+=:,./-]+$/.test(arg) ? arg : `'${arg.replaceAll("'", `'"'"'`)}'`)

const strings = (value: unknown) =>
  value && typeof value === 'object' ? Object.values(value).filter(item => typeof item === 'string') : []

/** Sorted unique `${NAME}` variables referenced in a server's headers or env map. */
export function mcpServerEnvNames(server: AgentMcpServerDecl): string[] {
  const values = [...strings(server.headers), ...strings(server.env)]
  return [...new Set(values.flatMap(value => [...value.matchAll(VARIABLE)].map(match => match[1])))].sort()
}

/** What an MCP server runs or connects to once it is on, and the variables it is given.
 * Shown wherever the server is listed, so people read it before they turn it on. */
export function McpDisclosure({ server }: { server: AgentMcpServerDecl }) {
  const copy = useMarketCopy()
  const { command, url } = server
  if (!command && !url) {
    return null
  }
  const sent = mcpServerEnvNames(server)
  return (
    <div className="market-server">
      {command ? copy.runs : copy.connects}{' '}
      <code dir="ltr">{visible(command ? [command, ...strings(server.args)].map(quoted).join(' ') : url!)}</code>
      {sent.length > 0 && (
        <div>
          {copy.sends} <code dir="ltr">{visible(sent.join(', '))}</code>
        </div>
      )}
    </div>
  )
}
