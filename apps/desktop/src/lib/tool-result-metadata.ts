import { parseExactJson } from '@/lib/json-precision'

/** Gateway display hints are not the tool's result. Keep them off the raw
 * payload so summaries cannot overwrite evidence, including false/null/"". */
export interface ToolResultMetadata {
  duration_s?: number
  error?: string | boolean
  inline_diff?: string
  message?: string
  preview?: string
  summary?: string
  todos?: unknown
  /** Live-only MCP App view capability (absent after a history reload). */
  mcp_app?: McpAppRef
}

/** `tool.complete`'s `mcp_app`: an unguessable per-view token and the UI resource it renders. */
export interface McpAppRef {
  resource_uri: string
  view_token: string
}

export function mcpAppRef(value: unknown): McpAppRef | undefined {
  if (!value || typeof value !== 'object') {
    return undefined
  }

  const record = value as Record<string, unknown>

  return typeof record.view_token === 'string' && record.view_token !== '' && typeof record.resource_uri === 'string'
    ? { resource_uri: record.resource_uri, view_token: record.view_token }
    : undefined
}

export interface ToolResultSource {
  result?: unknown
  toolResultMetadata?: ToolResultMetadata
}

/** A derived record for existing presentation code; never stored as the result. */
export function toolResultRecord(source: ToolResultSource): Record<string, unknown> {
  let value = source.result

  if (typeof value === 'string') {
    try {
      value = parseExactJson(value)
    } catch {
      value = undefined
    }
  }

  const record = value && typeof value === 'object' && !Array.isArray(value) ? value : {}

  // Authoritative result fields win over fallible/abbreviated display hints.
  return { ...source.toolResultMetadata, ...record }
}

/** The event's own account of a failure, for calls whose result carries none. */
export function envelopeErrorText(metadata: ToolResultMetadata | undefined): string {
  const text = typeof metadata?.error === 'string' ? metadata.error : metadata?.message

  return text?.trim() ?? ''
}
