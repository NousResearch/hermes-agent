import { parseMaybeObject } from './fallback-model'

type MemoryOperation = 'recall' | 'reflect' | 'remove' | 'save' | 'update'

export interface MemoryActivityInfo {
  /** Human-readable provider badge (e.g. "Built-in", "Hindsight", "Honcho", "Mem0"). */
  provider: string
  /** Whether this is the built-in MEMORY.md / USER.md store vs an external memory provider. */
  builtin: boolean
  /** Optional target file or scope (e.g. "MEMORY.md", "USER.md"). */
  target?: string
  /** High-level operation verb for UI tone and summary. */
  operation: MemoryOperation
}

const EXTERNAL_PROVIDER_PREFIXES: readonly { label: string; pattern: RegExp }[] = [
  { label: 'Hindsight', pattern: /^(?:mcp__)?hindsight[_-]/i },
  { label: 'Honcho', pattern: /^(?:mcp__)?honcho[_-]/i },
  { label: 'Mem0', pattern: /^(?:mcp__)?mem0[_-]/i },
  { label: 'Supermemory', pattern: /^(?:mcp__)?supermemory[_-]/i },
  { label: 'Obsidian', pattern: /^(?:mcp__)?obsidian[_-](?:memory|reflect|recall|save|search)/i },
  { label: 'ByteRover', pattern: /^(?:mcp__)?byterover[_-]/i },
  { label: 'Zep', pattern: /^(?:mcp__)?zep[_-]/i },
  { label: 'Letta', pattern: /^(?:mcp__)?letta[_-]/i }
]

const GENERIC_MEMORY_TOOLS = new Set([
  'memory',
  'memory_add',
  'memory_delete',
  'memory_recall',
  'memory_reflect',
  'memory_remove',
  'memory_retain',
  'memory_save',
  'memory_search',
  'memory_update',
  'recall',
  'reflect',
  'retain'
])

function formatProviderName(raw: string): string {
  const trimmed = raw.trim()

  if (!trimmed || /^(builtin|default|local|none)$/i.test(trimmed)) {
    return 'Built-in'
  }

  return trimmed
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, letter => letter.toUpperCase())
}

function inferOperation(toolName: string, action?: string): MemoryOperation {
  const token = `${toolName} ${action ?? ''}`.toLowerCase().replace(/[_-]+/g, ' ')

  if (/\b(remove|delete|forget|clear)\b/.test(token)) {
    return 'remove'
  }

  if (/\b(reflect|consolidate|summarize)\b/.test(token)) {
    return 'reflect'
  }

  if (/\b(recall|search|query|get|read|list|fetch)\b/.test(token)) {
    return 'recall'
  }

  if (/\b(replace|update|edit|patch)\b/.test(token)) {
    return 'update'
  }

  return 'save'
}

export function isMemoryTool(toolName: string): boolean {
  const normalized = toolName.trim().toLowerCase()

  if (!normalized) {
    return false
  }

  if (GENERIC_MEMORY_TOOLS.has(normalized) || normalized.startsWith('memory_')) {
    return true
  }

  return EXTERNAL_PROVIDER_PREFIXES.some(entry => entry.pattern.test(normalized))
}

/**
 * Extract structured memory provider & target metadata for a tool call so the
 * Activity Log can render a distinct built-in (`MEMORY.md` / `USER.md`) or
 * external memory provider pill right next to the tool row.
 */
export function detectMemoryActivity(
  toolName: string,
  args?: unknown,
  activeProvider?: null | string
): MemoryActivityInfo | null {
  if (!isMemoryTool(toolName)) {
    return null
  }

  const normalized = toolName.trim().toLowerCase()
  const record = parseMaybeObject(args)
  const action = typeof record.action === 'string' ? record.action : undefined
  const operation = inferOperation(normalized, action)

  if (normalized === 'memory') {
    const rawTarget = typeof record.target === 'string' ? record.target.trim().toLowerCase() : ''
    const target = rawTarget === 'user' ? 'USER.md' : rawTarget === 'memory' ? 'MEMORY.md' : 'MEMORY.md'

    return {
      builtin: true,
      operation,
      provider: 'Built-in',
      target
    }
  }

  const matched = EXTERNAL_PROVIDER_PREFIXES.find(entry => entry.pattern.test(normalized))

  if (matched) {
    return {
      builtin: false,
      operation,
      provider: matched.label
    }
  }

  const providerLabel = activeProvider ? formatProviderName(activeProvider) : 'Memory'

  return {
    builtin: providerLabel === 'Built-in',
    operation,
    provider: providerLabel
  }
}
