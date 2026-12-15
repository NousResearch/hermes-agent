// Per-tool MCP gating. A server's optional `tools.include` (whitelist) /
// `tools.exclude` (denylist) decide which discovered tools the agent registers
// — `include` wins, no filter means all. Mirrors `_register_server_tools` in
// `tools/mcp/client.py`.

export interface McpToolsFilter {
  exclude?: string[]
  include?: string[]
}

type ServerConfig = Record<string, unknown>

const asNames = (value: unknown): string[] | undefined =>
  Array.isArray(value) ? value.filter((v): v is string => typeof v === 'string') : undefined

const toolsObject = (server: ServerConfig | null | undefined): Record<string, unknown> => {
  const tools = server?.tools

  return tools && typeof tools === 'object' && !Array.isArray(tools) ? (tools as Record<string, unknown>) : {}
}

export function readToolsFilter(server: ServerConfig | null | undefined): McpToolsFilter {
  const tools = toolsObject(server)

  return { exclude: asNames(tools.exclude), include: asNames(tools.include) }
}

const isGlob = (entry: string) => /[*?[]/.test(entry)

// Python's fnmatch.translate, case-sensitive: `*`, `?`, `[seq]`, `[!seq]`; an unclosed `[` is literal.
function globToRegExp(glob: string): RegExp {
  let out = ''

  for (let i = 0; i < glob.length; i++) {
    const ch = glob[i]

    if (ch === '*') {
      out += '[\\s\\S]*'
    } else if (ch === '?') {
      out += '[\\s\\S]'
    } else if (ch === '[') {
      let j = i + 1

      if (glob[j] === '!') {
        j++
      }

      if (glob[j] === ']') {
        j++
      }

      while (j < glob.length && glob[j] !== ']') {
        j++
      }

      if (j >= glob.length) {
        out += '\\['
      } else {
        let body = glob.slice(i + 1, j).replace(/\\/g, '\\\\')

        if (body.startsWith('!')) {
          body = `^${body.slice(1)}`
        } else if (body.startsWith('^')) {
          body = `\\${body}`
        }

        out += `[${body}]`
        i = j
      }
    } else {
      out += ch.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    }
  }

  return new RegExp(`^(?:${out})$`)
}

/** Same rule as `tools/mcp/schema.py::matches_name_filter`: exact names, or `*`/`?`/`[` globs (case-sensitive). */
export function matchesNameFilter(name: string, entries: readonly string[] | undefined): boolean {
  return (entries ?? []).some(entry => entry === name || (isGlob(entry) && globToRegExp(entry).test(name)))
}

export function isToolEnabled(server: ServerConfig | null | undefined, name: string): boolean {
  const { exclude, include } = readToolsFilter(server)

  // An explicit `include` (even []) is a whitelist — the runtime registers nothing for `[]`
  // (tools/mcp/registration.py), so the desktop must not show every tool as enabled (#12865).
  if (include !== undefined) {
    return matchesNameFilter(name, include)
  }

  return !matchesNameFilter(name, exclude)
}

// Toggle one tool, preserving the config's mode (include if the key is present, even empty, else
// an exclude denylist). An emptied exclude is dropped; an emptied include is kept (block-all).
export function toggleToolInServer(server: ServerConfig, name: string): ServerConfig {
  const { exclude, include } = readToolsFilter(server)
  const key = include !== undefined ? 'include' : 'exclude'
  const current = (key === 'include' ? include : exclude) ?? []
  const names = current.includes(name) ? current.filter(n => n !== name) : [...current, name]
  const tools = { ...toolsObject(server) }

  if (key === 'include') {
    tools.include = names
  } else if (names.length) {
    tools.exclude = names
  } else {
    delete tools.exclude
  }

  const next = { ...server }

  if (Object.keys(tools).length) {
    next.tools = tools
  } else {
    delete next.tools
  }

  return next
}

export type ToolsFilterMode = 'exclude' | 'include'

// Writes the on/off set in the config's current mode, or in `mode` when given: `include` is an allowlist,
// so a tool the server adds later stays off until turned on; `exclude` turns new tools on automatically.
export function setDisabledTools(
  server: ServerConfig,
  disabled: string[],
  discovered: string[],
  mode?: ToolsFilterMode
) {
  const { exclude, include } = readToolsFilter(server)
  // A discovered tool a stored exclude glob blocks stays off whatever the caller passed: rewriting the
  // denylist as an allowlist must not turn on what `delete_*` kept off.
  const allowlist = mode === undefined ? include !== undefined : mode === 'include'
  const globs = allowlist && include === undefined ? (exclude ?? []).filter(isGlob) : []
  const off = new Set([...disabled, ...discovered.filter(name => matchesNameFilter(name, globs))])
  const seen = new Set(discovered)
  const tools = { ...toolsObject(server) }
  const kept = (stored: string[] | undefined) => (stored ?? []).filter(name => !seen.has(name))

  if (allowlist) {
    delete tools.exclude
    // An include entry that covers a discovered tool is replaced by the explicit on-set; keeping a glob
    // like `read_*` would turn back on a `read_x` the user just switched off.
    const extra = kept(include).filter(entry => !discovered.some(name => matchesNameFilter(name, [entry])))
    tools.include = [...discovered.filter(name => !off.has(name)), ...extra]
  } else {
    delete tools.include

    const names = [...discovered.filter(name => off.has(name)), ...kept(exclude)]

    if (names.length) {
      tools.exclude = names
    } else {
      delete tools.exclude
    }
  }

  const next = { ...server }

  if (Object.keys(tools).length) {
    next.tools = tools
  } else {
    delete next.tools
  }

  return next
}

/** `entry` with its include/exclude replaced by `filter`; other `tools` keys (resources, prompts) are kept. */
export function withToolsFilter(entry: ServerConfig, filter: McpToolsFilter): ServerConfig {
  const tools = { ...toolsObject(entry) }

  delete tools.include
  delete tools.exclude

  if (filter.include !== undefined) {
    tools.include = filter.include
  }

  if (filter.exclude !== undefined) {
    tools.exclude = filter.exclude
  }

  return { ...entry, tools }
}

export const countEnabledTools = (server: ServerConfig | null | undefined, names: string[]): number =>
  names.filter(name => isToolEnabled(server, name)).length
