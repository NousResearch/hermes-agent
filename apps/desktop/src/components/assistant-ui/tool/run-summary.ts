import { translateNow } from '@/i18n'
import { summarizeShellCommand } from '@/lib/summarize-command'
import { firstStringField } from '@/lib/text'
import { externalServiceIdentity, resolveEffectiveToolNames } from '@/lib/tool-service-logo'

import {
  compactPreview,
  fileEditBasename,
  findFirstUrl,
  hostnameOf,
  isFileEditTool,
  parseMaybeObject,
  toolCallBlocked,
  toolCallFailed
} from './fallback-model'
import { skillActivityTitle } from './skill-activity'

/**
 * The little a summary needs from a tool call, stated structurally so both
 * shapes of tool part satisfy it — the stored `ChatMessagePart` and the live
 * one assistant-ui hands to a renderer.
 */
export interface ToolCallLike {
  args?: unknown
  completedAt?: number
  isError?: boolean
  result?: unknown
  toolCallId?: string
  toolName: string
}

export function isToolCallPart<T extends { type: string }>(part: T): part is Extract<T, { type: 'tool-call' }> {
  return part.type === 'tool-call'
}

type RunCategory =
  | 'analyze'
  | 'blocked'
  | 'browse'
  | 'delegate'
  | 'edit'
  | 'explore'
  | 'interact'
  | 'other'
  | 'read'
  | 'run'
  | 'search'

// Clause order is fixed so the same run always reads the same way, whichever
// category happens to be live.
const CATEGORY_ORDER: readonly RunCategory[] = [
  'edit',
  'explore',
  'search',
  'read',
  'browse',
  'interact',
  'analyze',
  'run',
  'blocked',
  'delegate',
  'other'
]

const CATEGORY_COPY: Record<RunCategory, { noun: [string, string]; past: string; present: string }> = {
  analyze: { noun: ['image', 'images'], past: 'Analyzed', present: 'Analyzing' },
  // A refused command never ran, so it is never counted under "Ran".
  blocked: {
    noun: ['command', 'commands'],
    get past() {
      return translateNow('assistant.tool.actions.blocked')
    },
    get present() {
      return translateNow('assistant.tool.actions.blocked')
    }
  },
  browse: { noun: ['page', 'pages'], past: 'Opened', present: 'Opening' },
  delegate: { noun: ['task', 'tasks'], past: 'Delegated', present: 'Delegating' },
  edit: { noun: ['file', 'files'], past: 'Edited', present: 'Editing' },
  explore: { noun: ['file', 'files'], past: 'Explored', present: 'Exploring' },
  interact: { noun: ['browser action', 'browser actions'], past: 'Performed', present: 'Performing' },
  other: { noun: ['tool', 'tools'], past: 'Used', present: 'Using' },
  read: { noun: ['page', 'pages'], past: 'Read', present: 'Reading' },
  run: { noun: ['command', 'commands'], past: 'Ran', present: 'Running' },
  search: { noun: ['query', 'queries'], past: 'Searched', present: 'Searching' }
}

// Routed by name so a web search never counts as an explored file (#123085).
// Browser tools other than navigation are interaction, not page loads: a
// screenshot or a click fetches nothing, so they must not be counted as pages.
const TOOL_CATEGORY: Record<string, RunCategory> = {
  browser_navigate: 'browse',
  delegate_task: 'delegate',
  execute_code: 'run',
  list_files: 'explore',
  read_file: 'explore',
  search_files: 'explore',
  session_search: 'search',
  terminal: 'run',
  vision_analyze: 'analyze',
  web_extract: 'read',
  web_search: 'search'
}

function toolCategory(toolName: string): RunCategory {
  if (isFileEditTool(toolName)) {
    return 'edit'
  }

  return TOOL_CATEGORY[toolName] ?? (toolName.startsWith('browser_') ? 'interact' : 'other')
}

/** The one call a `tool_call` ran, when the summary has words for it; anything else as it is. */
function summarizedCall(tool: ToolCallLike): ToolCallLike {
  const names = resolveEffectiveToolNames(tool.toolName, tool.args)

  if (tool.toolName !== 'tool_call' || names.length !== 1 || toolCategory(names[0]) === 'other') {
    return tool
  }

  const args = parseMaybeObject(tool.args)
  const call = parseMaybeObject(Array.isArray(args.calls) ? args.calls[0] : args)

  return { ...tool, args: call.arguments ?? tool.args, toolName: names[0] }
}

function callCategory(tool: ToolCallLike): RunCategory {
  const category = toolCategory(tool.toolName)

  return category === 'run' && toolCallBlocked(tool) ? 'blocked' : category
}

/**
 * How many things one call acted on. One call is one thing everywhere except
 * `web_extract`, which takes up to five URLs — counting its calls would report
 * five fetched pages as one.
 */
function unitCount(tool: ToolCallLike): number {
  if (tool.toolName !== 'web_extract') {
    return 1
  }

  const urls = parseMaybeObject(tool.args).urls

  return Array.isArray(urls) && urls.length > 0 ? urls.length : 1
}

function isPending(tool: ToolCallLike): boolean {
  return tool.result === undefined && tool.completedAt === undefined
}

const DRAFTING_KEY: Record<RunCategory, string> = {
  analyze: 'other',
  blocked: 'command',
  browse: 'page',
  delegate: 'delegate',
  edit: 'edit',
  explore: 'lookup',
  interact: 'browser',
  other: 'other',
  read: 'page',
  run: 'command',
  search: 'search'
}

/**
 * How a call reads while the model is still writing it — "Writing command…".
 * Nothing runs yet, so this never borrows the live verb ("Running"): that one
 * belongs to the tool's own row, which appears when the tool starts.
 */
export function toolDraftingLabel(toolName: string, detail?: null | string): string {
  const label = translateNow(`assistant.tool.drafting.${DRAFTING_KEY[toolCategory(toolName)]}`)

  return detail ? `${label} ${detail}` : label
}

/** The thing a tool acted on, as the header should name it. */
function toolTarget(tool: ToolCallLike): string {
  const args = parseMaybeObject(tool.args)
  const category = callCategory(tool)

  if (category === 'run' || category === 'blocked') {
    return summarizeShellCommand(firstStringField(args, ['command', 'code']))
  }

  // A lone search names what its own row names — the quoted query for
  // web_search — so the summary and the rows underneath it read as the same
  // work. The real schema key is `query`; `search_term` is a tolerated legacy
  // spelling.
  if (category === 'search') {
    const query = firstStringField(args, ['query', 'search_term'])

    return query ? `“${compactPreview(query, 48)}”` : ''
  }

  // A page read or a navigation names its host the way its own row does, so a
  // lone extract reads "Read example.com/docs" right above a row saying the
  // same. findFirstUrl walks the args, so the real `urls` list shape and the
  // legacy string-`url` shape both name a host.
  if (category === 'read' || category === 'browse') {
    return hostnameOf(findFirstUrl(args))
  }

  const path = firstStringField(args, ['path', 'file', 'filepath'])

  return path ? fileEditBasename(path) : firstStringField(args, ['query', 'url'])
}

/**
 * One clause per category. A category holding a single thing says what it was
 * ("Edited wiring.tsx"); anything else counts ("explored 3 files"). A settled
 * command is the exception — "ran 5 commands" is the useful reading, and a
 * command line only earns its space while it's the thing you're waiting on.
 */
function clause(category: RunCategory, tools: ToolCallLike[], live: boolean): string {
  const copy = CATEGORY_COPY[category]
  const verb = live ? copy.present : copy.past
  const count = tools.reduce((sum, tool) => sum + unitCount(tool), 0)
  const target = count === 1 && category !== 'interact' ? toolTarget(tools[0]) : ''

  if (target && (live || category !== 'run')) {
    return `${verb} ${target}`
  }

  return `${verb} ${count} ${copy.noun[count === 1 ? 0 : 1]}`
}

function lowerFirst(text: string): string {
  return text.charAt(0).toLowerCase() + text.slice(1)
}

/**
 * Collapse a run of tool calls into the single grey line that stands in for it
 * — "Explored 3 files, ran 5 commands". While the run is live, the category
 * holding its most recent call speaks in the present tense so the line reads as
 * work in progress rather than work already done.
 *
 * Whether the run is `live` is the caller's to say, not something readable off
 * the calls: a call can be left without a result by a turn that ended or an
 * agent that moved on, and a run like that has to read as finished rather than
 * narrate work that stopped happening.
 *
 * A run only ever holds ephemeral activity — file edits and other cards are
 * split out before this sees them (`splitRunItems`), so there is no aggregate
 * diff to report here; each edit carries its own +N/−M on its card.
 */
export function summarizeToolRun(calls: readonly ToolCallLike[], live: boolean): string {
  const tools = calls.map(summarizedCall)
  // Which clause narrates in the present tense: normally the outstanding call,
  // but sequential calls leave gaps where the run is still going and nothing is
  // pending. The most recent call covers these, and it's the one the ticker is
  // showing anyway.
  const narrating = live ? (tools.find(isPending) ?? tools.at(-1)) : undefined
  const liveCategory = narrating ? callCategory(narrating) : null

  const byCategory = new Map<RunCategory, ToolCallLike[]>()
  const skillClauses: string[] = []
  const integrationServices = new Map<string, string>()
  const liveServices = new Set<string>()

  for (const tool of tools) {
    const skill = skillActivityTitle(tool, live)

    if (skill) {
      skillClauses.push(skill)

      continue
    }

    const effectiveNames = resolveEffectiveToolNames(tool.toolName, tool.args)
    const identities = effectiveNames
      .map(name => externalServiceIdentity(name))
      .filter((item): item is NonNullable<typeof item> => item !== null)

    if (identities.length > 0) {
      for (const identity of identities) {
        if (!integrationServices.has(identity.key)) {
          integrationServices.set(identity.key, identity.title)
        }

        if (live && tool === narrating) {
          liveServices.add(identity.key)
        }
      }

      continue
    }

    const category = callCategory(tool)
    const group = byCategory.get(category)

    if (group) {
      group.push(tool)
    } else {
      byCategory.set(category, [tool])
    }
  }

  const integrationClauses = [...integrationServices.entries()].map(([key, title]) =>
    translateNow(liveServices.has(key) ? 'assistant.tool.usingIntegration' : 'assistant.tool.usedIntegration', title)
  )
  const clauses = CATEGORY_ORDER.flatMap(category => {
    const group = byCategory.get(category)

    return group ? [clause(category, group, category === liveCategory)] : []
  })

  const failed = calls.filter(toolCallFailed).length

  if (failed) {
    clauses.push(translateNow('assistant.tool.failedCalls', failed))
  }

  return [...integrationClauses, ...skillClauses, ...clauses]
    .map((text, index) => (index === 0 ? text : lowerFirst(text)))
    .join(', ')
}
