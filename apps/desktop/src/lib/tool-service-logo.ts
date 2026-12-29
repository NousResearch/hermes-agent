import type { ConnectorLogoSubject } from '@/components/ui/connector-logo'
import { connectorIconUrl, connectorTitle, connectorToolName } from '@/lib/connector-tools'
import type { McpServerLogoInfo } from '@/store/mcp-server-logos'

/** Parse an MCP tool name (`mcp__<server>__<tool>`), mirroring `connectorToolName`. */
export function mcpToolName(name: string): { action: string; server: string } | null {
  const match = /^mcp__([a-z0-9_-]+)__(.+)$/i.exec(name)

  return match ? { action: match[2].replace(/_/g, ' ').toLowerCase(), server: match[1] } : null
}

/** Hermes-native session/agent/platform tools that wear the Hermes wing mark. */
const HERMES_NATIVE_TOOLS = new Set([
  'cronjob',
  'cronjob_manage',
  'delegate_task',
  'desktop_project',
  'manage_connections',
  'session_search',
  'session_search_recall',
  'skill_manage',
  'skill_view',
  'skills_list'
])

export function isHermesNativeTool(name: string): boolean {
  return HERMES_NATIVE_TOOLS.has(name) || name.startsWith('kanban_') || name.startsWith('hermes_')
}

export interface ServiceToolLabels {
  done: string
  pending: string
}

const HERMES_TOOL_LABELS: Readonly<Record<string, ServiceToolLabels>> = {
  cronjob: { done: 'Updated scheduled jobs', pending: 'Updating scheduled jobs' },
  cronjob_manage: { done: 'Updated scheduled jobs', pending: 'Updating scheduled jobs' },
  delegate_task: { done: 'Delegated a task', pending: 'Delegating a task' },
  desktop_project: { done: 'Updated workspace', pending: 'Updating workspace' },
  kanban_attach: { done: 'Attached a file to a task', pending: 'Attaching a file to a task' },
  kanban_attach_url: { done: 'Attached a link to a task', pending: 'Attaching a link to a task' },
  kanban_attachments: { done: 'Checked task attachments', pending: 'Checking task attachments' },
  kanban_block: { done: 'Blocked a task', pending: 'Blocking a task' },
  kanban_comment: { done: 'Commented on a task', pending: 'Commenting on a task' },
  kanban_complete: { done: 'Completed a task', pending: 'Completing a task' },
  kanban_create: { done: 'Created a task', pending: 'Creating a task' },
  kanban_heartbeat: { done: 'Updated task progress', pending: 'Updating task progress' },
  kanban_link: { done: 'Linked tasks', pending: 'Linking tasks' },
  kanban_list: { done: 'Checked tasks', pending: 'Checking tasks' },
  kanban_request_changes: { done: 'Requested task changes', pending: 'Requesting task changes' },
  kanban_request_review: { done: 'Requested task review', pending: 'Requesting task review' },
  kanban_schedule: { done: 'Scheduled a task', pending: 'Scheduling a task' },
  kanban_show: { done: 'Opened a task', pending: 'Opening a task' },
  kanban_unblock: { done: 'Unblocked a task', pending: 'Unblocking a task' },
  manage_connections: { done: 'Checked connections', pending: 'Checking connections' },
  session_search: { done: 'Searched past chats', pending: 'Searching past chats' },
  session_search_recall: { done: 'Searched past chats', pending: 'Searching past chats' },
  skill_manage: { done: 'Updated a skill', pending: 'Updating a skill' },
  skill_view: { done: 'Loaded a skill', pending: 'Loading a skill' },
  skills_list: { done: 'Checked skills', pending: 'Checking skills' }
}

export function hermesNativeToolLabels(name: string): ServiceToolLabels | null {
  return HERMES_TOOL_LABELS[name] ?? null
}

/** Display name of the external integration a tool belongs to, or `null`. */
export function externalServiceTitle(name: string): string | null {
  const connector = connectorToolName(name)

  if (connector) {
    return connectorTitle(connector.connector)
  }

  const mcp = mcpToolName(name)

  return mcp ? connectorTitle(mcp.server) : null
}

/** Common action verbs conjugated into natural present/past-tense states. */
const ACTION_VERBS: Readonly<Record<string, readonly [pending: string, done: string]>> = {
  add: ['Adding', 'Added'],
  archive: ['Archiving', 'Archived'],
  assign: ['Assigning', 'Assigned'],
  cancel: ['Cancelling', 'Cancelled'],
  check: ['Checking', 'Checked'],
  close: ['Closing', 'Closed'],
  comment: ['Commenting on', 'Commented on'],
  create: ['Creating', 'Created'],
  delete: ['Deleting', 'Deleted'],
  deploy: ['Deploying', 'Deployed'],
  download: ['Downloading', 'Downloaded'],
  edit: ['Editing', 'Edited'],
  export: ['Exporting', 'Exported'],
  fetch: ['Fetching', 'Fetched'],
  find: ['Finding', 'Found'],
  get: ['Reading', 'Read'],
  invite: ['Inviting', 'Invited'],
  list: ['Listing', 'Listed'],
  merge: ['Merging', 'Merged'],
  move: ['Moving', 'Moved'],
  open: ['Opening', 'Opened'],
  patch: ['Updating', 'Updated'],
  post: ['Posting', 'Posted'],
  publish: ['Publishing', 'Published'],
  query: ['Querying', 'Queried'],
  react: ['Reacting to', 'Reacted to'],
  read: ['Reading', 'Read'],
  remove: ['Removing', 'Removed'],
  reply: ['Replying to', 'Replied to'],
  review: ['Reviewing', 'Reviewed'],
  run: ['Running', 'Ran'],
  schedule: ['Scheduling', 'Scheduled'],
  search: ['Searching', 'Searched'],
  send: ['Sending', 'Sent'],
  set: ['Setting', 'Set'],
  share: ['Sharing', 'Shared'],
  start: ['Starting', 'Started'],
  stop: ['Stopping', 'Stopped'],
  sync: ['Syncing', 'Synced'],
  trigger: ['Triggering', 'Triggered'],
  update: ['Updating', 'Updated'],
  upload: ['Uploading', 'Uploaded'],
  write: ['Writing', 'Wrote']
}

function conjugateAction(phrase: string): ServiceToolLabels {
  const words = phrase.split(/\s+/).filter(Boolean)

  if (words.length === 0) {
    return { done: '', pending: '' }
  }

  const head = words[0]!.toLowerCase()
  const rest = words.slice(1).join(' ')
  const pair = ACTION_VERBS[head]

  if (pair) {
    const [pendingVerb, doneVerb] = pair

    return {
      done: rest ? `${doneVerb} ${rest}` : doneVerb,
      pending: rest ? `${pendingVerb} ${rest}` : pendingVerb
    }
  }

  const fallback = phrase[0]!.toUpperCase() + phrase.slice(1)

  return { done: fallback, pending: fallback }
}

/**
 * Format clean, jargon-free present/past-tense labels for a connector or MCP
 * tool call (`connectors__slack__send_message` → `Slack · Sending message` /
 * `Slack · Sent message`, `mcp__linear__list_issues` → `Linear · Listing issues`
 * / `Linear · Listed issues`). Never exposes `connectors__` or `mcp__` prefixes.
 */
export function formatServiceToolLabels(name: string): ServiceToolLabels | null {
  const connector = connectorToolName(name)
  const parsed = connector
    ? { action: connector.action, service: connector.connector }
    : (() => {
        const mcp = mcpToolName(name)

        return mcp ? { action: mcp.action, service: mcp.server } : null
      })()

  if (!parsed) {
    return null
  }

  const serviceTitle = connectorTitle(parsed.service)
  const servicePrefix = `${parsed.service.replace(/[-_]+/g, ' ').toLowerCase()} `
  const rawAction = parsed.action.replace(/[-_]+/g, ' ').trim().toLowerCase()
  const trimmedAction = rawAction.startsWith(servicePrefix) ? rawAction.slice(servicePrefix.length).trim() : rawAction
  const conjugated = conjugateAction(trimmedAction)

  return {
    done: conjugated.done ? `${serviceTitle} · ${conjugated.done}` : serviceTitle,
    pending: conjugated.pending ? `${serviceTitle} · ${conjugated.pending}` : serviceTitle
  }
}

export interface ToolInputEntry {
  key: string
  multiline: boolean
  value: string
}

function parseArgsObject(args: unknown): Record<string, unknown> | null {
  if (args && typeof args === 'object' && !Array.isArray(args)) {
    return args as Record<string, unknown>
  }

  if (typeof args === 'string') {
    const trimmed = args.trim()

    if (!trimmed.startsWith('{')) {
      return null
    }

    try {
      const parsed = JSON.parse(trimmed)

      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : null
    } catch {
      return null
    }
  }

  return null
}

/**
 * Extract compact, readable `key / value` input entries for an expanded
 * service or Hermes-native tool call so clicking a row immediately reveals
 * what was queried or sent.
 */
export function toolInputEntries(args: unknown): ToolInputEntry[] {
  const record = parseArgsObject(args)

  if (!record) {
    return []
  }

  const entries: ToolInputEntry[] = []

  for (const [key, raw] of Object.entries(record)) {
    if (raw === undefined || raw === null || raw === '') {
      continue
    }

    if (typeof raw === 'string') {
      const trimmed = raw.trim()

      if (!trimmed) {
        continue
      }

      entries.push({ key, multiline: trimmed.includes('\n'), value: trimmed })

      continue
    }

    if (typeof raw === 'number' || typeof raw === 'boolean') {
      entries.push({ key, multiline: false, value: String(raw) })

      continue
    }

    try {
      const formatted = JSON.stringify(raw, null, 2)

      if (formatted && formatted !== '{}' && formatted !== '[]') {
        entries.push({ key, multiline: formatted.includes('\n'), value: formatted })
      }
    } catch {
      entries.push({ key, multiline: false, value: String(raw) })
    }
  }

  return entries
}

const PRIMARY_TARGET_KEYS = [
  'channel',
  'repo',
  'repository',
  'team',
  'project',
  'worker',
  'script_name',
  'dashboard',
  'query',
  'q',
  'issue',
  'issue_id',
  'pr',
  'pull_number',
  'task_id',
  'path',
  'url',
  'title',
  'name'
] as const

/**
 * Short inline target hint for a collapsed service/Hermes tool row
 * (e.g. `#releases`, `ENG`, `edge-router`, `error_rate_5m`).
 */
export function toolPrimaryTarget(args: unknown): string | null {
  const record = parseArgsObject(args)

  if (!record) {
    return null
  }

  for (const key of PRIMARY_TARGET_KEYS) {
    const raw = record[key]

    if (typeof raw === 'string') {
      const singleLine = raw.trim().replace(/\s+/g, ' ')

      if (singleLine && singleLine.length <= 64) {
        return singleLine
      }
    } else if (typeof raw === 'number') {
      return String(raw)
    }
  }

  return null
}

/**
 * Natural headline for a folded multi-tool run that used external integrations
 * (e.g. `Used Slack`, `Used Slack and Linear`, `Used Slack, Linear, and 4 more`).
 */
export function formatIntegrationRunHeadline(toolNames: readonly string[]): string | null {
  const services: string[] = []

  for (const name of toolNames) {
    const title = externalServiceTitle(name)

    if (title && !services.includes(title)) {
      services.push(title)
    }
  }

  if (services.length === 0) {
    return null
  }

  if (services.length === 1) {
    return `Used ${services[0]}`
  }

  if (services.length === 2) {
    return `Used ${services[0]} and ${services[1]}`
  }

  return `Used ${services[0]}, ${services[1]}, and ${services.length - 2} more`
}

export function formatServiceToolTitle(name: string): string | null {
  return formatServiceToolLabels(name)?.done ?? null
}

/**
 * Resolve the external or Hermes-native service subject for a chat tool row,
 * or `null` for standard local tools (`terminal`, `read_file`, `web_search`, …).
 */
export function toolServiceSubject(
  toolName: string,
  innerToolName: string | undefined,
  mcpServers: Readonly<Record<string, McpServerLogoInfo>> = {}
): ConnectorLogoSubject | null {
  const effective = innerToolName || toolName

  if (isHermesNativeTool(effective)) {
    return {
      hermes: true,
      name: 'hermes',
      title: 'Hermes'
    }
  }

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
