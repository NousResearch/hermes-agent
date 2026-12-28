import { resolveAgentSettingsSection } from '../agent-settings/settings-routes'
import { SETTINGS_ROUTE } from '../routes'

import { configSubpageForField } from './config-subpages'
import { SECTIONS } from './constants'

/**
 * What `::setting{key="…"}` may draw in a chat reply. The key is model output, and a page or file the
 * agent read can talk it into any key, so this fails safe: a live control only for the keys listed
 * here, a link to the Settings page for every other key that page has, nothing for the rest.
 */

/** Pages whose switches, choices and numbers may be changed from the chat. */
const CONTROL_SECTIONS: ReadonlySet<string> = new Set(['chat', 'memory', 'voice'])

/** Single keys of the other pages: limits and sizes, never what the agent is allowed to do. */
const CONTROL_KEYS: ReadonlySet<string> = new Set([
  'agent.api_max_retries',
  'agent.max_turns',
  'checkpoints.max_snapshots',
  'delegation.child_timeout_seconds',
  'delegation.max_concurrent_children',
  'delegation.max_iterations',
  'delegation.reasoning_effort',
  'desktop.repo_scan_enabled',
  'file_read_max_chars',
  'terminal.timeout',
  'tool_output.max_bytes',
  'tool_output.max_line_length',
  'tool_output.max_lines'
])

/** Rows of those pages that need their page: they start a sign-in, a setup step or a plugin. */
const PAGE_ONLY_KEYS: ReadonlySet<string> = new Set([
  'context.engine',
  'memory.provider',
  'stt.provider',
  'voice.client_direct',
  'voice.voice_chat_mode'
])

const SAFETY_KEY = /^(?:approvals|security|hooks|command_allowlist)(?:\.|$)/

// Holds a credential, an address or something that gets run, whichever page a later key lands on.
const SENSITIVE_NAME =
  /(?:^|[._])(?:api|auth|command|credentials?|cwd|endpoint|env|exec|executable|host|key|keys|password|path|paths|private|roots|secret|token|uri|url|urls)(?:[._]|$)|_image$/

export interface SettingPlace {
  /** The Settings section that holds it (`config:<section>`). */
  section: string
  /** The row to land on; absent when that page draws the key inside another control. */
  field?: string
}

/** The Settings page a key lives on, or null when Settings has none. */
export function settingPlace(key: string): SettingPlace | null {
  const section = SECTIONS.find(candidate => candidate.keys.includes(key))

  if (section) {
    return { field: key, section: section.id }
  }

  return /^(?:approvals|security)\./.test(key) ? { section: 'safety' } : null
}

/** Whether a key may be a live control in a chat reply at all (its schema still has a say). */
export function chatMayChangeSetting(key: string): boolean {
  if (SAFETY_KEY.test(key) || SENSITIVE_NAME.test(key) || PAGE_ONLY_KEYS.has(key)) {
    return false
  }

  const section = settingPlace(key)?.section

  return section !== undefined && (CONTROL_SECTIONS.has(section) || CONTROL_KEYS.has(key))
}

/** The link that opens a key's row in Settings: *owner*'s own page when it is known, else the app's. */
export function settingHref(place: SettingPlace, owner?: { connectionId: string; profile: string } | null): string {
  const params = new URLSearchParams({ tab: `config:${place.section}` })
  const page = place.field && configSubpageForField(place.section, place.field)

  if (page) {
    params.set('page', page)
  }

  if (owner && resolveAgentSettingsSection(params)) {
    params.set('panel', 'settings')
    params.set('agentProfile', owner.profile)
    params.set('connection', owner.connectionId)
  }

  if (place.field) {
    params.set('field', place.field)
  }

  return `${SETTINGS_ROUTE}?${params}`
}
