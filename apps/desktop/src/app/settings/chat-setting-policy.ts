import type { ConfigFieldSchema } from '@/types/hermes'

import { resolveAgentSettingsSection } from '../agent-settings/settings-routes'
import { SETTINGS_ROUTE } from '../routes'

import { configSubpageForField } from './config-subpages'
import { ENUM_OPTIONS, FREE_INPUT_KEYS, SECTIONS } from './constants'

/**
 * What `::setting{key="…"}` may draw in a chat reply. The key is model output, and a page or file the
 * agent read can talk it into any key, so this fails safe: a live control only for the keys listed
 * here, a link to the Settings page for every other key that page has, nothing for the rest.
 *
 * A key belongs here only when it is a switch, a number, or a choice from a fixed list the app ships,
 * and its value can never be a path, an address, a command or a credential, nor pick or start a
 * service. Typed text and anything naming a provider, an engine or a model stay on their page.
 */
const CONTROL_KEYS: ReadonlySet<string> = new Set([
  'auxiliary.compression.timeout',
  'checkpoints.max_snapshots',
  'compression.codex_gpt55_autoraise',
  'compression.enabled',
  'compression.protect_last_n',
  'compression.target_ratio',
  'compression.threshold',
  'delegation.child_timeout_seconds',
  'delegation.max_concurrent_children',
  'delegation.reasoning_effort',
  'desktop.repo_scan_enabled',
  'display.show_reasoning',
  'file_read_max_chars',
  'memory.memory_char_limit',
  'memory.memory_enabled',
  'memory.user_char_limit',
  'memory.user_profile_enabled',
  'stt.echo_transcripts',
  'stt.gemini.mode',
  'terminal.timeout',
  'timezone',
  'tool_output.max_bytes',
  'tool_output.max_line_length',
  'tool_output.max_lines',
  'tts.neutts.device',
  'tts.xai.bit_rate',
  'tts.xai.optimize_streaming_latency',
  'tts.xai.sample_rate',
  'tts.xai.speed',
  // Uses the speech provider already chosen in Settings; it cannot pick one.
  'voice.auto_tts',
  'voice.concise_responses',
  'voice.greeting',
  'voice.max_recording_seconds'
])

/** Names for what people ask for most that has no row of its own (the main model, API keys, how the app
 *  looks), and the page to open. Only ever a link. */
const PAGE_KEYS: ReadonlyMap<string, string> = new Map([
  ['appearance', 'appearance'],
  ['display.skin', 'appearance'],
  ['model', 'model'],
  ['model.default', 'model'],
  ['model.provider', 'model'],
  ['providers', 'providers']
])

/** Whether a reply names the main model itself, not another setting (or a guess at one) on its page. */
export const namesMainModel = (key: string): boolean => PAGE_KEYS.get(key) === 'model'

export interface SettingPlace {
  /** The Settings section that holds it (`config:<section>`), or `providers` for API keys. */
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

  if (/^(?:approvals|security)\./.test(key)) {
    return { section: 'safety' }
  }

  const page = PAGE_KEYS.get(key)

  return page ? { section: page } : null
}

/**
 * What a reply's own spelling of a key means. Small models sometimes write a key they half remember: one
 * without its group (`auto_tts`) is that key when only one fits, and an unknown name inside a group that
 * sits on a single page (`voice.short_replies`) is a link to that page. Only a real key ever comes back as
 * one, so `chatMayChangeSetting` still decides every control.
 */
export function settingFromReply(name: string): { key: string; place: SettingPlace | null } {
  const place = settingPlace(name)

  if (place) {
    return { key: name, place }
  }

  const keys = SECTIONS.flatMap(section => section.keys)
  const [group, rest] = name.split('.', 2)

  if (rest === undefined) {
    const meant = keys.filter(
      key => key.includes('.') && (key.endsWith(`.${name}`) || key.replaceAll('.', '_') === name)
    )

    return meant.length === 1 ? { key: meant[0]!, place: settingPlace(meant[0]!) } : { key: name, place: null }
  }

  const pages = SECTIONS.filter(section => section.keys.some(key => key.startsWith(`${group}.`)))

  return { key: name, place: rest && pages.length === 1 ? { section: pages[0]!.id } : null }
}

/** Whether a key may be a live control in a chat reply at all (`fitsChat` still has a say). */
export function chatMayChangeSetting(key: string): boolean {
  return CONTROL_KEYS.has(key)
}

/** Whether the machine's own field for an allowed key is a switch, a number or a fixed choice. A value
 *  the shipped list does not have was typed into the file by hand, so that row stays on its page. */
export function fitsChat(key: string, field: ConfigFieldSchema, value: unknown): boolean {
  if (!chatMayChangeSetting(key) || FREE_INPUT_KEYS.has(key)) {
    return false
  }

  // A quoted value ("off") is text to the switch, which would draw it as on.
  if (field.type === 'boolean' || field.type === 'number') {
    return typeof value !== 'string'
  }

  // Time zone names are a fixed list too, sent by the machine because it is too long to ship here.
  const zones = key === 'timezone' && field.type === 'select' ? ['', ...(field.options ?? [])] : []

  return (ENUM_OPTIONS[key] ?? zones).map(String).includes(String(value ?? ''))
}

/** The link that opens a key's row in Settings: *owner*'s own page when it is known, else the app's. */
export function settingHref(place: SettingPlace, owner?: { connectionId: string; profile: string } | null): string {
  const params = new URLSearchParams(
    place.section === 'providers' ? { pview: 'keys', tab: 'providers' } : { tab: `config:${place.section}` }
  )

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
