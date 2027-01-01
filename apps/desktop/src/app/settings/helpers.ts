import { foldPersonalityName } from '@/lib/personalities'
import { asText, normalize } from '@/lib/text'
import { isLiveEngineMode, LIVE_ENGINE_SIGN_IN, type VoiceLiveStatus } from '@/lib/voice-live'
import { localShowReasoning } from '@/store/reasoning-disclosure'
import type { ConfigFieldSchema, HermesConfig, HermesConfigRecord, ToolsetInfo } from '@/types/hermes'

import { BUILTIN_PERSONALITIES, ENUM_OPTIONS, PROVIDER_GROUPS, SECTIONS } from './constants'
import { GPT_LIVE_VOICE_KEY, gptLiveVoices } from './helpers/gpt-live-voices'

// Canonical implementations live in @/lib/text; re-exported here so the many
// settings/capabilities call sites keep their import path.
export { asText, includesQuery, prettyName } from '@/lib/text'

/** Strip leading emoji from toolset titles (CLI registry prefixes labels with icons). */
export const stripToolsetLabel = (label: string): string =>
  label.replace(/^[\p{Emoji}\p{Extended_Pictographic}\s]+/u, '').trim() || label

export const toolsetDisplayLabel = (toolset: Pick<ToolsetInfo, 'label' | 'name'>): string =>
  stripToolsetLabel(asText(toolset.label || toolset.name))

export const toolNames = (t: ToolsetInfo) => (Array.isArray(t.tools) ? t.tools.map(asText).filter(Boolean) : [])

export const withoutKey = <T>(record: Record<string, T>, key: string) => {
  const next = { ...record }
  delete next[key]

  return next
}

export const redactedValue = (v: string) => (v.length <= 8 ? '••••' : `${v.slice(0, 4)}...${v.slice(-4)}`)

// The backend wraps stored-key previews in a write-guard sentinel
// (hermes_cli/web_routers/_common.redacted_credential_preview): show the inner
// preview, and a plain mask for the label-less forms.
export const credentialPreview = (value: null | string | undefined): null | string => {
  if (!value?.startsWith('«redacted')) {
    return value || null
  }

  const inner = /^«redacted:(.+)»$/.exec(value)?.[1]?.trim()

  return inner || '••••••••'
}

// Longest-prefix match so a more specific group like ``MINIMAX_CN_`` is
// chosen over its shorter parent ``MINIMAX_``. Falls back to the bucket
// "Other" used by the Keys settings view for un-grouped env vars.
export const providerGroup = (key: string) => {
  let best: (typeof PROVIDER_GROUPS)[number] | undefined

  for (const candidate of PROVIDER_GROUPS) {
    if (!key.startsWith(candidate.prefix)) {
      continue
    }

    if (!best || candidate.prefix.length > best.prefix.length) {
      best = candidate
    }
  }

  return best?.name ?? 'Other'
}

export const providerMeta = (name: string) =>
  PROVIDER_GROUPS.find(g => g.name === name && (g.description || g.docsUrl)) ??
  PROVIDER_GROUPS.find(g => g.name === name)

export const providerPriority = (name: string) => providerMeta(name)?.priority ?? 99

const POLLUTING_PATH_PARTS = new Set(['__proto__', 'constructor', 'prototype'])

function isSafePart(part: string): boolean {
  return part.length > 0 && !POLLUTING_PATH_PARTS.has(part)
}

function configPathParts(path: string): string[] {
  const parts = path.split('.')

  if (!parts.every(isSafePart)) {
    throw new Error(`Unsafe config path: ${path}`)
  }

  return parts
}

function safeSet(target: Record<string, unknown>, key: string, value: unknown): void {
  if (key === '__proto__' || key === 'constructor' || key === 'prototype' || !key) {
    throw new Error(`Unsafe config key: ${key}`)
  }

  Object.defineProperty(target, key, {
    value,
    writable: true,
    enumerable: true,
    configurable: true
  })
}

export function getNested(obj: HermesConfigRecord, path: string): unknown {
  let cur: unknown = obj

  for (const part of configPathParts(path)) {
    if (cur == null || typeof cur !== 'object') {
      return undefined
    }

    if (!Object.prototype.hasOwnProperty.call(cur, part)) {
      return undefined
    }

    cur = (cur as Record<string, unknown>)[part]
  }

  return cur
}

export const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

/**
 * Structural diff between two config snapshots: an object holding only the
 * branches of `next` that changed relative to `base`. Plain-object values are
 * compared key by key so editing one field doesn't drag its untouched
 * siblings back into the result; arrays and scalars are compared as whole
 * values.
 *
 * The autosave path sends this instead of the full draft so a field the user
 * never touched — one an agent may have changed via `hermes config set`
 * while Settings was open with a stale snapshot — is never resent with its
 * now-stale value. `PUT /api/config` deep-merges onto disk, so an omitted
 * key keeps whatever is currently there.
 */
export function diffConfig(base: HermesConfigRecord, next: HermesConfigRecord): HermesConfigRecord {
  const patch: HermesConfigRecord = {}

  for (const key of Object.keys(next)) {
    const baseValue = base[key]
    const nextValue = next[key]

    if (isPlainObject(baseValue) && isPlainObject(nextValue)) {
      const nested = diffConfig(baseValue, nextValue)

      if (Object.keys(nested).length > 0) {
        patch[key] = nested
      }
    } else if (JSON.stringify(baseValue) !== JSON.stringify(nextValue)) {
      patch[key] = nextValue
    }
  }

  return patch
}

/** The user's edit of a list (*before* became *typed*) applied to the list as it is *now*: only the
 *  entries they removed go, only the ones they typed are added. */
export function applyListEdit(now: readonly string[], before: readonly string[], typed: readonly string[]): string[] {
  return JSON.stringify(now) === JSON.stringify(before)
    ? [...typed]
    : [
        ...now.filter(item => typed.includes(item) || !before.includes(item)),
        ...typed.filter(item => !before.includes(item) && !now.includes(item))
      ]
}

/** *patch* merged over *base* as `PUT /api/config` merges it onto the file: objects key by key,
 *  every other value whole, and a null never blanks a section. */
export function mergeConfig(base: HermesConfigRecord, patch: HermesConfigRecord): HermesConfigRecord {
  const merged = { ...base }

  for (const [key, value] of Object.entries(patch)) {
    const current = Object.hasOwn(base, key) ? base[key] : undefined

    if (!isPlainObject(current)) {
      merged[key] = value
    } else if (value !== null) {
      merged[key] = isPlainObject(value) ? mergeConfig(current, value) : value
    }
  }

  return merged
}

/**
 * True when an edit clears the entire "Enabled Toolsets" list — i.e. the
 * previous config had a non-empty toolsets array and the next one is an
 * explicit empty array.
 *
 * A *missing* toolsets key is deliberately NOT a clear: `PUT /api/config`
 * deep-merges the override onto the stored config (`_deep_merge` preserves base
 * keys absent from the override), so an import that omits `toolsets` leaves the
 * existing toolsets intact. Prompting there would warn about a wipe that never
 * happens. Only an explicit `[]` actually empties the list.
 *
 * Clearing every toolset silently disables memory, terminal, web search,
 * delegation, and most tools, and config auto-saves with no undo, so callers
 * use this to confirm the destructive transition before applying it. Any edit
 * that keeps at least one toolset — or that never had one — returns false.
 */
export function clearsEnabledToolsets(prev: HermesConfigRecord, next: HermesConfigRecord): boolean {
  const prevToolsets = getNested(prev, 'toolsets')
  const nextToolsets = getNested(next, 'toolsets')
  const hadToolsets = Array.isArray(prevToolsets) && prevToolsets.length > 0
  const clearsToolsets = Array.isArray(nextToolsets) && nextToolsets.length === 0

  return hadToolsets && clearsToolsets
}

// Voice renders only fields for the selected TTS/STT provider. Search and the
// page share this rule so every indexed field can actually mount when opened.
const LIVE_AUTH_KEYS = new Set(Object.values(LIVE_ENGINE_SIGN_IN).map(signIn => signIn.authKey))

export interface VoiceFieldOptions {
  /** What an unset `stt.provider` runs now, as the backend names it (`stt_auto_provider`). */
  sttAuto?: null | string
  live?: VoiceLiveStatus['mode']
  portal?: boolean
}

export function filterVoiceFields(
  fields: [string, ConfigFieldSchema][],
  config: HermesConfigRecord,
  options?: VoiceFieldOptions
) {
  // Only Portal pages with the Call Type picker give each live engine its own disclosure.
  const liveEngineCards = options?.portal && fields.some(([key]) => key === 'voice.voice_chat_mode')

  return fields.filter(([key]) => voiceFieldVisible(key, config, options, liveEngineCards))
}

// A local command reads the same `stt.local` section as the built-in local engine; Nous serves OpenAI's.
const VOICE_SECTION_OF = new Map([
  ['local_command', 'local'],
  ['nous', 'openai']
])

function liveFieldVisible(
  engine: string,
  config: HermesConfigRecord,
  autoMode: VoiceFieldOptions['live'],
  liveEngineCards: boolean
): boolean {
  // Portal keeps every live editor mounted for deep links and edits during a status refresh.
  if (liveEngineCards && isLiveEngineMode(engine)) {
    return true
  }

  const mode = normalize(getNested(config, 'voice.voice_chat_mode')).replace('_', '-')

  return (!mode || mode === 'auto' ? autoMode : mode) === engine
}

export function voiceFieldVisible(
  key: string,
  config: HermesConfigRecord,
  options?: VoiceFieldOptions,
  liveEngineCards = false
): boolean {
  // `voice.<engine>.auth` is drawn by the live voice accounts panel under the engine picker.
  if (LIVE_AUTH_KEYS.has(key)) {
    return false
  }

  // Advanced combines live conversation, transcription and speech. Each has its own picker.
  const live = /^voice\.([^.]+_live)\./.exec(key)

  if (live) {
    return liveFieldVisible(live[1].replace('_', '-'), config, options?.live, liveEngineCards)
  }

  const match = /^(tts|stt)\.([^.]+)\./.exec(key)

  if (!match) {
    return true
  }

  const [, domain, provider] = match

  if (domain === 'stt' && !getNested(config, 'stt.enabled')) {
    return false
  }

  const picked = normalize(asText(configFieldValue(config, `${domain}.provider`)))

  // Unset speech-to-text tries the local engine first (its model decides whether it can run), then
  // what the backend says serves it instead.
  if (domain === 'stt' && !picked && provider === 'local') {
    return true
  }

  const selected = picked || (domain === 'stt' && options?.sttAuto) || ''
  // Backend defaults when the key is unset: TTS → edge, STT → local.
  // An empty string used to hide every nested model field.
  const fallback = domain === 'tts' ? 'edge' : 'local'
  // The Nous subscription is served by the OpenAI audio path
  // (`tools/tts_tool.py:_get_provider` and
  // `speech/transcription/transcriber.py:_get_provider` both map ``nous`` to
  // ``openai``), so the openai.* fields are the ones that actually configure it.
  // The managed Nous gateway proxies only the REST audio API, not the OpenAI
  // Realtime socket (`speech/transcription/streaming.py:_openai_credentials`),
  // so the streaming model cannot run while Nous is selected.
  if (key === 'stt.openai.streaming_model' && selected === 'nous') {
    return false
  }

  const effective = VOICE_SECTION_OF.get(selected) ?? (selected || fallback)

  return provider === effective
}

export function inferFieldSchema(value: unknown): ConfigFieldSchema {
  if (typeof value === 'boolean') {
    return { type: 'boolean' }
  }

  if (typeof value === 'number') {
    return { type: 'number' }
  }

  if (Array.isArray(value)) {
    return { type: 'list' }
  }

  return { type: 'string' }
}

// Rows a page draws even while the key is unset. `stt.provider` has no seeded default (unset =
// autodetect, Local transcription first), so neither the schema nor the config names it on a fresh agent,
// and the page lost its only provider picker.
const UNSET_FIELD_SCHEMAS: Record<string, ConfigFieldSchema> = { 'stt.provider': { type: 'select' } }

// Backend schema omits some declared keys; config presence is the availability signal.
export function sectionFieldEntries(
  schema: Record<string, ConfigFieldSchema>,
  config: HermesConfigRecord
): Map<string, [string, ConfigFieldSchema][]> {
  return new Map(
    SECTIONS.map(s => [
      s.id,
      s.keys.flatMap(k => {
        const value = getNested(config, k)
        const field = schema[k] ?? (value === undefined ? UNSET_FIELD_SCHEMAS[k] : inferFieldSchema(value))

        return field ? [[k, field] as [string, ConfigFieldSchema]] : []
      })
    ])
  )
}

export function setNested(obj: HermesConfigRecord, path: string, value: unknown): HermesConfigRecord {
  const clone = structuredClone(obj)
  const parts = configPathParts(path)
  let cur: Record<string, unknown> = clone

  for (let i = 0; i < parts.length - 1; i += 1) {
    const part = parts[i]

    if (!isSafePart(part)) {
      throw new Error(`Unsafe config path part: ${part}`)
    }

    const existing = Object.prototype.hasOwnProperty.call(cur, part) ? cur[part] : undefined

    if (existing == null || typeof existing !== 'object') {
      safeSet(cur, part, {})
    }

    cur = cur[part] as Record<string, unknown>
  }

  safeSet(cur, parts[parts.length - 1], value)

  return clone
}

// Reasoning Blocks edits what local surfaces show, and they read the local key a local
// `/reasoning show|hide` saves (`display.platforms.cli.show_reasoning`) before the global one.
// The schema has no entry for that per-platform key, so the field stays on the global key and
// shows the local value, and a change writes both.
const LOCAL_SHOW_REASONING = 'display.platforms.cli.show_reasoning'

// `tts.use_gateway: true` from an older version sends speech through the Nous subscription whatever
// `tts.provider` names (`tools/tts_tool.py:_get_provider`).
const LEGACY_SPEECH_GATEWAY = 'tts.use_gateway'
const CONFIG_TRUTHY = new Set(['true', '1', 'yes', 'on'])

const speaksThroughNous = (config: HermesConfigRecord) =>
  CONFIG_TRUTHY.has(String(getNested(config, LEGACY_SPEECH_GATEWAY) ?? '').trim().toLowerCase())

/** The value a Settings field shows. A quoted Reasoning Blocks value reads as the gateway's `_norm_bool`;
 *  the speech engine is the one that speaks. The config itself keeps what is stored. */
export function configFieldValue(config: HermesConfigRecord, key: string): unknown {
  if (key === 'tts.provider' && speaksThroughNous(config)) {
    return 'nous'
  }

  if (key !== 'display.show_reasoning') {
    return getNested(config, key)
  }

  const value = localShowReasoning((config as HermesConfig).display)

  return typeof value === 'string' ? GATEWAY_TRUTHY.has(value.trim().toLowerCase()) : value
}

const GATEWAY_TRUTHY = new Set(['true', '1', 'yes', 'on', 'raw', 'verbose'])

/** The config after a Settings field edit. */
export function setConfigField(config: HermesConfigRecord, key: string, value: unknown): HermesConfigRecord {
  const next = setNested(config, key, value)

  // Switched off with the pick, or picking the engine `tts.provider` already names would change nothing.
  if (key === 'tts.provider' && speaksThroughNous(config)) {
    return setNested(next, LEGACY_SPEECH_GATEWAY, false)
  }

  return key === 'display.show_reasoning' ? setNested(next, LOCAL_SHOW_REASONING, value) : next
}

function personalityOptions(config: HermesConfigRecord): string[] {
  // The Python runtime (`hermes_cli.personality.available_personalities`) honours both
  // the root-level `personalities` block and `agent.personalities` (agent wins on a name
  // clash). Read both so a root-registered persona the CLI/gateway resolve also appears in
  // the dropdown (#123297).
  // Fold each key the way the runtime does (`available_personalities`:
  // `str(name).strip().lower()`, dropping the neutral spellings) so a case-variant,
  // whitespace-padded, or neutral-named block never surfaces a row the runtime can't
  // resolve, and a root/agent case clash dedupes to one canonical name (#123297).
  const customNames: string[] = []

  for (const key of ['personalities', 'agent.personalities']) {
    const block = getNested(config, key)

    if (isPlainObject(block)) {
      for (const name of Object.keys(block)) {
        const folded = foldPersonalityName(name)

        if (folded) {
          customNames.push(folded)
        }
      }
    }
  }

  return [...new Set(['', ...BUILTIN_PERSONALITIES, ...customNames])]
}

// Built-in provider names, mirroring `tts_tool.py:BUILTIN_TTS_PROVIDERS` and
// `transcription_tools.py:BUILTIN_STT_PROVIDERS`. The runtime rejects a built-in
// name as a command provider before any config lookup
// (`_resolve_command_provider_config`: `key = provider.lower().strip()`, then
// `if key in BUILTIN_*_PROVIDERS: return None`), so a ``providers.edge`` block
// declaring ``type: command`` still dispatches to native Edge.
//
// These are deliberately NOT derived from `ENUM_OPTIONS`, which is a *display*
// list and already drifts from the runtime sets: it omits `deepinfra` (TTS) and
// `deepinfra`/`local_command` (STT). It also includes `nous`, which the runtime
// resolves to `openai` before any command-provider lookup, so it must never be
// offered as a command provider. Filtering on the display list would offer
// those names as command providers that the runtime would never honour.
const BUILTIN_TTS_PROVIDERS = new Set([
  'edge',
  'elevenlabs',
  'openai',
  'nous',
  'minimax',
  'xai',
  'mistral',
  'gemini',
  'neutts',
  'kittentts',
  'piper',
  'deepinfra'
])

const BUILTIN_STT_PROVIDERS = new Set([
  'local',
  'local_command',
  'groq',
  'openai',
  'nous',
  'mistral',
  'xai',
  'elevenlabs',
  'deepinfra',
  'gemini'
])

// A user-declared command provider, mirroring the runtime discriminator
// (`tts_tool.py:_is_command_provider_config` / `transcription_tools.py`): `type`
// is OPTIONAL and case/space-insensitive (absent or normalizing to "command"),
// and `command` MUST be a non-empty string. So a canonical block written as just
// ``{ command: "curl …" }`` with no ``type:`` — a fully valid runtime provider
// under ``providers.*`` — qualifies too, while built-in blocks (which carry
// ``voice``/``model`` and no ``command``) and the ``providers`` container itself
// (no ``command``) are skipped.
function isCommandProvider(value: unknown): boolean {
  if (value == null || typeof value !== 'object' || Array.isArray(value)) {
    return false
  }

  const record = value as Record<string, unknown>
  const type = normalize(record.type)

  if (type !== '' && type !== 'command') {
    return false
  }

  return typeof record.command === 'string' && record.command.trim() !== ''
}

// Names of user-defined command providers, so the settings dropdown can offer
// them alongside the built-ins instead of only whichever one is currently active
// (otherwise, once you switch away from a custom provider it drops off the list
// and can only be reselected by hand-editing config.yaml).
//
// Mirrors the runtime's dual resolution (`tts_tool.py:_get_named_provider_config`,
// `transcription_tools.py`): the CANONICAL location is nested —
// ``tts.providers.<name>`` / ``stt.providers.<name>`` — with a back-compat
// fallback to a top-level ``tts.<name>`` / ``stt.<name>`` block. We enumerate
// both (deduped), keeping only sections that satisfy isCommandProvider and whose
// name the runtime would actually resolve as a command provider — built-ins are
// excluded case-insensitively, matching the runtime's `provider.lower().strip()`
// guard, so a ``providers.EDGE`` command block is not offered.
export function commandProviderNames(config: HermesConfigRecord, section: 'tts' | 'stt'): string[] {
  const builtins = section === 'tts' ? BUILTIN_TTS_PROVIDERS : BUILTIN_STT_PROVIDERS
  const names = new Set<string>()

  for (const path of [`${section}.providers`, section]) {
    const block = getNested(config, path)

    if (!block || typeof block !== 'object' || Array.isArray(block)) {
      continue
    }

    for (const [name, value] of Object.entries(block as Record<string, unknown>)) {
      if (isCommandProvider(value) && !builtins.has(normalize(name))) {
        names.add(name)
      }
    }
  }

  return [...names]
}

// Voice sets per OpenAI speech model, per the OpenAI TTS API docs: tts-1 and
// tts-1-hd support 9 voices; gpt-4o-mini-tts supports those plus ballad,
// verse, marin, and cedar (13 total). Unknown/future models get the full
// union (the field is free-input anyway — this only narrows suggestions).
const OPENAI_TTS1_VOICES = new Set(['alloy', 'ash', 'coral', 'echo', 'fable', 'nova', 'onyx', 'sage', 'shimmer'])
// The Speech API voices the Realtime API refuses.
const OPENAI_SPEECH_ONLY_VOICES = new Set(['fable', 'nova', 'onyx'])

// Plugin-registered providers reach Desktop only through the backend schema's
// options; append them after the built-ins, unique case-insensitively as the
// backend dedupes them. The current value counts as seen, so a differently
// cased stored name is offered once, as stored.
function withSchemaProviders(opts: string[], schemaOptions: readonly unknown[] = [], current = ''): string[] {
  const seen = new Set([...opts, current].map(name => name.trim().toLowerCase()))
  const extra: string[] = []

  for (const entry of schemaOptions) {
    const name = typeof entry === 'string' ? entry.trim() : ''

    if (name && !seen.has(name.toLowerCase())) {
      extra.push(name)
      seen.add(name.toLowerCase())
    }
  }

  return extra.length > 0 ? [...opts, ...extra] : opts
}

/** What a field offers before the backend's own entries are added. */
function baseEnumOptions(key: string, config: HermesConfigRecord): string[] | undefined {
  if (key === 'display.personality') {
    return personalityOptions(config)
  }

  return key === GPT_LIVE_VOICE_KEY ? gptLiveVoices(getNested(config, 'voice.gpt_live.auth')) : ENUM_OPTIONS[key]
}

export function enumOptionsFor(
  key: string,
  value: unknown,
  config: HermesConfigRecord,
  dynamicOptions?: string[],
  schemaOptions?: readonly unknown[]
): string[] | undefined {
  let opts = dynamicOptions ?? baseEnumOptions(key, config)

  // A Hermes from before TinyASR runs only Whisper sizes: offer what this backend lists.
  if (key === 'stt.local.model' && schemaOptions?.length) {
    opts = schemaOptions.map(asText)
  }

  // Merge command providers and plugin-registered providers from the backend
  // schema, keeping built-ins first (#136485).
  if (!dynamicOptions && opts && (key === 'tts.provider' || key === 'stt.provider')) {
    const section = key.slice(0, 3) as 'tts' | 'stt'
    const custom = commandProviderNames(config, section).filter(name => !opts!.includes(name))

    if (custom.length > 0) {
      opts = [...opts, ...custom]
    }

    opts = withSchemaProviders(opts, schemaOptions, asText(value))
  }

  // Narrow OpenAI voice suggestions to what the selected model actually
  // accepts — offering `marin` against tts-1 would 400 at the API.
  if (!dynamicOptions && opts && key === 'tts.openai.voice') {
    const model = asText(getNested(config, 'tts.openai.model'))

    if (model === 'tts-1' || model === 'tts-1-hd') {
      opts = opts.filter(voice => OPENAI_TTS1_VOICES.has(voice))
    } else if (model.startsWith('gpt-realtime')) {
      opts = opts.filter(voice => !OPENAI_SPEECH_ONLY_VOICES.has(voice))
    }
  }

  if (!opts) {
    return undefined
  }

  const current = asText(value)

  return current && !opts.includes(current) ? [...opts, current] : opts
}

// `context.engine` values that select the built-in compressor: unset, and the `default` placeholder older
// pickers saved. Mirrors `_BUILTIN_ENGINE_NAMES` in plugins/context_engine/__init__.py.
const BUILTIN_ENGINE_ALIASES = new Set(['', 'compressor', 'default'])

function contextEngineValue(value: unknown): string {
  const name = asText(value).trim()

  return BUILTIN_ENGINE_ALIASES.has(name.toLowerCase()) ? 'compressor' : name
}

/** The value a config field shows: a built-in alias of `context.engine` reads as the compressor. */
export function fieldDisplayValue(key: string, value: unknown): unknown {
  return key === 'context.engine' ? contextEngineValue(value) : value
}

// What an older backend's `context.engine` schema offered (it never listed the compressor): names no engine answers to.
const PLACEHOLDER_ENGINE_OPTIONS = new Set(['default', 'custom'])

/** The `context.engine` select: the built-in compressor first, then the engines the backend discovered,
 * then the current value. A current backend lists `compressor` itself and its engines are taken as they
 * come (one may be named `custom`); an older one sends only the placeholders, which leaves Built-in plus
 * the current engine. */
function contextEngineOptions(schemaOptions: readonly unknown[] | undefined, value: unknown): string[] {
  const names = (schemaOptions ?? []).map(String)
  const discovered = names.includes('compressor') ? names : names.filter(name => !PLACEHOLDER_ENGINE_OPTIONS.has(name))
  const current = contextEngineValue(value)

  return [...new Set(['compressor', ...discovered, ...(current ? [current] : [])])]
}

/** A select field's options from its schema; `context.engine` goes through `contextEngineOptions`. */
export function schemaSelectOptions(key: string, schema: ConfigFieldSchema, value: unknown): string[] | undefined {
  if (schema.type !== 'select') {
    return undefined
  }

  return key === 'context.engine' ? contextEngineOptions(schema.options, value) : (schema.options ?? []).map(String)
}

// Built-in memory (MEMORY.md/USER.md) is controlled by memory_enabled, not
// memory.provider — only a real external plugin name gets provider-shaped
// affordances (config panel, OAuth connect). See #49513. Mirrors
// CORE_MEMORY_PROVIDER_SENTINELS in agent/memory_provider.py.
const CORE_MEMORY_PROVIDER_SENTINELS = new Set(['', 'default', 'builtin', 'built-in', 'none'])

export function isExternalMemoryProvider(value: unknown): value is string {
  return typeof value === 'string' && !CORE_MEMORY_PROVIDER_SENTINELS.has(value.trim().toLowerCase())
}
