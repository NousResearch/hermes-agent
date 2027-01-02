import { stripAnsi } from '@hermes/shared/ansi'

import { type ToolTitleKey, translateNow } from '@/i18n'
import { connectorOutcomeUnknown } from '@/lib/connector-tools'
import { diffFileHeaderRows } from '@/lib/diff-file-headers'
import { normalizeExternalUrl } from '@/lib/external-link'
import { isLocalFilesystemImageTarget, mediaKind } from '@/lib/media'
import { shellCopy } from '@/lib/shell-copy'
import { capitalize, firstStringField, normalize } from '@/lib/text'
import { CONNECTION_CARD_KEY, isCardTool, isFileEditTool, isSilentTool } from '@/lib/tool-render-class'
import { envelopeErrorText, toolResultRecord } from '@/lib/tool-result-metadata'
import { extractToolErrorMessage, formatToolResultSummary } from '@/lib/tool-result-summary'
import {
  formatServiceToolLabels,
  hermesNativeToolLabels,
  isHermesNativeTool,
  toolPrimaryTarget
} from '@/lib/tool-service-logo'

import { skillActivityTitle } from '../skill-activity'

import {
  browserExecStepLabel,
  commandLabel,
  compactPreview,
  contextValue,
  formatDurationSeconds,
  isLeftOut,
  isNeutralFailure,
  isRecord,
  numberValue,
  parseMaybeObject,
  toolCallBlocked,
  unwrapToolPayload,
  withRefusalFields
} from './format'
import { findFirstUrl, hostnameOf, looksLikePath, looksLikeUrl } from './targets'
import type {
  CountMetric,
  MessageRunningStateSlice,
  SearchResultRow,
  ToolMeta,
  ToolMetaSpec,
  ToolPart,
  ToolStatus,
  ToolTitleAction,
  ToolTone,
  ToolView
} from './types'

export * from './format'
export * from './targets'
export * from './types'

// The transcript's render budget prices a turn by the same classification, so
// it lives in `@/lib/tool-render-class` where both sides can reach it without
// pulling this module's formatting/i18n weight into the cost path.
export { CONNECTION_CARD_KEY, isCardTool, isFileEditTool, isSilentTool }

export interface DiffLineStats {
  added: number
  removed: number
}

export function countDiffLineStats(diff: string): DiffLineStats {
  const lines = diff.split('\n')
  const headers = diffFileHeaderRows(lines)
  let added = 0
  let removed = 0

  for (const [index, line] of lines.entries()) {
    if (headers.has(index)) {
      continue
    }

    if (line.startsWith('+')) {
      added += 1
    } else if (line.startsWith('-')) {
      removed += 1
    }
  }

  return { added, removed }
}

export function fileEditPath(args: Record<string, unknown>, result: Record<string, unknown>): string {
  return (
    firstStringField(args, ['path', 'file', 'filepath']) ||
    firstStringField(result, ['path', 'file', 'filepath', 'resolved_path']) ||
    htmlPathFromInlineDiff(firstStringField(result, ['inline_diff', 'diff']))
  )
}

/** The edited file's full path where the tool ran, for finding it on disk; the tool may have been
 *  given a relative or `~` path. */
export function fileEditDiskPath(args: Record<string, unknown>, result: Record<string, unknown>): string {
  return firstStringField(result, ['resolved_path']) || fileEditPath(args, result)
}

export function fileEditBasename(path: string): string {
  const normalized = path.replace(/\\/g, '/').trim()

  return normalized.split('/').filter(Boolean).pop() || normalized
}

function numericField(record: Record<string, unknown>, key: string): number | undefined {
  const value = record[key]

  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

function readFileLineLabel(args: Record<string, unknown>, result: Record<string, unknown>): string {
  if (numericField(args, 'offset') === undefined && numericField(args, 'limit') === undefined) {
    return ''
  }

  const content = firstStringField(result, ['content'])
  const offset = numericField(args, 'offset')
  const limit = numericField(args, 'limit')

  if (offset !== undefined && offset > 0) {
    if (limit === undefined || limit <= 1) {
      return `L${offset}`
    }

    return `L${offset}-${offset + limit - 1}`
  }

  const lines = content
    .split('\n')
    .map(line => /^(\d+)\|/.exec(line)?.[1])
    .filter((line): line is string => !!line)
    .map(Number)

  if (lines.length === 0) {
    return ''
  }

  const start = lines[0]!
  const end = lines[lines.length - 1]!

  return start === end ? `L${start}` : `L${start}-${end}`
}

function readFileDisplayTarget(args: Record<string, unknown>, result: Record<string, unknown>): string {
  const inherited = firstStringField(args, ['context', 'preview'])

  if (inherited) {
    return inherited
  }

  const path = firstStringField(args, ['path', 'file', 'filepath'])

  if (!path) {
    return ''
  }

  const lineLabel = readFileLineLabel(args, result)

  return [fileEditBasename(path), lineLabel].filter(Boolean).join(' ')
}

// The real command, preferring the actual argument over the backend's
// display preview. `context` is a *summarized* preview ("sleep 70 + 2
// commands") the gateway sends on tool.start before real args arrive — fine
// as a placeholder for the live title, wrong for the `$` transcript, which
// must show what actually ran.
function shellCommand(args: Record<string, unknown>): string {
  return (
    firstStringField(args, ['command', 'code']) || firstStringField(args, ['context', 'preview']) || contextValue(args)
  )
}

const TOOL_META: Record<ToolTitleKey, ToolMetaSpec> = {
  browser_click: {
    icon: 'globe',
    tone: 'browser'
  },
  browser_fill: {
    icon: 'globe',
    tone: 'browser'
  },
  browser_navigate: {
    icon: 'globe',
    tone: 'browser'
  },
  browser_snapshot: {
    icon: 'globe',
    tone: 'browser'
  },
  browser_take_screenshot: {
    icon: 'file-media',
    tone: 'browser'
  },
  browser_type: {
    icon: 'globe',
    tone: 'browser'
  },
  clarify: {
    icon: 'question',
    tone: 'agent'
  },
  cronjob: {
    icon: 'watch',
    tone: 'agent'
  },
  edit_file: { icon: 'edit', tone: 'file' },
  execute_code: {
    icon: 'terminal',
    tone: 'terminal'
  },
  image_generate: {
    failedKey: 'assistant.tool.titles.image_generate.failed',
    icon: 'file-media',
    tone: 'image'
  },
  list_files: {
    icon: 'files',
    tone: 'file'
  },
  memory: {
    icon: 'brain',
    tone: 'agent'
  },
  patch: { icon: 'edit', tone: 'file' },
  read_file: { icon: 'file', tone: 'file' },
  search_files: {
    icon: 'search',
    tone: 'file'
  },
  session_search_recall: {
    icon: 'search',
    tone: 'agent'
  },
  terminal: {
    icon: 'terminal',
    tone: 'terminal'
  },
  todo: { icon: 'tools', tone: 'agent' },
  vision_analyze: {
    icon: 'eye',
    tone: 'image'
  },
  web_extract: { icon: 'globe', tone: 'web' },
  web_search: { icon: 'search', tone: 'web' },
  write_file: { icon: 'edit', tone: 'file' }
}

function isToolTitleKey(name: string): name is ToolTitleKey {
  return name in TOOL_META
}

/** The tool a row is about: the call the `tool_call` bridge ran (`innerToolName`), else the row's own. */
export function rowToolName(part: Pick<ToolPart, 'innerToolName' | 'toolName'>): string {
  return part.innerToolName || part.toolName
}

// `cronjob_manage` is the current name of `cronjob`: one icon, subtitle and detail for both.
const TOOL_ALIASES: Readonly<Record<string, string>> = { cronjob_manage: 'cronjob' }

const canonicalTool = (name: string) => TOOL_ALIASES[name] ?? name

/** The tool that titles a row. A call through the `tool_call` bridge is stored with the gateway's label,
 *  which only exists in the present tense, so a tool this app has titles for wears those, as it did live.
 *  A label without a preview field may hold the argument in its words: that row keeps them. */
function titledTool(part: ToolPart): string {
  const called = canonicalTool(rowToolName(part))

  if (part.innerToolName && part.innerToolName !== part.toolName && part.labelPreview === undefined) {
    return canonicalTool(part.toolName)
  }

  return isToolTitleKey(called) || hermesNativeToolLabels(called) ? called : canonicalTool(part.toolName)
}

/** What a bridged call was about, for a row whose own title does not say it. Empty when the row shows it as
 *  its target hint. */
function bridgedCallAbout(part: ToolPart, args: Record<string, unknown>): string {
  let about = part.labelPreview?.trim() ?? ''

  // The gateway clips a past-chat query and wraps it (`recall: "…"`); a read by session has none.
  if (part.innerToolName === 'session_search' && ('query' in args || 'session_id' in args)) {
    about = compactPreview(firstStringField(args, ['query']), 120)
  }

  const target = isHermesNativeTool(rowToolName(part)) ? toolPrimaryTarget(args) : null

  return target?.toLowerCase().startsWith(about.replace(/(?:\.\.\.|…)$/, '').toLowerCase()) ? '' : about
}

function withCallAbout(
  parts: ToolTitleParts,
  plainTitle: string,
  part: ToolPart,
  args: Record<string, unknown>
): ToolTitleParts {
  // A title with its target in it needs nothing more, and one kept from the gateway's label has the preview in it.
  const complete = parts.title !== plainTitle || titledTool(part) === canonicalTool(part.toolName)
  const about = complete ? '' : bridgedCallAbout(part, args)

  if (!about) {
    return parts
  }

  return {
    action: parts.action && { ...parts.action, suffix: `${parts.action.suffix}  ${about}` },
    title: `${parts.title}  ${about}`
  }
}

const INLINE_CODE_SPLIT_RE = /(`[^`\n]+`)/g
const CITATION_MARKER_RE = /(?<=[\p{L}\p{N})\].,!?:;"'”’])\[(?:\d+(?:\s*,\s*\d+)*)\](?!\()/gu
const BACKTICK_NOISE_RE = /`{3,}/g

export const selectMessageRunning = (state: MessageRunningStateSlice) =>
  state.thread.isRunning && state.message.status?.type === 'running'

function titleForTool(name: string): string {
  const normalized = name.replace(/^browser_/, '').replace(/^web_/, '')

  return normalized.split('_').filter(Boolean).map(capitalize).join(' ') || name
}

const PREFIX_META: { icon?: string; labelKey: string; prefix: string; tone: ToolTone }[] = [
  { prefix: 'browser_', labelKey: 'browser', icon: 'globe', tone: 'browser' },
  { prefix: 'web_', labelKey: 'web', icon: 'globe', tone: 'web' }
]

function toolMeta(name: string): ToolMeta {
  if (isToolTitleKey(name)) {
    const meta = TOOL_META[name]

    return {
      done: translateNow(`assistant.tool.titles.${name}.done`),
      failed: meta.failedKey ? translateNow(meta.failedKey) : undefined,
      pending: translateNow(`assistant.tool.titles.${name}.pending`),
      pendingAction: translateNow(`assistant.tool.titles.${name}.pendingAction`),
      icon: meta.icon,
      tone: meta.tone
    }
  }

  const hermesLabels = hermesNativeToolLabels(name)

  if (hermesLabels) {
    return {
      done: hermesLabels.done,
      // A search that failed was still a search; a write that failed must not read as done.
      failed: name === 'session_search' ? hermesLabels.done : titleForTool(name),
      icon: 'tools',
      pending: hermesLabels.pending,
      pendingAction: translateNow('assistant.tool.actions.running'),
      tone: 'agent'
    }
  }

  const serviceLabels = formatServiceToolLabels(name)

  if (serviceLabels) {
    return {
      done: serviceLabels.done,
      failed: serviceLabels.failed,
      icon: 'tools',
      pending: serviceLabels.pending,
      pendingAction: translateNow('assistant.tool.actions.running'),
      tone: 'default'
    }
  }

  const action = titleForTool(name)
  const prefix = PREFIX_META.find(p => name.startsWith(p.prefix))

  if (prefix) {
    const prefixLabel = translateNow(`assistant.tool.prefixes.${prefix.labelKey}`)

    return {
      done: translateNow('assistant.tool.titleTemplates.prefixedDone', prefixLabel, action),
      pending: translateNow('assistant.tool.titleTemplates.runningPrefixedTool', prefixLabel, action),
      pendingAction: translateNow('assistant.tool.actions.running'),
      icon: prefix.icon,
      tone: prefix.tone
    }
  }

  return {
    done: action,
    pending: translateNow('assistant.tool.titleTemplates.runningTool', action),
    pendingAction: translateNow('assistant.tool.actions.running'),
    tone: 'default'
  }
}

const COUNT_FIELD_KEYS = [
  'count',
  'total',
  'result_count',
  'results_count',
  'num_results',
  'match_count',
  'matches_count',
  'file_count',
  'files_count',
  'item_count',
  'items_count',
  'search_count',
  'searches_count',
  'source_count',
  'sources_count',
  'document_count',
  'documents_count',
  'updated',
  'added',
  'removed',
  'deleted',
  'created',
  'changed',
  'processed',
  'steps'
] as const

const COUNT_ARRAY_KEYS = ['results', 'items', 'matches', 'files', 'documents', 'sources', 'rows'] as const

const COUNT_EXCLUDED_KEYS = new Set(['duration_s', 'exit_code', 'status_code'])

// Byte sizes in run metadata (`stdout_bytes_total`, ...) measure how much a
// tool printed, not how many results it found — never a count badge.
const COUNT_BYTES_KEY_RE = /(?:^|_)bytes(?:_|$)/i

const COUNT_NOUN_BY_FIELD: Partial<Record<(typeof COUNT_FIELD_KEYS)[number], string>> = {
  count: '',
  total: '',
  result_count: 'result',
  results_count: 'result',
  num_results: 'result',
  match_count: 'match',
  matches_count: 'match',
  file_count: 'file',
  files_count: 'file',
  item_count: 'item',
  items_count: 'item',
  search_count: 'search',
  searches_count: 'search',
  source_count: 'source',
  sources_count: 'source',
  document_count: 'document',
  documents_count: 'document',
  updated: 'item',
  added: 'item',
  removed: 'item',
  deleted: 'item',
  created: 'item',
  changed: 'item',
  processed: 'item',
  steps: 'step'
}

const COUNT_NOUN_BY_ARRAY: Record<(typeof COUNT_ARRAY_KEYS)[number], string> = {
  documents: 'document',
  files: 'file',
  items: 'item',
  matches: 'match',
  results: 'result',
  rows: 'row',
  sources: 'source'
}

const DEFAULT_COUNT_NOUN_BY_TOOL: Record<string, string> = {
  browser_snapshot: 'item',
  list_files: 'file',
  search_files: 'result',
  session_search: 'result',
  todo: 'todo',
  todo_list: 'todo',
  web_search: 'result'
}

function countFromUnknown(value: unknown): null | number {
  if (Array.isArray(value)) {
    return value.length > 0 ? value.length : null
  }

  const n = numberValue(value)

  if (n === null || n <= 0) {
    return null
  }

  return Math.round(n)
}

function singularizeNoun(noun: string): string {
  const normalized = normalize(noun)

  if (!normalized) {
    return ''
  }

  if (normalized.endsWith('ies') && normalized.length > 3) {
    return `${normalized.slice(0, -3)}y`
  }

  if (/(xes|zes|ches|shes|sses)$/.test(normalized) && normalized.length > 3) {
    return normalized.slice(0, -2)
  }

  if (normalized.endsWith('s') && normalized.length > 2 && !normalized.endsWith('ss')) {
    return normalized.slice(0, -1)
  }

  return normalized
}

function pluralizeNoun(noun: string, count: number): string {
  if (count === 1) {
    return noun
  }

  if (noun === 'search') {
    return 'searches'
  }

  if (noun.endsWith('y') && noun.length > 1 && !/[aeiou]y$/i.test(noun)) {
    return `${noun.slice(0, -1)}ies`
  }

  if (/(s|x|z|ch|sh)$/i.test(noun)) {
    return `${noun}es`
  }

  return `${noun}s`
}

function formatCountLabel(metric: CountMetric): string {
  return `${metric.count} ${pluralizeNoun(metric.noun, metric.count)}`
}

function countMetric(count: number, noun: string): CountMetric {
  return { count, noun: singularizeNoun(noun) || 'item' }
}

function normalizeMetricForTool(toolName: string, metric: CountMetric): CountMetric {
  if (toolName === 'web_search') {
    return countMetric(metric.count, 'result')
  }

  return metric
}

function fallbackCountNoun(toolName: string): string {
  return DEFAULT_COUNT_NOUN_BY_TOOL[toolName] || 'item'
}

function dynamicCountNounFromKey(key: string, fallbackNoun: string): string {
  const normalized = key.toLowerCase()

  if (normalized === 'count' || normalized === 'total') {
    return fallbackNoun
  }

  const stripped = normalized.replace(/_(count|total)$/i, '').replace(/^num_/, '')

  return singularizeNoun(stripped) || fallbackNoun
}

function countFromRecord(record: Record<string, unknown>, fallbackNoun: string): CountMetric | null {
  for (const key of COUNT_FIELD_KEYS) {
    const value = record[key]
    const count = countFromUnknown(value)

    if (count !== null) {
      return countMetric(count, COUNT_NOUN_BY_FIELD[key] || fallbackNoun)
    }
  }

  for (const key of COUNT_ARRAY_KEYS) {
    const value = record[key]
    const count = countFromUnknown(value)

    if (count !== null) {
      return countMetric(count, COUNT_NOUN_BY_ARRAY[key] || fallbackNoun)
    }
  }

  for (const [key, value] of Object.entries(record)) {
    if (COUNT_EXCLUDED_KEYS.has(key) || COUNT_BYTES_KEY_RE.test(key)) {
      continue
    }

    if (!/_count$|_total$/i.test(key)) {
      continue
    }

    const count = countFromUnknown(value)

    if (count !== null) {
      return countMetric(count, dynamicCountNounFromKey(key, fallbackNoun))
    }
  }

  return null
}

function countFromText(value: string, fallbackNoun: string): CountMetric | null {
  const text = value.trim()

  if (!text) {
    return null
  }

  const unitMatch =
    text.match(/\b(\d+)\s+(results?|items?|files?|matches?|documents?|sources?|searches?|steps?|rows?)\b/i) ||
    text.match(/\b(?:did|found|returned|listed|searched|matched|updated|created|deleted|processed)\s+(\d+)\b/i)

  if (unitMatch?.[1]) {
    const n = Number(unitMatch[1])
    const noun = unitMatch[2] ? singularizeNoun(unitMatch[2]) : fallbackNoun

    return Number.isFinite(n) && n > 0 ? countMetric(Math.round(n), noun) : null
  }

  return null
}

function toolResultCount(
  part: ToolPart,
  argsRecord: Record<string, unknown>,
  resultRecord: Record<string, unknown>
): CountMetric | null {
  if (part.result === undefined) {
    return null
  }

  const fallbackNounByTool = fallbackCountNoun(titledTool(part))

  if (part.toolName === 'web_search') {
    const hits = collectResultItems(part.result)

    if (hits.length) {
      return countMetric(hits.length, 'result')
    }
  }

  // Memory success payloads put the live total on `entry_count` — keep the noun
  // as entry/entries instead of falling through the generic `*_count` path.
  if (part.toolName === 'memory') {
    const entryTotal = countFromUnknown(resultRecord.entry_count)

    if (entryTotal !== null) {
      return countMetric(entryTotal, 'entry')
    }
  }

  const directCount = countFromRecord(resultRecord, fallbackNounByTool)

  if (directCount !== null) {
    return normalizeMetricForTool(part.toolName, directCount)
  }

  const payload = unwrapToolPayload(part.result)

  if (isRecord(payload)) {
    const payloadCount = countFromRecord(payload, fallbackNounByTool)

    if (payloadCount !== null) {
      return normalizeMetricForTool(part.toolName, payloadCount)
    }
  }

  const summaryText =
    firstStringField(resultRecord, ['summary', 'message', 'detail']) || fallbackDetailText(argsRecord, resultRecord)

  const textMetric = countFromText(summaryText, fallbackNounByTool)

  return textMetric ? normalizeMetricForTool(part.toolName, textMetric) : null
}

export function looksRedundant(title: string, detail: string): boolean {
  if (!detail) {
    return true
  }

  const norm = (input: string) => input.toLowerCase().replace(/\s+/g, ' ').trim()

  return norm(title) === norm(detail)
}

export function cleanVisibleText(text: string): string {
  return text
    .split(INLINE_CODE_SPLIT_RE)
    .map(part =>
      part.startsWith('`')
        ? part
        : part
            .replace(BACKTICK_NOISE_RE, '')
            .replace(CITATION_MARKER_RE, '')
            .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_match, label: string, href: string) => {
              const normalized = normalizeExternalUrl(href)

              return `${label} ${normalized}`
            })
    )
    .join('')
}

function summarizeBrowserSnapshot(snapshot: string): string {
  const count = (re: RegExp) => snapshot.match(re)?.length ?? 0

  const stats = [
    `${count(/button\s+"[^"]+"/g)} buttons`,
    `${count(/link\s+"[^"]+"/g)} links`,
    `${count(/(?:textbox|combobox|searchbox)\s+"[^"]+"/g)} inputs`
  ].join(' · ')

  const labels = Array.from(snapshot.matchAll(/(?:button|link|combobox|textbox)\s+"([^"]+)"/g))
    .map(m => m[1].trim())
    .filter(Boolean)
    .slice(0, 4)

  return labels.length ? `${stats}\nTop controls: ${labels.join(', ')}` : stats
}

function collectResultItems(value: unknown): unknown[] {
  if (Array.isArray(value)) {
    return value
  }

  const record = parseMaybeObject(value)

  for (const key of [
    'web',
    'results',
    'search_results',
    'sources',
    'web_sources',
    'items',
    'organic_results',
    'organic',
    'matches',
    'documents'
  ]) {
    const candidate = record[key]

    if (Array.isArray(candidate)) {
      return candidate
    }

    if (isRecord(candidate)) {
      const nested = collectResultItems(candidate)

      if (nested.length) {
        return nested
      }
    }
  }

  const payload = unwrapToolPayload(record)

  return payload === record ? [] : collectResultItems(payload)
}

function extractSearchResults(result: unknown, limit = 6): SearchResultRow[] {
  const list = collectResultItems(result)

  return list
    .map(item => {
      const r = parseMaybeObject(item)

      return {
        title: cleanVisibleText(firstStringField(r, ['title', 'name'])),
        url: firstStringField(r, ['url', 'href', 'link']),
        snippet: cleanVisibleText(firstStringField(r, ['snippet', 'description', 'body']))
      }
    })
    .filter(hit => hit.title || hit.url)
    .slice(0, limit)
}

function toolErrorText(part: ToolPart, result: Record<string, unknown>): string {
  // A refused approval carries one sentence for the person ("You denied this
  // command — it did not run."); the model-facing "BLOCKED: … Do NOT retry"
  // text stays in the raw payload, as in the CLI (agent/display.py).
  const userSummary = typeof result.user_summary === 'string' ? result.user_summary.trim() : ''

  if (userSummary) {
    return userSummary
  }

  const extractedError = extractToolErrorMessage(part.result)

  if (part.isError) {
    return (
      extractedError ||
      envelopeErrorText(part.toolResultMetadata) ||
      (typeof part.result === 'string' && part.result.trim()) ||
      'Tool returned an error.'
    )
  }

  if (extractedError) {
    return extractedError
  }

  if (result.success === false || result.ok === false) {
    return firstStringField(result, ['message', 'reason', 'detail']) || 'Tool returned success=false.'
  }

  if (typeof result.status === 'string' && /^(error|failed|failure|fatal|exception)$/i.test(result.status.trim())) {
    return firstStringField(result, ['message', 'reason', 'detail']) || `Tool returned status "${result.status}".`
  }

  // A non-zero exit code alone is a weak failure signal: grep returns 1 on
  // no-match, diff returns 1 on differences, piped commands surface the last
  // stage's code, etc. — all routinely produce useful output and aren't
  // failures. Only treat it as an error when the command produced no real
  // output to show; otherwise render the output normally (not red).
  // `output_preview` counts as output: background-process polls report their
  // text under that name, so omitting it painted healthy `process` rows red.
  const exit = numberValue(result.exit_code)

  if (exit !== null && exit !== 0) {
    const hasOutput = Boolean(firstStringField(result, ['output', 'stdout', 'stderr', 'output_preview'])?.trim())

    return hasOutput ? '' : `Command failed with exit code ${exit}.`
  }

  return ''
}

/** The row's word for an app call that may have run although it failed, so it never reads like a plain
 *  failure, and the sentence the expanded row leads with. Every other failure keeps the plain error row. */
function outcomeCopy(part: ToolPart, status: ToolStatus): { detail: string; label?: string } {
  return status !== 'success' && connectorOutcomeUnknown(part.result)
    ? {
        detail: translateNow('assistant.tool.connectorOutcome.unknownDetail'),
        label: translateNow('assistant.tool.connectorOutcome.unknown')
      }
    : { detail: '' }
}

function toolStatus(part: ToolPart, resultRecord: Record<string, unknown>): ToolStatus {
  if (part.result === undefined && part.completedAt === undefined) {
    return 'running'
  }

  // A call the user stopped is expected to have no result; don't warn about it.
  if (part.result === undefined && !part.isError) {
    return part.interrupted ? 'notice' : 'warning'
  }

  // Explicit success wins over isError / nested-error heuristics. Memory writes
  // return `{ success: true }` when the batch landed; a stale outer `isError`
  // envelope must not paint a real save amber.
  if (resultRecord.success === true || resultRecord.ok === true) {
    return 'success'
  }

  const error = toolErrorText(part, resultRecord)

  if (!error) {
    return 'success'
  }

  // An app call that may have run is not a plain failure: retrying it blindly could repeat it.
  if (connectorOutcomeUnknown(part.result)) {
    return 'warning'
  }

  // A guessed read path missing is routine exploration, not a broken tool.
  // Keep the explanation available without a destructive alarm. Writes and
  // permission failures deliberately do not take this path.
  if (part.toolName === 'read_file' && /^File not found:/i.test(error)) {
    return 'notice'
  }

  if (part.toolName === 'terminal' && error === 'Command failed with exit code 1.') {
    return 'notice'
  }

  if (isNeutralFailure(part.toolName, part.result) || isLeftOut(part.result)) {
    return 'notice'
  }

  // A rejected memory write is a budget negotiation, not a failure: the store
  // refuses an over-limit batch and the agent retries smaller. Soft warning —
  // never destructive-red beside routine bookkeeping.
  return part.toolName === 'memory' ? 'warning' : 'error'
}

function durationLabel(resultRecord: Record<string, unknown>): string | undefined {
  const seconds = numberValue(resultRecord.duration_s)

  if (seconds === null || seconds < 0) {
    return undefined
  }

  return formatDurationSeconds(seconds)
}

const NON_DELIVERABLE_TOOLS = new Set([
  'annotate_preview',
  'drive_preview',
  'gui_tour',
  'list_files',
  'read_file',
  'search_files'
])

function toolPreviewTarget(toolName: string, args: Record<string, unknown>, result: Record<string, unknown>): string {
  if (toolName === 'tool_call') {
    const calls = Array.isArray(args.calls) ? args.calls : [args]
    const call = parseMaybeObject(calls[0])

    if (calls.length === 1 && typeof call.name === 'string') {
      return toolPreviewTarget(call.name, parseMaybeObject(call.arguments), result)
    }
  }

  // Reading an existing file is not producing a deliverable.
  if (NON_DELIVERABLE_TOOLS.has(toolName) || (toolName === 'desktop_preview' && args.action !== 'open')) {
    return ''
  }

  const direct =
    firstStringField(result, ['preview', 'url', 'target']) ||
    firstStringField(args, ['preview', 'url', 'target', 'path', 'file', 'filepath']) ||
    firstStringField(result, ['path', 'file', 'filepath'])

  if (direct && (looksLikeUrl(direct) || looksLikePath(direct))) {
    return direct
  }

  if (toolName === 'browser_navigate' || toolName === 'web_extract' || toolName === 'web_search') {
    const explicit = firstStringField(args, ['url', 'search_term', 'query']) || firstStringField(result, ['url'])

    return looksLikeUrl(explicit) ? explicit : findFirstUrl(args, result)
  }

  if (isFileEditTool(toolName)) {
    return htmlPathFromInlineDiff(firstStringField(result, ['inline_diff', 'diff']))
  }

  return ''
}

function toolImageUrl(args: Record<string, unknown>, result: Record<string, unknown>): string {
  const candidate =
    firstStringField(result, ['image_url', 'screenshot_path', 'url', 'path', 'image_path']) ||
    firstStringField(args, ['image_url', 'url', 'path'])

  if (!candidate) {
    return ''
  }

  // Filesystem images are resolved by the activity renderer through the
  // authenticated media pipeline before they reach an <img>. This matters for
  // vision_analyze, whose input commonly lives on the local or remote gateway.
  const isDataImage = candidate.toLowerCase().startsWith('data:image/')
  const isRemoteImage = /^https?:\/\//i.test(candidate) && /\.(png|jpe?g|gif|webp|bmp|svg)(\?|#|$)/i.test(candidate)
  const isLocalImage = isLocalFilesystemImageTarget(candidate) && mediaKind(candidate) === 'image'

  return isDataImage || isRemoteImage || isLocalImage ? candidate : ''
}

export function stripInlineDiffChrome(value: string): string {
  return value
    ? stripAnsi(value)
        .replace(/^\s*┊\s*review diff\s*\n/i, '')
        .trim()
    : ''
}

function htmlPathFromInlineDiff(value: string): string {
  const cleaned = stripInlineDiffChrome(value)

  for (const match of cleaned.matchAll(/(?:^|\s)(?:[ab]\/)?([^\s]+\.html?)(?=\s|$)/gi)) {
    const candidate = match[1]?.trim()

    if (candidate) {
      return candidate
    }
  }

  return ''
}

function stripDividerLines(value: string): string {
  return value
    .split('\n')
    .filter(line => !/^[-=]{3,}\s*$/.test(line.trim()))
    .join('\n')
    .trim()
}

export function inlineDiffFromResult(result: unknown): string {
  const record = parseMaybeObject(result)

  for (const key of ['inline_diff', 'diff']) {
    const value = record[key]

    if (typeof value === 'string' && value.trim()) {
      return stripInlineDiffChrome(value)
    }
  }

  return ''
}

// Falls back to a string only when there's something concrete to render —
// counts of opaque items/fields are noise, not signal.
function minimalValueSummary(value: unknown): string {
  if (value == null) {
    return ''
  }

  if (typeof value === 'string') {
    return value
  }

  if (typeof value === 'number' || typeof value === 'boolean') {
    return String(value)
  }

  return ''
}

function fallbackDetailText(args: unknown, result: unknown): string {
  const argContext = contextValue(args)
  const resultContext = contextValue(result)

  if (result !== undefined) {
    if (resultContext && resultContext !== argContext) {
      return resultContext
    }

    const fromResult = formatToolResultSummary(result) || minimalValueSummary(result)

    if (fromResult) {
      return fromResult
    }

    return resultContext || ''
  }

  return argContext || formatToolResultSummary(args) || minimalValueSummary(args)
}

function cronScalar(value: unknown): string {
  if (typeof value === 'string') {
    return value.trim()
  }

  if (typeof value === 'number' && Number.isFinite(value)) {
    return String(value)
  }

  return ''
}

function formatCronTime(iso: string): string {
  const ts = Date.parse(iso)

  if (Number.isNaN(ts)) {
    return iso
  }

  return new Date(ts).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit'
  })
}

function cronjobSubtitle(argsRecord: Record<string, unknown>, resultRecord: Record<string, unknown>): string {
  const jobs = Array.isArray(resultRecord.jobs) ? resultRecord.jobs : null

  if (jobs) {
    return jobs.length
      ? shellCopy({
          classic: `${jobs.length} cron job${jobs.length === 1 ? '' : 's'}`,
          redesign: translateNow('cron.count', jobs.length)
        })
      : shellCopy({ classic: 'No cron jobs', redesign: translateNow('cron.emptyTitleNew') })
  }

  const message = firstStringField(resultRecord, ['message'])

  if (message) {
    return message
  }

  const action = firstStringField(argsRecord, ['action']) || 'manage'
  const name = firstStringField(resultRecord, ['name']) || firstStringField(argsRecord, ['name', 'job_id'])
  const label = capitalize(action)

  return name
    ? `${label} ${name}`
    : shellCopy({ classic: `Cron ${action}`, redesign: `${translateNow('cron.title')} · ${action}` })
}

function cronjobDetail(argsRecord: Record<string, unknown>, resultRecord: Record<string, unknown>): string {
  const jobs = Array.isArray(resultRecord.jobs) ? resultRecord.jobs : null

  if (jobs) {
    if (!jobs.length) {
      return shellCopy({ classic: 'No cron jobs scheduled', redesign: translateNow('cron.emptyTitleNew') })
    }

    return jobs
      .slice(0, 20)
      .map(job => {
        const row = isRecord(job) ? job : {}

        const name =
          firstStringField(row, ['name', 'id']) ||
          shellCopy({ classic: 'job', redesign: translateNow('assistant.tool.titles.cronjob.done') })

        const sched = firstStringField(row, ['schedule_display', 'schedule'])

        return sched ? `- ${name} · ${sched}` : `- ${name}`
      })
      .join('\n')
  }

  const nextRun = cronScalar(resultRecord.next_run_at)

  const rows: [string, string][] = [
    ['Schedule', cronScalar(resultRecord.schedule)],
    ['Repeat', cronScalar(resultRecord.repeat)],
    ['Delivery', cronScalar(resultRecord.deliver)],
    ['Next run', nextRun ? formatCronTime(nextRun) : '']
  ]

  const lines = rows.filter(([, value]) => value).map(([key, value]) => `${key}: ${value}`)

  return lines.length ? lines.join('\n') : fallbackDetailText(argsRecord, resultRecord)
}

function outputLines(result: Record<string, unknown>): string {
  return Array.isArray(result.lines)
    ? result.lines.filter((line): line is string => typeof line === 'string').join('\n')
    : ''
}

function codeOutputPreview(result: Record<string, unknown>): string {
  const stdout = firstStringField(result, ['stdout', 'output']) || outputLines(result)
  const sample = stripAnsi(stdout.slice(0, 512))
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(Boolean)
  const more = sample.length > 3 || stdout.length > 512 || result.stdout_truncated === true
  const text = sample.slice(0, 3).join(' · ')

  return compactPreview(more && text ? text + '…' : text, 56)
}

function toolSubtitle(
  part: ToolPart,
  argsRecord: Record<string, unknown>,
  resultRecord: Record<string, unknown>
): string {
  const toolName = part.toolName

  if (toolName === 'browser_navigate') {
    const url =
      firstStringField(argsRecord, ['url', 'target']) ||
      firstStringField(resultRecord, ['url']) ||
      findFirstUrl(argsRecord, resultRecord)

    return url ? hostnameOf(url) : 'Navigated in browser'
  }

  if (toolName === 'browser_snapshot') {
    const snapshot = firstStringField(resultRecord, ['snapshot'])

    return snapshot ? summarizeBrowserSnapshot(snapshot) : 'Captured a browser accessibility snapshot'
  }

  if (toolName === 'browser_click') {
    const clicked = firstStringField(resultRecord, ['clicked']) || firstStringField(argsRecord, ['ref', 'target'])

    if (!clicked) {
      return 'Clicked on page'
    }

    return clicked.startsWith('@') ? `Clicked page element (internal ref ${clicked})` : `Clicked ${clicked}`
  }

  if (toolName === 'browser_fill' || toolName === 'browser_type') {
    const field = firstStringField(argsRecord, ['label', 'field', 'ref', 'target'])
    const value = firstStringField(argsRecord, ['value', 'text'])

    return (
      [field && `Field: ${field}`, value && `Value: ${compactPreview(value, 42)}`].filter(Boolean).join(' · ') ||
      'Filled page input'
    )
  }

  if (toolName === 'web_search') {
    const query = firstStringField(argsRecord, ['search_term', 'query']) || contextValue(argsRecord)

    return query ? `Query: ${query}` : 'Queried web sources'
  }

  if (toolName === 'execute_code') {
    return codeOutputPreview(resultRecord)
  }

  if (toolName === 'terminal') {
    const output = firstStringField(resultRecord, ['output', 'stdout', 'stderr'])
    const lines = outputLines(resultRecord)
    const previewSource = (output || lines).trim()

    if (previewSource) {
      const firstMeaningfulLine = previewSource
        .split('\n')
        .map(line => line.trim())
        .find(line => line.length > 0)

      if (firstMeaningfulLine) {
        return compactPreview(firstMeaningfulLine, 160)
      }
    }

    const command = firstStringField(argsRecord, ['context', 'preview', 'command', 'code']) || contextValue(argsRecord)

    return command ? '' : 'Executed command'
  }

  if (toolName === 'read_file' || isFileEditTool(toolName)) {
    const isEdit = isFileEditTool(toolName)

    const path = isEdit
      ? fileEditPath(argsRecord, resultRecord)
      : firstStringField(argsRecord, ['path', 'file', 'filepath'])

    if (path) {
      return path
    }

    if (!isEdit) {
      return fallbackDetailText(argsRecord, resultRecord)
    }

    return inlineDiffFromResult(resultRecord) ? 'Changed file' : ''
  }

  if (toolName === 'web_extract') {
    const url =
      firstStringField(argsRecord, ['url']) ||
      firstStringField(resultRecord, ['url']) ||
      findFirstUrl(argsRecord, resultRecord)

    return url ? hostnameOf(url) : 'Fetched webpage'
  }

  if (toolName === 'memory') {
    // The raw payload is bookkeeping the user never needs: usage counters, a
    // note telling the model not to retry, and the full operations array. The
    // human-readable line is the only part worth showing.
    return firstStringField(resultRecord, ['message', 'error'])
  }

  if (canonicalTool(toolName) === 'cronjob') {
    return cronjobSubtitle(argsRecord, resultRecord)
  }

  return (
    compactPreview(formatToolResultSummary(part.result), 120) ||
    compactPreview(resultRecord, 120) ||
    compactPreview(argsRecord, 120) ||
    fallbackDetailText(argsRecord, resultRecord)
  )
}

function toolDetailLabel(toolName: string): string {
  if (toolName === 'web_search') {
    return 'Details'
  }

  if (toolName === 'browser_snapshot') {
    return 'Snapshot summary'
  }

  return ''
}

function toolDetailText(
  part: ToolPart,
  argsRecord: Record<string, unknown>,
  resultRecord: Record<string, unknown>
): string {
  if (part.toolName === 'browser_snapshot') {
    const snapshot = firstStringField(resultRecord, ['snapshot'])

    return snapshot ? summarizeBrowserSnapshot(snapshot) : fallbackDetailText(argsRecord, resultRecord)
  }

  if (part.toolName === 'terminal' || part.toolName === 'execute_code') {
    // Streams are split out into ToolView.stdout / ToolView.stderr by
    // buildToolView so the renderer can label them separately. The merged
    // fallback here is only used when the backend doesn't expose either
    // stream individually.
    const output = firstStringField(resultRecord, ['output', 'stdout', 'stderr'])

    const lines = outputLines(resultRecord)

    if (output || lines) {
      return [output, lines].filter(Boolean).join('\n')
    }

    // A terminal row with no output already shows its command in the `$`
    // transcript above; the generic fallback would print the same string a
    // second time. `execute_code` has no transcript, so it keeps the fallback.
    if (part.toolName === 'terminal') {
      return ''
    }
  }

  if (part.toolName === 'web_extract') {
    const direct = firstStringField(resultRecord, ['content', 'text', 'markdown', 'body', 'summary', 'message'])

    if (direct) {
      return direct.replace(/\s*in\s+\d+(?:\.\d+)?s\s*$/i, '').trim()
    }

    const results = Array.isArray(resultRecord.results) ? resultRecord.results : []

    const aggregated = results
      .map(item => {
        const row = parseMaybeObject(item)

        return firstStringField(row, ['content', 'text', 'markdown', 'body'])
      })
      .filter(Boolean)
      .join('\n\n---\n\n')

    if (aggregated) {
      return aggregated
    }
  }

  if (part.toolName === 'read_file' && part.result !== undefined) {
    const content = firstStringField(resultRecord, ['content', 'text', 'data', 'body'])

    if (content) {
      return content
    }
  }

  if (part.toolName === 'memory') {
    // Same reasoning as toolSubtitle: without this the generic fallback dumps
    // the whole args + result payload into the expanded row.
    return firstStringField(resultRecord, ['message', 'error'])
  }

  if (isFileEditTool(part.toolName)) {
    if (inlineDiffFromResult(part.result)) {
      return ''
    }

    const summary = firstStringField(resultRecord, ['message', 'summary'])

    if (summary) {
      return summary
    }

    if (fileEditPath(argsRecord, resultRecord)) {
      return ''
    }

    return fallbackDetailText(argsRecord, resultRecord)
  }

  if (part.toolName === 'web_search') {
    const detail = fallbackDetailText(argsRecord, resultRecord)
    const seconds = numberValue(resultRecord.duration_s)
    const duration = seconds === null ? '' : formatDurationSeconds(seconds)

    if (!duration) {
      return detail
    }

    return detail
      .replace(/^\s*-\s*Duration\s+S\s*:\s*[-+]?[\d.]+(?:e[-+]?\d+)?\s*$/gim, `- Duration: ${duration}`)
      .replace(/\bDuration\s+S\s*:/gi, 'Duration:')
  }

  if (canonicalTool(part.toolName) === 'cronjob') {
    return cronjobDetail(argsRecord, resultRecord)
  }

  return fallbackDetailText(argsRecord, resultRecord)
}

export function toolCopyPayload(part: ToolPart, view: ToolView): { label: string; text: string } {
  const copy = {
    command: translateNow('assistant.tool.copyCommand'),
    content: translateNow('assistant.tool.copyContent'),
    file: translateNow('assistant.tool.copyFile'),
    output: translateNow('assistant.tool.copyOutput'),
    path: translateNow('assistant.tool.copyPath'),
    query: translateNow('assistant.tool.copyQuery'),
    results: translateNow('assistant.tool.copyResults'),
    url: translateNow('assistant.tool.copyUrl'),
    generic: translateNow('common.copy')
  }

  const args = parseMaybeObject(part.args)
  const result = parseMaybeObject(part.result)
  const detail = view.detail.trim()
  const hasSubstantialOutput = detail.length > 16

  if (part.toolName === 'terminal' || part.toolName === 'execute_code') {
    if (hasSubstantialOutput) {
      return { label: copy.output, text: detail }
    }

    const command = firstStringField(args, ['command', 'code']) || contextValue(args)

    if (command) {
      return { label: copy.command, text: command }
    }
  }

  if (part.toolName === 'web_extract') {
    if (hasSubstantialOutput) {
      return { label: copy.content, text: detail }
    }

    const url = firstStringField(args, ['url', 'target']) || findFirstUrl(args, result)

    if (url) {
      return { label: copy.url, text: url }
    }
  }

  if (part.toolName === 'browser_navigate') {
    const url = firstStringField(args, ['url', 'target']) || findFirstUrl(args, result)

    if (url) {
      return { label: copy.url, text: url }
    }
  }

  if (part.toolName === 'web_search') {
    if (view.searchHits?.length) {
      const text = view.searchHits.map(hit => [hit.title, hit.url, hit.snippet].filter(Boolean).join('\n')).join('\n\n')

      return { label: copy.results, text }
    }

    const query = firstStringField(args, ['search_term', 'query']) || contextValue(args)

    if (query) {
      return { label: copy.query, text: query }
    }
  }

  if (part.toolName === 'read_file' && part.result !== undefined) {
    if (hasSubstantialOutput) {
      return { label: copy.file, text: detail }
    }

    const path = firstStringField(args, ['path', 'file', 'filepath'])

    if (path) {
      return { label: copy.path, text: path }
    }
  }

  if (isFileEditTool(part.toolName)) {
    if (view.inlineDiff.trim()) {
      return { label: copy.file, text: view.inlineDiff }
    }

    const path = fileEditPath(args, result)

    if (path) {
      return { label: copy.path, text: path }
    }
  }

  if (detail) {
    return { label: copy.output, text: detail }
  }

  return { label: copy.generic, text: view.title }
}

interface ToolTitleParts {
  action?: ToolTitleAction
  title: string
}

function titlePartsFromAction(title: string, action?: string): ToolTitleParts {
  if (!action) {
    return { title }
  }

  const actionStart = title.indexOf(action)

  if (actionStart < 0) {
    return { title }
  }

  return {
    action: {
      prefix: title.slice(0, actionStart),
      suffix: title.slice(actionStart + action.length),
      text: action
    },
    title
  }
}

// A model-authored terminal `context`/`preview` sometimes already opens with
// the verb the title template prepends ("Running grep …"), which renders as a
// doubled "Running Running grep …". Drop a leading word that matches the action
// we're about to prefix so the verb appears once.
function withoutLeadingAction(value: string, action: string): string {
  const verb = action.trim()
  const text = value.trimStart()
  const boundary = text.search(/\s/)

  if (!verb || boundary < 0) {
    return value
  }

  return text.slice(0, boundary).toLowerCase() === verb.toLowerCase() ? text.slice(boundary + 1).trimStart() : value
}

/** A title the tool alone decides, ahead of the per-tool heuristics in `dynamicTitle`. */
function presetTitle(part: ToolPart, args: Record<string, unknown>): ToolTitleParts | undefined {
  const skillTitle = skillActivityTitle(part)

  if (skillTitle) {
    return { title: skillTitle }
  }

  return canonicalTool(rowToolName(part)) === 'cronjob' ? cronRowTitle(part, args) : undefined
}

const CRON_ROW_ACTIONS: ReadonlySet<string> = new Set(['create', 'pause', 'remove', 'resume', 'update'])

/** The failed twin of each action; pausing and resuming are updates to the job. */
const CRON_ROW_FAILED: Record<string, string> = { create: 'cron.failedSave', remove: 'cron.failedDelete' }

/** The one label a cron row gets, direct or through the tool_call bridge (whose gateway label would
 *  otherwise read "Scheduling  create"): never the raw action verb. Other actions (list, run, ...)
 *  keep the tool's own title. */
function cronRowTitle(part: ToolPart, args: Record<string, unknown>): ToolTitleParts | undefined {
  const action = firstStringField(args, ['action'])

  if (!CRON_ROW_ACTIONS.has(action)) {
    return undefined
  }

  if (part.result === undefined) {
    return { title: translateNow('assistant.tool.cronRow.running') }
  }

  const result = toolResultRecord(part)

  const name =
    firstStringField(result, ['name']) ||
    firstStringField(parseMaybeObject(result.job), ['name']) ||
    firstStringField(parseMaybeObject(result.removed_job), ['name']) ||
    firstStringField(args, ['name'])

  if (isLeftOut(part.result)) {
    return {
      title: name
        ? translateNow('assistant.tool.cronRow.leftOut', name)
        : translateNow('assistant.tool.cronRow.leftOutUnnamed')
    }
  }

  // The row's own status decides, so the title and the error mark never disagree.
  if (toolStatus(part, result) !== 'success') {
    if (result.job_saved === true) {
      return { title: translateNow('assistant.tool.cronRow.savedNotScheduled') }
    }

    return { title: translateNow(CRON_ROW_FAILED[action] ?? 'cron.failedUpdate') }
  }

  // Kept for the turn-end card, not saved: never "Scheduled" before (or after a Deny of) the card.
  if (result.proposed === true) {
    return {
      title: name
        ? translateNow('assistant.tool.cronRow.proposed', name)
        : translateNow('assistant.tool.cronRow.proposedUnnamed')
    }
  }

  return {
    title: name
      ? translateNow(`assistant.tool.cronRow.done.${action}`, name)
      : translateNow(`assistant.tool.cronRow.unnamed.${action}`)
  }
}

// The verb a terminal/execute_code row leads with. A call an approval or guard
// refused never ran, so it never reads "Ran".
function shellAction(part: ToolPart): string {
  if (toolCallBlocked(part)) {
    return translateNow('assistant.tool.actions.blocked')
  }

  const code = part.toolName === 'execute_code'
  const pending = part.result === undefined

  if (pending) {
    return translateNow(code ? 'assistant.tool.actions.runningCode' : 'assistant.tool.actions.running')
  }

  return translateNow(code ? 'assistant.tool.actions.ranCode' : 'assistant.tool.actions.ran')
}

function dynamicTitle(
  part: ToolPart,
  args: Record<string, unknown>,
  result: Record<string, unknown>,
  fallback: ToolTitleParts
): ToolTitleParts {
  const preset = presetTitle(part, args)

  if (preset) {
    return preset
  }

  const verb = (gerund: string, past: string) => (part.result === undefined ? gerund : past)

  const titledAction = (action: string, title: string): ToolTitleParts =>
    titlePartsFromAction(title, part.result === undefined ? action : undefined)

  if (part.toolName === 'web_extract') {
    const url = findFirstUrl(args, result)
    const action = verb(translateNow('assistant.tool.actions.reading'), translateNow('assistant.tool.actions.read'))

    return url
      ? titledAction(action, translateNow('assistant.tool.titleTemplates.actionTarget', action, hostnameOf(url)))
      : fallback
  }

  if (part.toolName === 'browser_navigate') {
    const url = findFirstUrl(args, result)

    if (!url) {
      return fallback
    }

    const failed =
      part.isError || result.success === false || result.ok === false || Boolean(firstStringField(result, ['error']))

    if (failed) {
      const failAction = translateNow('assistant.tool.actions.failedToOpen')

      return titledAction(
        failAction,
        translateNow('assistant.tool.titleTemplates.actionTarget', failAction, hostnameOf(url))
      )
    }

    const action = verb(translateNow('assistant.tool.actions.opening'), translateNow('assistant.tool.actions.opened'))

    return titledAction(action, translateNow('assistant.tool.titleTemplates.actionTarget', action, hostnameOf(url)))
  }

  if (part.toolName === 'web_search') {
    const query = firstStringField(args, ['search_term', 'query']) || contextValue(args)

    const action = verb(
      translateNow('assistant.tool.actions.searching'),
      translateNow('assistant.tool.actions.searched')
    )

    return query
      ? titledAction(
          action,
          translateNow('assistant.tool.titleTemplates.actionQuoted', action, compactPreview(query, 48))
        )
      : fallback
  }

  if (part.toolName === 'read_file') {
    const target = readFileDisplayTarget(args, result)
    const action = verb(translateNow('assistant.tool.actions.reading'), translateNow('assistant.tool.actions.read'))

    return target
      ? titledAction(action, translateNow('assistant.tool.titleTemplates.actionTarget', action, target))
      : fallback
  }

  if (part.toolName === 'terminal' || part.toolName === 'execute_code') {
    const command = shellCommand(args)

    if (command) {
      const action = shellAction(part)
      const label = compactPreview(commandLabel(part.toolName, command), 160)

      return titledAction(
        action,
        translateNow('assistant.tool.titleTemplates.actionCommand', action, withoutLeadingAction(label, action))
      )
    }
  }

  if (part.toolName === 'browser_exec') {
    // The browser_exec schema asks the model to open `code` with a one-line
    // `# …` comment describing the step in plain language; the CLI/TUI
    // already surface it (agent/display.py). Mirror that here so desktop
    // rows read "Searching Amazon for paper towels" instead of the generic
    // "Browser Exec".
    const label = browserExecStepLabel(firstStringField(args, ['code']))

    if (label) {
      return { title: label }
    }
  }

  if (isFileEditTool(part.toolName)) {
    const path = fileEditPath(args, result)

    if (path) {
      return { title: fileEditBasename(path) }
    }
  }

  return fallback
}

/** Status + detected preview target only — for feeds that never render the
 *  row (the live completion handler) and must not pay for titles/details. */
export function toolPreviewOutcome(part: ToolPart): { previewTarget: string; status: ToolStatus } {
  const resultRecord = toolResultRecord(part)

  return {
    previewTarget: toolPreviewTarget(part.toolName, parseMaybeObject(part.args), resultRecord),
    status: toolStatus(part, resultRecord)
  }
}

function resolveBaseToolTitle(part: ToolPart, meta: ToolMeta, status: ToolStatus): string {
  if (part.result === undefined) {
    return meta.pending
  }

  // Over-budget memory refusals stay amber — don't claim "Saved".
  if (part.toolName === 'memory' && status !== 'success') {
    return translateNow('assistant.tool.memoryWriteNoted')
  }

  return status === 'error' && meta.failed ? meta.failed : meta.done
}

export function buildToolView(call: ToolPart, inlineDiff: string): ToolView {
  const part = withRefusalFields(call)
  const argsRecord = parseMaybeObject(part.args)
  const resultRecord = toolResultRecord(part)
  const titled = titledTool(part)
  const meta = toolMeta(titled)
  const status = toolStatus(part, resultRecord)
  // Skip residual error-heuristic text once status is success (stale isError
  // envelope over a landed memory write would otherwise foul the subtitle).
  const error = status === 'success' ? '' : toolErrorText(part, resultRecord)
  const baseTitle = resolveBaseToolTitle({ ...part, toolName: titled }, meta, status)
  const titleParts = dynamicTitle(
    { ...part, toolName: titled },
    argsRecord,
    resultRecord,
    titlePartsFromAction(baseTitle, part.result === undefined ? meta.pendingAction : undefined)
  )

  const unavailable = part.result === undefined && part.completedAt !== undefined

  const title = unavailable
    ? translateNow(part.interrupted ? 'assistant.tool.resultInterrupted' : 'assistant.tool.resultUnavailable')
    : titleParts.title

  const titleEnriched = title !== baseTitle
  const shownTitle = withCallAbout({ ...titleParts, title }, baseTitle, part, argsRecord)
  const baseSubtitle = error || toolSubtitle(part, argsRecord, resultRecord)

  const keepSubtitleWithTitle =
    part.toolName === 'terminal' ||
    part.toolName === 'execute_code' ||
    (isFileEditTool(part.toolName) && Boolean(baseSubtitle.trim()))

  const subtitle = titleEnriched && !error && !keepSubtitleWithTitle ? '' : baseSubtitle
  const detailBody = stripDividerLines(toolDetailText(part, argsRecord, resultRecord))

  const outcome = outcomeCopy(part, status)

  const detail = error
    ? [outcome.detail, error, detailBody]
        .filter(Boolean)
        .filter((value, index, list) => list.findIndex(entry => entry.trim() === value.trim()) === index)
        .join('\n\n')
    : detailBody

  const searchHits =
    part.toolName === 'web_search' && status !== 'error' ? extractSearchResults(part.result) : undefined

  const searchQuery =
    part.toolName === 'web_search'
      ? firstStringField(argsRecord, ['search_term', 'query']) || contextValue(argsRecord)
      : ''

  const resultCount = status === 'error' ? null : toolResultCount(part, argsRecord, resultRecord)

  // For shell/code tools we surface stdout and stderr as separate labeled
  // streams in the renderer. Many CLIs use stderr for informational
  // messages (npm progress, git hints), so we deliberately don't paint
  // stderr destructively even though it's tagged.
  const rendersAnsi = part.toolName === 'terminal' || part.toolName === 'execute_code'
  const stdout = rendersAnsi ? firstStringField(resultRecord, ['stdout']) : ''
  const stderrRaw = rendersAnsi ? firstStringField(resultRecord, ['stderr']) : ''
  // Only attach stderr when the backend actually returned it as its own
  // field — otherwise the merged `detail` already covers it and double-
  // rendering would duplicate output.
  const hasSplitStreams = rendersAnsi && (Boolean(stdout) || Boolean(stderrRaw))
  const terminalCommand = part.toolName === 'terminal' ? shellCommand(argsRecord) : undefined
  const terminalExitCode = part.toolName === 'terminal' ? numericField(resultRecord, 'exit_code') : undefined

  return {
    countLabel: resultCount ? formatCountLabel(resultCount) : undefined,
    detail,
    detailLabel: error ? 'Error details' : toolDetailLabel(part.toolName),
    durationLabel: durationLabel(resultRecord),
    icon: meta.icon,
    imageUrl: toolImageUrl(argsRecord, resultRecord),
    inlineDiff,
    outcomeLabel: outcome.label,
    previewTarget: toolPreviewTarget(rowToolName(part), argsRecord, resultRecord),
    rendersAnsi: rendersAnsi || undefined,
    searchQuery: searchQuery || undefined,
    searchHits: searchHits?.length ? searchHits : undefined,
    stderr: hasSplitStreams ? stderrRaw || undefined : undefined,
    terminalCommand,
    terminalExitCode,
    stdout: hasSplitStreams ? stdout || undefined : undefined,
    status,
    subtitle,
    title: shownTitle.title,
    titleAction: unavailable ? undefined : shownTitle.action,
    tone: meta.tone
  }
}
