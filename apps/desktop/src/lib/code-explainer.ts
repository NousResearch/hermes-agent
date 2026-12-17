/**
 * ```explainer — an interactive code explanation (request trace) the agent
 * authors as JSON and the Desktop renders with its own safe, in-app React
 * renderer: no iframe, no script, no network, no plugin.
 *
 * The spec is deliberately small. A `renderer` this build does not ship (an
 * Atlas / GenUI style name, a typo) never triggers an install or a fetch: it
 * degrades to the readable outline, which is also what the source view and
 * the copy action produce.
 *
 * Pure module: parsing, the failure-path walk, and the outline are all here
 * so the inline embed, the rail view and the tests share one reading.
 *
 * MASKING. Every string the spec carries passes through the shared
 * credential masker at parse time, and the rail's source/copy/download text
 * comes from `maskExplainerSource`, so a sample password or a Set-Cookie
 * value reads the same masked way inline, in the outline, on the failure
 * branch, in source chips and in the side panel.
 */

import { BROWSER_LOG_REDACTED, isSensitiveObjectKey, redactCredentialText } from '@/lib/browser-client-log-redaction'

export type ExplainerPlacement = 'inline' | 'panel'

/** Renderers this build draws natively. Anything else → outline fallback. */
export const EXPLAINER_RENDERERS: ReadonlySet<string> = new Set(['trace', 'outline'])

export interface ExplainerSample {
  label: string
  value: string
}

export interface ExplainerSource {
  label: string
  line?: number
  path: string
}

export interface ExplainerStep {
  detail: string
  failure?: { detail: string; label: string }
  from: string
  label: string
  /** Index into `sources`, when the step names where it happens. */
  source?: number
  to: string
}

export interface ExplainerSpec {
  placement: ExplainerPlacement
  /** The renderer the agent asked for, verbatim (lower-cased). */
  renderer: string
  samples: ExplainerSample[]
  sources: ExplainerSource[]
  steps: ExplainerStep[]
  title: string
}

const MAX_STEPS = 40
const MAX_ITEMS = 12
const MAX_TEXT = 400
const MAX_SAMPLE = 2000

// Masked before the length cap, so a cap can never cut a secret out of reach
// of the masker.
function text(value: unknown, max = MAX_TEXT): string {
  return typeof value === 'string' ? maskText(value).trim().slice(0, max) : ''
}

function sensitiveLabel(label: unknown): boolean {
  return typeof label === 'string' && isSensitiveObjectKey(label.trim())
}

// Samples can themselves be JSON strings. Mask their structure before clipping;
// text-only masking misses numeric credentials and label/value pairs.
function maskText(value: string, depth = 0): string {
  const input = value.trimStart()

  if (!input.startsWith('{') && !input.startsWith('[')) {
    return redactCredentialText(value)
  }

  if (depth >= 32) {
    return BROWSER_LOG_REDACTED
  }

  try {
    const masked = JSON.stringify(maskValue(JSON.parse(input), undefined, depth + 1))
    const display = redactCredentialText(value)

    // Keep sample formatting only if it represents the same masked values.
    return JSON.stringify(JSON.parse(display)) === masked ? display : masked
  } catch {
    return BROWSER_LOG_REDACTED
  }
}

function maskValue(value: unknown, key?: string, depth = 0): unknown {
  if (depth >= 32 || (key && isSensitiveObjectKey(key.trim()))) {
    return BROWSER_LOG_REDACTED
  }

  if (typeof value === 'string') {
    return maskText(value, depth)
  }

  if (Array.isArray(value)) {
    return value.map(item => maskValue(item, undefined, depth + 1))
  }

  const obj = record(value)

  if (!obj) {
    return value
  }

  const hideValue = sensitiveLabel(obj.label)

  return Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, hideValue && k === 'value' ? BROWSER_LOG_REDACTED : maskValue(v, k, depth + 1)]))
}

/** The explainer fence as the rail's source view, copy and download show it:
 *  never export the raw fence if parsing or masking fails. */
export function maskExplainerSource(code: string): string {
  try {
    return JSON.stringify(maskValue(JSON.parse(code.trim())), null, 2)
  } catch {
    return BROWSER_LOG_REDACTED
  }
}

function record(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : null
}

function list(value: unknown, max: number): Record<string, unknown>[] {
  return Array.isArray(value) ? value.map(record).filter((r): r is Record<string, unknown> => r !== null).slice(0, max) : []
}

function parseSource(raw: Record<string, unknown>): ExplainerSource | null {
  const path = text(raw.path)

  // Never turn a masked, shortened or URL-shaped display string into a file action.
  if (!path || path !== raw.path || path.includes(BROWSER_LOG_REDACTED) || /^[\\/]{2}|[\r\n\0]/.test(path)) {
    return null
  }

  if (/^[a-z][\w+.-]*:/i.test(path) && !/^[a-z]:[\\/]/i.test(path)) {
    return null
  }

  const line = typeof raw.line === 'number' && Number.isInteger(raw.line) && raw.line > 0 ? raw.line : undefined

  return { label: text(raw.label) || path, line, path }
}

function parseStep(raw: Record<string, unknown>, indices: ReadonlyMap<number, number>): ExplainerStep | null {
  const label = text(raw.label)

  if (!label) {
    return null
  }

  const failureRaw = record(raw.failure)
  const failureLabel = failureRaw ? text(failureRaw.label) : ''
  const source = typeof raw.source === 'number' ? indices.get(raw.source) : undefined

  return {
    detail: text(raw.detail),
    failure: failureRaw && failureLabel ? { detail: text(failureRaw.detail), label: failureLabel } : undefined,
    from: text(raw.from, 60),
    label,
    source,
    to: text(raw.to, 60)
  }
}

/** Parse an ```explainer fence body. Null when it is not (yet) a usable spec —
 *  mid-stream JSON prefixes included, so callers keep the plain code block. */
export function parseExplainer(code: string | undefined): ExplainerSpec | null {
  let raw: unknown

  try {
    raw = JSON.parse((code ?? '').trim())
  } catch {
    return null
  }

  const root = record(raw)

  if (!root) {
    return null
  }

  const sources: ExplainerSource[] = []
  const indices = new Map<number, number>()

  if (Array.isArray(root.sources)) {
    root.sources.slice(0, MAX_ITEMS).forEach((entry, index) => {
      const item = record(entry)
      const source = item && parseSource(item)

      if (source) {
        indices.set(index, sources.length)
        sources.push(source)
      }
    })
  }

  const steps = list(root.steps, MAX_STEPS)
    .map(step => parseStep(step, indices))
    .filter((s): s is ExplainerStep => s !== null)

  if (steps.length === 0) {
    return null
  }

  const samples = list(root.samples, MAX_ITEMS)
    .map(sample => ({ label: text(sample.label, 80), value: sensitiveLabel(sample.label) ? BROWSER_LOG_REDACTED : text(sample.value, MAX_SAMPLE) }))
    .filter(sample => sample.value)

  return {
    placement: root.placement === 'panel' ? 'panel' : 'inline',
    renderer: (text(root.renderer, 40) || 'trace').toLowerCase(),
    samples,
    sources,
    steps,
    title: text(root.title, 120)
  }
}

export function isSupportedExplainerRenderer(spec: Pick<ExplainerSpec, 'renderer'>): boolean {
  return EXPLAINER_RENDERERS.has(spec.renderer)
}

export type TraceStepState = 'done' | 'current' | 'pending' | 'failed' | 'skipped'

/** Index of the step where the failure path diverges, or -1 when no step
 *  declares one (the failure toggle is then hidden). */
export function failureIndex(spec: Pick<ExplainerSpec, 'steps'>): number {
  return spec.steps.findIndex(step => step.failure)
}

/**
 * State of every step at cursor `at` (0-based, the step being shown). With
 * `failing`, the walk stops at the first failing step: it shows as `failed`
 * and every later step as `skipped`, all computed locally.
 */
export function traceStates(spec: Pick<ExplainerSpec, 'steps'>, at: number, failing: boolean): TraceStepState[] {
  const stop = failing ? failureIndex(spec) : -1
  const last = stop === -1 ? spec.steps.length - 1 : stop
  const cursor = Math.max(0, Math.min(at, last))

  return spec.steps.map((_, index) => {
    if (stop !== -1 && index > stop) {
      return 'skipped'
    }

    if (index < cursor) {
      return 'done'
    }

    if (index === cursor) {
      return stop === index ? 'failed' : 'current'
    }

    return 'pending'
  })
}

/** Last reachable cursor on the current path. */
export function traceLastIndex(spec: Pick<ExplainerSpec, 'steps'>, failing: boolean): number {
  const stop = failing ? failureIndex(spec) : -1

  return stop === -1 ? spec.steps.length - 1 : stop
}

export function sourceRef(source: ExplainerSource): string {
  return source.line ? `${source.path}:${source.line}` : source.path
}

/** Readable plain-text outline: the fallback for unsupported renderers and
 *  the `outline` renderer. `withSourceList` appends the referenced files. */
export function explainerOutline(
  spec: ExplainerSpec,
  labels: { failure: string; sample: string; sources: string },
  withSourceList = true
): string {
  const lines: string[] = []

  if (spec.title) {
    lines.push(spec.title, '')
  }

  for (const sample of spec.samples) {
    lines.push(`${labels.sample}${sample.label ? ` (${sample.label})` : ''}: ${sample.value}`)
  }

  if (spec.samples.length > 0) {
    lines.push('')
  }

  spec.steps.forEach((step, index) => {
    const route = step.from || step.to ? `${step.from || '?'} → ${step.to || '?'}: ` : ''
    const where = step.source === undefined ? '' : ` [${sourceRef(spec.sources[step.source]!)}]`
    lines.push(`${index + 1}. ${route}${step.label}${step.detail ? ` — ${step.detail}` : ''}${where}`)

    if (step.failure) {
      lines.push(`   ✗ ${labels.failure}: ${step.failure.label}${step.failure.detail ? ` — ${step.failure.detail}` : ''}`)
    }
  })

  if (withSourceList && spec.sources.length > 0) {
    lines.push('', `${labels.sources}:`)

    for (const source of spec.sources) {
      lines.push(`- ${source.label === source.path ? sourceRef(source) : `${source.label} (${sourceRef(source)})`}`)
    }
  }

  return lines.join('\n')
}

/**
 * The format contract the composer shortcut appends to the user's request, so
 * the model learns the fence only when the user asks for it (no always-on
 * prompt growth). Kept in English: it is a machine contract, the user's own
 * request text above it is localized.
 */
export function explainerRequestFormat(placement: ExplainerPlacement): string {
  return [
    'Answer with one ```explainer fenced block containing JSON (no HTML, no scripts, no external URLs):',
    `{"title": "...", "renderer": "trace", "placement": "${placement}",`,
    ' "samples": [{"label": "sample request", "value": "..."}],',
    ' "sources": [{"path": "relative/or/absolute/file", "line": 42, "label": "handler"}],',
    ' "steps": [{"from": "Client", "to": "API", "label": "POST /login", "detail": "...", "source": 0,',
    '   "failure": {"label": "401 Unauthorized", "detail": "what happens when this step fails"}}]}',
    'Use real files from this workspace for sources, label every sample input as a sample, and give at least one step a failure branch.'
  ].join('\n')
}

// Composer prompt-snippet output shortcuts: the localized request plus the
// format contract, with the placement the user picked.
const SNIPPET_PLACEMENT: Partial<Record<string, ExplainerPlacement>> = {
  explainTraceInline: 'inline',
  explainTracePanel: 'panel'
}

export function snippetInsertText(key: string, text: string): string {
  const placement = SNIPPET_PLACEMENT[key]

  return placement ? `${text}\n\n${explainerRequestFormat(placement)}` : text
}
