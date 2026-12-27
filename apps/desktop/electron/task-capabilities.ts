/**
 * OPEN-VERSE v2.0.6 / v2.1.0 — capability vocabulary, task classification and
 * worker selection for the 3-tier Task Router.
 *
 * No Electron and no Node imports on purpose: main, the renderer (which paints
 * the pre-flight hint) and the mobile shell must all answer the same question
 * the same way, so nothing here may depend on a host the others do not share.
 * The queue, the registry read and the dispatch live in task-router.ts; the
 * wire lives in task-transport.ts.
 *
 * Routing contract (see docs/architecture/ACCOUNT_SYNC_DEVICE_REGISTRY.md):
 *   tier 1  this device covers every capability  -> run locally, immediately
 *   tier 2  an eligible online worker covers them -> dispatch silently, stream
 *   tier 3  neither                             -> honest structured status with
 *                                                  Queue Task / Cancel. Never
 *                                                  hang, crash or pretend.
 */

import type { RegisteredDevice } from './account-sync'

/** The complete vocabulary. A task may only ever ask for one of these. */
export const TASK_CAPABILITIES = ['chat', 'web_search', 'files', 'shell', 'browser', 'docker'] as const

export type TaskCapability = (typeof TASK_CAPABILITIES)[number]

/** The agent core and its backend features (search, memory, BYOK model calls).
 *  Every surface owns these, so they never justify a round trip to another
 *  computer — this is what keeps a phone's chat on the phone. */
const ALWAYS_LOCAL: readonly TaskCapability[] = ['chat', 'web_search']

/** Capabilities only a non-sandboxed desktop owns today. Kept as a table so a
 *  future capability is one row rather than a ladder of platform `if`s. */
const DESKTOP_ONLY: readonly TaskCapability[] = ['files', 'shell', 'browser', 'docker']

const DESKTOP_PLATFORMS: ReadonlySet<string> = new Set(['windows', 'macos', 'linux'])

export function isTaskCapability(value: unknown): value is TaskCapability {
  return typeof value === 'string' && (TASK_CAPABILITIES as readonly string[]).includes(value)
}

/** The minimum a routing decision needs about a device; `RegisteredDevice`
 *  satisfies it, and so does a bare platform record on a surface that has not
 *  registered yet. */
export interface CapabilityHost {
  platform: string
  capabilities?: Record<string, unknown> | null
}

function advertisedOverrides(raw: unknown): TaskCapability[] {
  if (!Array.isArray(raw)) return []
  return raw.filter(isTaskCapability)
}

/** What this device can actually do.
 *
 *  A device may publish an explicit `capabilities.task_capabilities` list to
 *  narrow (a desktop with no container runtime) or widen (a phone with a files
 *  provider) the platform default; `chat`/`web_search` are unioned in because a
 *  surface that cannot chat is not a routing target at all. */
export function taskCapabilitiesFor(host: CapabilityHost): TaskCapability[] {
  const explicit = advertisedOverrides(host.capabilities?.task_capabilities)
  const base = explicit.length
    ? explicit
    : DESKTOP_PLATFORMS.has(host.platform)
      ? [...ALWAYS_LOCAL, ...DESKTOP_ONLY]
      : [...ALWAYS_LOCAL]
  return Array.from(new Set([...ALWAYS_LOCAL, ...base]))
}

/** A capability the host does not advertise is missing, not broken: it filters
 *  the candidate set here instead of failing after we already dispatched. */
export function deviceSupports(host: CapabilityHost, required: readonly TaskCapability[]): boolean {
  const advertised = taskCapabilitiesFor(host)
  return required.every(cap => advertised.includes(cap))
}

interface ClassificationRule {
  capability: TaskCapability
  patterns: readonly RegExp[]
}

/** Heuristic classification for a task's text.
 *
 *  Deliberately high precision over recall: over-classifying a phone task sends
 *  it to another computer for no reason, which is a worse surprise than the
 *  task failing locally with an honest message. Anything we cannot read with
 *  confidence stays `chat` and runs here. A caller that already knows (a tool
 *  the composer attached, a slash command) passes `declared`, which wins. */
const CLASSIFICATION_RULES: readonly ClassificationRule[] = [
  {
    capability: 'docker',
    patterns: [/\bdocker(?:-?\s?compose)?\b/i, /\bdockerfile\b/i, /\bcontainer\s+(?:image|registry)\b/i]
  },
  {
    capability: 'shell',
    patterns: [
      /\b(?:pnpm|npm|yarn|gradle|cargo|pip3?|make|cmake|pytest|tsc)\b/i,
      /\bgit\s+(?:clone|push|pull|rebase|checkout|merge|stash)\b/i,
      /\b(?:chmod|chown|sudo|ssh|scp|rsync|brew|apt(?:-get)?)\b/i,
      /\brun\s+(?:the\s+|a\s+)?(?:build|tests?|scripts?|server|commands?|pipeline)\b/i
    ]
  },
  {
    capability: 'browser',
    patterns: [
      /\bbrows(?:e|er|ing)\b/i,
      /\bnavigat(?:e|ing|ion)\b/i,
      /\bscreenshot\b/i,
      /\bheadless\b/i,
      /\b(?:playwright|puppeteer)\b/i,
      /\bwebview\b/i
    ]
  },
  {
    capability: 'files',
    patterns: [
      /\b(?:repository|repo|workspace|project\s+directory)\b/i,
      /\b(?:read|write|edit|create|delete|rename|move)\s+(?:the\s+|a\s+|this\s+|my\s+)?(?:file|folder|directory|path)\b/i,
      /(?:^|\s)(?:~|\.{1,2})\/[\w.-]+\/?/
    ]
  },
  {
    capability: 'web_search',
    patterns: [
      /\b(?:search|google|look\s+up|find)\s+(?:the\s+|on\s+the\s+)?(?:web|internet|online)\b/i,
      /\b(?:latest|breaking|today'?s?)\s+news\b/i
    ]
  }
]

export interface TaskIntent {
  text: string
  /** Declared up front by the caller — a tool the composer already attached,
   *  an attachment that needs parsing, an explicit `/route` hint. Wins over
   *  the heuristic, because the caller knows more than the words do. */
  declared?: readonly TaskCapability[]
}

/** One return shape: the ordered, de-duplicated set of capabilities this task
 *  requires. Always includes `chat`, so an empty result is never possible. */
export function classifyTask(intent: TaskIntent): TaskCapability[] {
  const text = intent.text ?? ''
  const declared = (intent.declared ?? []).filter(isTaskCapability)
  const matched = CLASSIFICATION_RULES.filter(rule =>
    rule.patterns.some(pattern => pattern.test(text))
  ).map(rule => rule.capability)
  return Array.from(new Set([...ALWAYS_LOCAL, ...declared, ...matched]))
}

export interface RouteCandidate {
  device: RegisteredDevice
  score: number
}

/** Consent gate. `control_enabled` is the registry's own field (default false);
 *  `capabilities.worker_trusted` is the same opt-in expressed as a capability so
 *  a device can advertise worker mode without widening the registry schema.
 *  Neither is ever inferred from "it is a desktop" — a desktop is only a
 *  candidate because it is *allowed* to be one. */
export function isEligibleWorker(device: RegisteredDevice): boolean {
  if (device.revoked) return false
  if (device.status !== 'online') return false
  if (device.control_enabled) return true
  return device.capabilities?.worker_trusted === true
}

function scoreWorker(device: RegisteredDevice): number {
  let score = 0
  if (device.control_enabled) score += 100
  else if (device.capabilities?.worker_trusted === true) score += 80
  if (DESKTOP_PLATFORMS.has(device.platform)) score += 10
  return score
}

/** Eligible, capable workers for `required`, best first.
 *
 *  Ordering is fully deterministic (score, then last-seen, then device id) so
 *  two devices routing the same task at the same moment pick the same worker
 *  and a later refresh never reshuffles an assignment that already started. */
export function selectRouteCandidates(
  devices: readonly RegisteredDevice[],
  required: readonly TaskCapability[],
  selfDeviceId: string
): RouteCandidate[] {
  return devices
    .filter(device => device.device_id !== selfDeviceId)
    .filter(isEligibleWorker)
    .filter(device => deviceSupports(device, required))
    .map(device => ({ device, score: scoreWorker(device) }))
    .sort(
      (a, b) =>
        b.score - a.score ||
        b.device.last_seen_at - a.device.last_seen_at ||
        a.device.device_id.localeCompare(b.device.device_id)
    )
}
