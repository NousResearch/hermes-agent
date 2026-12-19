import { DEFAULT_REASONING_EFFORT, isReasoningEffort } from '@hermes/shared'

import { translateNow } from '@/i18n/runtime'
import { normalize } from '@/lib/text'
import { notify } from '@/store/notifications'

/** The level ladder a shortcut steps through: thinking off, then the normal
 *  levels in ascending order. `max`/`ultra`/`persistent` are deliberately absent — they are
 *  expensive tiers kept behind an explicit menu pick, so stepping must not
 *  cross into them (#71627). */
export const REASONING_STEP_LEVELS = ['none', 'minimal', 'low', 'medium', 'high', 'xhigh'] as const

export type ReasoningStepLevel = (typeof REASONING_STEP_LEVELS)[number]

export type ReasoningStepDirection = -1 | 1

/** Resolve what a step starts from: `none` (thinking off), a real level, or
 *  the fallback for an unset/unknown value. */
const DEFAULT_STEP_LEVEL = DEFAULT_REASONING_EFFORT as ReasoningStepLevel

export function normalizeReasoningStepLevel(
  effort: string,
  fallback: string = DEFAULT_REASONING_EFFORT
): ReasoningStepLevel {
  const value = normalize(effort || fallback)

  if (value === 'none') {
    return 'none'
  }

  return isReasoningEffort(value) && REASONING_STEP_LEVELS.includes(value as ReasoningStepLevel)
    ? (value as ReasoningStepLevel)
    : DEFAULT_STEP_LEVEL
}

/** One notch up/down the ladder, clamped at both ends — never wraps, never
 *  reaches past `xhigh` into `max`/`ultra`. The expensive tiers sit ABOVE the
 *  ladder: stepping down rejoins it at `xhigh`; stepping up has nowhere to go,
 *  so the current value is returned unchanged (callers treat that as a no-op).
 *  `levels` (the model's declared `reasoning_efforts`, #164122) narrows the
 *  ladder to exactly those levels; undefined keeps the generic ladder, while
 *  an empty declaration makes stepping a no-op. A current level outside the
 *  declaration steps to the nearest declared one in that direction. */
export function stepReasoningEffort(
  effort: string,
  direction: ReasoningStepDirection,
  fallback: string = DEFAULT_REASONING_EFFORT,
  levels?: readonly string[] | null
): ReasoningStepLevel | 'max' | 'ultra' | 'persistent' {
  const value = normalize(effort || fallback)

  const ladder = levels == null ? REASONING_STEP_LEVELS : REASONING_STEP_LEVELS.filter(level => levels.includes(level))

  if (value === 'max' || value === 'ultra' || value === 'persistent') {
    return direction === -1 ? (ladder.at(-1) ?? value) : value
  }

  const current = normalizeReasoningStepLevel(value)
  const position = REASONING_STEP_LEVELS.indexOf(current)
  const ahead = ladder.filter(level => (REASONING_STEP_LEVELS.indexOf(level) - position) * direction > 0)

  return (direction === 1 ? ahead[0] : ahead.at(-1)) ?? current
}

type RequestGateway = <T>(method: string, params?: Record<string, unknown>) => Promise<T>

/** Push a stepped level onto the session (session-scoped `config.set`, same
 *  RPC the model menu uses). Returns the gateway-reported value so the caller
 *  can settle its optimistic write on the truth, not the guess. */
export async function writeSessionReasoningEffort(
  request: RequestGateway,
  sessionId: string,
  effort: ReasoningStepLevel | 'max' | 'ultra' | 'persistent'
): Promise<ReasoningStepLevel> {
  const result = await request<{ status?: unknown; value?: unknown }>('config.set', {
    key: 'reasoning',
    session_id: sessionId,
    value: effort
  })

  // A level picked while a reply streams is the owner's for the next turn, like a model menu pick.
  if (result?.status === 'deferred') {
    notify({
      id: `model-pick-deferred-${sessionId}`,
      kind: 'info',
      message: translateNow('shell.modelMenu.pickDeferred', effort)
    })
  }

  return normalizeReasoningStepLevel(typeof result?.value === 'string' ? result.value : effort)
}
