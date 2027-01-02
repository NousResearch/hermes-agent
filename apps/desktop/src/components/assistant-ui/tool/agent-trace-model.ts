import type { SubagentStep } from '@/store/subagents'

/** When an agent started, ended and called its tools, in epoch milliseconds. */
export interface AgentTrace {
  endedAt?: number
  /** The last evidence of work, pulses or not. Absent: silence cannot be judged. */
  heardAt?: number
  startedAt: number
  steps: readonly SubagentStep[]
}

/** How much time the line spans at most while agents work. */
export const LIVE_WINDOW_MS = 150_000
/** Silence after which a working agent is called quiet. A long test run is quiet too, so this is no alarm. */
export const QUIET_AFTER_MS = 300_000

const MIN_WINDOW_MS = 8_000

/** Pulse height in dots by kind of call: looking is low, changing and running taller, the web tallest. */
const TOOL_HEIGHT: readonly (readonly [RegExp, number])[] = [
  [/^(read_|search_|session_search|skill_view|skills_list|list_|tool_)/, 2],
  [/^(write_|patch|edit_|skill_manage|memory)/, 4],
  [/^(terminal|execute_|process)/, 6],
  [/^(web_|browser|x_search)/, 8]
]

export const stepHeight = (tool: string): number => TOOL_HEIGHT.find(([pattern]) => pattern.test(tool))?.[1] ?? 3

export interface TraceClock {
  live: boolean
  now: number
  windowMs: number
}

/**
 * While anyone works the right end is now. The run fills the width from its start,
 * and scrolls once it is longer than the live window. Once all have finished, time stops and the whole run fits the same width.
 */
export function traceClock(traces: readonly AgentTrace[], now: number): TraceClock {
  const start = Math.min(...traces.map(trace => trace.startedAt))

  if (traces.some(trace => trace.endedAt === undefined)) {
    return { live: true, now, windowMs: Math.min(LIVE_WINDOW_MS, Math.max(MIN_WINDOW_MS, now - start)) }
  }

  const end = Math.max(...traces.map(trace => trace.endedAt ?? 0))

  return { live: false, now: end, windowMs: Math.max(MIN_WINDOW_MS, end - start) }
}

/** The latest event on an agent's line: a call, or its start. */
export const lastPulseAt = (trace: AgentTrace): number => trace.steps.at(-1)?.at ?? trace.startedAt
