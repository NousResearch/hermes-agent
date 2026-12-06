/**
 * What makes Hermes stick, as closed IA counters (`ia.sticking.*`): the first routine saved (counted by
 * the Routines sheet, which knows its list was empty) and the first skill Hermes saved.
 *
 * "First" is read from the backend's own list, never from a latch of this module's: a skill is the
 * first when the agent-made skills are now exactly the ones this call created. The list is read only
 * while collection is on, and the answer belongs to the scope that asked (captureIaRecorder).
 */

import { getSkills } from '@/hermes'

import { desktopMetricsEnabled } from './desktop-metrics'
import { captureIaRecorder } from './ia-metrics'
import { $recordsIaMetrics } from './shell-policy'

const record = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : {}

/** A tool result arrives parsed or as its JSON text, depending on the emitter. */
function outcomeOf(result: unknown): Record<string, unknown> {
  if (typeof result !== 'string') {
    return record(result)
  }

  try {
    return record(JSON.parse(result))
  } catch {
    return {}
  }
}

/** The skills a finished `skill_manage` call created: its single `create`, or a batch's created rows.
 *  A failed, refused or staged (awaiting approval) call created none. */
export function createdSkillNames(args: unknown, result: unknown): string[] {
  const outcome = outcomeOf(result)

  if (outcome.success !== true || outcome.staged === true) {
    return []
  }

  if (Array.isArray(outcome.results)) {
    return outcome.results
      .map(record)
      .filter(row => row.action === 'create' && row.success === true && typeof row.name === 'string')
      .map(row => row.name as string)
  }

  const call = record(args)

  return call.action === 'create' && typeof call.name === 'string' ? [call.name] : []
}

/** A live `skill_manage` finished: count Hermes' first saved skill. */
export async function noteSkillManageComplete(args: unknown, result: unknown): Promise<void> {
  const created = createdSkillNames(args, result)

  if (!created.length || !desktopMetricsEnabled() || !$recordsIaMetrics.get()) {
    return
  }

  const recordFor = captureIaRecorder()
  const skills = await getSkills().catch(() => null)

  // An older backend names no provenance: the answer is unknown, so nothing counts.
  if (!skills || skills.some(skill => !skill.provenance)) {
    return
  }

  const own = skills.filter(skill => skill.provenance === 'agent')

  if (own.length > 0 && own.every(skill => created.includes(skill.name))) {
    recordFor('ia.sticking.first_skill')
  }
}
