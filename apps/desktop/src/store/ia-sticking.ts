/**
 * What makes Hermes stick, as closed IA counters (`ia.sticking.*`): the first routine saved (counted by
 * the Routines sheet, which knows its list was empty) and the first skill Hermes saved.
 *
 * "First" is read from the backend's own list, never from a latch of this module's: a skill is the
 * first when the agent-made skills are now no more than the ones this call created. The list is read only
 * while collection is on, and the answer belongs to the scope that asked (captureIaRecorder).
 */

import { getSkills } from '@/hermes'
import { recordOf } from '@/lib/connector-tools'

import { desktopMetricsEnabled } from './desktop-metrics'
import { captureIaRecorder } from './ia-metrics'
import { $recordsIaMetrics } from './shell-policy'

/** How many skills a finished `skill_manage` call created: its single `create`, or a batch's created
 *  rows. A failed, refused or staged (awaiting approval) call created none. The result arrives parsed
 *  or as its JSON text, depending on the emitter. */
export function createdSkillCount(args: unknown, result: unknown): number {
  const outcome = recordOf(result)

  if (outcome.success !== true || outcome.staged === true) {
    return 0
  }

  if (Array.isArray(outcome.results)) {
    return outcome.results
      .map(row => recordOf(row))
      .filter(row => row.action === 'create' && row.success === true).length
  }

  const call = recordOf(args)

  return call.action === 'create' ? 1 : 0
}

/** A live `skill_manage` finished: count Hermes' first saved skill. */
export async function noteSkillManageComplete(args: unknown, result: unknown): Promise<void> {
  const created = createdSkillCount(args, result)

  if (!created || !desktopMetricsEnabled() || !$recordsIaMetrics.get()) {
    return
  }

  const recordFor = captureIaRecorder()
  const skills = await getSkills().catch(() => null)

  // An older backend names no provenance: the answer is unknown, so nothing counts.
  if (!skills || skills.some(skill => !skill.provenance)) {
    return
  }

  const own = skills.filter(skill => skill.provenance === 'agent')

  // Counted, not named: the list shows a skill by its declared name, which need not be the name
  // the call created it under.
  if (own.length > 0 && own.length <= created) {
    recordFor('ia.sticking.first_skill')
  }
}
