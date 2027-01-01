/**
 * What makes Hermes stick, as closed IA counters (`ia.sticking.*`): the first routine saved (counted by
 * the Routines sheet, which knows its list was empty) and the first skill Hermes saved.
 *
 * "First" is read from the backend's own list, never from a latch of this module's: a skill is the
 * first when the agent-made skills are now no more than the ones this call created. The list is read only
 * while collection is on, and the answer belongs to the scope that asked (captureIaRecorder). Creations
 * that finish while a read is out share its answer, so two first skills made together count once.
 */

import { $apiRequestScope } from '@/api/client'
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

/** Creations reported for one scope whose list read has not answered yet. */
interface SkillTally {
  created: number
  reports: number
  settled: Promise<void>
}

const openTallies = new Map<string, SkillTally>()

/** A live `skill_manage` finished: count Hermes' first saved skill. */
export function noteSkillManageComplete(args: unknown, result: unknown): Promise<void> {
  const created = createdSkillCount(args, result)

  if (!created || !desktopMetricsEnabled() || !$recordsIaMetrics.get()) {
    return Promise.resolve()
  }

  const { connectionId, profile } = $apiRequestScope.get()
  const key = `${connectionId}|${profile}`
  const open = openTallies.get(key)

  // Creations that finish together are answered together: each one's own read would already list
  // the other's skill, so neither would look like the first.
  if (open) {
    open.created += created
    open.reports += 1

    return open.settled
  }

  const tally: SkillTally = { created, reports: 1, settled: Promise.resolve() }

  openTallies.set(key, tally)
  tally.settled = settleFirstSkill(key, tally, captureIaRecorder())

  return tally.settled
}

async function settleFirstSkill(
  key: string,
  tally: SkillTally,
  recordFor: ReturnType<typeof captureIaRecorder>
): Promise<void> {
  let reports = 0

  try {
    // A creation reported while the list was out may or may not be in it: only a read that started
    // after every reported creation can be compared with their total.
    while (reports !== tally.reports) {
      reports = tally.reports
      const skills = await getSkills().catch(() => null)

      // An older backend names no provenance: the answer is unknown, so nothing counts.
      if (!skills || skills.some(skill => !skill.provenance)) {
        return
      }

      const own = skills.filter(skill => skill.provenance === 'agent')

      // Counted, not named: the list shows a skill by its declared name, which need not be the name
      // the call created it under.
      if (reports === tally.reports && own.length > 0 && own.length <= tally.created) {
        recordFor('ia.sticking.first_skill')
      }
    }
  } finally {
    // Closed in the tick its answer is read, so a later report starts a read of its own.
    openTallies.delete(key)
  }
}
